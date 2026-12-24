// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;

use super::ledger::{SessionLedgerStore, classify_tool_signals};
use super::observe::{DecisionObservation, ObservationEmitter};
use super::plan::{
    StageCascadePlan, StageCascadePolicyConfig, StageCascadePolicyMode, StageTierPlan,
};
use super::shadow::{SHADOW_PROPOSAL_STATE_KEY, ShadowProposal};
use crate::algorithms::fall_through::FallThrough;
use crate::algorithms::llm_class::{LlmClassifierConfig, LlmTaskClassifier};
use crate::algorithms::stage::{StageRouterConfig, TierPromptProcessor};
use crate::algorithms::util::capacity;
use crate::algorithms::util::prompts;
use crate::algorithms::util::stage::{
    DecisionSource, HandoffNoteConfig, PickOutcome, PickerMode, Tier, has_hard_text_cue, pick_tier,
    record_routing_decision,
};
use crate::algorithms::util::tool_signals::ToolSignalProcessor;
use crate::core::algorithm::Driver;
use crate::core::classifier::{Classification, Classifier, Score};
use crate::core::processor::{Event, Processor};
use crate::core::state::{State, StateValue};
use crate::{LibsyError, Result};
use switchyard_protocol::{Request, Response};

const CURRENT_TIER_KEY: &str = "stage_tier_current";
const SOURCE_KEY: &str = "stage_tier_source";
const LAST_DECISION_CONTEXT_KEY: &str = "stage_tier_decision_context";
const PROPOSED_TIER_KEY: &str = "stage_tier_proposed";
const LAST_DECISION_COMPLETED_KEY: &str = "stage_tier_decision_completed";
const JUDGE_CALLED_KEY: &str = "stage_tier_judge_called";
const CONFIDENCE_KEY: &str = "stage_tier_confidence";
pub const DECISION_ID_STATE_KEY: &str = "stage_cascade_decision_id";
const HOLD_PREFIX: &str = "stage_tier_hold:";

fn hold_key(id: &str) -> String {
    format!("{HOLD_PREFIX}{id}")
}

fn escalated(
    signal: &crate::algorithms::util::tool_signals::ToolSignals,
    compaction_override: bool,
) -> bool {
    signal.severity >= 0.7
        || signal.repeated_failure
        || (signal.compacted && compaction_override)
        || signal.loop_repeated_result
        || signal.loop_repeated_call
        || signal.loop_alternating
        || signal.loop_error_streak
        || signal.same_file_churn
        || signal.semantic_actions.loop_repeated_read
        || (signal.verification_failed && signal.edits_since_verification)
}

struct TierEligibilityGate {
    plan: Arc<StageCascadePlan>,
    compaction_override: bool,
}

#[async_trait]
impl Classifier for TierEligibilityGate {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let eligible = self.plan.eligible_for_request(request, false);
        if eligible.is_empty() {
            let forced = self
                .plan
                .eligible_for_request(request, true)
                .into_iter()
                .find(|tier| tier.allow_hard_forced_judge_only);
            let Some(tier) = forced else {
                return Err(self.plan.default_for_request(request).err().unwrap_or(
                    LibsyError::AlgorithmError {
                        message: "request does not match any eligible stage cascade tier".into(),
                    },
                ));
            };
            return self.choose(state, driver, tier, "hard_forced");
        }
        if !self
            .plan
            .tiers
            .iter()
            .any(|tier| self.plan.hard_rejection(request, tier).is_some())
        {
            return Ok((Classification::Ambiguous(vec![]), None));
        }
        let default = self.plan.default_for_request(request)?;
        let chosen = if state
            .tool_signals
            .as_ref()
            .is_some_and(|signal| escalated(signal, self.compaction_override))
        {
            eligible.last().copied().unwrap_or(default)
        } else {
            eligible
                .iter()
                .find(|tier| tier.id == default.id)
                .copied()
                .unwrap_or(default)
        };
        self.choose(state, driver, chosen, "hard_eligibility")
    }
}

impl TierEligibilityGate {
    fn choose(
        &self,
        state: &mut State,
        driver: &Driver,
        tier: &StageTierPlan,
        source: &str,
    ) -> Result<(Classification, Option<Response>)> {
        state.extra.insert(
            SOURCE_KEY.to_string(),
            StateValue::String(source.to_string()),
        );
        let target = driver.first_model_for(&tier.category)?.clone();
        record_routing_decision(DecisionSource::Override, driver.provider_model(&target));
        let evidence = serde_json::json!({
            "source": source,
            "verdict": tier.id,
            "category": tier.category.as_str(),
        });
        driver.set_evidence(evidence);
        Ok((
            Classification::Scores(vec![Score {
                target,
                confidence: 1.0,
                category: Some(tier.category.clone()),
            }]),
            None,
        ))
    }
}

struct TierStageClassifier {
    plan: Arc<StageCascadePlan>,
    mode: PickerMode,
    confidence_threshold: f64,
    capable_first_threshold: f64,
    compaction_override: bool,
    capable_hold_turns: i64,
    efficient_hold_turns: Option<i64>,
    handoff_notes: Option<HandoffNoteConfig>,
    ledger: Arc<SessionLedgerStore>,
    observer: Option<Arc<ObservationEmitter>>,
    policy: StageCascadePolicyConfig,
    escalation_budget: Arc<parking_lot::Mutex<BTreeMap<String, (Instant, u32)>>>,
}

impl TierStageClassifier {
    #[allow(clippy::too_many_arguments)]
    fn new(
        plan: Arc<StageCascadePlan>,
        mode: PickerMode,
        confidence_threshold: f64,
        capable_first_threshold: f64,
        compaction_override: bool,
        capable_hold_turns: i64,
        efficient_hold_turns: Option<i64>,
        handoff_notes: Option<HandoffNoteConfig>,
        observer: Option<Arc<ObservationEmitter>>,
        policy: StageCascadePolicyConfig,
    ) -> Self {
        Self {
            plan,
            mode,
            confidence_threshold,
            capable_first_threshold,
            compaction_override,
            capable_hold_turns,
            efficient_hold_turns,
            handoff_notes,
            ledger: Arc::new(SessionLedgerStore::default()),
            observer,
            policy,
            escalation_budget: Arc::new(parking_lot::Mutex::new(BTreeMap::new())),
        }
    }

    fn consume_unknown_capacity_budget(&self, tier: &str) -> bool {
        let now = Instant::now();
        let mut budgets = self.escalation_budget.lock();
        budgets.retain(|_, (window_start, _)| {
            now.saturating_duration_since(*window_start) < Duration::from_secs(60)
        });
        let entry = budgets
            .entry(tier.to_string())
            .or_insert((now, self.policy.max_escalations_per_minute));
        if entry.1 == 0 {
            return false;
        }
        entry.1 -= 1;
        true
    }

    fn consume_hold<'a>(
        &self,
        state: &mut State,
        eligible: &[&'a StageTierPlan],
    ) -> Option<&'a StageTierPlan> {
        for tier in eligible {
            let key = hold_key(&tier.id);
            match state.extra.get_mut(&key) {
                Some(StateValue::Count(remaining)) if *remaining > 0 => {
                    *remaining -= 1;
                    if *remaining == 0 {
                        state.extra.remove(&key);
                    }
                    return Some(*tier);
                }
                Some(StateValue::Bool(true)) => return Some(*tier),
                _ => {}
            }
        }
        None
    }

    fn set_hold(&self, state: &mut State, tier: &StageTierPlan, turns: i64) {
        if turns == 0 {
            return;
        }
        let key = hold_key(&tier.id);
        if turns < 0 {
            state.extra.insert(key, StateValue::Bool(true));
        } else {
            state.extra.insert(key, StateValue::Count(turns as u32));
        }
    }

    fn apply_handoff_note(
        &self,
        request: &mut Request,
        tier: &StageTierPlan,
        source: DecisionSource,
    ) {
        let Some(config) = &self.handoff_notes else {
            return;
        };
        let tier = match &tier.category {
            switchyard_protocol::Category::Capable => Tier::Capable,
            switchyard_protocol::Category::Efficient => Tier::Efficient,
            _ => return,
        };
        if let Some(note) = config.note_for(tier, source) {
            prompts::append_note(&mut request.llm_request, note);
        }
    }

    fn record_shadow_proposal(
        &self,
        state: &mut State,
        decision_id: &str,
        served: &StageTierPlan,
        proposed: Option<&str>,
    ) {
        let proposal = if self.policy.mode == StageCascadePolicyMode::Shadow {
            proposed
                .filter(|id| *id != served.id)
                .and_then(|id| self.plan.tier(id))
                .and_then(|proposed| {
                    ShadowProposal {
                        decision_id: decision_id.to_string(),
                        plan_fingerprint: self.plan.fingerprint.clone(),
                        policy_fingerprint: self.policy.fingerprint(),
                        primary_tier: served.id.clone(),
                        primary_category: served.category.as_str().to_string(),
                        proposed_tier: proposed.id.clone(),
                        proposed_category: proposed.category.as_str().to_string(),
                    }
                    .encode()
                })
        } else {
            None
        };
        match proposal {
            Some(encoded) => {
                state.extra.insert(
                    SHADOW_PROPOSAL_STATE_KEY.to_string(),
                    StateValue::String(encoded),
                );
            }
            None => {
                state.extra.remove(SHADOW_PROPOSAL_STATE_KEY);
            }
        }
    }

    fn score_tier(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let eligible = self.plan.eligible_for_request(request, false);
        if eligible.is_empty() {
            return self.plan.default_for_request(request).and_then(|tier| {
                let target = driver.first_model_for(&tier.category)?.clone();
                Ok((
                    Classification::Scores(vec![Score {
                        target,
                        confidence: 1.0,
                        category: Some(tier.category.clone()),
                    }]),
                    None,
                ))
            });
        }
        let default = self.plan.default_for_request(request)?;
        if let Some(held) = self.consume_hold(state, &eligible) {
            let mut selected = held;
            let mut source = if selected.category == switchyard_protocol::Category::Efficient {
                DecisionSource::EfficientHold
            } else {
                DecisionSource::CapableHold
            };
            let mut capacity_denied = false;
            if selected.category == switchyard_protocol::Category::Capable
                && capacity::allows_escalation(request, &selected.id) == Some(false)
                && let Some(fallback_tier) = eligible
                    .iter()
                    .copied()
                    .find(|tier| tier.category == switchyard_protocol::Category::Efficient)
            {
                selected = fallback_tier;
                source = DecisionSource::CapacityDenied;
                capacity_denied = true;
            }
            state.extra.insert(
                SOURCE_KEY.to_string(),
                StateValue::String(source.as_str().to_string()),
            );
            let target = driver.first_model_for(&selected.category)?.clone();
            record_routing_decision(source, driver.provider_model(&target));
            let mut evidence = serde_json::json!({
                "source": "tier_hold",
                "verdict": selected.id,
            });
            if capacity_denied {
                evidence["capacity_denied"] = serde_json::json!(true);
            }
            driver.set_evidence(evidence);
            return Ok((
                Classification::Scores(vec![Score {
                    target,
                    confidence: 1.0,
                    category: Some(selected.category.clone()),
                }]),
                None,
            ));
        }
        let current = state
            .extra
            .get(CURRENT_TIER_KEY)
            .and_then(|value| match value {
                StateValue::String(id) => Some(id.clone()),
                _ => None,
            })
            .and_then(|id| eligible.iter().find(|tier| tier.id == id).copied())
            .unwrap_or(default);
        let observation = classify_tool_signals(state.tool_signals.as_ref());
        let ledger = self
            .ledger
            .record(request, &current.id, current.rank, observation);
        let last_was_judge = matches!(
            state.extra.get(SOURCE_KEY),
            Some(StateValue::String(source)) if source == "llm_classifier"
        );
        let Some(mut signal) = state.tool_signals.clone() else {
            if has_hard_text_cue(request)
                || crate::algorithms::util::request_facts::RequestCapabilityFacts::of(
                    &request.llm_request,
                )
                .has_images
            {
                return Ok((Classification::Ambiguous(vec![]), None));
            }
            let selected = if !current.judge_only
                && current.rank > default.rank
                && !ledger.recovery_ready_with(self.policy.min_recovery_streak)
                && !last_was_judge
                && !ledger.pinned
            {
                current
            } else {
                default
            };
            return self.apply_policy(
                state,
                request,
                driver,
                current,
                selected,
                DecisionSource::NoSignal,
                None,
                &ledger,
            );
        };
        signal.compacted &= self.compaction_override;
        let (mode, threshold) = if self.mode == PickerMode::CapableFirst
            && self.plan.default_tier().category == switchyard_protocol::Category::Capable
        {
            (PickerMode::CapableFirst, self.capable_first_threshold)
        } else {
            (self.mode, self.confidence_threshold)
        };
        let outcome = pick_tier(&signal, mode, threshold);
        match outcome {
            PickOutcome::ConsultClassifier { .. } => Ok((Classification::Ambiguous(vec![]), None)),
            PickOutcome::Resolved {
                tier,
                source,
                confidence,
                ..
            } => {
                let wants_escalation = tier == Tier::Capable;
                let source = if source == DecisionSource::NoSignal
                    && (has_hard_text_cue(request)
                        || crate::algorithms::util::request_facts::RequestCapabilityFacts::of(
                            &request.llm_request,
                        )
                        .has_images)
                {
                    return Ok((Classification::Ambiguous(vec![]), None));
                } else {
                    source
                };
                let lower = if eligible.iter().any(|tier| tier.id == default.id) {
                    default
                } else {
                    *eligible.first().unwrap_or(&current)
                };
                let planned_capable_rank = self
                    .plan
                    .tiers
                    .iter()
                    .filter(|tier| tier.category == switchyard_protocol::Category::Capable)
                    .map(|tier| tier.rank)
                    .min();
                let proposed = if wants_escalation {
                    if planned_capable_rank.is_some_and(|rank| current.rank >= rank) {
                        current
                    } else {
                        eligible
                            .iter()
                            .copied()
                            .find(|tier| tier.rank > current.rank)
                            .unwrap_or(current)
                    }
                } else if !current.judge_only
                    && current.rank > lower.rank
                    && !ledger.recovery_ready_with(self.policy.min_recovery_streak)
                    && !last_was_judge
                    && !ledger.pinned
                {
                    current
                } else {
                    lower
                };
                let capacity_decision = if wants_escalation && source != DecisionSource::Override {
                    Some(capacity::escalation_decision(request, &proposed.id))
                } else {
                    None
                };
                let capacity_allowed = match capacity_decision {
                    Some(capacity::CapacityDecision::Denied) => false,
                    Some(capacity::CapacityDecision::Unknown) => {
                        self.consume_unknown_capacity_budget(&proposed.id)
                    }
                    Some(capacity::CapacityDecision::Allowed) | None => true,
                };
                let (selected, source) = if !capacity_allowed {
                    (
                        if eligible.iter().any(|tier| tier.id == current.id) {
                            current
                        } else {
                            default
                        },
                        DecisionSource::CapacityDenied,
                    )
                } else {
                    (proposed, source)
                };
                self.apply_policy(
                    state, request, driver, current, selected, source, confidence, &ledger,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_policy(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
        current: &StageTierPlan,
        selected: &StageTierPlan,
        source: DecisionSource,
        confidence: Option<f64>,
        ledger: &super::ledger::LedgerSnapshot,
    ) -> Result<(Classification, Option<Response>)> {
        let switch = selected.id != current.id;
        let action = if switch && self.policy.mode != StageCascadePolicyMode::Enforce {
            "observed"
        } else if switch
            && (ledger.agent_switches >= self.policy.max_switches_per_agent
                || ledger.session_switches >= self.policy.max_switches_per_session)
        {
            "budget_denied"
        } else {
            "served"
        };
        state.extra.insert(
            PROPOSED_TIER_KEY.to_string(),
            StateValue::String(selected.id.clone()),
        );
        let chosen = if action == "served" {
            selected
        } else {
            current
        };
        let chosen_source = match action {
            "observed" => DecisionSource::PolicyObserved,
            "budget_denied" => DecisionSource::SwitchBudgetDenied,
            _ => source,
        };
        self.apply_handoff_note(request, chosen, chosen_source);
        self.resolved(state, driver, chosen, chosen_source, confidence)
    }

    fn resolved(
        &self,
        state: &mut State,
        driver: &Driver,
        tier: &StageTierPlan,
        source: DecisionSource,
        confidence: Option<f64>,
    ) -> Result<(Classification, Option<Response>)> {
        state.extra.insert(
            SOURCE_KEY.to_string(),
            StateValue::String(source.as_str().to_string()),
        );
        let target = driver.first_model_for(&tier.category)?.clone();
        record_routing_decision(source, driver.provider_model(&target));
        let mut evidence = serde_json::json!({
            "source": source.as_str(),
            "verdict": tier.id,
            "category": tier.category.as_str(),
        });
        if let Some(confidence) = confidence {
            evidence["confidence"] = serde_json::json!(confidence);
        }
        match confidence {
            Some(confidence) => state.extra.insert(
                CONFIDENCE_KEY.to_string(),
                StateValue::String(format!("{confidence:.6}")),
            ),
            None => state.extra.remove(CONFIDENCE_KEY),
        };
        driver.set_evidence(evidence);
        Ok((
            Classification::Scores(vec![Score {
                target,
                confidence: confidence.unwrap_or(1.0),
                category: Some(tier.category.clone()),
            }]),
            None,
        ))
    }
}

#[async_trait]
impl Processor for TierStageClassifier {
    async fn process(&self, state: &mut State, event: Event<'_>) -> Result<()> {
        if let Event::Decision {
            request,
            selected_model_id,
            category: Some(category),
            driver,
            ..
        } = event
            && let Some(tier) = self.plan.tier_for_category(&category)
        {
            let previous = state
                .extra
                .get(CURRENT_TIER_KEY)
                .and_then(|value| match value {
                    StateValue::String(id) => Some(id.clone()),
                    _ => None,
                });
            let decision_id = uuid::Uuid::now_v7().to_string();
            state.extra.insert(
                DECISION_ID_STATE_KEY.to_string(),
                StateValue::String(decision_id.clone()),
            );
            let proposed = state
                .extra
                .get(PROPOSED_TIER_KEY)
                .and_then(|value| match value {
                    StateValue::String(tier) => Some(tier.clone()),
                    _ => None,
                });
            let judge_called = matches!(
                state.extra.remove(JUDGE_CALLED_KEY),
                Some(StateValue::Bool(true))
            );
            let confidence = match state.extra.remove(CONFIDENCE_KEY) {
                Some(StateValue::String(confidence)) => confidence.parse::<f64>().ok(),
                _ => None,
            };
            if let Some(observer) = &self.observer {
                let source = state
                    .extra
                    .get(SOURCE_KEY)
                    .and_then(|value| match value {
                        StateValue::String(source) => Some(source.clone()),
                        _ => None,
                    })
                    .unwrap_or_else(|| "fall_open".to_string());
                let observation = classify_tool_signals(state.tool_signals.as_ref());
                let ledger = self.ledger.peek(request, &tier.id);
                let candidates = self
                    .plan
                    .candidates_for_request(
                        request,
                        previous.as_deref(),
                        self.policy.max_candidates,
                    )
                    .into_iter()
                    .map(|tier| tier.id.as_str())
                    .collect::<Vec<_>>();
                let action = if source == "policy_observed" {
                    "observed"
                } else if source == "switch_budget_denied" {
                    "budget_denied"
                } else {
                    "served"
                };
                let decision_observation = DecisionObservation {
                    decision_id: &decision_id,
                    plan_fingerprint: &self.plan.fingerprint,
                    source: &source,
                    selected_tier: &tier.id,
                    selected_rank: tier.rank,
                    category: tier.category.as_str(),
                    provider_model: driver.provider_model(selected_model_id).as_str(),
                    confidence,
                    judge_called,
                    prior_tier: previous.as_deref(),
                    candidates,
                    outcome: observation.class,
                    rounds_in_tier: ledger.rounds_in_tier,
                    recovery_ready: ledger.recovery_ready_with(self.policy.min_recovery_streak),
                    policy_mode: self.policy.mode.as_str(),
                    policy_fingerprint: &self.policy.fingerprint(),
                    agent_switches: ledger.agent_switches,
                    session_switches: ledger.session_switches,
                    proposed_tier: proposed.as_deref(),
                    action,
                    reversals: ledger.reversals,
                    pinned: ledger.pinned,
                    failing_set: &observation.failing_set,
                    semantic_actions: state
                        .tool_signals
                        .as_ref()
                        .map(|signals| signals.semantic_actions),
                };
                observer.emit_decision(request, &decision_observation);
                state.extra.insert(
                    LAST_DECISION_CONTEXT_KEY.to_string(),
                    StateValue::String(observer.decision_context(request, &decision_observation)),
                );
                state.extra.insert(
                    LAST_DECISION_COMPLETED_KEY.to_string(),
                    StateValue::Bool(false),
                );
            }
            self.record_shadow_proposal(state, &decision_id, tier, proposed.as_deref());
            state.extra.remove(PROPOSED_TIER_KEY);
            let previous = state
                .extra
                .insert(
                    CURRENT_TIER_KEY.to_string(),
                    StateValue::String(tier.id.clone()),
                )
                .and_then(|value| match value {
                    StateValue::String(id) => self.plan.tier(&id).cloned(),
                    _ => None,
                });
            if let Some(previous) = previous {
                let max_rank = self
                    .plan
                    .tiers
                    .iter()
                    .map(|tier| tier.rank)
                    .max()
                    .unwrap_or(tier.rank);
                if tier.rank > previous.rank && tier.rank < max_rank {
                    self.set_hold(state, tier, self.capable_hold_turns);
                } else if tier.rank < previous.rank
                    && tier.category == switchyard_protocol::Category::Efficient
                    && let Some(turns) = self.efficient_hold_turns
                {
                    self.set_hold(state, tier, turns);
                }
            }
            if request
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.session_final)
                == Some(true)
            {
                self.ledger.remove(request);
            }
        }
        Ok(())
    }
}

#[async_trait]
impl Classifier for TierStageClassifier {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        self.score_tier(state, request, driver)
    }

    fn tracks_answers(&self) -> bool {
        true
    }

    fn observe_answer(&self, state: &mut State, answer: crate::core::algorithm::AnswerSummary) {
        if !answer.final_reply {
            return;
        }
        let unverified = state
            .tool_signals
            .as_ref()
            .is_some_and(|signals| signals.edits_since_verification || signals.verification_failed);
        if unverified {
            let key = "unverified_completion";
            let next = match state.extra.get(key) {
                Some(StateValue::Count(count)) => count.saturating_add(1),
                _ => 1,
            };
            state.extra.insert(key.to_string(), StateValue::Count(next));
        }
        if let Some(observer) = &self.observer {
            let already_completed = matches!(
                state.extra.get(LAST_DECISION_COMPLETED_KEY),
                Some(StateValue::Bool(true))
            );
            let context =
                state
                    .extra
                    .get(LAST_DECISION_CONTEXT_KEY)
                    .and_then(|value| match value {
                        StateValue::String(context) => Some(context.clone()),
                        _ => None,
                    });
            if !already_completed && let Some(context) = context {
                let outcome = classify_tool_signals(state.tool_signals.as_ref());
                observer.emit_turn_completion(
                    &context,
                    answer.final_reply,
                    outcome.class,
                    unverified,
                    answer.input_tokens,
                    answer.output_tokens,
                );
                state.extra.insert(
                    LAST_DECISION_COMPLETED_KEY.to_string(),
                    StateValue::Bool(true),
                );
            }
        }
    }
}

struct TierFallOpen {
    plan: Arc<StageCascadePlan>,
}

#[async_trait]
impl Classifier for TierFallOpen {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        state.extra.insert(
            SOURCE_KEY.to_string(),
            StateValue::String("fall_open".to_string()),
        );
        let tier = self.plan.default_for_request(request)?;
        let target = driver.first_model_for(&tier.category)?.clone();
        driver.set_evidence_if_empty(serde_json::json!({
            "source": "fall_open",
            "verdict": tier.id,
            "category": tier.category.as_str(),
        }));
        Ok((
            Classification::Scores(vec![Score {
                target,
                confidence: 0.0,
                category: Some(tier.category.clone()),
            }]),
            None,
        ))
    }
}

struct JudgeStamp {
    inner: Arc<dyn Classifier>,
    judge: Option<switchyard_protocol::ModelId>,
    plan: Arc<StageCascadePlan>,
    policy_mode: StageCascadePolicyMode,
}

#[async_trait]
impl Classifier for JudgeStamp {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        let scoped = self
            .judge
            .as_ref()
            .map(|judge| driver.for_judge(judge.clone()));
        let driver = scoped.as_ref().unwrap_or(driver);
        let (mut classification, served) = self.inner.score(state, request, driver).await?;
        if let Some(winner) = classification.argmax(false)? {
            state
                .extra
                .insert(JUDGE_CALLED_KEY.to_string(), StateValue::Bool(true));
            state.extra.insert(
                CONFIDENCE_KEY.to_string(),
                StateValue::String(format!("{:.6}", winner.confidence)),
            );
            let winner_tier = winner
                .category
                .as_ref()
                .and_then(|category| self.plan.tier_for_category(category).cloned());
            if self.policy_mode != StageCascadePolicyMode::Enforce
                && served.is_none()
                && let Some(winner_tier) = winner_tier
            {
                let current = state
                    .extra
                    .get(CURRENT_TIER_KEY)
                    .and_then(|value| match value {
                        StateValue::String(id) => self.plan.tier(id).cloned(),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.plan.default_tier().clone());
                if current.id != winner_tier.id {
                    state.extra.insert(
                        PROPOSED_TIER_KEY.to_string(),
                        StateValue::String(winner_tier.id.clone()),
                    );
                    let target = driver.first_model_for(&current.category)?.clone();
                    record_routing_decision(
                        DecisionSource::PolicyObserved,
                        driver.provider_model(&target),
                    );
                    classification = Classification::Scores(vec![Score {
                        target,
                        confidence: winner.confidence,
                        category: Some(current.category.clone()),
                    }]);
                    state.extra.insert(
                        SOURCE_KEY.to_string(),
                        StateValue::String(DecisionSource::PolicyObserved.as_str().to_string()),
                    );
                    driver.set_evidence(serde_json::json!({
                        "source": DecisionSource::PolicyObserved.as_str(),
                        "verdict": current.id,
                        "category": current.category.as_str(),
                        "proposed_tier": winner_tier.id,
                        "proposed_category": winner_tier.category.as_str(),
                        "confidence": winner.confidence,
                    }));
                    return Ok((classification, served));
                }
            }
            state.extra.insert(
                SOURCE_KEY.to_string(),
                StateValue::String("llm_classifier".to_string()),
            );
            record_routing_decision(
                DecisionSource::LlmClassifier,
                driver.provider_model(&winner.target),
            );
            driver.set_evidence_if_empty(serde_json::json!({"source": "llm-classifier"}));
        }
        Ok((classification, served))
    }
}

pub(crate) fn build_tiered_route(
    config: StageRouterConfig,
    observer: Option<Arc<ObservationEmitter>>,
) -> Result<FallThrough> {
    let plan = config
        .route_plan
        .clone()
        .ok_or_else(|| LibsyError::AlgorithmError {
            message: "tiered route requires a route plan".into(),
        })?;
    if let Some(fallback) = &config.llm_fallback
        && (fallback.config.classify_trigger
            != crate::algorithms::util::affinity::ClassifyTrigger::EveryRequest
            || fallback.config.message_hash_fallback)
    {
        return Err(LibsyError::AlgorithmError {
            message: "classify_trigger and message_hash_fallback have no effect on the stage fallback judge".into(),
        });
    }
    for (name, threshold) in [
        ("confidence_threshold", config.confidence_threshold),
        ("capable_first_threshold", config.capable_first_threshold),
    ] {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(LibsyError::AlgorithmError {
                message: format!("{name} must be between 0 and 1, got {threshold}"),
            });
        }
    }
    config.tool_semantics.validate()?;
    for (name, turns) in [
        ("capable_hold_turns", Some(config.capable_hold_turns)),
        ("efficient_hold_turns", config.efficient_hold_turns),
    ] {
        let Some(turns) = turns else { continue };
        if !(-1..=i64::from(u32::MAX)).contains(&turns) {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "{name} must be -1 or between 0 and {}, got {turns}",
                    u32::MAX
                ),
            });
        }
    }
    let capable_first_threshold = config.capable_first_threshold;
    let compaction_override = config.compaction_override;
    let efficient_hold_turns = config.efficient_hold_turns;
    let handoff_notes = config.handoff_notes.clone();
    let capable_system_prompt = config.capable_system_prompt.clone();
    let efficient_system_prompt = config.efficient_system_prompt.clone();
    let signals = ToolSignalProcessor {
        recent_window: config
            .recent_window
            .unwrap_or(crate::algorithms::util::tool_signals::DEFAULT_RECENT_WINDOW),
        tool_semantics: config.tool_semantics,
    };
    let policy_mode = config.policy.mode;
    let classifier = Arc::new(TierStageClassifier::new(
        Arc::new(plan.clone()),
        config.mode,
        config.confidence_threshold,
        capable_first_threshold,
        compaction_override,
        config.capable_hold_turns,
        efficient_hold_turns,
        handoff_notes,
        observer,
        config.policy,
    ));
    let mut route = FallThrough::new_with_state()
        .with_name("stage_cascade")
        .with_processor(Arc::new(signals))
        .with_processor(classifier.clone());
    if capable_system_prompt.is_some() || efficient_system_prompt.is_some() {
        route = route.with_processor(Arc::new(TierPromptProcessor::new(
            capable_system_prompt,
            efficient_system_prompt,
        )));
    }
    route = route
        .with_classifier(Arc::new(TierEligibilityGate {
            plan: Arc::new(plan.clone()),
            compaction_override,
        }))
        .with_classifier(classifier);
    if let Some(fallback) = config.llm_fallback {
        let inner = LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: fallback.config,
        })?;
        route = route.with_classifier(Arc::new(JudgeStamp {
            inner: Arc::new(inner),
            judge: fallback.target,
            plan: Arc::new(plan.clone()),
            policy_mode,
        }));
    }
    route = route.with_classifier(Arc::new(TierFallOpen {
        plan: Arc::new(plan),
    }));
    Ok(route)
}
