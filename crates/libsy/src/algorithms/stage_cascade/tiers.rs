// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use async_trait::async_trait;

use super::ledger::{SessionLedgerStore, classify_tool_signals};
use super::observe::{DecisionObservation, ObservationEmitter};
use super::plan::{StageCascadePlan, StageTierPlan};
use crate::algorithms::fall_through::FallThrough;
use crate::algorithms::llm_class::{LlmClassifierConfig, LlmTaskClassifier};
use crate::algorithms::stage::StageRouterConfig;
use crate::algorithms::util::capacity;
use crate::algorithms::util::stage::{
    DecisionSource, PickOutcome, PickerMode, Tier, has_hard_text_cue, pick_tier,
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
const HOLD_PREFIX: &str = "stage_tier_hold:";

fn hold_key(id: &str) -> String {
    format!("{HOLD_PREFIX}{id}")
}

fn escalated(signal: &crate::algorithms::util::tool_signals::ToolSignals) -> bool {
    signal.severity >= 0.7
        || signal.repeated_failure
        || signal.compacted
        || signal.loop_repeated_result
        || signal.loop_repeated_call
        || signal.loop_alternating
        || signal.loop_error_streak
        || signal.same_file_churn
        || (signal.verification_failed && signal.edits_since_verification)
}

struct TierEligibilityGate {
    plan: Arc<StageCascadePlan>,
}

#[async_trait]
impl Classifier for TierEligibilityGate {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        if !crate::algorithms::util::request_facts::RequestCapabilityFacts::of(&request.llm_request)
            .has_images
        {
            return Ok((Classification::Ambiguous(vec![]), None));
        }
        let eligible = self.plan.eligible_for_request(request, false);
        if eligible.is_empty() {
            let forced = self
                .plan
                .eligible_for_request(request, true)
                .into_iter()
                .find(|tier| tier.allow_hard_forced_judge_only);
            let Some(tier) = forced else {
                return Err(LibsyError::AlgorithmError {
                    message: "request does not match any eligible stage cascade tier".into(),
                });
            };
            return self.choose(state, driver, tier, "hard_forced");
        }
        let default = self.plan.default_for_request(request)?;
        let has_constraint = self
            .plan
            .tiers
            .iter()
            .any(|tier| tier.supports_images == Some(false));
        if !has_constraint {
            return Ok((Classification::Ambiguous(vec![]), None));
        }
        let chosen = if state.tool_signals.as_ref().is_some_and(escalated) {
            eligible.last().copied().unwrap_or(default)
        } else {
            eligible
                .iter()
                .find(|tier| tier.id == default.id)
                .copied()
                .unwrap_or(default)
        };
        self.choose(state, driver, chosen, "modality_eligibility")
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
    capable_hold_turns: i64,
    ledger: Arc<SessionLedgerStore>,
    observer: Option<Arc<ObservationEmitter>>,
}

impl TierStageClassifier {
    fn new(
        plan: Arc<StageCascadePlan>,
        mode: PickerMode,
        confidence_threshold: f64,
        capable_hold_turns: i64,
        observer: Option<Arc<ObservationEmitter>>,
    ) -> Self {
        Self {
            plan,
            mode,
            confidence_threshold,
            capable_hold_turns,
            ledger: Arc::new(SessionLedgerStore::default()),
            observer,
        }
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

    fn set_hold(&self, state: &mut State, tier: &StageTierPlan) {
        if self.capable_hold_turns == 0 {
            return;
        }
        let key = hold_key(&tier.id);
        if self.capable_hold_turns < 0 {
            state.extra.insert(key, StateValue::Bool(true));
        } else {
            state
                .extra
                .insert(key, StateValue::Count(self.capable_hold_turns as u32));
        }
    }

    fn score_tier(
        &self,
        state: &mut State,
        request: &Request,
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
            let target = driver.first_model_for(&held.category)?.clone();
            record_routing_decision(DecisionSource::CapableHold, driver.provider_model(&target));
            driver.set_evidence(serde_json::json!({
                "source": "tier_hold",
                "verdict": held.id,
            }));
            return Ok((
                Classification::Scores(vec![Score {
                    target,
                    confidence: 1.0,
                    category: Some(held.category.clone()),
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
        let ledger = self.ledger.record(request, &current.id, observation);
        let Some(signal) = state.tool_signals.clone() else {
            if has_hard_text_cue(request) {
                return Ok((Classification::Ambiguous(vec![]), None));
            }
            let selected =
                if !current.judge_only && current.rank > default.rank && !ledger.recovery_ready() {
                    current
                } else {
                    default
                };
            return self.resolved(state, driver, selected, DecisionSource::NoSignal, None);
        };
        let outcome = pick_tier(&signal, self.mode, self.confidence_threshold);
        match outcome {
            PickOutcome::ConsultClassifier { .. } => Ok((Classification::Ambiguous(vec![]), None)),
            PickOutcome::Resolved {
                tier,
                source,
                confidence,
                ..
            } => {
                let wants_escalation = tier == Tier::Capable;
                let source = if source == DecisionSource::NoSignal && has_hard_text_cue(request) {
                    return Ok((Classification::Ambiguous(vec![]), None));
                } else {
                    source
                };
                let lower = if eligible.iter().any(|tier| tier.id == default.id) {
                    default
                } else {
                    *eligible.first().unwrap_or(&current)
                };
                let proposed = if wants_escalation {
                    eligible
                        .iter()
                        .copied()
                        .find(|tier| tier.rank > current.rank)
                        .unwrap_or(current)
                } else if !current.judge_only
                    && current.rank > lower.rank
                    && !ledger.recovery_ready()
                {
                    current
                } else {
                    lower
                };
                let (selected, source) = if wants_escalation
                    && source != DecisionSource::Override
                    && capacity::allows_escalation(request, &proposed.id) == Some(false)
                {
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
                self.resolved(state, driver, selected, source, confidence)
            }
        }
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
                    .eligible_for_request(request, false)
                    .into_iter()
                    .map(|tier| tier.id.as_str())
                    .collect::<Vec<_>>();
                observer.emit_decision(
                    request,
                    &DecisionObservation {
                        plan_fingerprint: &self.plan.fingerprint,
                        source: &source,
                        selected_tier: &tier.id,
                        selected_rank: tier.rank,
                        category: tier.category.as_str(),
                        provider_model: driver.provider_model(selected_model_id).as_str(),
                        confidence: None,
                        prior_tier: previous.as_deref(),
                        candidates,
                        outcome: observation.class,
                        rounds_in_tier: ledger.rounds_in_tier,
                        recovery_ready: ledger.recovery_ready(),
                    },
                );
            }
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
            if previous.is_some_and(|previous| tier.rank > previous.rank) {
                self.set_hold(state, tier);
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
        if !unverified {
            return;
        }
        let key = "unverified_completion";
        let next = match state.extra.get(key) {
            Some(StateValue::Count(count)) => count.saturating_add(1),
            _ => 1,
        };
        state.extra.insert(key.to_string(), StateValue::Count(next));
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
        let (classification, served) = self.inner.score(state, request, driver).await?;
        if let Some(winner) = classification.argmax(false)? {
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

pub(crate) fn build_tiered_route(config: StageRouterConfig) -> Result<FallThrough> {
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
    if !(0.0..=1.0).contains(&config.confidence_threshold) {
        return Err(LibsyError::AlgorithmError {
            message: format!(
                "confidence_threshold must be between 0 and 1, got {}",
                config.confidence_threshold
            ),
        });
    }
    let signals = ToolSignalProcessor {
        recent_window: config
            .recent_window
            .unwrap_or(crate::algorithms::util::tool_signals::DEFAULT_RECENT_WINDOW),
        tool_semantics: config.tool_semantics,
    };
    let observer = ObservationEmitter::from_env();
    let classifier = Arc::new(TierStageClassifier::new(
        Arc::new(plan.clone()),
        config.mode,
        config.confidence_threshold,
        config.capable_hold_turns,
        observer,
    ));
    let mut route = FallThrough::new_with_state()
        .with_name("stage_cascade")
        .with_processor(Arc::new(signals))
        .with_processor(classifier.clone())
        .with_classifier(Arc::new(TierEligibilityGate {
            plan: Arc::new(plan.clone()),
        }))
        .with_classifier(classifier);
    if let Some(fallback) = config.llm_fallback {
        let inner = LlmTaskClassifier::new(LlmClassifierConfig::Capability {
            config: fallback.config,
        })?;
        route = route.with_classifier(Arc::new(JudgeStamp {
            inner: Arc::new(inner),
            judge: fallback.target,
        }));
    }
    route = route.with_classifier(Arc::new(TierFallOpen {
        plan: Arc::new(plan),
    }));
    Ok(route)
}
