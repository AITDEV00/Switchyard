// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavior tests for the three-tier stage cascade.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, mpsc};

use switchyard_protocol::{
    Category, ContentBlock, DecisionAnswer, DecisionCitation, DecisionResponse, DecisionValue,
    LlmClientError, LlmRequest, Message, Metadata, ModelId, Probability, Request, Response, Role,
    ToolCall, ToolResult,
};

use super::StageCascade;
use super::observe::ObservationEmitter;
use super::shadow::shadow_proposal;
use crate::LlmFallback;
use crate::algorithms::llm_class::{
    CapabilityJudgeConfig, DecisionJudgeConfig, TaskClassifierConfig,
};
use crate::algorithms::stage::StageRouterConfig;
use crate::algorithms::stage_cascade::plan::{
    StageCascadePlan, StageCascadePolicyConfig, StageCascadePolicyMode, StageCascadeShadowConfig,
    StageTierPlan,
};
use crate::algorithms::util::affinity::ClassifyTrigger;
use crate::algorithms::util::stage::{HandoffNoteConfig, PickerMode};
use crate::core::algorithm::{Algorithm, Call, RuntimeModels};
use crate::core::testing::reply;
use crate::{DecisionChoice, LibsyError, Result, StageRouter};

const EFFICIENT: &str = "efficient";
const CAPABLE: &str = "capable";
const REASONER: &str = "reasoner";
const JUDGE: &str = "judge";

fn target(name: &str) -> ModelId {
    ModelId::new(name)
}

fn tier_map() -> BTreeMap<String, Category> {
    [
        (EFFICIENT.to_string(), Category::Efficient),
        (CAPABLE.to_string(), Category::Capable),
        (REASONER.to_string(), Category::Reasoner),
    ]
    .into()
}

/// A tiered decision judge over the three answer tiers, mirroring what a
/// stage_cascade route wires: three choices, one per tier, by exact name.
fn tiered_judge() -> DecisionJudgeConfig {
    DecisionJudgeConfig {
        choices: vec![
            DecisionChoice {
                id: EFFICIENT.into(),
                description: "ordinary work".into(),
            },
            DecisionChoice {
                id: CAPABLE.into(),
                description: "difficult coding".into(),
            },
            DecisionChoice {
                id: REASONER.into(),
                description: "genuinely reasoning-heavy turns".into(),
            },
        ],
        apply_cutoff_to: CAPABLE.into(),
        instructions: Some("pick a tier".into()),
        cutoff: None,
        tiers: Some(tier_map()),
        judge_deadline_ms: None,
        min_selected_probability: 0.0,
        min_margin: 0.0,
    }
}

fn cascade_config() -> StageRouterConfig {
    let judge = TaskClassifierConfig {
        judge: CapabilityJudgeConfig::Decision(tiered_judge()),
        fail_open: true,
        classify_trigger: ClassifyTrigger::EveryRequest,
        message_hash_fallback: false,
        recent_turn_window: None,
    };
    StageRouterConfig {
        llm_fallback: Some(LlmFallback {
            target: Some(target(JUDGE)),
            config: judge,
        }),
        ..StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
    }
}

fn cascade() -> Arc<dyn Algorithm> {
    Arc::new(StageCascade::new(cascade_config()).expect("test config is valid"))
}

fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
    [
        (Category::Judge, vec![target(JUDGE)]),
        (Category::Efficient, vec![target(EFFICIENT)]),
        (Category::Capable, vec![target(CAPABLE)]),
        (Category::Reasoner, vec![target(REASONER)]),
        (
            Category::Any,
            vec![target(CAPABLE), target(EFFICIENT), target(REASONER)],
        ),
    ]
    .into()
}

/// Records every served call: the target of model calls and the selected
/// choice of decision calls. Model calls echo their target so the answer's
/// origin is visible in the response text.
#[derive(Default)]
struct Recorder {
    model_calls: parking_lot::Mutex<Vec<String>>,
    decision_calls: parking_lot::Mutex<Vec<String>>,
    requests: parking_lot::Mutex<Vec<Request>>,
    selection: parking_lot::Mutex<Option<String>>,
    citations: parking_lot::Mutex<Option<Vec<DecisionCitation>>>,
    probabilities: parking_lot::Mutex<Option<Vec<f64>>>,
    fail_decisions: parking_lot::Mutex<bool>,
}

impl Recorder {
    fn select(self: &Arc<Self>, choice: &str) {
        *self.selection.lock() = Some(choice.to_string());
    }

    fn fail_decisions(self: &Arc<Self>) {
        *self.fail_decisions.lock() = true;
    }

    fn cite(self: &Arc<Self>, citations: Vec<DecisionCitation>) {
        *self.citations.lock() = Some(citations);
    }

    fn probabilities(self: &Arc<Self>, probabilities: Vec<f64>) {
        *self.probabilities.lock() = Some(probabilities);
    }

    /// Serves the routed leaf the way a host does after routing: records
    /// the target and echoes it back as the answer.
    fn serve_leaf(self: &Arc<Self>, target: ModelId, request: Request) -> Response {
        let target = target.to_string();
        self.model_calls.lock().push(target.clone());
        self.requests.lock().push(request);
        reply(target)
    }

    fn serve(
        self: &Arc<Self>,
    ) -> impl Fn(Call) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<()>> + Send>> + '_
    {
        let recorder = Arc::clone(self);
        move |call| {
            let recorder = Arc::clone(&recorder);
            Box::pin(async move {
                match call {
                    Call::Model(call) => {
                        let target = call.models.first().cloned().ok_or(LibsyError::NoTargets)?;
                        let response = recorder.serve_leaf(target, call.request.clone());
                        call.respond(std::future::ready(Ok(response))).await
                    }
                    Call::Decision(call) => {
                        let selected = recorder
                            .selection
                            .lock()
                            .clone()
                            .unwrap_or_else(|| EFFICIENT.to_string());
                        recorder.decision_calls.lock().push(selected.clone());
                        let citations = recorder.citations.lock().clone();
                        let probabilities = recorder.probabilities.lock().clone().map(|values| {
                            [EFFICIENT, CAPABLE, REASONER]
                                .iter()
                                .zip(values)
                                .map(|(id, value)| ((*id).to_string(), Probability(value)))
                                .collect::<BTreeMap<_, _>>()
                        });
                        let answer = if *recorder.fail_decisions.lock() {
                            Err(LibsyError::client_call(
                                JUDGE,
                                LlmClientError::General("decision service unavailable".into()),
                            ))
                        } else {
                            Ok(DecisionResponse {
                                id: None,
                                model: Some(call.model.clone()),
                                answers: BTreeMap::from([(
                                    "route".into(),
                                    DecisionAnswer {
                                        value: DecisionValue::Choice {
                                            selected,
                                            probabilities,
                                        },
                                        provider_confidence: None,
                                        citations,
                                    },
                                )]),
                                usage: Default::default(),
                            })
                        };
                        call.respond(std::future::ready(answer)).await
                    }
                }
            })
        }
    }
}

async fn drive(
    algorithm: Arc<dyn Algorithm>,
    request: Request,
    recorder: &Arc<Recorder>,
) -> Result<(ModelId, Response)> {
    let models = Arc::new(RuntimeModels::new(runtime_models()));
    let outcome = crate::drive(algorithm, request, Arc::clone(&models), recorder.serve()).await?;
    let selected = outcome.selected_model_id()?.clone();
    let response = match outcome.response {
        Some(response) => response,
        // The host serves the routed leaf; drive it the same way so the
        // recorder sees exactly the one completion the caller would pay for.
        None => recorder.serve_leaf(selected.clone(), outcome.request),
    };
    Ok((selected, response))
}

fn session_request(prompt: &str) -> Request {
    Request {
        llm_request: LlmRequest {
            model: Some("cascade".to_string()),
            messages: vec![Message::text(Role::User, prompt)],
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(Metadata {
            session_id: Some("session-1".to_string()),
            ..Default::default()
        }),
    }
}

/// One task followed by `failures` tool steps that all ended in an error.
fn failing_tool_request(failures: usize) -> Request {
    let mut messages = vec![Message::text(Role::User, "fix the build")];
    for index in 0..failures {
        let id = format!("call_{index}");
        messages.push(Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolCall(ToolCall {
                id: id.clone(),
                name: "Bash".to_string(),
                arguments: serde_json::json!({"command": "cargo test"}),
            })],
        ));
        messages.push(Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: id,
                content: vec![ContentBlock::Text {
                    text: "fatal runtime error: out of memory".to_string(),
                }],
                is_error: Some(true),
            })],
        ));
    }
    Request {
        llm_request: LlmRequest {
            model: Some("cascade".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(Metadata {
            session_id: Some("session-1".to_string()),
            ..Default::default()
        }),
    }
}

async fn answer_target(
    algorithm: Arc<dyn Algorithm>,
    request: Request,
    recorder: &Arc<Recorder>,
) -> String {
    let (selected, _) = drive(algorithm, request, recorder)
        .await
        .expect("drive succeeds");
    selected.to_string()
}

async fn answer_text(response: Response) -> String {
    let agg = response.llm_response.into_agg().await.expect("agg");
    agg.outputs
        .iter()
        .flat_map(|output| output.content.iter())
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

// ── Selection ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn ordinary_turn_defaults_to_efficient() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(EFFICIENT);
    let selected = answer_target(
        cascade(),
        session_request("summarize the meeting notes"),
        &recorder,
    )
    .await;
    assert_eq!(selected, EFFICIENT);
}

#[tokio::test]
async fn coding_turn_picks_capable() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let selected = answer_target(
        cascade(),
        session_request("hunt a multi-file concurrency bug across the scheduler"),
        &recorder,
    )
    .await;
    assert_eq!(selected, CAPABLE);
}

#[tokio::test]
async fn reasoning_turn_picks_reasoner() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(REASONER);
    let request = session_request(
        "prove whether this scheduling system can deadlock, and derive the exact constraint that prevents it",
    );
    let selected = answer_target(cascade(), request, &recorder).await;
    assert_eq!(selected, REASONER);
}

// ── Exactly one leaf, no consult ────────────────────────────────────────────

#[tokio::test]
async fn the_selected_tier_answers_with_exactly_one_leaf_call() {
    for choice in [EFFICIENT, CAPABLE, REASONER] {
        let recorder = Arc::new(Recorder::default());
        recorder.select(choice);
        let algorithm = cascade();
        let (selected, response) = drive(
            algorithm,
            session_request("debug this concurrent scheduler bug"),
            &recorder,
        )
        .await
        .expect("drive succeeds");
        assert_eq!(
            recorder.model_calls.lock().as_slice(),
            [choice.to_string()],
            "only the {choice} leaf may run"
        );
        assert_eq!(selected.to_string(), choice);
        let text = answer_text(response).await;
        assert_eq!(text, choice, "the leaf's own answer must reach the caller");
        // The only decision call is the cascade's own tier selection, made
        // before the leaf ran; no model is consulted after the answer.
        assert_eq!(recorder.decision_calls.lock().len(), 1);
    }
}

#[tokio::test]
async fn spend_only_for_the_chosen_leaf() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(REASONER);
    answer_target(
        cascade(),
        session_request("deep multi-step logical analysis with tight constraints"),
        &recorder,
    )
    .await;
    let calls = recorder.model_calls.lock().clone();
    assert_eq!(calls, vec![REASONER.to_string()]);
    // The other two leaves were never called, so no spend landed on them.
    assert!(!calls.contains(&EFFICIENT.to_string()));
    assert!(!calls.contains(&CAPABLE.to_string()));
}

// ── Disjoint origins: the hard paths never reach the reasoner ───────────────

#[tokio::test]
async fn tool_signal_escalation_lands_on_capable_even_when_the_judge_prefers_reasoner() {
    let recorder = Arc::new(Recorder::default());
    // The judge would pick the reasoner, but the hard path decides first.
    recorder.select(REASONER);
    let selected = answer_target(cascade(), failing_tool_request(3), &recorder).await;
    assert_eq!(selected, CAPABLE);
    // The signal override decided the turn, so the judge was never consulted.
    assert!(recorder.decision_calls.lock().is_empty());
}

#[tokio::test]
async fn a_hard_signal_from_capable_does_not_escalate_to_reasoner() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let algorithm = cascade();
    let first = answer_target(
        Arc::clone(&algorithm),
        session_request("hunt a multi-file concurrency bug across the scheduler"),
        &recorder,
    )
    .await;
    assert_eq!(first, CAPABLE);
    let second = answer_target(algorithm, failing_tool_request(3), &recorder).await;
    assert_eq!(
        second, CAPABLE,
        "hard signals must stay on the capable tier instead of climbing to reasoner"
    );
}

#[tokio::test]
async fn cascade_honors_compaction_override() -> Result<()> {
    for enabled in [true, false] {
        let mut config = cascade_config();
        config.compaction_override = enabled;
        let recorder = Arc::new(Recorder::default());
        let mut request = session_request("continue the refactor");
        request.llm_request.has_compaction = true;
        let algorithm: Arc<dyn Algorithm> = Arc::new(StageCascade::new(config)?);
        let selected = answer_target(algorithm, request, &recorder).await;
        assert_eq!(
            selected,
            if enabled { CAPABLE } else { EFFICIENT },
            "compaction_override={enabled}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn cascade_honors_efficient_hold_turns() -> Result<()> {
    let mut config = cascade_config();
    config.capable_hold_turns = 0;
    config.efficient_hold_turns = Some(2);
    let algorithm: Arc<dyn Algorithm> = Arc::new(StageCascade::new(config)?);
    let recorder = Arc::new(Recorder::default());

    recorder.select(CAPABLE);
    let first = answer_target(
        Arc::clone(&algorithm),
        session_request("hunt a multi-file concurrency bug across the scheduler"),
        &recorder,
    )
    .await;
    assert_eq!(first, CAPABLE);

    recorder.select(EFFICIENT);
    let second = answer_target(
        Arc::clone(&algorithm),
        session_request("summarize the meeting notes"),
        &recorder,
    )
    .await;
    assert_eq!(second, EFFICIENT);

    recorder.select(CAPABLE);
    let third = answer_target(
        Arc::clone(&algorithm),
        session_request("hunt a multi-file concurrency bug across the scheduler"),
        &recorder,
    )
    .await;
    assert_eq!(
        third, EFFICIENT,
        "the efficient hold must keep the de-escalated tier"
    );
    Ok(())
}

#[tokio::test]
async fn cascade_applies_prompts_and_handoff_notes() -> Result<()> {
    let mut config = cascade_config();
    config.capable_system_prompt = Some("CAPABLE PROMPT".into());
    config.efficient_system_prompt = Some("EFFICIENT PROMPT".into());
    config.handoff_notes = Some(HandoffNoteConfig::new("ESCALATION NOTE", None, true));
    let recorder = Arc::new(Recorder::default());
    let algorithm: Arc<dyn Algorithm> = Arc::new(StageCascade::new(config)?);
    let selected = answer_target(algorithm, failing_tool_request(3), &recorder).await;
    assert_eq!(selected, CAPABLE);
    let requests = recorder.requests.lock();
    let request = requests.last().ok_or_else(|| LibsyError::AlgorithmError {
        message: "missing served request".into(),
    })?;
    let serialized = format!("{:?}", request.llm_request);
    assert!(serialized.contains("CAPABLE PROMPT"), "{serialized}");
    assert!(serialized.contains("ESCALATION NOTE"), "{serialized}");
    Ok(())
}

// ── Classifier unavailable: stage_router parity ─────────────────────────────

#[tokio::test]
async fn an_unavailable_classifier_falls_open_like_a_stage_router() {
    let request = session_request("debug this function's race condition");
    let cascade_recorder = Arc::new(Recorder::default());
    cascade_recorder.fail_decisions();
    let cascade_selected = answer_target(cascade(), request.clone(), &cascade_recorder).await;
    // The same request through today's stage_router, whose judge is absent.
    let stage_router = Arc::new(
        StageRouter::new(StageRouterConfig::new(PickerMode::EfficientFirst, 0.5))
            .expect("valid stage config"),
    );
    let stage_recorder = Arc::new(Recorder::default());
    let stage_selected = answer_target(stage_router, request, &stage_recorder).await;
    assert_eq!(cascade_selected, stage_selected);
    // Both fell open to the picker's default tier.
    assert_eq!(cascade_selected, EFFICIENT);
    // One failed judge consult, then one leaf answering the turn.
    assert_eq!(cascade_recorder.decision_calls.lock().len(), 1);
    assert_eq!(
        cascade_recorder.model_calls.lock().as_slice(),
        [EFFICIENT.to_string()]
    );
}

// ── Configuration ────────────────────────────────────────────────────────────

#[test]
fn a_cascade_without_a_judge_is_rejected() {
    let config = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
    let error = match StageCascade::new(config) {
        Err(error) => error,
        Ok(_) => panic!("a cascade needs a tiered judge"),
    };
    assert!(
        error
            .to_string()
            .contains("stage_cascade requires a tiered decision judge"),
        "{error}"
    );
}

#[test]
fn a_cascade_with_a_binary_judge_is_rejected() {
    let judge = TaskClassifierConfig {
        judge: CapabilityJudgeConfig::Decision(DecisionJudgeConfig {
            tiers: None,
            ..tiered_judge()
        }),
        fail_open: true,
        classify_trigger: ClassifyTrigger::EveryRequest,
        message_hash_fallback: false,
        recent_turn_window: None,
    };
    let config = StageRouterConfig {
        llm_fallback: Some(LlmFallback {
            target: Some(target(JUDGE)),
            config: judge,
        }),
        ..StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
    };
    let error = match StageCascade::new(config) {
        Err(error) => error,
        Ok(_) => panic!("the judge must carry tier choices"),
    };
    assert!(
        error
            .to_string()
            .contains("stage_cascade requires a decision judge with tier choices"),
        "{error}"
    );
}

#[test]
fn a_cascade_judge_must_cover_every_plan_tier() {
    let mut judge = tiered_judge();
    judge.tiers.as_mut().expect("tiered judge").remove(REASONER);
    let config = StageRouterConfig {
        llm_fallback: Some(LlmFallback {
            target: Some(target(JUDGE)),
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Decision(judge),
                fail_open: true,
                classify_trigger: ClassifyTrigger::EveryRequest,
                message_hash_fallback: false,
                recent_turn_window: None,
            },
        }),
        ..StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
    };
    let error = match StageCascade::new(config) {
        Err(error) => error,
        Ok(_) => panic!("the judge must cover the plan tiers"),
    };
    assert!(
        error.to_string().contains("does not cover tier reasoner"),
        "{error}"
    );
}

#[test]
fn cascade_validates_stage_settings() {
    for mutate in [
        Box::new(|config: &mut StageRouterConfig| config.confidence_threshold = 1.5)
            as Box<dyn Fn(&mut StageRouterConfig)>,
        Box::new(|config: &mut StageRouterConfig| config.capable_hold_turns = -2),
        Box::new(|config: &mut StageRouterConfig| config.capable_first_threshold = -0.1),
    ] {
        let mut config = cascade_config();
        mutate(&mut config);
        assert!(StageCascade::new(config).is_err());
    }
}

// ── Holds: a reasoner selection arms no tier hold ────────────────────────────

#[tokio::test]
async fn a_reasoner_selection_arms_no_tier_hold() {
    // A classifier-selected reasoner is not a signal escalation, so it must
    // not pin the session to any tier: the next plain turn is judged on its
    // own merits and may land back on the default tier.
    let recorder = Arc::new(Recorder::default());
    recorder.select(REASONER);
    let algorithm = cascade();
    let models = Arc::new(RuntimeModels::new(runtime_models()));

    let first = crate::drive(
        Arc::clone(&algorithm),
        session_request("derive the invariant, this needs the deepest reasoning"),
        Arc::clone(&models),
        recorder.serve(),
    )
    .await
    .expect("first turn routes");
    assert_eq!(first.selected_model_id().unwrap().to_string(), REASONER);

    // The judge now selects the default tier for the follow-up.
    recorder.select(EFFICIENT);
    let second = crate::drive(
        Arc::clone(&algorithm),
        session_request("now just restate it in one sentence"),
        models,
        recorder.serve(),
    )
    .await
    .expect("second turn routes");
    // No hold forced the follow-up back onto the reasoner.
    assert_eq!(second.selected_model_id().unwrap().to_string(), EFFICIENT);
}

// ── Modality eligibility: an excluded tier never answers an image turn ────────

use crate::TierCapabilities;
use switchyard_protocol::ImageSource;

fn vision_constrained_cascade() -> Arc<dyn Algorithm> {
    let mut config = cascade_config();
    config.tier_capabilities = TierCapabilities {
        efficient_vision: Some(true),
        capable_vision: Some(false),
        reasoner_vision: Some(true),
    };
    Arc::new(StageCascade::new(config).expect("test config is valid"))
}

fn image_request(content: Vec<ContentBlock>) -> Request {
    let mut request = session_request("what is in this screenshot");
    request.llm_request.messages = vec![Message::new(Role::User, content)];
    request
}

fn screenshot_block() -> ContentBlock {
    ContentBlock::Image {
        source: ImageSource::Base64 {
            media_type: Some("image/png".to_string()),
            data: "aGVsbG8=".to_string(),
        },
    }
}

#[tokio::test]
async fn an_image_turn_never_lands_on_the_text_only_tier() {
    for excluded_choice in [CAPABLE] {
        let recorder = Arc::new(Recorder::default());
        // The judge, a hold, or a hard signal all point at the excluded tier.
        recorder.select(excluded_choice);
        let selected = answer_target(
            vision_constrained_cascade(),
            image_request(vec![
                ContentBlock::Text {
                    text: "describe this".to_string(),
                },
                screenshot_block(),
            ]),
            &recorder,
        )
        .await;
        assert_eq!(
            selected, EFFICIENT,
            "an image turn must route among the eligible tiers"
        );
    }
}

#[tokio::test]
async fn a_hard_signal_escalation_on_an_image_turn_skips_the_excluded_tier() {
    let recorder = Arc::new(Recorder::default());
    // Repeated failing tool results force the capable tier on a text turn.
    // On an image turn the same escalation must skip the text-only leaf
    // rather than produce a guaranteed 400.
    let mut request = failing_tool_request(3);
    request
        .llm_request
        .messages
        .push(Message::new(Role::User, vec![screenshot_block()]));
    let selected = answer_target(vision_constrained_cascade(), request, &recorder).await;
    assert_eq!(
        selected, REASONER,
        "escalation on an image turn goes to the highest eligible tier"
    );
}

#[tokio::test]
async fn a_text_turn_keeps_the_existing_three_tier_behavior_when_vision_is_constrained() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let selected = answer_target(
        vision_constrained_cascade(),
        session_request("refactor the scheduler module"),
        &recorder,
    )
    .await;
    assert_eq!(selected, CAPABLE);
}

#[tokio::test]
async fn an_image_in_history_keeps_the_session_off_the_excluded_tier() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let mut request = session_request("and now summarize our discussion");
    request
        .llm_request
        .messages
        .insert(0, Message::new(Role::User, vec![screenshot_block()]));
    let selected = answer_target(vision_constrained_cascade(), request, &recorder).await;
    assert_eq!(selected, EFFICIENT);
}

#[tokio::test]
async fn an_image_returned_by_a_tool_keeps_the_turn_off_the_excluded_tier() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let mut request = session_request("run the screenshot tool");
    request.llm_request.messages.push(Message::new(
        Role::Tool,
        vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: "call_0".to_string(),
            content: vec![screenshot_block()],
            is_error: None,
        })],
    ));
    let selected = answer_target(vision_constrained_cascade(), request, &recorder).await;
    assert_eq!(selected, EFFICIENT);
}

#[tokio::test]
async fn a_judge_outage_still_never_routes_an_image_to_the_excluded_tier() {
    let recorder = Arc::new(Recorder::default());
    recorder.fail_decisions();
    let selected = answer_target(
        vision_constrained_cascade(),
        image_request(vec![screenshot_block()]),
        &recorder,
    )
    .await;
    // Fail-open lands on the eligible default, never on the excluded tier.
    assert_eq!(selected, EFFICIENT);
}

#[tokio::test]
async fn an_image_turn_with_no_eligible_tier_fails_before_any_model_call() {
    let mut config = cascade_config();
    config.tier_capabilities = TierCapabilities {
        efficient_vision: Some(false),
        capable_vision: Some(false),
        reasoner_vision: Some(false),
    };
    let algorithm = Arc::new(StageCascade::new(config).expect("test config is valid"));
    let recorder = Arc::new(Recorder::default());
    let result = crate::drive(
        algorithm,
        image_request(vec![screenshot_block()]),
        Arc::new(RuntimeModels::new(runtime_models())),
        recorder.serve(),
    )
    .await;
    let error = match result {
        Ok(_) => panic!("no tier can serve an image turn; expected a failure"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("no tier accepts"));
    assert!(
        recorder.model_calls.lock().is_empty(),
        "the request must fail before any provider call"
    );
}

#[tokio::test]
async fn an_unconstrained_cascade_keeps_routing_image_turns_to_the_judge_tier() {
    // No declarations: the cascade must not change behavior for deployments
    // whose tiers are interchangeable.
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let selected = answer_target(
        cascade(),
        image_request(vec![screenshot_block()]),
        &recorder,
    )
    .await;
    assert_eq!(selected, CAPABLE);
}

#[tokio::test]
async fn fallback_candidates_on_an_image_turn_exclude_the_text_only_tier() {
    // The reviewer's core case at the routing layer: an image turn routed to
    // the vision-capable tier must carry fallback candidates that never
    // include the text-only tier, so a completion failure on the selected
    // tier cannot strand the request on a target that rejects images.
    let recorder = Arc::new(Recorder::default());
    recorder.select(EFFICIENT);
    let models = Arc::new(
        RuntimeModels::new(runtime_models()).with_image_targets(vec![
            (target(EFFICIENT), true),
            (target(CAPABLE), false),
            (target(REASONER), true),
        ]),
    );
    let outcome = crate::drive(
        vision_constrained_cascade(),
        image_request(vec![screenshot_block()]),
        models,
        recorder.serve(),
    )
    .await
    .expect("drive succeeds");
    let candidates = outcome.selected_model_ids.clone();
    assert_eq!(
        candidates,
        vec![target(EFFICIENT), target(REASONER)],
        "image fallback candidates must exclude the text-only tier"
    );
    assert!(
        !candidates.contains(&target(CAPABLE)),
        "the text-only tier must never be an image candidate"
    );
}

#[tokio::test]
async fn fallback_candidates_on_a_text_turn_keep_the_full_ordering() {
    // The same constrained route: a text turn keeps the original candidate
    // construction, so ordinary text behavior is unchanged.
    let recorder = Arc::new(Recorder::default());
    recorder.select(EFFICIENT);
    let models = Arc::new(
        RuntimeModels::new(runtime_models()).with_image_targets(vec![
            (target(EFFICIENT), true),
            (target(CAPABLE), false),
            (target(REASONER), true),
        ]),
    );
    let outcome = crate::drive(
        vision_constrained_cascade(),
        session_request("summarize the meeting notes"),
        models,
        recorder.serve(),
    )
    .await
    .expect("drive succeeds");
    assert_eq!(
        outcome.selected_model_ids,
        vec![target(EFFICIENT), target(CAPABLE), target(REASONER)],
        "text fallback candidates keep the original ordering"
    );
}

#[tokio::test]
async fn a_reasoner_only_vision_chain_offers_only_reasoner_candidates() {
    // When efficient and capable both reject images, the routed image turn
    // lands on the reasoner tier and its fallback list is empty rather than
    // reaching back for a tier that cannot serve the request.
    let mut config = cascade_config();
    config.tier_capabilities = TierCapabilities {
        efficient_vision: Some(false),
        capable_vision: Some(false),
        reasoner_vision: Some(true),
    };
    let algorithm = Arc::new(StageCascade::new(config).expect("test config is valid"));
    let recorder = Arc::new(Recorder::default());
    let models = Arc::new(
        RuntimeModels::new(runtime_models()).with_image_targets(vec![
            (target(EFFICIENT), false),
            (target(CAPABLE), false),
            (target(REASONER), true),
        ]),
    );
    let outcome = crate::drive(
        algorithm,
        image_request(vec![screenshot_block()]),
        models,
        recorder.serve(),
    )
    .await
    .expect("drive succeeds");
    assert_eq!(
        outcome.selected_model_ids,
        vec![target(REASONER)],
        "a reasoner-only vision chain has no other eligible candidate"
    );
}

fn with_capacity_header(mut request: Request, snapshot: &str) -> Request {
    let headers = request
        .metadata
        .get_or_insert_with(Metadata::default)
        .http_headers
        .get_or_insert_with(http::HeaderMap::new);
    headers.insert(
        "x-switchyard-tier-capacity",
        http::HeaderValue::from_str(snapshot).expect("valid header"),
    );
    request
}

#[tokio::test]
async fn ordinary_turn_skips_the_judge_without_a_routing_signal() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let selected = answer_target(
        cascade(),
        session_request("summarize the meeting notes"),
        &recorder,
    )
    .await;
    assert_eq!(selected, EFFICIENT);
    assert!(
        recorder.decision_calls.lock().is_empty(),
        "a turn with no routing signal must not pay for the judge"
    );
}

#[tokio::test]
async fn decision_verdicts_are_cached_for_an_unchanged_conversation() {
    let algorithm = cascade();
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let first = answer_target(
        algorithm.clone(),
        session_request("debug this concurrent scheduler bug"),
        &recorder,
    )
    .await;
    let second = answer_target(
        algorithm.clone(),
        session_request("debug this concurrent scheduler bug"),
        &recorder,
    )
    .await;
    assert_eq!(first, CAPABLE);
    assert_eq!(second, CAPABLE);
    assert_eq!(recorder.decision_calls.lock().len(), 1);

    recorder.select(EFFICIENT);
    let mut changed = session_request("debug this concurrent scheduler bug");
    changed
        .llm_request
        .messages
        .push(Message::text(Role::User, "debug the lock ordering"));
    let third = answer_target(algorithm, changed, &recorder).await;
    assert_eq!(third, EFFICIENT);
    assert_eq!(recorder.decision_calls.lock().len(), 2);
}

#[tokio::test]
async fn tiered_judge_records_citations_in_evidence_and_cache() -> Result<()> {
    let algorithm = cascade();
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let citations = vec![DecisionCitation::Message {
        index: 0,
        block: Some(0),
        reason_code: Some("task_goal".into()),
    }];
    recorder.cite(citations.clone());
    let request = session_request("debug this concurrent scheduler bug");
    let models = Arc::new(RuntimeModels::new(runtime_models()));

    let first = crate::drive(
        Arc::clone(&algorithm),
        request.clone(),
        Arc::clone(&models),
        recorder.serve(),
    )
    .await?;
    assert_eq!(first.selected_model_id()?.to_string(), CAPABLE);
    let first_evidence = first
        .metadata
        .expect("routing metadata")
        .evidence
        .expect("routing evidence");
    assert_eq!(first_evidence["source"], "decision_classifier");
    assert_eq!(first_evidence["citations"], serde_json::json!(citations));
    assert_eq!(recorder.decision_calls.lock().len(), 1);

    let second = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(second.selected_model_id()?.to_string(), CAPABLE);
    let second_evidence = second
        .metadata
        .expect("cached routing metadata")
        .evidence
        .expect("cached routing evidence");
    assert_eq!(second_evidence["source"], "decision_cache");
    assert_eq!(second_evidence["citations"], serde_json::json!(citations));
    assert_eq!(
        recorder.decision_calls.lock().len(),
        1,
        "a cached tier verdict must carry its citations"
    );
    Ok(())
}

#[tokio::test]
async fn observation_reports_judge_called_and_selected_probability() -> Result<()> {
    let (sender, receiver) = mpsc::sync_channel(8);
    let emitter = Arc::new(ObservationEmitter::with_sender(
        sender,
        b"test-key".to_vec(),
        "v1".to_string(),
    ));
    let algorithm: Arc<dyn Algorithm> = Arc::new(StageCascade::with_observer(
        cascade_config(),
        Some(emitter),
    )?);
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    recorder.probabilities(vec![0.2, 0.75, 0.05]);
    let selected = answer_target(
        algorithm,
        session_request("debug this concurrent scheduler bug"),
        &recorder,
    )
    .await;
    assert_eq!(selected, CAPABLE);
    let line = receiver.try_recv().expect("routing decision event");
    let value: serde_json::Value = serde_json::from_str(&line).expect("json event");
    assert_eq!(value["event"], "routing_decision");
    assert_eq!(value["judge_called"], true);
    let confidence = value["confidence"].as_f64().expect("confidence");
    assert!(
        (confidence - 0.75).abs() < 1e-6,
        "observation must carry the judge's selected probability, got {confidence}"
    );
    Ok(())
}

#[tokio::test]
async fn tiered_judge_rejects_unknown_citations_and_falls_open() -> Result<()> {
    let algorithm = cascade();
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    recorder.cite(vec![DecisionCitation::Evidence {
        id: "call_missing".into(),
        reason_code: None,
    }]);
    let request = session_request("debug this concurrent scheduler bug");
    let models = Arc::new(RuntimeModels::new(runtime_models()));
    let outcome = crate::drive(algorithm, request, Arc::clone(&models), recorder.serve()).await?;
    assert_eq!(outcome.selected_model_id()?.to_string(), EFFICIENT);
    let evidence = outcome
        .metadata
        .expect("routing metadata")
        .evidence
        .expect("routing evidence");
    assert_eq!(evidence["source"], "fail_open");
    assert_eq!(evidence["reason_code"], "invalid_verdict");
    assert_eq!(recorder.decision_calls.lock().len(), 1);
    Ok(())
}

#[tokio::test]
async fn a_failed_decision_call_opens_a_cooldown_for_following_turns() {
    let algorithm = cascade();
    let recorder = Arc::new(Recorder::default());
    recorder.fail_decisions();
    let first = answer_target(
        algorithm.clone(),
        session_request("debug this concurrent scheduler bug"),
        &recorder,
    )
    .await;
    assert_eq!(first, EFFICIENT);
    assert_eq!(recorder.decision_calls.lock().len(), 1);

    let mut next = session_request("debug this concurrent scheduler bug");
    next.llm_request
        .messages
        .push(Message::text(Role::User, "try another approach"));
    let second = answer_target(algorithm, next, &recorder).await;
    assert_eq!(second, EFFICIENT);
    assert_eq!(
        recorder.decision_calls.lock().len(),
        1,
        "the breaker must skip the judge while the failure cooldown is active"
    );
}

#[tokio::test]
async fn saturated_capable_tier_downgrades_an_optional_judge_escalation() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let request = with_capacity_header(
        session_request("debug this concurrent scheduler bug"),
        r#"{"tiers":{"capable":{"healthy":true,"rho":0.95,"headroom":0.05}}}"#,
    );
    let selected = answer_target(cascade(), request, &recorder).await;
    assert_eq!(selected, EFFICIENT);
}

#[tokio::test]
async fn healthy_capable_tier_keeps_the_judge_escalation() {
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let request = with_capacity_header(
        session_request("debug this concurrent scheduler bug"),
        r#"{"tiers":{"capable":{"healthy":true,"rho":0.20,"headroom":0.80}}}"#,
    );
    let selected = answer_target(cascade(), request, &recorder).await;
    assert_eq!(selected, CAPABLE);
}

#[tokio::test]
async fn saturated_capable_tier_still_serves_a_hard_signal_override() {
    let recorder = Arc::new(Recorder::default());
    let request = with_capacity_header(
        failing_tool_request(3),
        r#"{"tiers":{"capable":{"healthy":true,"rho":0.95,"headroom":0.05}}}"#,
    );
    let selected = answer_target(cascade(), request, &recorder).await;
    assert_eq!(selected, CAPABLE);
}

#[tokio::test]
async fn cached_verdict_survives_an_open_judge_breaker() {
    let algorithm = cascade();
    let recorder = Arc::new(Recorder::default());
    recorder.select(CAPABLE);
    let mut cached_request = session_request("debug this concurrent scheduler bug");
    cached_request.metadata = None;
    let first = answer_target(algorithm.clone(), cached_request.clone(), &recorder).await;
    assert_eq!(first, CAPABLE);
    assert_eq!(recorder.decision_calls.lock().len(), 1);

    recorder.fail_decisions();
    let mut other = session_request("debug the parser race condition");
    other.metadata = None;
    let _ = answer_target(algorithm.clone(), other, &recorder).await;
    assert_eq!(
        recorder.decision_calls.lock().len(),
        2,
        "a fresh decision failed and opened the breaker"
    );

    let cached = answer_target(algorithm, cached_request, &recorder).await;
    assert_eq!(cached, CAPABLE);
    assert_eq!(
        recorder.decision_calls.lock().len(),
        2,
        "a cached verdict must be served before the breaker rejects a call"
    );
}

#[tokio::test]
async fn explicit_judge_abstention_falls_open_without_caching_a_choice() {
    let recorder = Arc::new(Recorder::default());
    recorder.select("abstain");
    let request = session_request("debug this concurrent scheduler bug");
    let selected = answer_target(cascade(), request, &recorder).await;
    assert_eq!(selected, EFFICIENT);
    assert_eq!(recorder.decision_calls.lock().len(), 1);
    assert_eq!(
        recorder.model_calls.lock().as_slice(),
        [EFFICIENT.to_string()]
    );
}
fn named(name: &str) -> Category {
    Category::Named(std::sync::Arc::from(name))
}

fn generic_tiers() -> Vec<StageTierPlan> {
    vec![
        StageTierPlan {
            id: "fast".into(),
            category: named("fast"),
            rank: 0,
            description: "fast tier".into(),
            supports_images: Some(true),
            supports_audio: None,
            supports_video: None,
            supports_files: None,
            supports_tools: None,
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
        StageTierPlan {
            id: "balanced".into(),
            category: named("balanced"),
            rank: 10,
            description: "balanced tier".into(),
            supports_images: Some(true),
            supports_audio: None,
            supports_video: None,
            supports_files: None,
            supports_tools: None,
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
        StageTierPlan {
            id: "deep".into(),
            category: named("deep"),
            rank: 20,
            description: "deep tier".into(),
            supports_images: Some(false),
            supports_audio: None,
            supports_video: None,
            supports_files: None,
            supports_tools: None,
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
        StageTierPlan {
            id: "math".into(),
            category: named("math"),
            rank: 30,
            description: "math tier".into(),
            supports_images: Some(true),
            supports_audio: None,
            supports_video: None,
            supports_files: None,
            supports_tools: None,
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
    ]
}

fn generic_cascade() -> Arc<dyn Algorithm> {
    let plan = StageCascadePlan::new(generic_tiers(), Some("fast")).expect("valid plan");
    let judge = DecisionJudgeConfig {
        choices: generic_tiers()
            .into_iter()
            .map(|tier| DecisionChoice {
                id: tier.id,
                description: tier.description,
            })
            .collect(),
        tiers: Some(
            generic_tiers()
                .into_iter()
                .map(|tier| (tier.id, tier.category))
                .collect(),
        ),
        instructions: Some("pick a tier".into()),
        ..Default::default()
    };
    let config = StageRouterConfig {
        route_plan: Some(plan),
        llm_fallback: Some(LlmFallback {
            target: Some(target(JUDGE)),
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Decision(judge),
                fail_open: true,
                classify_trigger: ClassifyTrigger::EveryRequest,
                message_hash_fallback: false,
                recent_turn_window: None,
            },
        }),
        ..StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
    };
    Arc::new(StageCascade::new(config).expect("valid generic cascade"))
}

fn generic_cascade_with_policy(policy: StageCascadePolicyConfig) -> Arc<dyn Algorithm> {
    let plan = StageCascadePlan::new(generic_tiers(), Some("fast")).expect("valid plan");
    let judge = DecisionJudgeConfig {
        choices: generic_tiers()
            .into_iter()
            .map(|tier| DecisionChoice {
                id: tier.id,
                description: tier.description,
            })
            .collect(),
        tiers: Some(
            generic_tiers()
                .into_iter()
                .map(|tier| (tier.id, tier.category))
                .collect(),
        ),
        instructions: Some("pick a tier".into()),
        ..Default::default()
    };
    let config = StageRouterConfig {
        route_plan: Some(plan),
        llm_fallback: Some(LlmFallback {
            target: Some(target(JUDGE)),
            config: TaskClassifierConfig {
                judge: CapabilityJudgeConfig::Decision(judge),
                fail_open: true,
                classify_trigger: ClassifyTrigger::EveryRequest,
                message_hash_fallback: false,
                recent_turn_window: None,
            },
        }),
        policy,
        ..StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
    };
    Arc::new(StageCascade::new(config).expect("valid generic cascade"))
}

fn generic_runtime_models() -> HashMap<Category, Vec<ModelId>> {
    [
        (Category::Judge, vec![target(JUDGE)]),
        (named("fast"), vec![ModelId::new("fast")]),
        (named("balanced"), vec![ModelId::new("balanced")]),
        (named("deep"), vec![ModelId::new("deep")]),
        (named("math"), vec![ModelId::new("math")]),
        (
            Category::Any,
            vec![
                ModelId::new("fast"),
                ModelId::new("balanced"),
                ModelId::new("deep"),
                ModelId::new("math"),
            ],
        ),
    ]
    .into()
}

#[tokio::test]
async fn generic_n_tier_cascade_routes_by_plan_without_code_changes() -> Result<()> {
    let algorithm = generic_cascade();
    let recorder = Arc::new(Recorder::default());
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let request = session_request("summarize the meeting notes");
    let outcome = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(outcome.selected_model_id()?.as_str(), "fast");
    assert!(recorder.decision_calls.lock().is_empty());
    Ok(())
}

#[tokio::test]
async fn generic_n_tier_cascade_judge_can_select_a_specialist_tier() -> Result<()> {
    let algorithm = generic_cascade();
    let recorder = Arc::new(Recorder::default());
    recorder.select("math");
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let request = session_request("prove this theorem with interacting constraints");
    let outcome = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(outcome.selected_model_id()?.as_str(), "math");
    assert_eq!(recorder.decision_calls.lock().as_slice(), ["math"]);
    Ok(())
}

#[tokio::test]
async fn generic_n_tier_cascade_excludes_an_image_incapable_tier() -> Result<()> {
    let algorithm = generic_cascade();
    let recorder = Arc::new(Recorder::default());
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let mut request = session_request("describe this image");
    request.llm_request.messages.push(Message::new(
        Role::User,
        vec![ContentBlock::Image {
            source: switchyard_protocol::ImageSource::Url {
                url: "https://example.test/image.png".into(),
                detail: None,
            },
        }],
    ));
    let outcome = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(outcome.selected_model_id()?.as_str(), "fast");
    assert!(recorder.decision_calls.lock().is_empty());
    Ok(())
}

fn green_edit_request() -> Request {
    let mut messages = vec![Message::text(Role::User, "fix the failing test")];
    messages.push(Message::new(
        Role::Assistant,
        vec![ContentBlock::ToolCall(ToolCall {
            id: "edit_1".to_string(),
            name: "Edit".to_string(),
            arguments: serde_json::json!({
                "file_path": "src/lib.rs",
                "old_string": "old",
                "new_string": "new"
            }),
        })],
    ));
    messages.push(Message::new(
        Role::Tool,
        vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: "edit_1".to_string(),
            content: vec![ContentBlock::Text {
                text: "edit applied".to_string(),
            }],
            is_error: None,
        })],
    ));
    messages.push(Message::new(
        Role::Assistant,
        vec![ContentBlock::ToolCall(ToolCall {
            id: "test_1".to_string(),
            name: "Bash".to_string(),
            arguments: serde_json::json!({"command": "cargo test"}),
        })],
    ));
    messages.push(Message::new(
        Role::Tool,
        vec![ContentBlock::ToolResult(ToolResult {
            tool_call_id: "test_1".to_string(),
            content: vec![ContentBlock::Text {
                text: "test result: ok. 3 passed; 0 failed".to_string(),
            }],
            is_error: None,
        })],
    ));
    Request {
        llm_request: LlmRequest {
            model: Some("cascade".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(Metadata {
            session_id: Some("session-1".to_string()),
            ..Default::default()
        }),
    }
}

#[tokio::test]
async fn generic_tier_deescalates_only_after_verified_recovery() -> Result<()> {
    let algorithm = generic_cascade();
    let recorder = Arc::new(Recorder::default());
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let mut escalated = failing_tool_request(3);
    escalated.metadata = Some(Metadata {
        session_id: Some("session-1".to_string()),
        ..Default::default()
    });
    let outcome = crate::drive(
        algorithm.clone(),
        escalated,
        Arc::clone(&models),
        recorder.serve(),
    )
    .await?;
    assert_eq!(outcome.selected_model_id()?.as_str(), "balanced");

    let idle = crate::drive(
        algorithm.clone(),
        session_request("continue"),
        Arc::clone(&models),
        recorder.serve(),
    );
    let outcome = idle.await?;
    assert_eq!(
        outcome.selected_model_id()?.as_str(),
        "balanced",
        "a no-signal turn must not de-escalate without verified recovery"
    );

    let first = crate::drive(
        algorithm.clone(),
        green_edit_request(),
        Arc::clone(&models),
        recorder.serve(),
    );
    assert_eq!(first.await?.selected_model_id()?.as_str(), "balanced");

    let second = crate::drive(
        algorithm,
        green_edit_request(),
        Arc::clone(&models),
        recorder.serve(),
    );
    assert_eq!(second.await?.selected_model_id()?.as_str(), "fast");
    Ok(())
}

#[test]
fn generic_hard_constraints_filter_tools_and_context_without_engine_changes() -> Result<()> {
    let mut tiers = generic_tiers();
    tiers[0].supports_tools = Some(false);
    tiers[1].supports_tools = Some(true);
    tiers[0].context_limit_tokens = Some(10);
    let plan = StageCascadePlan::new(tiers, Some("fast"))?;
    let mut request = session_request("run the repository tests");
    request
        .llm_request
        .tools
        .push(switchyard_protocol::Tool::Function(
            switchyard_protocol::ToolDefinition {
                name: "bash".into(),
                description: None,
                parameters: serde_json::json!({"type": "object"}),
                strict: None,
            },
        ));
    let eligible = plan.eligible_for_request(&request, false);
    assert!(eligible.iter().all(|tier| tier.id != "fast"));
    assert!(eligible.iter().any(|tier| tier.id == "balanced"));
    assert_eq!(
        plan.hard_rejection(&request, plan.tier("fast").unwrap()),
        Some(super::plan::HardRequirement::Tools)
    );
    assert!(
        plan.unmet_requirements(&request).is_empty(),
        "a requirement some tier satisfies is not unmet"
    );
    let mut all_tool_incapable = generic_tiers();
    for tier in &mut all_tool_incapable {
        tier.supports_tools = Some(false);
    }
    let constrained = StageCascadePlan::new(all_tool_incapable, Some("fast")).expect("valid plan");
    assert!(
        constrained
            .unmet_requirements(&request)
            .contains(&super::plan::HardRequirement::Tools)
    );
    let too_large = session_request(&"x".repeat(200));
    assert_eq!(
        plan.hard_rejection(&too_large, plan.tier("fast").unwrap()),
        Some(super::plan::HardRequirement::Context)
    );
    Ok(())
}

#[test]
fn generic_plan_validates_soft_capabilities_and_context_limits() {
    let mut tiers = generic_tiers();
    tiers[0].soft_capabilities.insert("debugging".into(), 0.8);
    let plan = StageCascadePlan::new(tiers.clone(), Some("fast")).expect("valid plan");
    assert!(plan.fingerprint.contains("debugging=0.8000"));
    let mut invalid = tiers;
    invalid[0].soft_capabilities.insert("debugging".into(), 1.5);
    assert!(StageCascadePlan::new(invalid, Some("fast")).is_err());
    let mut zero = generic_tiers();
    zero[0].context_limit_tokens = Some(0);
    assert!(StageCascadePlan::new(zero, Some("fast")).is_err());
}

#[tokio::test]
async fn observe_policy_records_but_does_not_serve_a_switch() -> Result<()> {
    let algorithm = generic_cascade_with_policy(StageCascadePolicyConfig {
        mode: StageCascadePolicyMode::Observe,
        ..Default::default()
    });
    let recorder = Arc::new(Recorder::default());
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let mut request = failing_tool_request(3);
    request.metadata = Some(Metadata {
        session_id: Some("session-1".to_string()),
        ..Default::default()
    });
    let outcome = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(
        outcome.selected_model_id()?.as_str(),
        "fast",
        "observe mode must not serve the proposed escalation"
    );
    let evidence = outcome
        .metadata
        .expect("routing metadata")
        .evidence
        .expect("routing evidence");
    assert_eq!(evidence["source"], "policy_observed");
    assert_eq!(evidence["verdict"], "fast");
    Ok(())
}

#[tokio::test]
async fn shadow_policy_records_proposal_without_serving_the_switch() -> Result<()> {
    let algorithm = generic_cascade_with_policy(StageCascadePolicyConfig {
        mode: StageCascadePolicyMode::Shadow,
        shadow: Some(StageCascadeShadowConfig::default()),
        ..Default::default()
    });
    assert!(algorithm.shadow_config().is_some());
    let recorder = Arc::new(Recorder::default());
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let request = failing_tool_request(3);
    let outcome = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(outcome.selected_model_id()?.as_str(), "fast");
    let proposal = shadow_proposal(&outcome.state).expect("shadow proposal");
    assert_eq!(proposal.primary_tier, "fast");
    assert_eq!(proposal.primary_category, "fast");
    assert_eq!(proposal.proposed_tier, "balanced");
    assert_eq!(proposal.proposed_category, "balanced");
    assert_eq!(
        proposal.decision_id,
        crate::stage_cascade_decision_id(&outcome.state).expect("decision id")
    );
    assert_eq!(
        proposal.policy_fingerprint,
        StageCascadePolicyConfig {
            mode: StageCascadePolicyMode::Shadow,
            shadow: Some(StageCascadeShadowConfig::default()),
            ..Default::default()
        }
        .fingerprint()
    );
    Ok(())
}

#[tokio::test]
async fn shadow_policy_keeps_current_tier_when_judge_proposes_specialist() -> Result<()> {
    let algorithm = generic_cascade_with_policy(StageCascadePolicyConfig {
        mode: StageCascadePolicyMode::Shadow,
        shadow: Some(StageCascadeShadowConfig::default()),
        ..Default::default()
    });
    let recorder = Arc::new(Recorder::default());
    recorder.select("math");
    let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
    let request = session_request("prove this theorem with interacting constraints");
    let outcome = crate::drive(algorithm, request, models, recorder.serve()).await?;
    assert_eq!(outcome.selected_model_id()?.as_str(), "fast");
    let proposal = shadow_proposal(&outcome.state).expect("shadow proposal");
    assert_eq!(proposal.primary_tier, "fast");
    assert_eq!(proposal.proposed_tier, "math");
    assert_eq!(proposal.proposed_category, "math");
    assert_eq!(recorder.decision_calls.lock().as_slice(), ["math"]);
    let evidence = outcome
        .metadata
        .expect("routing metadata")
        .evidence
        .expect("routing evidence");
    assert_eq!(evidence["source"], "policy_observed");
    assert_eq!(evidence["verdict"], "fast");
    assert_eq!(evidence["proposed_tier"], "math");
    Ok(())
}

#[tokio::test]
async fn observe_and_enforce_modes_do_not_emit_shadow_proposals() -> Result<()> {
    for mode in [
        StageCascadePolicyMode::Observe,
        StageCascadePolicyMode::Enforce,
    ] {
        let algorithm = generic_cascade_with_policy(StageCascadePolicyConfig {
            mode,
            shadow: Some(StageCascadeShadowConfig::default()),
            ..Default::default()
        });
        let recorder = Arc::new(Recorder::default());
        let models = Arc::new(RuntimeModels::new(generic_runtime_models()));
        let outcome =
            crate::drive(algorithm, failing_tool_request(3), models, recorder.serve()).await?;
        assert!(shadow_proposal(&outcome.state).is_none());
    }
    Ok(())
}

#[test]
fn shadow_config_validation_rejects_unbounded_and_credential_settings() {
    StageCascadeShadowConfig::default()
        .validate()
        .expect("default shadow config is valid");
    let invalid = [
        (
            StageCascadeShadowConfig {
                sample_rate: 1.1,
                ..Default::default()
            },
            "sample_rate",
        ),
        (
            StageCascadeShadowConfig {
                max_concurrency: 0,
                ..Default::default()
            },
            "max_concurrency",
        ),
        (
            StageCascadeShadowConfig {
                max_queue_depth: 1025,
                ..Default::default()
            },
            "max_queue_depth",
        ),
        (
            StageCascadeShadowConfig {
                timeout_ms: 0,
                ..Default::default()
            },
            "timeout_ms",
        ),
        (
            StageCascadeShadowConfig {
                max_response_bytes: 0,
                ..Default::default()
            },
            "max_response_bytes",
        ),
        (
            StageCascadeShadowConfig {
                max_retries: 4,
                ..Default::default()
            },
            "max_retries",
        ),
        (
            StageCascadeShadowConfig {
                max_capture_bytes: 0,
                ..Default::default()
            },
            "max_capture_bytes",
        ),
        (
            StageCascadeShadowConfig {
                forward_headers: vec!["Authorization".into()],
                ..Default::default()
            },
            "credential header",
        ),
        (
            StageCascadeShadowConfig {
                forward_headers: vec!["x-trace".into(), "X-Trace".into()],
                ..Default::default()
            },
            "duplicate",
        ),
        (
            StageCascadeShadowConfig {
                forward_headers: vec!["bad header".into()],
                ..Default::default()
            },
            "invalid",
        ),
    ];
    for (shadow, expected) in invalid {
        let error = StageCascadePolicyConfig {
            mode: StageCascadePolicyMode::Shadow,
            shadow: Some(shadow),
            ..Default::default()
        }
        .validate()
        .expect_err("invalid shadow config must fail");
        assert!(
            error.to_string().contains(expected),
            "expected {expected:?} in {error}"
        );
    }
}
