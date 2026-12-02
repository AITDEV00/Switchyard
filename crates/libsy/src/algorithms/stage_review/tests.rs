// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavior tests for the stage review gate.

use std::collections::HashMap;
use std::sync::Arc;

use futures::StreamExt;
use switchyard_protocol::{
    AggLlmResponse, Category, ContentBlock, LlmRequest, LlmResponse, LlmResponseChunk,
    LlmResponseStreamEvent, Message, Metadata, ModelId, Request, Response, ResponseOutput, Role,
    ToolCall,
};

use super::StageReview;
use crate::LibsyError;
use crate::Result;
use crate::algorithms::stage::StageRouterConfig;
use crate::algorithms::util::stage::PickerMode;
use crate::core::algorithm::{Algorithm, Call};
use crate::core::testing::{Serve, reply, test_drive_with_models};
use switchyard_protocol::DecisionResponse;

const EFFICIENT: &str = "weak";
const CAPABLE: &str = "strong";
const REVIEWER: &str = "reviewer";

fn target(name: &str) -> ModelId {
    ModelId::new(name)
}

fn gate(max_reviews: u32) -> Arc<dyn Algorithm> {
    let stage = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
    let mut config = super::StageReviewConfig::over(stage);
    config.max_reviews = max_reviews;
    Arc::new(StageReview::new(config).expect("test config is valid"))
}

fn runtime_models() -> HashMap<Category, Vec<ModelId>> {
    [
        (Category::Efficient, vec![target(EFFICIENT)]),
        (Category::Capable, vec![target(CAPABLE)]),
        (Category::Judge, vec![target(REVIEWER)]),
        (Category::Any, vec![target(CAPABLE), target(EFFICIENT)]),
    ]
    .into()
}

fn session_request(session: &str) -> Request {
    Request {
        llm_request: LlmRequest {
            model: Some("reviewed".to_string()),
            messages: vec![Message::text(Role::User, "analyze the architecture")],
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(Metadata {
            session_id: Some(session.to_string()),
            ..Default::default()
        }),
    }
}

/// Records every call, answering each target with a settable reply.
#[derive(Default)]
struct Recorder {
    calls: parking_lot::Mutex<Vec<String>>,
    /// Reply the reviewer target gets; other targets echo their name.
    reviewer_reply: parking_lot::Mutex<Option<String>>,
}

impl Recorder {
    fn reviewer_calls(&self) -> usize {
        self.calls
            .lock()
            .iter()
            .filter(|c| c.as_str() == REVIEWER)
            .count()
    }

    fn serve(self: &Arc<Self>) -> impl Serve {
        let recorder = Arc::clone(self);
        move |target: ModelId, _request: Request| {
            let recorder = Arc::clone(&recorder);
            async move {
                let target = target.to_string();
                recorder.calls.lock().push(target.clone());
                let completion = if target == REVIEWER {
                    recorder
                        .reviewer_reply
                        .lock()
                        .clone()
                        .unwrap_or_else(|| "APPROVE".to_string())
                } else {
                    target.clone()
                };
                Ok(reply(completion))
            }
        }
    }
}

async fn drive(
    algorithm: Arc<dyn Algorithm>,
    request: Request,
    serve: impl Serve,
) -> Result<(ModelId, Response)> {
    test_drive_with_models(algorithm, request, runtime_models(), serve).await
}

async fn answer_text(algorithm: Arc<dyn Algorithm>, request: Request, serve: impl Serve) -> String {
    let (_, response) = drive(algorithm, request, serve)
        .await
        .expect("drive succeeds");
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

/// A turn whose visible answer asks for a tool call.
fn tool_call_response() -> Response {
    Response {
        llm_response: LlmResponse::Agg(AggLlmResponse {
            outputs: vec![ResponseOutput {
                role: Role::Assistant,
                content: vec![ContentBlock::ToolCall(ToolCall {
                    id: "t1".to_string(),
                    name: "bash".to_string(),
                    arguments: serde_json::json!({}),
                })],
                url_citations: Vec::new(),
                stop_reason: None,
            }],
            ..AggLlmResponse::default()
        }),
        metadata: None,
        upstream_headers: http::HeaderMap::new(),
    }
}

/// A streamed terminal answer whose events must survive APPROVE untouched.
fn streamed_events(text: &str) -> Vec<LlmResponseStreamEvent> {
    let mut events = Vec::new();
    for chunk in [(0usize, text), (0, " tail")] {
        events.push(LlmResponseStreamEvent::preserved(
            "openai_chat",
            serde_json::json!({"type": "delta"}),
            vec![LlmResponseChunk::TextDelta {
                index: chunk.0,
                text: chunk.1.to_string(),
            }],
        ));
    }
    events
}

// ── Eligibility ────────────────────────────────────────────────────────────

#[tokio::test]
async fn capable_tier_turns_bypass_the_gate_entirely() {
    // A repeated-failure history forces Stage's hard override to capable.
    let recorder = Arc::new(Recorder::default());
    *recorder.reviewer_reply.lock() = Some("NEEDS_DEEPER_REASONING should never appear".into());
    let mut request = session_request("s-capable");
    for _ in 0..3 {
        request.llm_request.messages.push(Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolCall(ToolCall {
                id: "c".to_string(),
                name: "Bash".to_string(),
                arguments: serde_json::json!({"command": "make test"}),
            })],
        ));
        request.llm_request.messages.push(Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(switchyard_protocol::ToolResult {
                tool_call_id: "c".to_string(),
                content: vec![ContentBlock::Text {
                    text: "Error: exit status 1\nfatal error: deadlock".to_string(),
                }],
                is_error: Some(true),
            })],
        ));
    }

    let answer = answer_text(gate(1), request, recorder.serve()).await;

    assert_eq!(answer, CAPABLE, "the capable tier served the turn");
    assert_eq!(recorder.reviewer_calls(), 0, "no reviewer consult happened");
}

#[tokio::test]
async fn tool_call_turns_replay_without_review() {
    // Serve the efficient target a tool-call turn instead of an echo; the
    // gate must replay it untouched without consulting the reviewer.
    let calls: Arc<parking_lot::Mutex<Vec<String>>> = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let calls_for_serve = Arc::clone(&calls);
    let tool_turn = Arc::new(parking_lot::Mutex::new(Some(tool_call_response())));
    let tool_turn_for_serve = Arc::clone(&tool_turn);
    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        let tool_turn = Arc::clone(&tool_turn_for_serve);
        let calls = Arc::clone(&calls_for_serve);
        async move {
            calls.lock().push(target.clone());
            if target == EFFICIENT
                && let Some(response) = tool_turn.lock().take()
            {
                return Ok(response);
            }
            Ok(reply(if target == REVIEWER {
                "NEEDS_DEEPER_REASONING never reached".to_string()
            } else {
                target.clone()
            }))
        }
    };

    let (_, response) = drive(gate(1), session_request("s-tools"), serve)
        .await
        .expect("drive succeeds");
    let agg = response.llm_response.into_agg().await.expect("agg");

    let has_tool_call = agg.outputs.iter().any(|output| {
        output
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::ToolCall(_)))
    });
    assert!(has_tool_call, "the tool call survived untouched");
    assert_eq!(
        calls
            .lock()
            .iter()
            .filter(|c| c.as_str() == REVIEWER)
            .count(),
        0,
        "a tool-call turn is never reviewed"
    );
}

#[tokio::test]
async fn a_turn_without_a_session_is_not_reviewed() {
    let recorder = Arc::new(Recorder::default());
    let mut request = session_request("");
    request.metadata = None;

    let answer = answer_text(gate(1), request, recorder.serve()).await;

    assert_eq!(answer, EFFICIENT);
    assert_eq!(recorder.reviewer_calls(), 0);
}

// ── Verdicts ───────────────────────────────────────────────────────────────

#[tokio::test]
async fn approve_replays_the_candidate_verbatim() {
    let recorder = Arc::new(Recorder::default());
    *recorder.reviewer_reply.lock() = Some("APPROVE".into());

    let answer = answer_text(gate(1), session_request("s-approve"), recorder.serve()).await;

    assert_eq!(answer, EFFICIENT, "the candidate is the answer");
    assert_eq!(recorder.reviewer_calls(), 1);
}

#[tokio::test]
async fn approve_preserves_streamed_events_byte_for_byte() {
    // Stream the candidate rather than buffering it as an agg; APPROVE must
    // replay the exact original events, not a re-synthesized stream.
    let events = Arc::new(parking_lot::Mutex::new(Some(streamed_events("streamed"))));
    let events_for_serve = Arc::clone(&events);
    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        let events = Arc::clone(&events_for_serve);
        async move {
            if target == EFFICIENT
                && let Some(events) = events.lock().take()
            {
                return Ok(Response {
                    llm_response: LlmResponse::Stream(Box::pin(futures::stream::iter(
                        events.into_iter().map(Ok),
                    ))),
                    metadata: None,
                    upstream_headers: http::HeaderMap::new(),
                });
            }
            Ok(reply(if target == REVIEWER {
                "APPROVE".to_string()
            } else {
                target.clone()
            }))
        }
    };

    let (_, response) = drive(gate(1), session_request("s-stream"), serve)
        .await
        .expect("drive succeeds");
    let mut stream = match response.llm_response {
        LlmResponse::Stream(stream) => stream,
        LlmResponse::Agg(_) => panic!("the replay must be a stream, not an agg"),
    };
    let mut collected: Vec<String> = Vec::new();
    while let Some(item) = stream.next().await {
        let event = item.expect("stream item ok");
        for chunk in event.normalized() {
            if let LlmResponseChunk::TextDelta { text, .. } = chunk {
                collected.push(text.clone());
            }
        }
    }

    assert_eq!(collected, vec!["streamed", " tail"]);
}

#[tokio::test]
async fn needs_deeper_reasoning_replaces_the_candidate_once() {
    let recorder = Arc::new(Recorder::default());
    *recorder.reviewer_reply.lock() =
        Some("NEEDS_DEEPER_REASONING The architecture is a three-layer design...".into());

    let answer = answer_text(gate(1), session_request("s-replace"), recorder.serve()).await;

    assert!(
        answer.contains("three-layer design"),
        "the reviewer's synthesis is the answer, got: {answer}"
    );
    assert_eq!(
        recorder.reviewer_calls(),
        2,
        "one consult plus one synthesis call"
    );
}

#[tokio::test]
async fn the_budget_caps_reviews_per_session() {
    let recorder = Arc::new(Recorder::default());
    *recorder.reviewer_reply.lock() = Some("APPROVE".into());
    let algorithm = gate(1);

    for session in ["s-budget", "s-budget"] {
        let answer = answer_text(
            algorithm.clone(),
            session_request(session),
            recorder.serve(),
        )
        .await;
        assert_eq!(answer, EFFICIENT);
    }

    assert_eq!(
        recorder.reviewer_calls(),
        1,
        "the second turn in a spent-budget session passes through"
    );

    *recorder.reviewer_reply.lock() = Some("NEEDS_DEEPER_REASONING injected".into());
    let answer = answer_text(
        algorithm.clone(),
        session_request("s-budget"),
        recorder.serve(),
    )
    .await;
    assert_eq!(
        answer, EFFICIENT,
        "a spent budget means no consult, so the revision never replaces the answer"
    );
    assert_eq!(
        recorder.reviewer_calls(),
        1,
        "the second turn in a spent-budget session passes through"
    );

    // A different session still gets its review under its own budget: it
    // consults (and replaces), proving the spent budget above was scoped.
    let answer = answer_text(
        algorithm,
        session_request("s-budget-other"),
        recorder.serve(),
    )
    .await;
    assert_ne!(
        answer, EFFICIENT,
        "a fresh session spends its own review, so the revision replaces the answer"
    );
    assert_eq!(
        recorder.reviewer_calls(),
        3,
        "the other session's consult plus synthesis were served"
    );
}

#[tokio::test]
async fn each_session_gets_its_own_budget() {
    let recorder = Arc::new(Recorder::default());
    *recorder.reviewer_reply.lock() = Some("APPROVE".into());
    let algorithm = gate(1);

    for session in ["s-one", "s-two"] {
        let answer = answer_text(
            algorithm.clone(),
            session_request(session),
            recorder.serve(),
        )
        .await;
        assert_eq!(answer, EFFICIENT);
    }

    assert_eq!(recorder.reviewer_calls(), 2);
}

#[tokio::test]
async fn an_unparseable_verdict_falls_open_to_the_candidate() {
    let recorder = Arc::new(Recorder::default());
    *recorder.reviewer_reply.lock() = Some("I think this is fine overall".into());

    let answer = answer_text(gate(1), session_request("s-parse"), recorder.serve()).await;

    assert_eq!(answer, EFFICIENT, "the candidate survived the bad verdict");
}

#[tokio::test]
async fn a_failed_reviewer_falls_open_to_the_candidate() {
    let calls: Arc<parking_lot::Mutex<Vec<String>>> = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let calls_for_error = Arc::clone(&calls);
    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        let calls = Arc::clone(&calls_for_error);
        async move {
            calls.lock().push(target.clone());
            if target == REVIEWER {
                return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                    status: http::StatusCode::INTERNAL_SERVER_ERROR,
                    body: "reviewer down".to_string(),
                    headers: Box::default(),
                });
            }
            Ok(reply(target.clone()))
        }
    };

    let answer = answer_text(gate(1), session_request("s-down"), serve).await;

    assert_eq!(answer, EFFICIENT, "fail-open released the candidate");
    assert_eq!(calls.lock().len(), 2, "candidate plus one failed consult");
}

#[tokio::test]
async fn fail_closed_surfaces_the_reviewer_error() {
    let stage = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
    let mut config = super::StageReviewConfig::over(stage);
    config.max_reviews = 1;
    config.fail_open = false;
    let algorithm: Arc<dyn Algorithm> =
        Arc::new(StageReview::new(config).expect("test config is valid"));
    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        async move {
            if target == REVIEWER {
                return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                    status: http::StatusCode::INTERNAL_SERVER_ERROR,
                    body: "reviewer down".to_string(),
                    headers: Box::default(),
                });
            }
            Ok(reply(target.clone()))
        }
    };

    let result = drive(algorithm, session_request("s-closed"), serve).await;

    assert!(result.is_err(), "fail-closed must not release the turn");
}

/// A serve closure over the shared reviewer health flag; build one per drive.
fn flaky_reviewer(
    down: Arc<parking_lot::Mutex<bool>>,
) -> impl Fn(
    ModelId,
    Request,
) -> futures::future::BoxFuture<
    'static,
    std::result::Result<Response, switchyard_protocol::LlmClientError>,
> + Send
+ Sync {
    move |target: ModelId, _request: Request| {
        let target = target.to_string();
        let down = Arc::clone(&down);
        Box::pin(async move {
            if target == REVIEWER {
                if *down.lock() {
                    return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                        status: http::StatusCode::INTERNAL_SERVER_ERROR,
                        body: "reviewer down".to_string(),
                        headers: Box::default(),
                    });
                }
                return Ok(reply("APPROVE"));
            }
            Ok(reply(target.clone()))
        })
    }
}

#[tokio::test]
async fn a_failed_consult_refunds_the_budget() {
    // The consult fails (reviewer down), so the budget is refunded; a later
    // turn in the same session can still be reviewed when the reviewer
    // recovers.
    let down = Arc::new(parking_lot::Mutex::new(true));

    let algorithm = gate(1);
    let first = drive(
        algorithm.clone(),
        session_request("s-refund"),
        flaky_reviewer(Arc::clone(&down)),
    )
    .await
    .expect("fail-open releases the candidate");
    assert_eq!(first.0.as_str(), EFFICIENT);

    *down.lock() = false;
    let answer = answer_text(
        algorithm,
        session_request("s-refund"),
        flaky_reviewer(Arc::clone(&down)),
    )
    .await;
    assert_eq!(answer, EFFICIENT, "the recovered reviewer approved");
}

#[tokio::test]
async fn the_failure_cap_stops_consulting_a_down_reviewer() {
    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        async move {
            if target == REVIEWER {
                return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                    status: http::StatusCode::INTERNAL_SERVER_ERROR,
                    body: "reviewer down".to_string(),
                    headers: Box::default(),
                });
            }
            Ok(reply(target.clone()))
        }
    };

    let algorithm = gate(1);
    for _ in 0..4 {
        let answer = answer_text(algorithm.clone(), session_request("s-cap"), serve).await;
        assert_eq!(answer, EFFICIENT);
    }
}

/// Serves calls exactly as the production host does: no blanket
/// `recover_errors`, only what the algorithm asked for on the call.
///
/// [`test_drive_with_models`] force-enables recovery on every call so
/// routing policies can be tested around failures. That mask is precisely
/// what let a consult using plain `call_model` abort the whole run in
/// production while every unit test passed: the host's serve loop
/// (`libsy-llm-client/src/run.rs::serve`) never sets `recover_errors`, so
/// an unrecovered reviewer error fails the request instead of reaching the
/// gate's fail-open release. This driver reproduces the host contract.
async fn drive_as_host(
    algorithm: Arc<dyn Algorithm>,
    request: Request,
    serve: impl Serve,
) -> Result<(ModelId, Response)> {
    use crate::core::algorithm::RuntimeModels;
    use crate::drive as host_drive;

    let serve = Arc::new(serve);
    let serve_for_tail = Arc::clone(&serve);
    let outcome = host_drive(
        algorithm,
        request,
        Arc::new(RuntimeModels::from(runtime_models())),
        move |call| {
            let serve = Arc::clone(&serve);
            async move {
                match call {
                    Call::Model(call) => {
                        let call = *call;
                        let target = call.models.first().cloned().ok_or(LibsyError::NoTargets)?;
                        let request = call.request.clone();
                        call.respond(async {
                            serve
                                .serve(target.clone(), request)
                                .await
                                .map_err(|source| LibsyError::client_call(target, source))
                        })
                        .await
                    }
                    Call::Decision(call) => {
                        let call = *call;
                        let model = call.model.clone();
                        call.respond(std::future::ready(Ok(DecisionResponse {
                            id: None,
                            model: Some(model),
                            answers: Default::default(),
                            usage: Default::default(),
                        })))
                        .await
                    }
                }
            }
        },
    )
    .await?;
    let selected_model = outcome.selected_model_id()?.clone();
    let response = match outcome.response {
        Some(response) => response,
        None => serve_for_tail
            .serve(selected_model.clone(), outcome.request)
            .await
            .map_err(|source| LibsyError::client_call(selected_model.clone(), source))?,
    };
    Ok((selected_model, response))
}

#[tokio::test]
async fn reviewer_transport_failure_fails_open_under_the_host_contract() {
    // Regression: the consult must request error recovery itself. Without
    // it, a down reviewer aborts the run in production (the client receives
    // the reviewer's 4xx/5xx) and the refund/fail-open logic never runs,
    // while the unit suite stays green because its harness force-recovers
    // every call.
    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        async move {
            if target == REVIEWER {
                return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                    status: http::StatusCode::SERVICE_UNAVAILABLE,
                    body: "reviewer unavailable".to_string(),
                    headers: Box::default(),
                });
            }
            Ok(reply(target.clone()))
        }
    };

    let (model, response) = drive_as_host(gate(1), session_request("s-host-down"), serve)
        .await
        .expect("fail-open releases the candidate under the host contract");

    assert_eq!(model.as_str(), EFFICIENT);
    let agg = response.llm_response.into_agg().await.expect("agg");
    let text = agg
        .outputs
        .iter()
        .flat_map(|output| output.content.iter())
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("");
    assert_eq!(text, EFFICIENT, "the buffered candidate is the answer");
}

#[tokio::test]
async fn reviewer_transport_failure_surfaces_error_when_fail_closed_under_the_host_contract() {
    let stage = StageRouterConfig::new(PickerMode::EfficientFirst, 0.5);
    let mut config = super::StageReviewConfig::over(stage);
    config.fail_open = false;
    let algorithm: Arc<dyn Algorithm> =
        Arc::new(StageReview::new(config).expect("test config is valid"));

    let serve = move |target: ModelId, _request: Request| {
        let target = target.to_string();
        async move {
            if target == REVIEWER {
                return Err(switchyard_protocol::LlmClientError::UpstreamHttp {
                    status: http::StatusCode::BAD_GATEWAY,
                    body: "reviewer down".to_string(),
                    headers: Box::default(),
                });
            }
            Ok(reply(target.clone()))
        }
    };

    let result = drive_as_host(algorithm, session_request("s-host-closed"), serve).await;

    assert!(
        result.is_err(),
        "fail-closed must surface the reviewer error"
    );
}

// ── Verdict parsing ───────────────────────────────────────────────────────

#[test]
fn verdict_pattern_accepts_only_leading_tokens() {
    let re = regex::Regex::new(super::VERDICT_PATTERN).expect("pattern compiles");
    assert!(re.captures("APPROVE").is_some());
    assert!(re.captures("NEEDS_DEEPER_REASONING").is_some());
    assert!(re.captures("**Verdict:** APPROVE").is_some());
    assert!(
        re.captures("final verdict: NEEDS_DEEPER_REASONING")
            .is_some()
    );
    assert!(re.captures("I cannot APPROVE this").is_none());
    assert!(re.captures("REDO").is_none());
}
