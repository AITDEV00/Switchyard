// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use async_trait::async_trait;
use http::HeaderMap;
use serde_json::{Value, json};
use switchyard_libsy::{
    Algorithm, LibsyError, ObservationEmitter, PickerMode, RuntimeModels, StageCascade,
    StageCascadePlan, StageCascadePolicyConfig, StageCascadePolicyMode, StageCascadeShadowConfig,
    StageRouterConfig, StageTierPlan,
};
use switchyard_llm_client::{
    Backend, ClientRouter, HttpBackendConfig, ModelConfig, TranslatingLlmClient, run,
};
use switchyard_protocol::{
    Category, ContentBlock, LlmClientError, LlmRequest, LlmResponse, Message, Metadata, ModelId,
    Request, Response, Role, RoutedLlmClient, ShadowCallOptions, ShadowCallResult, ToolCall,
    ToolResult, completion_text, text_response,
};
use tokio::sync::{Semaphore, mpsc as tokio_mpsc};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const PRIMARY: &str = "fast";
const SHADOW: &str = "balanced";

fn config() -> StageCascadeShadowConfig {
    StageCascadeShadowConfig::default()
}

fn request_with_headers(headers: Option<HeaderMap>) -> Request {
    let mut messages = vec![Message::text(Role::User, "fix the build")];
    for index in 0..3 {
        let id = format!("call_{index}");
        messages.push(Message::new(
            Role::Assistant,
            vec![ContentBlock::ToolCall(ToolCall {
                id: id.clone(),
                name: "Bash".to_string(),
                arguments: json!({"command": "cargo test"}),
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
            session_id: Some("session-shadow".to_string()),
            http_headers: headers,
            ..Metadata::default()
        }),
    }
}

fn request() -> Request {
    request_with_headers(None)
}

fn metadata_with(headers: &[(&str, &str)]) -> HeaderMap {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        map.insert(
            http::HeaderName::from_bytes(name.as_bytes()).expect("header name"),
            http::HeaderValue::from_str(value).expect("header value"),
        );
    }
    map
}

fn primary_response() -> Response {
    Response {
        llm_response: LlmResponse::Agg(text_response(None, "primary answer")),
        metadata: None,
        upstream_headers: HeaderMap::new(),
    }
}

fn shadow_response(text: &str) -> Response {
    Response {
        llm_response: LlmResponse::Agg(text_response(None, text)),
        metadata: None,
        upstream_headers: HeaderMap::new(),
    }
}

struct PrimaryClient {
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl RoutedLlmClient for PrimaryClient {
    async fn call(&self, _request: Request) -> Result<Response, LlmClientError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(primary_response())
    }
}

struct ShadowClient {
    calls: Arc<AtomicUsize>,
    output: Result<String, LlmClientError>,
}

#[async_trait]
impl RoutedLlmClient for ShadowClient {
    async fn call(&self, _request: Request) -> Result<Response, LlmClientError> {
        panic!("shadow calls must use call_shadow");
    }

    async fn call_shadow(
        &self,
        _request: Request,
        _options: ShadowCallOptions,
    ) -> Result<ShadowCallResult, LlmClientError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match &self.output {
            Ok(text) => Ok(ShadowCallResult {
                response: shadow_response(text),
                attempts: 1,
                status_code: 200,
                response_bytes: text.len(),
            }),
            Err(_) => Err(LlmClientError::Transport {
                source: Box::new(std::io::Error::other("shadow transport failure")),
            }),
        }
    }
}

struct BlockingShadowClient {
    calls: Arc<AtomicUsize>,
    active: Arc<AtomicUsize>,
    max_active: Arc<AtomicUsize>,
    started: tokio_mpsc::UnboundedSender<()>,
    release: Arc<Semaphore>,
}

#[async_trait]
impl RoutedLlmClient for BlockingShadowClient {
    async fn call(&self, _request: Request) -> Result<Response, LlmClientError> {
        panic!("shadow calls must use call_shadow");
    }

    async fn call_shadow(
        &self,
        _request: Request,
        _options: ShadowCallOptions,
    ) -> Result<ShadowCallResult, LlmClientError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_active.fetch_max(active, Ordering::SeqCst);
        let _ = self.started.send(());
        let permit = self
            .release
            .acquire()
            .await
            .map_err(|_| LlmClientError::Transport {
                source: Box::new(std::io::Error::other("release closed")),
            })?;
        permit.forget();
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(ShadowCallResult {
            response: shadow_response("shadow answer"),
            attempts: 1,
            status_code: 200,
            response_bytes: 13,
        })
    }
}

struct SleepingShadowClient {
    delay: Duration,
    calls: Arc<AtomicUsize>,
}

#[async_trait]
impl RoutedLlmClient for SleepingShadowClient {
    async fn call(&self, _request: Request) -> Result<Response, LlmClientError> {
        panic!("shadow calls must use call_shadow");
    }

    async fn call_shadow(
        &self,
        _request: Request,
        _options: ShadowCallOptions,
    ) -> Result<ShadowCallResult, LlmClientError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        Ok(ShadowCallResult {
            response: shadow_response("late shadow answer"),
            attempts: 1,
            status_code: 200,
            response_bytes: 18,
        })
    }
}

fn runtime_models() -> Arc<RuntimeModels> {
    let fast = PRIMARY.parse::<Category>().expect("category");
    let balanced = SHADOW.parse::<Category>().expect("category");
    Arc::new(RuntimeModels::new(HashMap::from([
        (fast, vec![ModelId::from(PRIMARY)]),
        (balanced, vec![ModelId::from(SHADOW)]),
        (
            Category::Any,
            vec![ModelId::from(PRIMARY), ModelId::from(SHADOW)],
        ),
    ])))
}

fn build_harness(
    primary: Arc<dyn RoutedLlmClient>,
    shadow: Arc<dyn RoutedLlmClient>,
) -> TestHarness {
    TestHarness {
        clients: ClientRouter::new(HashMap::from([
            (ModelId::from(PRIMARY), primary),
            (ModelId::from(SHADOW), shadow),
        ])),
        models: runtime_models(),
    }
}

struct TestHarness {
    clients: ClientRouter,
    models: Arc<RuntimeModels>,
}

impl TestHarness {
    async fn run(
        &self,
        shadow_config: StageCascadeShadowConfig,
        request: Request,
    ) -> (
        Result<(ModelId, Response), LibsyError>,
        mpsc::Receiver<String>,
    ) {
        self.run_on_route(shadow_config, request, "balanced tier")
            .await
    }

    async fn run_on_route(
        &self,
        shadow_config: StageCascadeShadowConfig,
        request: Request,
        route_description: &str,
    ) -> (
        Result<(ModelId, Response), LibsyError>,
        mpsc::Receiver<String>,
    ) {
        let (sender, receiver) = mpsc::sync_channel(64);
        let emitter = Arc::new(ObservationEmitter::with_sender(
            sender,
            b"test-key".to_vec(),
            "v1".to_string(),
        ));
        let plan = StageCascadePlan::new(
            vec![
                StageTierPlan {
                    id: PRIMARY.to_string(),
                    category: PRIMARY.parse().expect("category"),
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
                    id: SHADOW.to_string(),
                    category: SHADOW.parse().expect("category"),
                    rank: 10,
                    description: route_description.into(),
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
            ],
            Some(PRIMARY),
        )
        .expect("valid plan");
        let config = StageRouterConfig {
            route_plan: Some(plan),
            policy: StageCascadePolicyConfig {
                mode: StageCascadePolicyMode::Shadow,
                shadow: Some(shadow_config),
                ..Default::default()
            },
            ..StageRouterConfig::new(PickerMode::EfficientFirst, 0.5)
        };
        let algorithm: Arc<dyn Algorithm> = Arc::new(
            StageCascade::with_observer(config, Some(emitter))
                .expect("valid stage cascade shadow test config"),
        );
        let result = run(
            algorithm,
            self.clients.clone(),
            request,
            Arc::clone(&self.models),
            None,
        )
        .await;
        (result, receiver)
    }
}

async fn next_shadow_event(receiver: &mpsc::Receiver<String>) -> Value {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    let mut decision_id: Option<String> = None;
    loop {
        match receiver.try_recv() {
            Ok(line) => {
                let event: Value = serde_json::from_str(&line).expect("event JSON");
                if event["event"] == "routing_decision" {
                    decision_id = event["decision_id"].as_str().map(str::to_string);
                    continue;
                }
                if event["event"] != "shadow_outcome" {
                    continue;
                }
                assert_eq!(
                    event["decision_id"].as_str(),
                    decision_id.as_deref(),
                    "shadow outcome must join the primary routing decision"
                );
                return event;
            }
            Err(mpsc::TryRecvError::Empty) if tokio::time::Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            Err(error) => panic!("expected a shadow outcome event: {error}"),
        }
    }
}

fn http_config(base_url: String, api_key: Option<&str>) -> HttpBackendConfig {
    HttpBackendConfig {
        base_url,
        api_key: api_key.map(str::to_string),
        forward_auth: false,
        extra_headers: BTreeMap::new(),
        extra_body: BTreeMap::new(),
        omit_body_fields: BTreeSet::new(),
        reasoning_effort: None,
        max_retries: 0,
        failure_cooldown: Duration::ZERO,
        timeout: None,
    }
}

fn translating_client(
    primary_url: String,
    shadow_url: String,
    shadow_auth: Option<&str>,
    shadow_forward_auth: bool,
) -> TranslatingLlmClient {
    let shadow_backend = Backend::OpenAiChat(HttpBackendConfig {
        forward_auth: shadow_forward_auth,
        ..http_config(shadow_url, shadow_auth)
    });
    TranslatingLlmClient::new(&[
        ModelConfig::new(
            PRIMARY,
            Backend::OpenAiChat(http_config(primary_url, Some("primary-key"))),
            None,
        ),
        ModelConfig::new(SHADOW, shadow_backend, None),
    ])
    .expect("translating client")
}

fn chat_ok(text: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "chatcmpl-shadow",
        "object": "chat.completion",
        "model": SHADOW,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    }))
}

#[tokio::test]
async fn sampled_out_proposal_never_calls_shadow() {
    let primary_calls = Arc::new(AtomicUsize::new(0));
    let shadow_calls = Arc::new(AtomicUsize::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::clone(&primary_calls),
        }),
        Arc::new(ShadowClient {
            calls: Arc::clone(&shadow_calls),
            output: Ok("shadow answer".to_string()),
        }),
    );
    let (result, receiver) = test_harness
        .run(
            StageCascadeShadowConfig {
                sample_rate: 0.0,
                ..config()
            },
            request(),
        )
        .await;
    let (model, response) = result.expect("primary result");
    assert_eq!(model, ModelId::from(PRIMARY));
    let aggregate = response.llm_response.into_agg().await.expect("aggregate");
    assert_eq!(completion_text(&aggregate), "primary answer");
    assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
    assert_eq!(shadow_calls.load(Ordering::SeqCst), 0);
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "sampled_out");
    assert_eq!(event["reason"], "sampled_out");
    assert_eq!(event["primary_model"], PRIMARY);
    assert_eq!(event["shadow_model"], SHADOW);
    assert!(event["started_at_ms"].is_null());
}

#[tokio::test]
async fn shadow_call_is_background_and_failure_isolated() {
    let primary_calls = Arc::new(AtomicUsize::new(0));
    let shadow_calls = Arc::new(AtomicUsize::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::clone(&primary_calls),
        }),
        Arc::new(SleepingShadowClient {
            delay: Duration::from_millis(150),
            calls: Arc::clone(&shadow_calls),
        }),
    );
    let (result, receiver) = tokio::time::timeout(
        Duration::from_millis(100),
        test_harness.run(
            StageCascadeShadowConfig {
                timeout_ms: 5000,
                ..config()
            },
            request(),
        ),
    )
    .await
    .expect("primary response must not wait for shadow");
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "completed");
    assert_eq!(event["shadow_model"], SHADOW);
    assert_eq!(event["attempts"], 1);
    assert_eq!(primary_calls.load(Ordering::SeqCst), 1);
    assert_eq!(shadow_calls.load(Ordering::SeqCst), 1);

    let failing_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        Arc::new(ShadowClient {
            calls: Arc::new(AtomicUsize::new(0)),
            output: Err(LlmClientError::Transport {
                source: Box::new(std::io::Error::other("boom")),
            }),
        }),
    );
    let (result, receiver) = failing_harness.run(config(), request()).await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "failed");
    assert_eq!(event["reason"], "transport_error");
}

#[tokio::test]
async fn shadow_timeout_is_reported_without_affecting_primary() {
    let shadow_calls = Arc::new(AtomicUsize::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        Arc::new(SleepingShadowClient {
            delay: Duration::from_millis(200),
            calls: Arc::clone(&shadow_calls),
        }),
    );
    let (result, receiver) = test_harness
        .run(
            StageCascadeShadowConfig {
                timeout_ms: 20,
                ..config()
            },
            request(),
        )
        .await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "failed");
    assert_eq!(event["reason"], "timeout");
    assert_eq!(shadow_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn shadow_concurrency_and_queue_bounds_drop_excess_work() {
    let primary_calls = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let (started_tx, mut started_rx) = tokio_mpsc::unbounded_channel();
    let release = Arc::new(Semaphore::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: primary_calls,
        }),
        Arc::new(BlockingShadowClient {
            calls: Arc::clone(&calls),
            active: Arc::clone(&active),
            max_active: Arc::clone(&max_active),
            started: started_tx,
            release: Arc::clone(&release),
        }),
    );
    let bounded = StageCascadeShadowConfig {
        max_concurrency: 1,
        max_queue_depth: 1,
        timeout_ms: 5000,
        ..config()
    };

    let (first_result, first_events) = test_harness.run(bounded.clone(), request()).await;
    assert!(first_result.is_ok());
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("first call must start")
        .expect("started channel open");

    let (second_result, second_events) = test_harness.run(bounded.clone(), request()).await;
    assert!(second_result.is_ok());
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let (third_result, third_events) = test_harness.run(bounded, request()).await;
    assert!(third_result.is_ok());
    let dropped = next_shadow_event(&third_events).await;
    assert_eq!(dropped["outcome"], "dropped");
    assert_eq!(dropped["reason"], "queue_full");
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    release.add_permits(1);
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("queued call must start")
        .expect("started channel open");
    release.add_permits(1);

    let first = next_shadow_event(&first_events).await;
    let second = next_shadow_event(&second_events).await;
    assert_eq!(first["outcome"], "completed");
    assert_eq!(second["outcome"], "completed");
    assert_eq!(max_active.load(Ordering::SeqCst), 1);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn shadow_lanes_are_isolated_per_route_plan() {
    let calls = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let (started_tx, mut started_rx) = tokio_mpsc::unbounded_channel();
    let release = Arc::new(Semaphore::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        Arc::new(BlockingShadowClient {
            calls: Arc::clone(&calls),
            active,
            max_active,
            started: started_tx,
            release: Arc::clone(&release),
        }),
    );
    let bounded = StageCascadeShadowConfig {
        max_concurrency: 1,
        max_queue_depth: 1,
        timeout_ms: 5000,
        ..config()
    };

    let (first_result, first_events) = test_harness.run(bounded.clone(), request()).await;
    assert!(first_result.is_ok());
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("first call must start")
        .expect("started channel open");
    let (second_result, second_events) = test_harness.run(bounded.clone(), request()).await;
    assert!(second_result.is_ok());
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let (other_result, other_events) = test_harness
        .run_on_route(bounded, request(), "balanced tier alternate route")
        .await;
    assert!(other_result.is_ok());
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("other route must have its own shadow lane")
        .expect("started channel open");
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    release.add_permits(3);
    let first = next_shadow_event(&first_events).await;
    let second = next_shadow_event(&second_events).await;
    let other = next_shadow_event(&other_events).await;
    assert_eq!(first["outcome"], "completed");
    assert_eq!(second["outcome"], "completed");
    assert_eq!(other["outcome"], "completed");
}

#[tokio::test]
async fn queued_shadow_releases_its_queue_slot_when_it_starts() {
    let calls = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let (started_tx, mut started_rx) = tokio_mpsc::unbounded_channel();
    let release = Arc::new(Semaphore::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        Arc::new(BlockingShadowClient {
            calls: Arc::clone(&calls),
            active,
            max_active,
            started: started_tx,
            release: Arc::clone(&release),
        }),
    );
    let bounded = StageCascadeShadowConfig {
        max_concurrency: 1,
        max_queue_depth: 1,
        timeout_ms: 5000,
        ..config()
    };

    let (first_result, first_events) = test_harness.run(bounded.clone(), request()).await;
    assert!(first_result.is_ok());
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("first call must start")
        .expect("started channel open");

    let (second_result, second_events) = test_harness.run(bounded.clone(), request()).await;
    assert!(second_result.is_ok());
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    release.add_permits(1);
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("queued call must start")
        .expect("started channel open");

    // The second call now holds the only execution slot. Its queue entry must
    // already be released so a third call is queued instead of rejected.
    let (third_result, third_events) = test_harness.run(bounded, request()).await;
    assert!(third_result.is_ok());
    tokio::time::sleep(Duration::from_millis(30)).await;
    release.add_permits(1);
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("third call must start once the second finishes")
        .expect("started channel open");
    release.add_permits(1);

    let first = next_shadow_event(&first_events).await;
    let second = next_shadow_event(&second_events).await;
    let third = next_shadow_event(&third_events).await;
    assert_eq!(first["outcome"], "completed");
    assert_eq!(second["outcome"], "completed");
    assert_eq!(third["outcome"], "completed");
    assert_eq!(calls.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn queued_shadow_times_out_while_waiting_for_a_slot() {
    let calls = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let (started_tx, mut started_rx) = tokio_mpsc::unbounded_channel();
    let release = Arc::new(Semaphore::new(0));
    let test_harness = build_harness(
        Arc::new(PrimaryClient {
            calls: Arc::new(AtomicUsize::new(0)),
        }),
        Arc::new(BlockingShadowClient {
            calls: Arc::clone(&calls),
            active,
            max_active,
            started: started_tx,
            release: Arc::clone(&release),
        }),
    );
    let first_config = StageCascadeShadowConfig {
        max_concurrency: 1,
        max_queue_depth: 1,
        timeout_ms: 5000,
        ..config()
    };
    let (first_result, first_events) = test_harness.run(first_config, request()).await;
    assert!(first_result.is_ok());
    tokio::time::timeout(Duration::from_secs(1), started_rx.recv())
        .await
        .expect("first call must start")
        .expect("started channel open");

    let queued_config = StageCascadeShadowConfig {
        max_concurrency: 1,
        max_queue_depth: 1,
        timeout_ms: 20,
        ..config()
    };
    let (queued_result, queued_events) = test_harness.run(queued_config, request()).await;
    assert!(queued_result.is_ok());
    let queued = next_shadow_event(&queued_events).await;
    assert_eq!(queued["outcome"], "dropped");
    assert_eq!(queued["reason"], "queue_timeout");
    assert_eq!(queued["shadow_model"], SHADOW);
    assert_eq!(queued["shadow_provider_model"], SHADOW);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    release.add_permits(1);
    let first = next_shadow_event(&first_events).await;
    assert_eq!(first["outcome"], "completed");
}

#[tokio::test]
async fn shadow_uses_own_credentials_and_allowlisted_headers_only() {
    let primary_server = MockServer::start().await;
    let shadow_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok("primary"))
        .mount(&primary_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok("shadow"))
        .mount(&shadow_server)
        .await;
    let client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", shadow_server.uri()),
        Some("shadow-key"),
        false,
    ));
    let test_harness = build_harness(Arc::clone(&client) as _, Arc::clone(&client) as _);
    let shadow_request = request_with_headers(Some(metadata_with(&[
        ("authorization", "Bearer caller-secret"),
        ("cookie", "session=secret"),
        ("x-secret", "not-forwarded"),
        ("x-openai-fedramp", "owned"),
        ("x-trace-allowed", "trace-123"),
    ])));
    let (result, receiver) = test_harness
        .run(
            StageCascadeShadowConfig {
                forward_headers: vec![
                    "x-trace-allowed".to_string(),
                    "x-openai-fedramp".to_string(),
                ],
                ..config()
            },
            shadow_request,
        )
        .await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "completed");

    let shadow_requests = shadow_server
        .received_requests()
        .await
        .expect("recorded requests");
    assert_eq!(shadow_requests.len(), 1);
    let headers = &shadow_requests[0].headers;
    assert_eq!(
        headers
            .get("authorization")
            .and_then(|value| value.to_str().ok()),
        Some("Bearer shadow-key")
    );
    assert_eq!(
        headers
            .get("x-trace-allowed")
            .and_then(|value| value.to_str().ok()),
        Some("trace-123")
    );
    assert!(headers.get("cookie").is_none());
    assert!(headers.get("x-secret").is_none());
    assert!(headers.get("x-openai-fedramp").is_none());

    let forwarded_server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(chat_ok("never"))
        .expect(0)
        .mount(&forwarded_server)
        .await;
    let forwarded_client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", forwarded_server.uri()),
        None,
        true,
    ));
    let forwarded_harness = build_harness(Arc::clone(&forwarded_client) as _, forwarded_client);
    let (result, receiver) = forwarded_harness.run(config(), request()).await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "failed");
    assert_eq!(event["reason"], "credential_unresolved");
}

#[tokio::test]
async fn shadow_rejects_redirects() {
    let primary_server = MockServer::start().await;
    let redirect_target = MockServer::start().await;
    let shadow_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok("primary"))
        .mount(&primary_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/redirected"))
        .respond_with(chat_ok("redirected"))
        .expect(0)
        .mount(&redirect_target)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(302)
                .insert_header("location", format!("{}/redirected", redirect_target.uri())),
        )
        .mount(&shadow_server)
        .await;
    let client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", shadow_server.uri()),
        Some("shadow-key"),
        false,
    ));
    let test_harness = build_harness(Arc::clone(&client) as _, client);
    let (result, receiver) = test_harness.run(config(), request()).await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "failed");
    assert_eq!(event["reason"], "redirect_rejected");
    assert_eq!(event["status_code"], 302);
}

#[tokio::test]
async fn shadow_captures_bounded_excerpt_and_digest() {
    let primary_server = MockServer::start().await;
    let shadow_server = MockServer::start().await;
    let shadow_text = "hello world from shadow";
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok("primary"))
        .mount(&primary_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok(shadow_text))
        .mount(&shadow_server)
        .await;
    let client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", shadow_server.uri()),
        Some("shadow-key"),
        false,
    ));
    let test_harness = build_harness(Arc::clone(&client) as _, client);
    let (result, receiver) = test_harness
        .run(
            StageCascadeShadowConfig {
                capture_response_body: true,
                max_capture_bytes: 5,
                ..config()
            },
            request(),
        )
        .await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "completed");
    assert_eq!(event["response_chars"], shadow_text.chars().count());
    assert_eq!(event["response_excerpt"], "hello");
    assert_eq!(event["response_excerpt_truncated"], true);
    assert_eq!(event["input_tokens"], 3);
    assert_eq!(event["output_tokens"], 2);
    let digest = event["response_digest"].as_str().expect("digest");
    assert_eq!(digest.len(), 64);
    assert_eq!(
        digest,
        "79d6bd9c081a6e9d2f01b433592a79865ed28e0ad4b2f0c23387be8988494572"
    );
}

#[tokio::test]
async fn shadow_bounds_response_size_and_retries() {
    let primary_server = MockServer::start().await;
    let shadow_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok("primary"))
        .mount(&primary_server)
        .await;
    let attempts = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&attempts);
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(move |_request: &wiremock::Request| {
            if observed.fetch_add(1, Ordering::SeqCst) == 0 {
                ResponseTemplate::new(503).insert_header("retry-after", "0")
            } else {
                chat_ok("recovered")
            }
        })
        .mount(&shadow_server)
        .await;
    let client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", shadow_server.uri()),
        Some("shadow-key"),
        false,
    ));
    let test_harness = build_harness(Arc::clone(&client) as _, Arc::clone(&client) as _);
    let (result, receiver) = test_harness
        .run(
            StageCascadeShadowConfig {
                max_retries: 2,
                ..config()
            },
            request(),
        )
        .await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "completed");
    assert_eq!(event["attempts"], 2);
    assert_eq!(attempts.load(Ordering::SeqCst), 2);

    let large_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok(&"x".repeat(200)))
        .mount(&large_server)
        .await;
    let large_client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", large_server.uri()),
        Some("shadow-key"),
        false,
    ));
    let large_harness = build_harness(Arc::clone(&large_client) as _, large_client);
    let (result, receiver) = large_harness
        .run(
            StageCascadeShadowConfig {
                max_response_bytes: 64,
                ..config()
            },
            request(),
        )
        .await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "failed");
    assert_eq!(event["reason"], "response_too_large");
}

#[tokio::test]
async fn shadow_retry_budget_is_enforced_by_transport() {
    let primary_server = MockServer::start().await;
    let shadow_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(chat_ok("primary"))
        .mount(&primary_server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(503).insert_header("retry-after", "0"))
        .expect(2)
        .mount(&shadow_server)
        .await;
    let client = Arc::new(translating_client(
        format!("{}/v1", primary_server.uri()),
        format!("{}/v1", shadow_server.uri()),
        Some("shadow-key"),
        false,
    ));
    let test_harness = build_harness(Arc::clone(&client) as _, client);
    let (result, receiver) = test_harness
        .run(
            StageCascadeShadowConfig {
                max_retries: 1,
                ..config()
            },
            request(),
        )
        .await;
    assert!(result.is_ok());
    let event = next_shadow_event(&receiver).await;
    assert_eq!(event["outcome"], "failed");
    assert_eq!(event["reason"], "upstream_status");
    assert_eq!(event["status_code"], 503);
    assert_eq!(event["attempts"], 2);
}

struct CallOnlyClient;

#[async_trait]
impl RoutedLlmClient for CallOnlyClient {
    async fn call(&self, _request: Request) -> Result<Response, LlmClientError> {
        Err(LlmClientError::General("call is not used".into()))
    }
}

#[tokio::test]
async fn default_call_shadow_fails_closed_instead_of_running_a_normal_call() {
    let result = CallOnlyClient
        .call_shadow(Request::default(), ShadowCallOptions::default())
        .await;
    assert!(
        matches!(result, Err(LlmClientError::Configuration { .. })),
        "a client without an isolated shadow path must not alias call()"
    );
}
