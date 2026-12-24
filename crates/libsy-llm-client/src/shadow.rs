// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, non-blocking background shadow execution.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use switchyard_libsy::{
    ObservationEmitter, RuntimeModels, ShadowOutcome, ShadowOutcomeClass, ShadowProposal,
    StageCascadeShadowConfig,
};
use switchyard_protocol::{
    Category, LlmClientError, ModelId, Request, ShadowCallOptions, ShadowCallResult,
    completion_text,
};

use crate::run::ClientRouter;

type Sampler = Arc<dyn Fn() -> f64 + Send + Sync>;

#[derive(Clone)]
pub(crate) struct ShadowDispatcher {
    inner: Arc<ShadowInner>,
}

struct ShadowInner {
    sampler: Sampler,
    lanes: Mutex<HashMap<String, Arc<ShadowLane>>>,
}

struct ShadowLane {
    slots: Arc<Semaphore>,
    queued: Mutex<usize>,
    max_queue_depth: usize,
}

pub(crate) struct ShadowRequestContext<'a> {
    pub config: &'a StageCascadeShadowConfig,
    pub proposal: &'a ShadowProposal,
    pub base_request: &'a Request,
    pub primary_target: &'a ModelId,
    pub primary_provider_model: &'a ModelId,
    pub models: &'a RuntimeModels,
    pub clients: &'a ClientRouter,
    pub observer: Option<&'a Arc<ObservationEmitter>>,
}

enum Admission {
    Immediate(OwnedSemaphorePermit),
    Queued,
    Full,
}

struct QueuedGuard {
    lane: Arc<ShadowLane>,
}

impl Drop for QueuedGuard {
    fn drop(&mut self) {
        let mut queued = self.lane.queued.lock();
        *queued = queued.saturating_sub(1);
    }
}

struct OutcomeFields {
    class: ShadowOutcomeClass,
    reason: &'static str,
    shadow_target: Option<ModelId>,
    shadow_provider: Option<ModelId>,
    enqueued_at_ms: u64,
    started_at_ms: Option<u64>,
    finished_at_ms: u64,
    queue_wait_ms: u64,
    latency_ms: u64,
    attempts: u32,
    status_code: Option<u16>,
    response_bytes: Option<usize>,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    response_chars: Option<usize>,
    response_digest: Option<String>,
    response_excerpt: Option<String>,
    response_excerpt_truncated: bool,
}

impl ShadowDispatcher {
    pub(crate) fn new() -> Self {
        Self::with_sampler(Arc::new(rand::random::<f64>))
    }

    pub(crate) fn with_sampler(sampler: Sampler) -> Self {
        Self {
            inner: Arc::new(ShadowInner {
                sampler,
                lanes: Mutex::new(HashMap::new()),
            }),
        }
    }

    fn lane(&self, plan_fingerprint: &str, config: &StageCascadeShadowConfig) -> Arc<ShadowLane> {
        let key = format!(
            "{}:{}:{}",
            plan_fingerprint, config.max_concurrency, config.max_queue_depth
        );
        let mut lanes = self.inner.lanes.lock();
        if let Some(lane) = lanes.get(&key) {
            return Arc::clone(lane);
        }
        let lane = Arc::new(ShadowLane {
            slots: Arc::new(Semaphore::new(config.max_concurrency)),
            queued: Mutex::new(0),
            max_queue_depth: config.max_queue_depth,
        });
        lanes.insert(key, Arc::clone(&lane));
        lane
    }

    pub(crate) fn submit(&self, context: ShadowRequestContext<'_>) {
        let enqueued = Instant::now();
        let enqueued_at_ms = system_time_ms();
        let category = context.proposal.proposed_category.parse::<Category>().ok();
        let shadow_target = category.as_ref().and_then(|category| {
            context
                .models
                .models_for(category)
                .iter()
                .find(|model| context.models.serves_request(context.base_request, model))
                .cloned()
        });
        let shadow_provider = shadow_target
            .as_ref()
            .map(|target| context.clients.provider_model(target).clone());
        let finish = |fields: OutcomeFields| {
            let outcome = build_outcome(
                context.config,
                context.proposal,
                context.primary_target,
                context.primary_provider_model,
                fields,
            );
            emit_outcome(context.observer, context.base_request, &outcome);
        };
        if is_sampled_out(context.config.sample_rate, (self.inner.sampler)()) {
            finish(OutcomeFields {
                class: ShadowOutcomeClass::SampledOut,
                reason: "sampled_out",
                shadow_target,
                shadow_provider,
                enqueued_at_ms,
                started_at_ms: None,
                finished_at_ms: enqueued_at_ms,
                queue_wait_ms: 0,
                latency_ms: 0,
                attempts: 0,
                status_code: None,
                response_bytes: None,
                input_tokens: None,
                output_tokens: None,
                response_chars: None,
                response_digest: None,
                response_excerpt: None,
                response_excerpt_truncated: false,
            });
            return;
        }
        let Some(shadow_target) = shadow_target else {
            finish(OutcomeFields {
                class: ShadowOutcomeClass::Failed,
                reason: "backend_unresolved",
                shadow_target: None,
                shadow_provider: None,
                enqueued_at_ms,
                started_at_ms: None,
                finished_at_ms: enqueued_at_ms,
                queue_wait_ms: 0,
                latency_ms: 0,
                attempts: 0,
                status_code: None,
                response_bytes: None,
                input_tokens: None,
                output_tokens: None,
                response_chars: None,
                response_digest: None,
                response_excerpt: None,
                response_excerpt_truncated: false,
            });
            return;
        };
        if shadow_target == *context.primary_target
            || shadow_provider.as_ref() == Some(context.primary_provider_model)
        {
            finish(OutcomeFields {
                class: ShadowOutcomeClass::Dropped,
                reason: "same_as_primary",
                shadow_target: Some(shadow_target),
                shadow_provider,
                enqueued_at_ms,
                started_at_ms: None,
                finished_at_ms: enqueued_at_ms,
                queue_wait_ms: 0,
                latency_ms: 0,
                attempts: 0,
                status_code: None,
                response_bytes: None,
                input_tokens: None,
                output_tokens: None,
                response_chars: None,
                response_digest: None,
                response_excerpt: None,
                response_excerpt_truncated: false,
            });
            return;
        }
        if context.clients.route(&shadow_target).is_err() {
            finish(OutcomeFields {
                class: ShadowOutcomeClass::Failed,
                reason: "backend_unresolved",
                shadow_target: Some(shadow_target),
                shadow_provider,
                enqueued_at_ms,
                started_at_ms: None,
                finished_at_ms: enqueued_at_ms,
                queue_wait_ms: 0,
                latency_ms: 0,
                attempts: 0,
                status_code: None,
                response_bytes: None,
                input_tokens: None,
                output_tokens: None,
                response_chars: None,
                response_digest: None,
                response_excerpt: None,
                response_excerpt_truncated: false,
            });
            return;
        }

        let lane = self.lane(&context.proposal.plan_fingerprint, context.config);
        let admission = {
            let mut queued = lane.queued.lock();
            match Arc::clone(&lane.slots).try_acquire_owned() {
                Ok(permit) => Admission::Immediate(permit),
                Err(_) if *queued < lane.max_queue_depth => {
                    *queued += 1;
                    Admission::Queued
                }
                Err(_) => Admission::Full,
            }
        };
        let queued_guard = match &admission {
            Admission::Queued => Some(QueuedGuard {
                lane: Arc::clone(&lane),
            }),
            Admission::Immediate(_) | Admission::Full => None,
        };
        if matches!(admission, Admission::Full) {
            finish(OutcomeFields {
                class: ShadowOutcomeClass::Dropped,
                reason: "queue_full",
                shadow_target: Some(shadow_target),
                shadow_provider,
                enqueued_at_ms,
                started_at_ms: None,
                finished_at_ms: enqueued_at_ms,
                queue_wait_ms: 0,
                latency_ms: 0,
                attempts: 0,
                status_code: None,
                response_bytes: None,
                input_tokens: None,
                output_tokens: None,
                response_chars: None,
                response_digest: None,
                response_excerpt: None,
                response_excerpt_truncated: false,
            });
            return;
        }

        let config = context.config.clone();
        let proposal = context.proposal.clone();
        let base_request = context.base_request.clone();
        let primary_target = context.primary_target.clone();
        let primary_provider_model = context.primary_provider_model.clone();
        let clients = context.clients.clone();
        let observer = context.observer.cloned();
        let deadline = tokio::time::Instant::now() + config.timeout();
        let shadow_lane = Arc::clone(&lane);
        tokio::spawn(async move {
            let shadow_provider = clients.provider_model(&shadow_target).clone();
            let permit = match admission {
                Admission::Immediate(permit) => Some(permit),
                Admission::Queued => {
                    match tokio::time::timeout_at(
                        deadline,
                        Arc::clone(&shadow_lane.slots).acquire_owned(),
                    )
                    .await
                    {
                        Ok(Ok(permit)) => Some(permit),
                        Ok(Err(_)) => {
                            let outcome = unstarted_outcome(
                                &proposal,
                                (&primary_target, &primary_provider_model),
                                (&shadow_target, &shadow_provider),
                                &config,
                                ShadowOutcomeClass::Dropped,
                                "router_closing",
                                enqueued_at_ms,
                            );
                            emit_outcome(observer.as_ref(), &base_request, &outcome);
                            return;
                        }
                        Err(_) => {
                            let outcome = unstarted_outcome(
                                &proposal,
                                (&primary_target, &primary_provider_model),
                                (&shadow_target, &shadow_provider),
                                &config,
                                ShadowOutcomeClass::Dropped,
                                "queue_timeout",
                                enqueued_at_ms,
                            );
                            emit_outcome(observer.as_ref(), &base_request, &outcome);
                            return;
                        }
                    }
                }
                Admission::Full => None,
            };
            drop(queued_guard);
            let Some(permit) = permit else {
                return;
            };
            let started = Instant::now();
            let started_at_ms = system_time_ms();
            let prepared = clients.prepare_completion_request(base_request.clone(), &shadow_target);
            let event_request = prepared.clone();
            let options = ShadowCallOptions {
                max_retries: config.max_retries,
                max_response_bytes: config.max_response_bytes,
                timeout: deadline.saturating_duration_since(tokio::time::Instant::now()),
                forward_headers: config.forward_headers.clone(),
            };
            let client = match clients.route(&shadow_target) {
                Ok(client) => Arc::clone(client),
                Err(_) => {
                    let outcome = unstarted_outcome(
                        &proposal,
                        (&primary_target, &primary_provider_model),
                        (&shadow_target, &shadow_provider),
                        &config,
                        ShadowOutcomeClass::Failed,
                        "backend_unresolved",
                        enqueued_at_ms,
                    );
                    emit_outcome(observer.as_ref(), &event_request, &outcome);
                    return;
                }
            };
            let result = tokio::time::timeout_at(deadline, async {
                let call = client.call_shadow_with_attempts(prepared, options).await?;
                let ShadowCallResult {
                    response,
                    attempts,
                    status_code,
                    response_bytes,
                } = call;
                let response =
                    response.llm_response.into_agg().await.map_err(|error| {
                        switchyard_protocol::ShadowCallFailure { error, attempts }
                    })?;
                Ok::<_, switchyard_protocol::ShadowCallFailure>((
                    attempts,
                    status_code,
                    response_bytes,
                    response,
                ))
            })
            .await;
            drop(permit);
            let finished = Instant::now();
            let finished_at_ms = system_time_ms();
            let queue_wait_ms = duration_millis(started.saturating_duration_since(enqueued));
            let latency_ms = duration_millis(finished.saturating_duration_since(started));
            let outcome = match result {
                Ok(Ok((attempts, status_code, response_bytes, aggregate))) => {
                    let text = completion_text(&aggregate);
                    let response_chars = text.chars().count();
                    let response_digest = hex::encode(Sha256::digest(text.as_bytes()));
                    let (response_excerpt, response_excerpt_truncated) =
                        if config.capture_response_body {
                            let truncated = text.len() > config.max_capture_bytes;
                            (
                                Some(truncate_utf8(&text, config.max_capture_bytes)),
                                truncated,
                            )
                        } else {
                            (None, false)
                        };
                    build_outcome(
                        &config,
                        &proposal,
                        &primary_target,
                        &primary_provider_model,
                        OutcomeFields {
                            class: ShadowOutcomeClass::Completed,
                            reason: "completed",
                            shadow_target: Some(shadow_target),
                            shadow_provider: Some(shadow_provider),
                            enqueued_at_ms,
                            started_at_ms: Some(started_at_ms),
                            finished_at_ms,
                            queue_wait_ms,
                            latency_ms,
                            attempts,
                            status_code: Some(status_code),
                            response_bytes: Some(response_bytes),
                            input_tokens: aggregate.usage.input_tokens,
                            output_tokens: aggregate.usage.output_tokens,
                            response_chars: Some(response_chars),
                            response_digest: Some(response_digest),
                            response_excerpt,
                            response_excerpt_truncated,
                        },
                    )
                }
                Ok(Err(failure)) => {
                    let (reason, status_code) = error_reason(&failure.error);
                    build_outcome(
                        &config,
                        &proposal,
                        &primary_target,
                        &primary_provider_model,
                        OutcomeFields {
                            class: ShadowOutcomeClass::Failed,
                            reason,
                            shadow_target: Some(shadow_target),
                            shadow_provider: Some(shadow_provider),
                            enqueued_at_ms,
                            started_at_ms: Some(started_at_ms),
                            finished_at_ms,
                            queue_wait_ms,
                            latency_ms,
                            attempts: failure.attempts,
                            status_code,
                            response_bytes: None,
                            input_tokens: None,
                            output_tokens: None,
                            response_chars: None,
                            response_digest: None,
                            response_excerpt: None,
                            response_excerpt_truncated: false,
                        },
                    )
                }
                Err(_) => build_outcome(
                    &config,
                    &proposal,
                    &primary_target,
                    &primary_provider_model,
                    OutcomeFields {
                        class: ShadowOutcomeClass::Failed,
                        reason: "timeout",
                        shadow_target: Some(shadow_target),
                        shadow_provider: Some(shadow_provider),
                        enqueued_at_ms,
                        started_at_ms: Some(started_at_ms),
                        finished_at_ms,
                        queue_wait_ms,
                        latency_ms,
                        attempts: 0,
                        status_code: None,
                        response_bytes: None,
                        input_tokens: None,
                        output_tokens: None,
                        response_chars: None,
                        response_digest: None,
                        response_excerpt: None,
                        response_excerpt_truncated: false,
                    },
                ),
            };
            emit_outcome(observer.as_ref(), &event_request, &outcome);
        });
    }
}

fn unstarted_outcome(
    proposal: &ShadowProposal,
    primary: (&ModelId, &ModelId),
    shadow: (&ModelId, &ModelId),
    config: &StageCascadeShadowConfig,
    class: ShadowOutcomeClass,
    reason: &'static str,
    enqueued_at_ms: u64,
) -> ShadowOutcome {
    ShadowOutcome {
        decision_id: proposal.decision_id.clone(),
        plan_fingerprint: proposal.plan_fingerprint.clone(),
        policy_fingerprint: proposal.policy_fingerprint.clone(),
        primary_tier: proposal.primary_tier.clone(),
        primary_category: proposal.primary_category.clone(),
        primary_model: primary.0.to_string(),
        primary_provider_model: primary.1.to_string(),
        shadow_tier: Some(proposal.proposed_tier.clone()),
        shadow_category: Some(proposal.proposed_category.clone()),
        shadow_model: Some(shadow.0.to_string()),
        shadow_provider_model: Some(shadow.1.to_string()),
        sample_rate: config.sample_rate,
        outcome: class,
        reason: reason.to_string(),
        enqueued_at_ms,
        started_at_ms: None,
        finished_at_ms: system_time_ms(),
        queue_wait_ms: 0,
        latency_ms: 0,
        attempts: 0,
        status_code: None,
        response_bytes: None,
        input_tokens: None,
        output_tokens: None,
        response_chars: None,
        response_digest: None,
        response_excerpt: None,
        response_excerpt_truncated: false,
    }
}

fn build_outcome(
    config: &StageCascadeShadowConfig,
    proposal: &ShadowProposal,
    primary_target: &ModelId,
    primary_provider_model: &ModelId,
    fields: OutcomeFields,
) -> ShadowOutcome {
    ShadowOutcome {
        decision_id: proposal.decision_id.clone(),
        plan_fingerprint: proposal.plan_fingerprint.clone(),
        policy_fingerprint: proposal.policy_fingerprint.clone(),
        primary_tier: proposal.primary_tier.clone(),
        primary_category: proposal.primary_category.clone(),
        primary_model: primary_target.to_string(),
        primary_provider_model: primary_provider_model.to_string(),
        shadow_tier: Some(proposal.proposed_tier.clone()),
        shadow_category: Some(proposal.proposed_category.clone()),
        shadow_model: fields.shadow_target.map(|model| model.to_string()),
        shadow_provider_model: fields.shadow_provider.map(|model| model.to_string()),
        sample_rate: config.sample_rate,
        outcome: fields.class,
        reason: fields.reason.to_string(),
        enqueued_at_ms: fields.enqueued_at_ms,
        started_at_ms: fields.started_at_ms,
        finished_at_ms: fields.finished_at_ms,
        queue_wait_ms: fields.queue_wait_ms,
        latency_ms: fields.latency_ms,
        attempts: fields.attempts,
        status_code: fields.status_code,
        response_bytes: fields.response_bytes,
        input_tokens: fields.input_tokens,
        output_tokens: fields.output_tokens,
        response_chars: fields.response_chars,
        response_digest: fields.response_digest,
        response_excerpt: fields.response_excerpt,
        response_excerpt_truncated: fields.response_excerpt_truncated,
    }
}

fn emit_outcome(
    observer: Option<&Arc<ObservationEmitter>>,
    request: &Request,
    outcome: &ShadowOutcome,
) {
    if let Some(emitter) = observer {
        let _ = emitter.emit_shadow_outcome(request, outcome);
    }
    let decision_id = outcome.decision_id.as_str();
    let primary_tier = outcome.primary_tier.as_str();
    let shadow_tier = outcome.shadow_tier.as_deref().unwrap_or_default();
    let shadow_model = outcome.shadow_model.as_deref().unwrap_or_default();
    let reason = outcome.reason.as_str();
    let queue_wait_ms = outcome.queue_wait_ms;
    let latency_ms = outcome.latency_ms;
    let input_tokens = outcome.input_tokens;
    let output_tokens = outcome.output_tokens;
    let response_digest = outcome.response_digest.as_deref();
    match outcome.outcome {
        ShadowOutcomeClass::Completed => tracing::debug!(
            target: "libsy",
            decision_id,
            primary_tier,
            shadow_tier,
            shadow_model,
            outcome = "completed",
            reason,
            queue_wait_ms,
            latency_ms,
            input_tokens,
            output_tokens,
            response_digest,
            "shadow outcome"
        ),
        ShadowOutcomeClass::Failed => tracing::warn!(
            target: "libsy",
            decision_id,
            primary_tier,
            shadow_tier,
            shadow_model,
            outcome = "failed",
            reason,
            queue_wait_ms,
            latency_ms,
            "shadow outcome"
        ),
        ShadowOutcomeClass::Dropped | ShadowOutcomeClass::SampledOut => tracing::debug!(
            target: "libsy",
            decision_id,
            primary_tier,
            shadow_tier,
            shadow_model,
            outcome = outcome.outcome.as_str(),
            reason,
            queue_wait_ms,
            latency_ms,
            "shadow outcome"
        ),
    }
}

fn is_sampled_out(sample_rate: f64, draw: f64) -> bool {
    sample_rate <= 0.0 || draw >= sample_rate
}

fn error_reason(error: &LlmClientError) -> (&'static str, Option<u16>) {
    match error {
        LlmClientError::Timeout { .. } => ("timeout", None),
        LlmClientError::ResponseTooLarge { .. } => ("response_too_large", None),
        LlmClientError::UpstreamHttp { status, .. } if status.is_redirection() => {
            ("redirect_rejected", Some(status.as_u16()))
        }
        LlmClientError::UpstreamHttp { status, .. } => ("upstream_status", Some(status.as_u16())),
        LlmClientError::Configuration { .. } => ("credential_unresolved", None),
        LlmClientError::ResponseStateLimitExceeded { .. } => {
            ("response_state_limit_exceeded", None)
        }
        LlmClientError::ResponseStateConflict => ("response_state_conflict", None),
        LlmClientError::InvalidResponse { .. } | LlmClientError::ResponseTranslation(_) => {
            ("malformed_response", None)
        }
        LlmClientError::RequestEncoding(_)
        | LlmClientError::RequestTranslation(_)
        | LlmClientError::InvalidRequest { .. } => ("encode_failed", None),
        LlmClientError::ContextWindowExceeded { .. } => ("context_window_exceeded", None),
        LlmClientError::Transport { .. } | LlmClientError::TemporarilyUnavailable => {
            ("transport_error", None)
        }
        LlmClientError::Host { .. } => ("host_error", None),
        LlmClientError::Ffi { .. } => ("ffi_error", None),
        LlmClientError::General(_) => ("general_error", None),
        _ => ("other_error", None),
    }
}

fn truncate_utf8(text: &str, limit: usize) -> String {
    if text.len() <= limit {
        return text.to_string();
    }
    let end = (0..=limit)
        .rev()
        .find(|index| text.is_char_boundary(*index))
        .unwrap_or(0);
    text[..end].to_string()
}

fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn system_time_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_respects_rate_boundaries() {
        assert!(is_sampled_out(0.0, 0.0));
        assert!(is_sampled_out(0.0, 0.99));
        assert!(!is_sampled_out(1.0, 0.0));
        assert!(!is_sampled_out(1.0, 0.999));
        assert!(is_sampled_out(0.25, 0.25));
        assert!(!is_sampled_out(0.25, 0.249));
    }

    #[test]
    fn excerpt_truncation_stays_on_utf8_boundaries() {
        assert_eq!(truncate_utf8("hello world", 5), "hello");
        assert_eq!(truncate_utf8("héllo", 2), "h");
        assert_eq!(truncate_utf8("héllo", 3), "hé");
        assert_eq!(truncate_utf8("short", 10), "short");
    }
}
