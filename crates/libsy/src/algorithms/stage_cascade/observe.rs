// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

use hmac::{Hmac, Mac};
use sha2::Sha256;

use switchyard_protocol::Request;

use super::ledger::OutcomeClass;
use super::shadow::ShadowOutcome;
use crate::algorithms::util::tool_signals::{FailingSet, SemanticActionSignals};

type HmacSha256 = Hmac<Sha256>;

const EVENT_SCHEMA_VERSION: u32 = 1;
const CHANNEL_CAPACITY: usize = 256;
const MAX_EVENT_BYTES: usize = 16 * 1024;
const CAPACITY_HEADER: &str = "x-switchyard-tier-capacity";

#[derive(Clone, Debug)]
pub struct DecisionObservation<'a> {
    pub decision_id: &'a str,
    pub plan_fingerprint: &'a str,
    pub source: &'a str,
    pub selected_tier: &'a str,
    pub selected_rank: u32,
    pub category: &'a str,
    pub provider_model: &'a str,
    pub confidence: Option<f64>,
    pub judge_called: bool,
    pub prior_tier: Option<&'a str>,
    pub candidates: Vec<&'a str>,
    pub outcome: OutcomeClass,
    pub rounds_in_tier: u32,
    pub recovery_ready: bool,
    pub policy_mode: &'a str,
    pub policy_fingerprint: &'a str,
    pub agent_switches: u32,
    pub session_switches: u32,
    pub proposed_tier: Option<&'a str>,
    pub action: &'a str,
    pub reversals: u32,
    pub pinned: bool,
    pub failing_set: &'a FailingSet,
    pub semantic_actions: Option<SemanticActionSignals>,
}

fn semantic_actions_event(semantic: Option<SemanticActionSignals>) -> serde_json::Value {
    let Some(semantic) = semantic else {
        return serde_json::Value::Null;
    };
    serde_json::json!({
        "action_rounds": semantic.action_rounds,
        "action_kind_count": semantic.action_kind_count,
        "distinct_targets": semantic.distinct_targets,
        "edited_files": semantic.edited_files,
        "edited_files_read_before": semantic.edited_files_read_before,
        "uncovered_edits": semantic.uncovered_edits,
        "repeated_read_incidents": semantic.repeated_read_incidents,
        "stale_read_incidents": semantic.stale_read_incidents,
        "loop_repeated_read": semantic.loop_repeated_read,
    })
}

/// Bounded non-blocking emitter for routing and shadow observation events.
#[derive(Debug)]
pub struct ObservationEmitter {
    key: Vec<u8>,
    key_version: String,
    sender: Option<mpsc::SyncSender<String>>,
    dropped: Arc<AtomicU64>,
}

fn spawn_event_writer<W>(
    receiver: mpsc::Receiver<String>,
    dropped: Arc<AtomicU64>,
    writer: Arc<parking_lot::Mutex<W>>,
) -> std::io::Result<std::thread::JoinHandle<()>>
where
    W: Write + Send + 'static,
{
    std::thread::Builder::new()
        .name("switchyard-observation".into())
        .spawn(move || {
            while let Ok(line) = receiver.recv() {
                let mut handle = writer.lock();
                if handle.write_all(line.as_bytes()).is_err()
                    || handle.write_all(b"\n").is_err()
                    || handle.flush().is_err()
                {
                    dropped.fetch_add(1, Ordering::Relaxed);
                    break;
                }
            }
        })
}

impl ObservationEmitter {
    /// Creates the emitter from environment configuration, when enabled.
    pub fn from_env() -> Option<Arc<Self>> {
        let enabled = std::env::var("SWITCHYARD_OBSERVATION_EVENTS")
            .ok()
            .is_some_and(|value| {
                matches!(
                    value.to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "stdout"
                )
            });
        if !enabled {
            return None;
        }
        let key = std::env::var("SWITCHYARD_OBSERVATION_HMAC_KEY")
            .ok()
            .filter(|value| !value.is_empty())?;
        let key_version = std::env::var("SWITCHYARD_OBSERVATION_HMAC_KEY_VERSION")
            .unwrap_or_else(|_| "v1".to_string());
        let (sender, receiver) = mpsc::sync_channel::<String>(CHANNEL_CAPACITY);
        let dropped = Arc::new(AtomicU64::new(0));
        let writer_dropped = Arc::clone(&dropped);
        let writer = Arc::new(parking_lot::Mutex::new(std::io::stdout()));
        let spawned = spawn_event_writer(receiver, writer_dropped, writer);
        if spawned.is_err() {
            return None;
        }
        Some(Arc::new(Self {
            key: key.into_bytes(),
            key_version,
            sender: Some(sender),
            dropped,
        }))
    }

    /// Creates an emitter writing encoded events to a caller-owned channel.
    pub fn with_sender(
        sender: mpsc::SyncSender<String>,
        key: Vec<u8>,
        key_version: String,
    ) -> Self {
        Self {
            key,
            key_version,
            sender: Some(sender),
            dropped: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Encodes one primary routing decision event.
    pub fn encode_decision(
        &self,
        request: &Request,
        observation: &DecisionObservation<'_>,
    ) -> String {
        let now_ms = system_time_ms();
        let metadata = request.metadata.as_ref();
        let capacity_header_present = metadata
            .and_then(|metadata| metadata.http_headers.as_ref())
            .is_some_and(|headers| headers.contains_key(CAPACITY_HEADER));
        let event = serde_json::json!({
            "schema_version": EVENT_SCHEMA_VERSION,
            "event": "routing_decision",
            "timestamp_ms": now_ms,
            "decision_id": observation.decision_id,
            "route_plan_fingerprint": observation.plan_fingerprint,
            "policy_mode": observation.policy_mode,
            "policy_fingerprint": observation.policy_fingerprint,
            "source": observation.source,
            "selected_tier": observation.selected_tier,
            "selected_rank": observation.selected_rank,
            "category": observation.category,
            "provider_model": observation.provider_model,
            "confidence": observation.confidence,
            "prior_tier": observation.prior_tier,
            "candidates": observation.candidates,
            "outcome_class": format!("{:?}", observation.outcome),
            "rounds_in_tier": observation.rounds_in_tier,
            "recovery_ready": observation.recovery_ready,
            "agent_switches": observation.agent_switches,
            "session_switches": observation.session_switches,
            "proposed_tier": observation.proposed_tier,
            "action": observation.action,
            "reversals": observation.reversals,
            "pinned": observation.pinned,
            "failing_set": self.failing_set_summary(observation.failing_set),
            "semantic_actions": semantic_actions_event(observation.semantic_actions),
            "capacity_header_present": capacity_header_present,
            "judge_called": observation.judge_called,
            "refs": self.refs(request),
        });
        event.to_string()
    }

    /// Encodes the decision context carried to turn completion events.
    pub fn decision_context(
        &self,
        request: &Request,
        observation: &DecisionObservation<'_>,
    ) -> String {
        let event: serde_json::Value =
            serde_json::from_str(&self.encode_decision(request, observation)).unwrap_or_default();
        serde_json::json!({
            "decision_id": event["decision_id"],
            "selected_tier": event["selected_tier"],
            "selected_rank": event["selected_rank"],
            "category": event["category"],
            "provider_model": event["provider_model"],
            "source": event["source"],
            "route_plan_fingerprint": event["route_plan_fingerprint"],
            "policy_mode": event["policy_mode"],
            "policy_fingerprint": event["policy_fingerprint"],
            "refs": event["refs"],
            "failing_set": event["failing_set"],
            "semantic_actions": event["semantic_actions"],
            "timestamp_ms": event["timestamp_ms"],
        })
        .to_string()
    }

    /// Emits one turn completion event joining the decision context.
    pub fn emit_turn_completion(
        &self,
        context_json: &str,
        final_reply: bool,
        outcome: OutcomeClass,
        unverified_completion: bool,
        input_tokens: Option<u64>,
        output_tokens: Option<u64>,
    ) -> bool {
        if self.sender.is_none() {
            return false;
        }
        let Ok(context) = serde_json::from_str::<serde_json::Value>(context_json) else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        };
        let event = serde_json::json!({
            "schema_version": EVENT_SCHEMA_VERSION,
            "event": "turn_completion",
            "timestamp_ms": system_time_ms(),
            "decision_id": context["decision_id"],
            "selected_tier": context["selected_tier"],
            "selected_rank": context["selected_rank"],
            "category": context["category"],
            "provider_model": context["provider_model"],
            "source": context["source"],
            "route_plan_fingerprint": context["route_plan_fingerprint"],
            "policy_mode": context["policy_mode"],
            "policy_fingerprint": context["policy_fingerprint"],
            "refs": context["refs"],
            "failing_set": context["failing_set"],
            "semantic_actions": context["semantic_actions"],
            "decision_timestamp_ms": context["timestamp_ms"],
            "final_reply": final_reply,
            "outcome_class": format!("{outcome:?}"),
            "unverified_completion": unverified_completion,
            "verification_known": !unverified_completion,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        });
        self.send_line(event.to_string())
    }

    /// Encodes one shadow outcome event.
    pub fn encode_shadow_outcome(&self, request: &Request, outcome: &ShadowOutcome) -> String {
        let now_ms = system_time_ms();
        let event = serde_json::json!({
            "schema_version": EVENT_SCHEMA_VERSION,
            "event": "shadow_outcome",
            "timestamp_ms": now_ms,
            "decision_id": outcome.decision_id,
            "route_plan_fingerprint": outcome.plan_fingerprint,
            "policy_fingerprint": outcome.policy_fingerprint,
            "policy_mode": "shadow",
            "primary_tier": outcome.primary_tier,
            "primary_category": outcome.primary_category,
            "primary_model": outcome.primary_model,
            "primary_provider_model": outcome.primary_provider_model,
            "shadow_tier": outcome.shadow_tier,
            "shadow_category": outcome.shadow_category,
            "shadow_model": outcome.shadow_model,
            "shadow_provider_model": outcome.shadow_provider_model,
            "sample_rate": outcome.sample_rate,
            "outcome": outcome.outcome.as_str(),
            "reason": outcome.reason,
            "enqueued_at_ms": outcome.enqueued_at_ms,
            "started_at_ms": outcome.started_at_ms,
            "finished_at_ms": outcome.finished_at_ms,
            "queue_wait_ms": outcome.queue_wait_ms,
            "latency_ms": outcome.latency_ms,
            "attempts": outcome.attempts,
            "status_code": outcome.status_code,
            "response_bytes": outcome.response_bytes,
            "input_tokens": outcome.input_tokens,
            "output_tokens": outcome.output_tokens,
            "response_chars": outcome.response_chars,
            "response_digest": outcome.response_digest,
            "response_excerpt": outcome.response_excerpt,
            "response_excerpt_truncated": outcome.response_excerpt_truncated,
            "refs": self.refs(request),
        });
        event.to_string()
    }

    /// Emits one bounded shadow outcome event without blocking the caller.
    pub fn emit_shadow_outcome(&self, request: &Request, outcome: &ShadowOutcome) -> bool {
        if self.sender.is_none() {
            return false;
        }
        self.send_line(self.encode_shadow_outcome(request, outcome))
    }

    /// Emits one primary routing decision event without blocking the caller.
    pub fn emit_decision(&self, request: &Request, observation: &DecisionObservation<'_>) -> bool {
        if self.sender.is_none() {
            return false;
        }
        self.send_line(self.encode_decision(request, observation))
    }

    fn send_line(&self, line: String) -> bool {
        let Some(sender) = &self.sender else {
            return false;
        };
        if line.len() > MAX_EVENT_BYTES || sender.try_send(line).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Number of events dropped by the bounded emitter.
    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    fn refs(&self, request: &Request) -> serde_json::Value {
        let metadata = request.metadata.as_ref();
        let ref_or_null = |field: &str, value: Option<&str>| {
            value
                .filter(|value| !value.is_empty())
                .map(|value| self.reference(field, value))
                .map_or(serde_json::Value::Null, serde_json::Value::String)
        };
        let caller_scope = metadata
            .and_then(|metadata| metadata.http_headers.as_ref())
            .and_then(|headers| headers.get("x-switchyard-caller-scope"))
            .and_then(|value| value.to_str().ok());
        serde_json::json!({
            "key_version": self.key_version,
            "caller_scope": ref_or_null("caller_scope", caller_scope),
            "session": ref_or_null("session", metadata.and_then(|metadata| metadata.session_id.as_deref())),
            "agent": ref_or_null("agent", metadata.and_then(|metadata| metadata.agent_id.as_deref())),
            "parent_agent": ref_or_null("parent_agent", metadata.and_then(|metadata| metadata.parent_agent_id.as_deref())),
            "turn": ref_or_null("turn", metadata.and_then(|metadata| metadata.turn_id.as_deref())),
            "task": ref_or_null("task", metadata.and_then(|metadata| metadata.task_id.as_deref())),
            "request": ref_or_null("request", metadata.and_then(|metadata| metadata.correlation_id.as_deref())),
        })
    }

    fn reference(&self, field: &str, value: &str) -> String {
        let mut mac = HmacSha256::new_from_slice(&self.key).expect("HMAC accepts any key length");
        mac.update(field.as_bytes());
        mac.update(b":");
        mac.update(value.as_bytes());
        format!(
            "{}:{}",
            self.key_version,
            hex::encode(mac.finalize().into_bytes())
        )
    }

    fn failing_set_summary(&self, failing_set: &FailingSet) -> serde_json::Value {
        match failing_set {
            FailingSet::Unknown => serde_json::json!({
                "known": false,
                "count": serde_json::Value::Null,
                "digest": serde_json::Value::Null,
            }),
            FailingSet::Empty => serde_json::json!({
                "known": true,
                "count": 0,
                "digest": serde_json::Value::Null,
            }),
            FailingSet::Known(ids) => serde_json::json!({
                "known": true,
                "count": ids.len(),
                "digest": self.reference("failing_set", &ids.join("\u{1f}")),
            }),
        }
    }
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
    use switchyard_protocol::Metadata;

    fn emitter() -> ObservationEmitter {
        ObservationEmitter {
            key: b"test-key".to_vec(),
            key_version: "v1".into(),
            sender: None,
            dropped: Arc::new(AtomicU64::new(0)),
        }
    }

    fn observation<'a>() -> DecisionObservation<'a> {
        static UNKNOWN_FAILING_SET: FailingSet = FailingSet::Unknown;
        DecisionObservation {
            decision_id: "decision-test",
            plan_fingerprint: "plan-1",
            source: "no_signal",
            selected_tier: "fast",
            selected_rank: 0,
            category: "fast",
            provider_model: "fast-model",
            confidence: None,
            judge_called: false,
            prior_tier: Some("fast"),
            candidates: vec!["fast", "deep"],
            outcome: OutcomeClass::Unattributable,
            rounds_in_tier: 1,
            recovery_ready: false,
            policy_mode: "enforce",
            policy_fingerprint: "policy-1",
            agent_switches: 0,
            session_switches: 0,
            proposed_tier: Some("fast"),
            action: "served",
            reversals: 0,
            pinned: false,
            failing_set: &UNKNOWN_FAILING_SET,
            semantic_actions: Some(SemanticActionSignals {
                action_rounds: 3,
                action_kind_count: 2,
                distinct_targets: 4,
                edited_files: 1,
                edited_files_read_before: 1,
                uncovered_edits: 0,
                repeated_read_incidents: 0,
                stale_read_incidents: 0,
                loop_repeated_read: false,
            }),
        }
    }

    #[test]
    fn event_contains_hmac_refs_and_no_raw_identifiers() {
        let emitter = emitter();
        let request = Request {
            metadata: Some(Metadata {
                session_id: Some("raw-session-secret".into()),
                agent_id: Some("raw-agent-secret".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let line = emitter.encode_decision(&request, &observation());
        assert!(!line.contains("raw-session-secret"));
        assert!(!line.contains("raw-agent-secret"));
        let value: serde_json::Value = serde_json::from_str(&line).expect("json event");
        assert_eq!(value["event"], "routing_decision");
        assert_eq!(value["schema_version"], 1);
        let session_ref = value["refs"]["session"].as_str().expect("session ref");
        assert!(session_ref.starts_with("v1:"));
        assert_eq!(session_ref.len(), "v1:".len() + 64);
    }

    #[test]
    fn full_emitter_queue_drops_without_blocking() {
        let (sender, _receiver) = mpsc::sync_channel(1);
        let emitter = ObservationEmitter {
            key: b"test-key".to_vec(),
            key_version: "v1".into(),
            sender: Some(sender),
            dropped: Arc::new(AtomicU64::new(0)),
        };
        let request = Request::default();
        assert!(emitter.emit_decision(&request, &observation()));
        assert!(!emitter.emit_decision(&request, &observation()));
        assert_eq!(emitter.dropped(), 1);
    }

    #[test]
    fn turn_completion_joins_decision_id_and_keeps_refs() {
        let (sender, receiver) = mpsc::sync_channel(4);
        let emitter = ObservationEmitter {
            key: b"test-key".to_vec(),
            key_version: "v1".into(),
            sender: Some(sender),
            dropped: Arc::new(AtomicU64::new(0)),
        };
        let request = Request {
            metadata: Some(Metadata {
                session_id: Some("session-secret".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let observation = observation();
        let context = emitter.decision_context(&request, &observation);
        assert!(emitter.emit_turn_completion(
            &context,
            true,
            OutcomeClass::Progress,
            false,
            Some(10),
            Some(5)
        ));
        let line = receiver.try_recv().expect("completion event");
        let value: serde_json::Value = serde_json::from_str(&line).expect("json");
        assert_eq!(value["event"], "turn_completion");
        assert_eq!(value["decision_id"], observation.decision_id);
        assert_eq!(value["final_reply"], true);
        assert_eq!(value["input_tokens"], 10);
        assert_eq!(value["semantic_actions"]["action_rounds"], 3);
        assert!(!line.contains("session-secret"));
    }

    #[test]
    fn shadow_outcome_event_is_joinable_and_bounded() {
        let (sender, receiver) = mpsc::sync_channel(4);
        let emitter = ObservationEmitter::with_sender(sender, b"test-key".to_vec(), "v1".into());
        let request = Request {
            metadata: Some(Metadata {
                session_id: Some("raw-session-secret".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        let outcome = ShadowOutcome {
            decision_id: "decision-shadow".into(),
            plan_fingerprint: "plan-1".into(),
            policy_fingerprint: "policy-1".into(),
            primary_tier: "fast".into(),
            primary_category: "fast".into(),
            primary_model: "fast".into(),
            primary_provider_model: "fast-provider".into(),
            shadow_tier: Some("balanced".into()),
            shadow_category: Some("balanced".into()),
            shadow_model: Some("balanced".into()),
            shadow_provider_model: Some("balanced-provider".into()),
            sample_rate: 0.25,
            outcome: crate::ShadowOutcomeClass::Completed,
            reason: "completed".into(),
            enqueued_at_ms: 10,
            started_at_ms: Some(12),
            finished_at_ms: 20,
            queue_wait_ms: 2,
            latency_ms: 8,
            attempts: 1,
            status_code: Some(200),
            response_bytes: Some(64),
            input_tokens: Some(10),
            output_tokens: Some(5),
            response_chars: Some(12),
            response_digest: Some("digest".into()),
            response_excerpt: None,
            response_excerpt_truncated: false,
        };
        assert!(emitter.emit_shadow_outcome(&request, &outcome));
        let line = receiver.try_recv().expect("shadow event");
        assert!(!line.contains("raw-session-secret"));
        let value: serde_json::Value = serde_json::from_str(&line).expect("json event");
        assert_eq!(value["event"], "shadow_outcome");
        assert_eq!(value["decision_id"], "decision-shadow");
        assert_eq!(value["outcome"], "completed");
        assert_eq!(value["shadow_model"], "balanced");
        assert_eq!(value["response_digest"], "digest");
        assert_eq!(value["response_excerpt"], serde_json::Value::Null);
        let session_ref = value["refs"]["session"].as_str().expect("session ref");
        assert!(session_ref.starts_with("v1:"));
    }

    #[test]
    fn references_are_domain_separated_and_stable() {
        let emitter = emitter();
        let first = emitter.reference("session", "abc");
        let second = emitter.reference("agent", "abc");
        assert_ne!(first, second);
        assert_eq!(first, emitter.reference("session", "abc"));
    }

    #[test]
    fn event_writer_releases_its_lock_between_events() {
        struct AckWriter {
            bytes: Vec<u8>,
            flushed: mpsc::SyncSender<()>,
        }

        impl std::io::Write for AckWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.bytes.extend_from_slice(buf);
                Ok(buf.len())
            }

            fn flush(&mut self) -> std::io::Result<()> {
                let _ = self.flushed.try_send(());
                Ok(())
            }
        }

        let (line_tx, line_rx) = mpsc::sync_channel(1);
        let (flush_tx, flush_rx) = mpsc::sync_channel(1);
        let writer = Arc::new(parking_lot::Mutex::new(AckWriter {
            bytes: Vec::new(),
            flushed: flush_tx,
        }));
        let dropped = Arc::new(AtomicU64::new(0));
        let handle = spawn_event_writer(line_rx, Arc::clone(&dropped), Arc::clone(&writer))
            .expect("spawn writer");
        line_tx.send("line".to_string()).expect("send line");
        flush_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("writer flush");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            if writer.try_lock().is_some() {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "event writer held its writer lock while idle"
            );
            std::thread::yield_now();
        }
        drop(line_tx);
        handle.join().expect("join writer");
    }
}
