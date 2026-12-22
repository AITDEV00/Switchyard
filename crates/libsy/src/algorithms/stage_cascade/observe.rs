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

type HmacSha256 = Hmac<Sha256>;

const EVENT_SCHEMA_VERSION: u32 = 1;
const CHANNEL_CAPACITY: usize = 256;
const CAPACITY_HEADER: &str = "x-switchyard-tier-capacity";

#[derive(Clone, Debug)]
pub struct DecisionObservation<'a> {
    pub plan_fingerprint: &'a str,
    pub source: &'a str,
    pub selected_tier: &'a str,
    pub selected_rank: u32,
    pub category: &'a str,
    pub provider_model: &'a str,
    pub confidence: Option<f64>,
    pub prior_tier: Option<&'a str>,
    pub candidates: Vec<&'a str>,
    pub outcome: OutcomeClass,
    pub rounds_in_tier: u32,
    pub recovery_ready: bool,
}

#[derive(Debug)]
pub struct ObservationEmitter {
    key: Vec<u8>,
    key_version: String,
    sender: Option<mpsc::SyncSender<String>>,
    dropped: Arc<AtomicU64>,
}

impl ObservationEmitter {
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
        let spawned = std::thread::Builder::new()
            .name("switchyard-observation".into())
            .spawn(move || {
                let stdout = std::io::stdout();
                let mut handle = stdout.lock();
                while let Ok(line) = receiver.recv() {
                    if handle.write_all(line.as_bytes()).is_err()
                        || handle.write_all(b"\n").is_err()
                    {
                        writer_dropped.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    let _ = handle.flush();
                }
            });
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

    pub fn encode_decision(
        &self,
        request: &Request,
        observation: &DecisionObservation<'_>,
    ) -> String {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
            .unwrap_or(0);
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
        let capacity_header_present = metadata
            .and_then(|metadata| metadata.http_headers.as_ref())
            .is_some_and(|headers| headers.contains_key(CAPACITY_HEADER));
        let event = serde_json::json!({
            "schema_version": EVENT_SCHEMA_VERSION,
            "event": "routing_decision",
            "timestamp_ms": now_ms,
            "decision_id": uuid::Uuid::now_v7().to_string(),
            "route_plan_fingerprint": observation.plan_fingerprint,
            "policy_mode": "enforce",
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
            "capacity_header_present": capacity_header_present,
            "judge_called": observation.source == "llm_classifier",
            "refs": {
                "key_version": self.key_version,
                "caller_scope": ref_or_null("caller_scope", caller_scope),
                "session": ref_or_null("session", metadata.and_then(|metadata| metadata.session_id.as_deref())),
                "agent": ref_or_null("agent", metadata.and_then(|metadata| metadata.agent_id.as_deref())),
                "parent_agent": ref_or_null("parent_agent", metadata.and_then(|metadata| metadata.parent_agent_id.as_deref())),
                "turn": ref_or_null("turn", metadata.and_then(|metadata| metadata.turn_id.as_deref())),
                "task": ref_or_null("task", metadata.and_then(|metadata| metadata.task_id.as_deref())),
                "request": ref_or_null("request", metadata.and_then(|metadata| metadata.correlation_id.as_deref())),
            }
        });
        event.to_string()
    }

    pub fn emit_decision(&self, request: &Request, observation: &DecisionObservation<'_>) -> bool {
        let Some(sender) = &self.sender else {
            return false;
        };
        let line = self.encode_decision(request, observation);
        if line.len() > 16 * 1024 {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if sender.try_send(line).is_err() {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        true
    }

    #[cfg(test)]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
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
        DecisionObservation {
            plan_fingerprint: "plan-1",
            source: "no_signal",
            selected_tier: "fast",
            selected_rank: 0,
            category: "fast",
            provider_model: "fast-model",
            confidence: None,
            prior_tier: Some("fast"),
            candidates: vec!["fast", "deep"],
            outcome: OutcomeClass::Unattributable,
            rounds_in_tier: 1,
            recovery_ready: false,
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
    fn references_are_domain_separated_and_stable() {
        let emitter = emitter();
        let first = emitter.reference("session", "abc");
        let second = emitter.reference("agent", "abc");
        assert_ne!(first, second);
        assert_eq!(first, emitter.reference("session", "abc"));
    }
}
