// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shadow-mode proposal state, bounded outcomes, and shared header policy.

use serde::{Deserialize, Serialize};

use crate::core::state::{State, StateValue};

/// State key holding the serialized shadow proposal for the current decision.
pub const SHADOW_PROPOSAL_STATE_KEY: &str = "stage_cascade_shadow_proposal";

/// One shadow decision proposed while the served tier stayed the primary.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ShadowProposal {
    /// Routing decision identifier shared with the primary decision event.
    pub decision_id: String,
    /// Route-plan fingerprint.
    pub plan_fingerprint: String,
    /// Policy fingerprint.
    pub policy_fingerprint: String,
    /// Tier served to the caller.
    pub primary_tier: String,
    /// Category of the served tier.
    pub primary_category: String,
    /// Alternate tier proposed by policy.
    pub proposed_tier: String,
    /// Category of the proposed tier.
    pub proposed_category: String,
}

impl ShadowProposal {
    /// Serializes the proposal for storage in routing state.
    pub fn encode(&self) -> Option<String> {
        serde_json::to_string(self).ok()
    }
}

/// Returns the shadow proposal recorded by the stage cascade, when present.
pub fn shadow_proposal(state: &State) -> Option<ShadowProposal> {
    let StateValue::String(encoded) = state.extra.get(SHADOW_PROPOSAL_STATE_KEY)? else {
        return None;
    };
    serde_json::from_str(encoded).ok()
}

/// Result class for one shadow attempt.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShadowOutcomeClass {
    /// The shadow backend answered successfully.
    Completed,
    /// The shadow call could not complete.
    Failed,
    /// The shadow lane or request policy prevented dispatch.
    Dropped,
    /// The request was not selected by sampling.
    SampledOut,
}

impl ShadowOutcomeClass {
    /// Stable lowercase outcome label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Dropped => "dropped",
            Self::SampledOut => "sampled_out",
        }
    }
}

/// Structured, privacy-safe outcome of one shadow observation.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowOutcome {
    /// Routing decision identifier shared with the primary decision event.
    pub decision_id: String,
    /// Route-plan fingerprint.
    pub plan_fingerprint: String,
    /// Policy fingerprint.
    pub policy_fingerprint: String,
    /// Tier served to the caller.
    pub primary_tier: String,
    /// Category of the served tier.
    pub primary_category: String,
    /// Target that served the caller.
    pub primary_model: String,
    /// Provider model that served the caller.
    pub primary_provider_model: String,
    /// Alternate tier shadowed, when known.
    pub shadow_tier: Option<String>,
    /// Category of the shadow tier, when known.
    pub shadow_category: Option<String>,
    /// Target that received the shadow call, when resolved.
    pub shadow_model: Option<String>,
    /// Provider model that received the shadow call, when resolved.
    pub shadow_provider_model: Option<String>,
    /// Configured sampling rate.
    pub sample_rate: f64,
    /// Outcome class.
    pub outcome: ShadowOutcomeClass,
    /// Stable reason code.
    pub reason: String,
    /// Enqueue timestamp in Unix milliseconds.
    pub enqueued_at_ms: u64,
    /// Start timestamp in Unix milliseconds, when the call started.
    pub started_at_ms: Option<u64>,
    /// Completion timestamp in Unix milliseconds.
    pub finished_at_ms: u64,
    /// Time spent waiting for a concurrency slot.
    pub queue_wait_ms: u64,
    /// Time spent in the shadow HTTP call.
    pub latency_ms: u64,
    /// HTTP attempts made.
    pub attempts: u32,
    /// Final HTTP status code, when known.
    pub status_code: Option<u16>,
    /// Response body bytes read, when known.
    pub response_bytes: Option<usize>,
    /// Input tokens reported by the shadow backend.
    pub input_tokens: Option<u64>,
    /// Output tokens reported by the shadow backend.
    pub output_tokens: Option<u64>,
    /// Response text characters, when known.
    pub response_chars: Option<usize>,
    /// SHA-256 of the response text.
    pub response_digest: Option<String>,
    /// Bounded response excerpt, only when body capture is enabled.
    pub response_excerpt: Option<String>,
    /// Whether the response excerpt was truncated.
    pub response_excerpt_truncated: bool,
}

/// Whether a header name is a known credential carrier and must never be forwarded.
pub fn is_shadow_credential_header(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "authorization"
            | "proxy-authorization"
            | "cookie"
            | "set-cookie"
            | "x-api-key"
            | "api-key"
            | "x-goog-api-key"
            | "x-auth-token"
            | "x-access-token"
            | "x-amz-security-token"
    ) || (lower.starts_with("x-user-") && lower.ends_with("-key"))
}
