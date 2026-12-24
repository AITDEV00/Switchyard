// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use switchyard_protocol::{Category, Request};

use super::shadow::is_shadow_credential_header;
use crate::algorithms::util::request_facts::RequestCapabilityFacts;
use crate::{LibsyError, Result};

pub const MAX_TIERS: usize = 16;
pub const TIER_ID_MAX_CHARS: usize = 64;
pub const MAX_SOFT_CAPABILITIES: usize = 32;
pub const POLICY_CONFIG_VERSION: u32 = 1;
pub const MAX_CANDIDATES: usize = 16;
pub const MAX_SHADOW_CONCURRENCY: usize = 64;
pub const MAX_SHADOW_QUEUE_DEPTH: usize = 1024;
pub const MAX_SHADOW_TIMEOUT_MS: u64 = 300_000;
pub const MAX_SHADOW_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_SHADOW_RETRIES: u32 = 3;
pub const MAX_SHADOW_CAPTURE_BYTES: usize = 8 * 1024;
pub const MAX_SHADOW_FORWARD_HEADERS: usize = 16;

/// Whether a policy decision is served, recorded only, or disabled.
#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageCascadePolicyMode {
    /// Apply decisions normally.
    #[default]
    Enforce,
    /// Serve the current/default tier and record the alternate decision.
    Shadow,
    /// Serve the current/default tier and record evidence only.
    Observe,
}

impl StageCascadePolicyMode {
    /// Stable policy mode label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enforce => "enforce",
            Self::Shadow => "shadow",
            Self::Observe => "observe",
        }
    }
}

/// Bounds for bounded background shadow execution in shadow policy mode.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageCascadeShadowConfig {
    /// Fraction of eligible proposals to shadow, in `[0, 1]`.
    pub sample_rate: f64,
    /// In-flight shadow calls allowed per route.
    pub max_concurrency: usize,
    /// Calls waiting for a concurrency slot before queueing drops are recorded.
    pub max_queue_depth: usize,
    /// Deadline for queue wait plus execution, retries included.
    pub timeout_ms: u64,
    /// Largest shadow response body read.
    pub max_response_bytes: usize,
    /// Extra attempts after the first shadow request.
    pub max_retries: u32,
    /// Whether a bounded excerpt of the shadow response text is captured.
    pub capture_response_body: bool,
    /// Excerpt length bound when capture is enabled.
    pub max_capture_bytes: usize,
    /// Request header names allowed to reach the shadow backend.
    pub forward_headers: Vec<String>,
}

impl Default for StageCascadeShadowConfig {
    fn default() -> Self {
        Self {
            sample_rate: 1.0,
            max_concurrency: 2,
            max_queue_depth: 8,
            timeout_ms: 30_000,
            max_response_bytes: 1_048_576,
            max_retries: 0,
            capture_response_body: false,
            max_capture_bytes: 4096,
            forward_headers: Vec::new(),
        }
    }
}

impl StageCascadeShadowConfig {
    /// Duration for queue wait plus execution, retries included.
    pub fn timeout(&self) -> std::time::Duration {
        std::time::Duration::from_millis(self.timeout_ms)
    }

    /// Validates sampling, resource bounds, and header allowlist entries.
    pub fn validate(&self) -> Result<()> {
        if !self.sample_rate.is_finite() || !(0.0..=1.0).contains(&self.sample_rate) {
            return Err(LibsyError::AlgorithmError {
                message: "stage cascade shadow sample_rate must be between 0 and 1".into(),
            });
        }
        if !(1..=MAX_SHADOW_CONCURRENCY).contains(&self.max_concurrency) {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow max_concurrency must be between 1 and {MAX_SHADOW_CONCURRENCY}"
                ),
            });
        }
        if self.max_queue_depth > MAX_SHADOW_QUEUE_DEPTH {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow max_queue_depth must be at most {MAX_SHADOW_QUEUE_DEPTH}"
                ),
            });
        }
        if self.timeout_ms == 0 || self.timeout_ms > MAX_SHADOW_TIMEOUT_MS {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow timeout_ms must be between 1 and {MAX_SHADOW_TIMEOUT_MS}"
                ),
            });
        }
        if self.max_response_bytes == 0 || self.max_response_bytes > MAX_SHADOW_RESPONSE_BYTES {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow max_response_bytes must be between 1 and {MAX_SHADOW_RESPONSE_BYTES}"
                ),
            });
        }
        if self.max_retries > MAX_SHADOW_RETRIES {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow max_retries must be at most {MAX_SHADOW_RETRIES}"
                ),
            });
        }
        if self.max_capture_bytes == 0 || self.max_capture_bytes > MAX_SHADOW_CAPTURE_BYTES {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow max_capture_bytes must be between 1 and {MAX_SHADOW_CAPTURE_BYTES}"
                ),
            });
        }
        if self.forward_headers.len() > MAX_SHADOW_FORWARD_HEADERS {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade shadow forwards at most {MAX_SHADOW_FORWARD_HEADERS} headers"
                ),
            });
        }
        let mut seen = std::collections::BTreeSet::new();
        for name in &self.forward_headers {
            let trimmed = name.trim();
            if trimmed.is_empty() || trimmed.len() != name.len() {
                return Err(LibsyError::AlgorithmError {
                    message: "stage cascade shadow forward_headers must be non-empty and have no surrounding whitespace".into(),
                });
            }
            if http::header::HeaderName::from_bytes(trimmed.as_bytes()).is_err() {
                return Err(LibsyError::AlgorithmError {
                    message: format!("invalid stage cascade shadow forward header name: {name}"),
                });
            }
            if is_shadow_credential_header(trimmed) {
                return Err(LibsyError::AlgorithmError {
                    message: format!(
                        "stage cascade shadow forward_headers cannot include credential header {name}"
                    ),
                });
            }
            if !seen.insert(trimmed.to_ascii_lowercase()) {
                return Err(LibsyError::AlgorithmError {
                    message: format!("duplicate stage cascade shadow forward header: {name}"),
                });
            }
        }
        Ok(())
    }

    /// Stable representation included in the policy fingerprint.
    pub fn fingerprint(&self) -> String {
        format!(
            "s{:.4}:c{}:q{}:t{}:b{}:r{}:k{}:m{}:h{}",
            self.sample_rate,
            self.max_concurrency,
            self.max_queue_depth,
            self.timeout_ms,
            self.max_response_bytes,
            self.max_retries,
            self.capture_response_body,
            self.max_capture_bytes,
            self.forward_headers.join(",")
        )
    }
}

/// Versioned typed policy for the stage cascade governor.
#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StageCascadePolicyConfig {
    /// Policy schema version.
    pub version: u32,
    /// Consecutive recovery observations required before de-escalating.
    pub min_recovery_streak: u32,
    /// Maximum tier switches retained per agent ledger.
    pub max_switches_per_agent: u32,
    /// Maximum tier switches retained per session across agents.
    pub max_switches_per_session: u32,
    /// Maximum candidate tiers sent to the judge or recorded.
    pub max_candidates: usize,
    /// Conservative escalation admission budget per minute when capacity is unknown.
    pub max_escalations_per_minute: u32,
    /// Observe, shadow, or enforce policy decisions.
    pub mode: StageCascadePolicyMode,
    /// Bounds for background shadow execution when `mode` is `shadow`.
    pub shadow: Option<StageCascadeShadowConfig>,
}

impl Default for StageCascadePolicyConfig {
    fn default() -> Self {
        Self {
            version: POLICY_CONFIG_VERSION,
            min_recovery_streak: 2,
            max_switches_per_agent: 4,
            max_switches_per_session: 8,
            max_candidates: 8,
            max_escalations_per_minute: 16,
            mode: StageCascadePolicyMode::Enforce,
            shadow: None,
        }
    }
}

impl StageCascadePolicyConfig {
    /// Validates policy version, thresholds, and switch budgets.
    pub fn validate(&self) -> Result<()> {
        if self.version != POLICY_CONFIG_VERSION {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade policy version must be {POLICY_CONFIG_VERSION}, got {}",
                    self.version
                ),
            });
        }
        if self.min_recovery_streak == 0 || self.min_recovery_streak > 10 {
            return Err(LibsyError::AlgorithmError {
                message: "stage cascade min_recovery_streak must be between 1 and 10".into(),
            });
        }
        if self.max_switches_per_agent == 0 || self.max_switches_per_session == 0 {
            return Err(LibsyError::AlgorithmError {
                message: "stage cascade switch budgets must be greater than zero".into(),
            });
        }
        if self.max_switches_per_agent > self.max_switches_per_session {
            return Err(LibsyError::AlgorithmError {
                message: "stage cascade per-agent switch budget cannot exceed the session budget"
                    .into(),
            });
        }
        if !(2..=MAX_CANDIDATES).contains(&self.max_candidates) {
            return Err(LibsyError::AlgorithmError {
                message: format!(
                    "stage cascade max_candidates must be between 2 and {MAX_CANDIDATES}"
                ),
            });
        }
        if self.max_escalations_per_minute == 0 || self.max_escalations_per_minute > 10_000 {
            return Err(LibsyError::AlgorithmError {
                message: "stage cascade max_escalations_per_minute must be between 1 and 10000"
                    .into(),
            });
        }
        if let Some(shadow) = &self.shadow {
            shadow.validate()?;
        }
        Ok(())
    }

    /// Stable representation included in decision and cache context.
    pub fn fingerprint(&self) -> String {
        format!(
            "v{}:r{}:a{}:s{}:c{}:e{}:{:?}:{}",
            self.version,
            self.min_recovery_streak,
            self.max_switches_per_agent,
            self.max_switches_per_session,
            self.max_candidates,
            self.max_escalations_per_minute,
            self.mode,
            self.shadow
                .as_ref()
                .map_or_else(|| "none".to_string(), StageCascadeShadowConfig::fingerprint)
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HardRequirement {
    Images,
    Audio,
    Video,
    Files,
    Tools,
    Context,
}

impl HardRequirement {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Images => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Files => "file",
            Self::Tools => "tool",
            Self::Context => "context",
        }
    }
}

/// One validated tier in a generic stage cascade route.
#[derive(Clone, Debug)]
pub struct StageTierPlan {
    /// Route-scoped tier identifier, distinct from target and category names.
    pub id: String,
    /// Runtime category used to resolve the tier's target models.
    pub category: Category,
    /// Ascending policy rank used for deterministic escalation.
    pub rank: u32,
    /// Description shown to the decision judge.
    pub description: String,
    /// Whether the tier accepts image input; `None` is unknown and does not satisfy a hard requirement.
    pub supports_images: Option<bool>,
    /// Whether the tier accepts audio input.
    pub supports_audio: Option<bool>,
    /// Whether the tier accepts video input.
    pub supports_video: Option<bool>,
    /// Whether the tier accepts file attachments.
    pub supports_files: Option<bool>,
    /// Whether the tier accepts tool declarations and tool use.
    pub supports_tools: Option<bool>,
    /// Declared context window limit in tokens, when known.
    pub context_limit_tokens: Option<u64>,
    /// Declared soft capability proficiency in `0..=1`; never expands hard eligibility.
    pub soft_capabilities: BTreeMap<String, f64>,
    /// Whether only the judge may select this tier in normal policy.
    pub judge_only: bool,
    /// Whether a hard requirement may force this judge-only tier.
    pub allow_hard_forced_judge_only: bool,
}

/// Validated immutable plan for a generic N-tier stage cascade.
#[derive(Clone, Debug)]
pub struct StageCascadePlan {
    /// Ordered tier definitions.
    pub tiers: Vec<StageTierPlan>,
    /// Tier used when deterministic policy has no stronger signal.
    pub default_tier: String,
    /// Stable fingerprint of tier configuration used in evidence and caches.
    pub fingerprint: String,
}

fn valid_tier_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= TIER_ID_MAX_CHARS
        && id.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
        })
        && !matches!(id, "any" | "judge")
}

fn flag(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "1",
        Some(false) => "0",
        None => "-",
    }
}

fn valid_soft_capability_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= TIER_ID_MAX_CHARS
        && name.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '-' | '.')
        })
}

impl StageCascadePlan {
    /// Validates tier IDs, ranks, categories, and the default tier.
    pub fn new(tiers: Vec<StageTierPlan>, default_tier: Option<&str>) -> Result<Self> {
        if tiers.is_empty() {
            return Err(LibsyError::AlgorithmError {
                message: "stage cascade plan must define at least one tier".into(),
            });
        }
        if tiers.len() > MAX_TIERS {
            return Err(LibsyError::AlgorithmError {
                message: format!("stage cascade plan supports at most {MAX_TIERS} tiers"),
            });
        }
        let mut ids = BTreeSet::new();
        let mut ranks = BTreeSet::new();
        let mut categories = BTreeSet::new();
        for tier in &tiers {
            if !valid_tier_id(&tier.id) {
                return Err(LibsyError::AlgorithmError {
                    message: format!("invalid stage cascade tier id: {}", tier.id),
                });
            }
            if !ids.insert(tier.id.as_str()) {
                return Err(LibsyError::AlgorithmError {
                    message: format!("duplicate stage cascade tier id: {}", tier.id),
                });
            }
            if !ranks.insert(tier.rank) {
                return Err(LibsyError::AlgorithmError {
                    message: format!("duplicate stage cascade tier rank: {}", tier.rank),
                });
            }
            if matches!(tier.category, Category::Any | Category::Judge)
                || !categories.insert(tier.category.as_str().to_string())
            {
                return Err(LibsyError::AlgorithmError {
                    message: format!(
                        "invalid or duplicate tier category: {}",
                        tier.category.as_str()
                    ),
                });
            }
            if tier.id == "abstain" || tier.id == "insufficient_evidence" {
                return Err(LibsyError::AlgorithmError {
                    message: format!("reserved judge choice id cannot be a tier: {}", tier.id),
                });
            }
            if tier.context_limit_tokens == Some(0) {
                return Err(LibsyError::AlgorithmError {
                    message: format!(
                        "tier {} context_limit_tokens must be greater than zero",
                        tier.id
                    ),
                });
            }
            if tier.soft_capabilities.len() > MAX_SOFT_CAPABILITIES {
                return Err(LibsyError::AlgorithmError {
                    message: format!(
                        "tier {} declares more than {MAX_SOFT_CAPABILITIES} soft capabilities",
                        tier.id
                    ),
                });
            }
            for (capability, proficiency) in &tier.soft_capabilities {
                if !valid_soft_capability_name(capability) {
                    return Err(LibsyError::AlgorithmError {
                        message: format!(
                            "invalid soft capability name on tier {}: {capability}",
                            tier.id
                        ),
                    });
                }
                if !proficiency.is_finite() || !(0.0..=1.0).contains(proficiency) {
                    return Err(LibsyError::AlgorithmError {
                        message: format!(
                            "soft capability {capability} on tier {} must be between 0 and 1",
                            tier.id
                        ),
                    });
                }
            }
        }
        let selected_default = match default_tier {
            Some(id) => tiers
                .iter()
                .find(|tier| tier.id == id)
                .ok_or_else(|| LibsyError::AlgorithmError {
                    message: format!("default tier is not defined: {id}"),
                })?
                .id
                .clone(),
            None => tiers
                .iter()
                .filter(|tier| !tier.judge_only)
                .min_by_key(|tier| tier.rank)
                .ok_or_else(|| LibsyError::AlgorithmError {
                    message: "stage cascade plan needs at least one non-judge-only tier".into(),
                })?
                .id
                .clone(),
        };
        if tiers
            .iter()
            .find(|tier| tier.id == selected_default)
            .is_some_and(|tier| tier.judge_only)
        {
            return Err(LibsyError::AlgorithmError {
                message: format!("default tier cannot be judge_only: {selected_default}"),
            });
        }
        let fingerprint = tiers
            .iter()
            .map(|tier| {
                format!(
                    "{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}",
                    tier.id,
                    tier.category.as_str(),
                    tier.rank,
                    flag(tier.supports_images),
                    flag(tier.supports_audio),
                    flag(tier.supports_video),
                    flag(tier.supports_files),
                    flag(tier.supports_tools),
                    tier.context_limit_tokens
                        .map_or("-".to_string(), |limit| limit.to_string()),
                    tier.judge_only,
                    tier.allow_hard_forced_judge_only,
                    tier.soft_capabilities
                        .iter()
                        .map(|(name, value)| format!("{name}={value:.4}"))
                        .collect::<Vec<_>>()
                        .join(","),
                    tier.description.len(),
                    tier.description.bytes().map(u32::from).sum::<u32>()
                )
            })
            .collect::<Vec<_>>()
            .join("|");
        Ok(Self {
            tiers,
            default_tier: selected_default,
            fingerprint,
        })
    }

    /// Looks up a tier by ID.
    pub fn tier(&self, id: &str) -> Option<&StageTierPlan> {
        self.tiers.iter().find(|tier| tier.id == id)
    }

    /// Returns the validated default tier.
    pub fn default_tier(&self) -> &StageTierPlan {
        self.tier(&self.default_tier)
            .expect("validated default tier")
    }

    /// Looks up the tier owning a runtime category.
    pub fn tier_for_category(&self, category: &Category) -> Option<&StageTierPlan> {
        self.tiers.iter().find(|tier| &tier.category == category)
    }

    /// Returns the first hard requirement this tier cannot satisfy for the request.
    pub fn hard_rejection(
        &self,
        request: &Request,
        tier: &StageTierPlan,
    ) -> Option<HardRequirement> {
        self.hard_rejections(request, tier).into_iter().next()
    }

    fn hard_rejections(
        &self,
        request: &Request,
        tier: &StageTierPlan,
    ) -> BTreeSet<HardRequirement> {
        let facts = RequestCapabilityFacts::of(&request.llm_request);
        let mut rejected = BTreeSet::new();
        if facts.has_images && tier.supports_images != Some(true) {
            rejected.insert(HardRequirement::Images);
        }
        if facts.has_audio && tier.supports_audio != Some(true) {
            rejected.insert(HardRequirement::Audio);
        }
        if facts.has_video && tier.supports_video != Some(true) {
            rejected.insert(HardRequirement::Video);
        }
        if facts.has_files && tier.supports_files != Some(true) {
            rejected.insert(HardRequirement::Files);
        }
        if facts.has_tools && tier.supports_tools != Some(true) {
            rejected.insert(HardRequirement::Tools);
        }
        if let Some(limit) = tier.context_limit_tokens
            && facts.estimated_context_tokens > limit
        {
            rejected.insert(HardRequirement::Context);
        }
        rejected
    }

    /// Returns every hard requirement no configured tier can satisfy for the request.
    pub fn unmet_requirements(&self, request: &Request) -> BTreeSet<HardRequirement> {
        let mut tiers = self.tiers.iter();
        let Some(first) = tiers.next() else {
            return BTreeSet::new();
        };
        let mut unmet = self.hard_rejections(request, first);
        for tier in tiers {
            let rejected = self.hard_rejections(request, tier);
            unmet = unmet.intersection(&rejected).copied().collect();
        }
        unmet
    }

    /// Returns tiers eligible for the request's hard constraints, in rank order.
    pub fn eligible_for_request<'a>(
        &'a self,
        request: &Request,
        include_judge_only: bool,
    ) -> Vec<&'a StageTierPlan> {
        let mut eligible = self
            .tiers
            .iter()
            .filter(|tier| self.hard_rejection(request, tier).is_none())
            .filter(|tier| include_judge_only || !tier.judge_only)
            .collect::<Vec<_>>();
        eligible.sort_by_key(|tier| tier.rank);
        eligible
    }

    /// Returns candidate tiers for a decision, capped by `max_candidates` while preserving
    /// the current and default tier when they are hard-eligible.
    pub fn candidates_for_request<'a>(
        &'a self,
        request: &Request,
        current: Option<&str>,
        max_candidates: usize,
    ) -> Vec<&'a StageTierPlan> {
        let mut candidates = self.eligible_for_request(request, true);
        candidates.sort_by_key(|tier| {
            let is_current = current == Some(tier.id.as_str());
            let is_default = tier.id == self.default_tier;
            (!is_current && !is_default, tier.rank)
        });
        candidates.truncate(max_candidates.max(1));
        candidates
    }

    /// Returns the default eligible tier, allowing an explicitly permitted hard-forced fallback.
    pub fn default_for_request<'a>(&'a self, request: &Request) -> Result<&'a StageTierPlan> {
        let eligible = self.eligible_for_request(request, false);
        if let Some(default) = eligible.iter().find(|tier| tier.id == self.default_tier) {
            return Ok(default);
        }
        if let Some(tier) = eligible.first() {
            return Ok(tier);
        }
        let forced = self
            .eligible_for_request(request, true)
            .into_iter()
            .find(|tier| tier.allow_hard_forced_judge_only);
        match forced {
            Some(tier) => Ok(tier),
            None => {
                let unmet = self
                    .unmet_requirements(request)
                    .iter()
                    .map(|requirement| requirement.as_str())
                    .collect::<Vec<_>>();
                let detail = if unmet.is_empty() {
                    "no tier accepts this request".to_string()
                } else {
                    format!(
                        "no tier accepts this request: unmet hard requirements: {}",
                        unmet.join(", ")
                    )
                };
                Err(LibsyError::AlgorithmError { message: detail })
            }
        }
    }
}
