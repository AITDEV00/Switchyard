// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use switchyard_protocol::{Category, Request};

use crate::algorithms::util::request_facts::RequestCapabilityFacts;
use crate::{LibsyError, Result};

pub const MAX_TIERS: usize = 16;
pub const TIER_ID_MAX_CHARS: usize = 64;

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
    /// Whether the tier accepts image input; `None` leaves it unconstrained.
    pub supports_images: Option<bool>,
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
                    "{}:{}:{}:{}:{}:{}",
                    tier.id,
                    tier.category.as_str(),
                    tier.rank,
                    tier.supports_images
                        .map_or("-", |value| if value { "1" } else { "0" }),
                    tier.judge_only,
                    tier.allow_hard_forced_judge_only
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

    fn image_eligible(&self, request: &Request, tier: &StageTierPlan) -> bool {
        !RequestCapabilityFacts::of(&request.llm_request).has_images
            || tier.supports_images != Some(false)
    }

    /// Returns tiers eligible for the request's modalities, in rank order.
    pub fn eligible_for_request<'a>(
        &'a self,
        request: &Request,
        include_judge_only: bool,
    ) -> Vec<&'a StageTierPlan> {
        let mut eligible = self
            .tiers
            .iter()
            .filter(|tier| self.image_eligible(request, tier))
            .filter(|tier| include_judge_only || !tier.judge_only)
            .collect::<Vec<_>>();
        eligible.sort_by_key(|tier| tier.rank);
        eligible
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
            None => Err(LibsyError::AlgorithmError {
                message: "request does not match any eligible stage cascade tier".into(),
            }),
        }
    }
}
