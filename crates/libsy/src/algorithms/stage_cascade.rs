// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stage routing with an explicit third answer tier above `capable`.
//!
//! [`StageCascade`] answers exactly as [`StageRouter`](super::stage::StageRouter)
//! does, through the same [`FallThrough`](super::fall_through::FallThrough)
//! cascade built by [`build_stage_route`](super::stage::build_stage_route): the
//! same tool-signal scoring, the same tier holds, the same fall-open default.
//! The one difference is the fallback judge: on a turn the tool signals cannot
//! decide, a tiered decision judge selects one of three answer tiers instead
//! of two, and the turn is answered by the tier it selects.
//!
//! The two selection origins stay disjoint:
//!
//! - the tool-signal escalation paths (repeated failure, compaction, critical
//!   error) land on `capable` exactly as they do without a reasoner, so the
//!   hard paths never reach the reasoner tier;
//! - the reasoner tier is reachable only through the judge, which the
//!   deployment's instructions reserve for genuinely reasoning-heavy turns.
//!
//! A turn is answered by exactly one leaf: the cascade routes once, the
//! selected tier's model produces the final answer, and no second model
//! consults it afterward. When the judge is unavailable or answers with a
//! choice that is not a tier, the route behaves exactly like a
//! [`StageRouter`](super::stage::StageRouter) whose classifier is absent:
//! the turn falls open to the picker's default tier.

use std::sync::Arc;

use async_trait::async_trait;

pub mod eligibility;
pub mod ledger;
pub mod observe;
pub mod plan;
pub mod shadow;
mod tiers;

use super::fall_through::FallThrough;
use super::stage::StageRouterConfig;
use crate::Result;
use crate::core::algorithm::{Algorithm, Driver, RoutingOutcome};
use crate::core::state::{State, StateValue};
use observe::ObservationEmitter;
use plan::{
    MAX_TIERS, StageCascadePlan, StageCascadePolicyMode, StageCascadeShadowConfig, StageTierPlan,
};
pub use tiers::DECISION_ID_STATE_KEY;

/// Returns the routing decision identifier recorded by the stage cascade, when present.
pub fn decision_id(state: &State) -> Option<&str> {
    match state.extra.get(DECISION_ID_STATE_KEY) {
        Some(StateValue::String(id)) => Some(id.as_str()),
        _ => None,
    }
}

#[cfg(test)]
mod tests;

/// Telemetry name for the cascade this module assembles.
const STAGE_CASCADE: &str = "stage_cascade";

/// Routes coding-agent turns across efficient, capable, and reasoner tiers.
///
/// The tool-signal paths, holds, and fall-open default come from
/// `config` verbatim. Only `config.llm_fallback` differs from a plain stage
/// router: it must be a tiered decision judge whose choices cover the three
/// tiers, and it may select the reasoner category in addition to the two
/// stage tiers.
pub struct StageCascade {
    route: FallThrough,
    shadow: Option<StageCascadeShadowConfig>,
    observer: Option<Arc<ObservationEmitter>>,
}

impl StageCascade {
    /// Builds the three-tier cascade over the runtime `efficient`, `capable`,
    /// and `reasoner` models.
    ///
    /// A request whose modalities a tier declares against routes among the
    /// eligible tiers only, ahead of the tool-signal override, the capable
    /// hold, and the decision judge, so no excluded tier can answer it.
    ///
    /// Errors when the underlying stage configuration is rejected, which
    /// includes a fallback judge that is absent, retains verdicts, or is not a
    /// tiered decision judge.
    pub fn new(config: StageRouterConfig) -> Result<Self> {
        Self::build(config, ObservationEmitter::from_env())
    }

    /// Builds the cascade with an explicit observation emitter.
    pub fn with_observer(
        config: StageRouterConfig,
        observer: Option<Arc<ObservationEmitter>>,
    ) -> Result<Self> {
        Self::build(config, observer)
    }

    fn build(config: StageRouterConfig, observer: Option<Arc<ObservationEmitter>>) -> Result<Self> {
        config.policy.validate()?;
        let shadow = (config.policy.mode == StageCascadePolicyMode::Shadow)
            .then(|| config.policy.shadow.clone())
            .flatten();
        let legacy_route = config.route_plan.is_none();
        let route_plan = match config.route_plan.clone() {
            Some(plan) => plan,
            None => legacy_route_plan(&config)?,
        };
        validate_judge(&config, &route_plan, legacy_route)?;
        let config = StageRouterConfig {
            route_plan: Some(route_plan),
            ..config
        };
        Ok(Self {
            route: tiers::build_tiered_route(config, observer.clone())?,
            shadow,
            observer,
        })
    }
}

fn validate_judge(
    config: &StageRouterConfig,
    plan: &StageCascadePlan,
    required: bool,
) -> Result<()> {
    let Some(fallback) = config.llm_fallback.as_ref() else {
        if required {
            return Err(crate::LibsyError::AlgorithmError {
                message: "stage_cascade requires a tiered decision judge".into(),
            });
        }
        return Ok(());
    };
    let tiers =
        fallback
            .config
            .tiered_judge()
            .ok_or_else(|| crate::LibsyError::AlgorithmError {
                message: "stage_cascade requires a decision judge with tier choices".to_string(),
            })?;
    for tier in &plan.tiers {
        match tiers.get(&tier.id) {
            Some(category) if category == &tier.category => {}
            Some(category) => {
                return Err(crate::LibsyError::AlgorithmError {
                    message: format!(
                        "stage_cascade decision judge maps tier {} to category {}, but the plan uses {}",
                        tier.id,
                        category.as_str(),
                        tier.category.as_str()
                    ),
                });
            }
            None => {
                return Err(crate::LibsyError::AlgorithmError {
                    message: format!(
                        "stage_cascade decision judge does not cover tier {}",
                        tier.id
                    ),
                });
            }
        }
    }
    Ok(())
}

fn legacy_route_plan(config: &StageRouterConfig) -> Result<StageCascadePlan> {
    let capabilities = config.tier_capabilities;
    let tiers = vec![
        StageTierPlan {
            id: "efficient".into(),
            category: switchyard_protocol::Category::Efficient,
            rank: 0,
            description: "ordinary work on the efficient model".into(),
            supports_images: Some(capabilities.efficient_vision.unwrap_or(true)),
            supports_audio: Some(true),
            supports_video: Some(true),
            supports_files: Some(true),
            supports_tools: Some(true),
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
        StageTierPlan {
            id: "capable".into(),
            category: switchyard_protocol::Category::Capable,
            rank: 10,
            description: "difficult coding and recovery on the capable model".into(),
            supports_images: Some(capabilities.capable_vision.unwrap_or(true)),
            supports_audio: Some(true),
            supports_video: Some(true),
            supports_files: Some(true),
            supports_tools: Some(true),
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
        StageTierPlan {
            id: "reasoner".into(),
            category: switchyard_protocol::Category::Reasoner,
            rank: 20,
            description: "reasoning-heavy turns on the reasoner model".into(),
            supports_images: Some(capabilities.reasoner_vision.unwrap_or(true)),
            supports_audio: Some(true),
            supports_video: Some(true),
            supports_files: Some(true),
            supports_tools: Some(true),
            context_limit_tokens: None,
            soft_capabilities: Default::default(),
            judge_only: false,
            allow_hard_forced_judge_only: false,
        },
    ];
    debug_assert!(tiers.len() <= MAX_TIERS);
    let default_tier = config.mode.default_tier();
    StageCascadePlan::new(
        tiers,
        Some(match default_tier {
            super::util::stage::Tier::Capable => "capable",
            super::util::stage::Tier::Efficient => "efficient",
        }),
    )
}

#[async_trait]
impl Algorithm for StageCascade {
    fn name(&self) -> &str {
        STAGE_CASCADE
    }

    async fn route(
        self: Arc<Self>,
        driver: Driver,
        request: switchyard_protocol::Request,
    ) -> Result<RoutingOutcome> {
        self.route.execute(driver, request).await
    }

    fn tracks_answers(&self) -> bool {
        self.route.tracks_answers()
    }

    async fn observe_answer(
        &self,
        session_id: &str,
        answer: crate::core::algorithm::AnswerSummary,
    ) {
        self.route.observe_answer(session_id, answer).await;
    }

    fn shadow_config(&self) -> Option<&StageCascadeShadowConfig> {
        self.shadow.as_ref()
    }

    fn observation_emitter(&self) -> Option<Arc<ObservationEmitter>> {
        self.observer.clone()
    }
}
