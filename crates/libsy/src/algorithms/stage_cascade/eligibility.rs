// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-aware tier eligibility for the stage cascade.
//!
//! A cascade composes three leaves that need not accept the same inputs. When a
//! leaf declares itself unable to serve a modality the request uses — today,
//! image input — the cascade must not route to it, whatever suggested that tier:
//! the tool-signal override, a capable hold, or the decision judge. The gate
//! below runs ahead of every tier-selecting classifier and decides the turn
//! itself whenever the request carries a modality that removes a tier.
//!
//! The policy is deterministic and tier-ordered:
//!
//! * a request whose modalities every tier serves keeps the existing behavior:
//!   the gate abstains and the stage cascade answers it exactly as before;
//! * a request some tiers cannot serve routes among the tiers that can, keeping
//!   the cascade's tier order — the efficient tier answers an ordinary
//!   image turn, the reasoner tier an image turn that needs the highest tier;
//! * a hard-signal or hold escalation toward an excluded tier escalates to the
//!   highest still-eligible tier instead, so tool-result escalation on an
//!   image turn lands on the reasoner rather than text-only-capable leaves;
//! * a request no configured tier can serve fails before any model call, with
//!   the offending modality named.
//!
//! The gate needs no state of its own: eligibility is recomputed from each
//! request's decoded content, so a prior image keeps affecting later turns of
//! the same conversation because the next model receives that history too.

use async_trait::async_trait;

use crate::algorithms::util::request_facts::RequestCapabilityFacts;
use crate::core::algorithm::Driver;
use crate::core::classifier::{Classification, Classifier, Score};
use crate::core::state::State;
use crate::{LibsyError, Result};
use switchyard_protocol::{Category, ModelId, Request, Response};

/// Per-tier input capabilities the cascade routes around.
///
/// `None` leaves the tier unconstrained, which is the default for routes whose
/// tiers are chosen to fit together and the behavior a plain stage cascade
/// keeps. An explicit `false` removes the tier from requests using that input.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TierCapabilities {
    /// Whether the efficient tier accepts image input.
    pub efficient_vision: Option<bool>,
    /// Whether the capable tier accepts image input.
    pub capable_vision: Option<bool>,
    /// Whether the reasoner tier accepts image input.
    pub reasoner_vision: Option<bool>,
}

impl TierCapabilities {
    /// Whether any tier is explicitly constrained, which is what arms the gate.
    pub fn is_constrained(&self) -> bool {
        [
            self.efficient_vision,
            self.capable_vision,
            self.reasoner_vision,
        ]
        .into_iter()
        .any(|vision| vision.is_some())
    }

    /// A vision-constrained request's fallback chain, best-first.
    ///
    /// The reasoner leads only when it alone serves the request: it is reserved
    /// by the cascade's judge instructions for genuinely reasoning-heavy turns,
    /// so an ordinary image turn that the efficient tier cannot serve routes to
    /// it without ever consulting the judge. Order otherwise follows the
    /// cascade's own efficient-before-capable-before-reasoner escalation.
    fn vision_chain(&self) -> Result<Vec<Category>> {
        let (efficient, capable, reasoner) = (
            self.efficient_vision.unwrap_or(true),
            self.capable_vision.unwrap_or(true),
            self.reasoner_vision.unwrap_or(true),
        );
        if !efficient && !capable && !reasoner {
            return Err(LibsyError::AlgorithmError {
                message: "request carries image input but no tier accepts it".to_string(),
            });
        }
        if reasoner && !efficient && !capable {
            return Ok(vec![Category::Reasoner]);
        }
        let mut chain = Vec::new();
        if efficient {
            chain.push(Category::Efficient);
        }
        if capable {
            chain.push(Category::Capable);
        }
        if reasoner {
            chain.push(Category::Reasoner);
        }
        Ok(chain)
    }
}

/// Decides image-carrying turns ahead of the stage cascade's tier selection.
pub struct ModalityGate {
    capabilities: TierCapabilities,
}

impl ModalityGate {
    pub fn new(capabilities: TierCapabilities) -> Self {
        Self { capabilities }
    }
}

#[async_trait]
impl Classifier for ModalityGate {
    async fn score(
        &self,
        state: &mut State,
        request: &mut Request,
        driver: &Driver,
    ) -> Result<(Classification, Option<Response>)> {
        if !RequestCapabilityFacts::of(&request.llm_request).has_images {
            // Every configured tier serves text: the existing cascade owns the
            // turn, unchanged.
            return Ok((Classification::Ambiguous(Vec::new()), None));
        }
        let chain = self.capabilities.vision_chain()?;
        let fallbacks = chain
            .iter()
            .flat_map(|category| driver.models_for(category).to_vec())
            .collect::<Vec<ModelId>>();
        if fallbacks.is_empty() {
            return Err(LibsyError::AlgorithmError {
                message: "request carries image input but no eligible tier has a model".to_string(),
            });
        }
        // A hard-signal escalation that would have claimed the capable tier —
        // repeated failure, a hard-or-critical error, or compaction — escalates
        // to the highest eligible tier instead: an image turn must not lose the
        // escalation to an ordinary-tier default, and the excluded capable
        // target must not answer it.
        let index = if chain.first() == Some(&Category::Efficient) && escalated_off_efficient(state)
        {
            chain.len() - 1
        } else {
            0
        };
        driver.set_evidence(serde_json::json!({
            "source": "modality_eligibility",
            "removed_tiers": removed_tiers(&self.capabilities),
        }));
        let target = fallbacks[index].clone();
        Ok((
            Classification::Scores(vec![Score {
                target,
                confidence: 1.0,
                category: Some(chain[index].clone()),
            }]),
            None,
        ))
    }
}

// The signal state a stage scorer would have escalated on: a hard or critical
// error severity, a repeated failure, or compaction. Reads the same facts the
// StageClassifier does, without re-scoring them.
fn escalated_off_efficient(state: &State) -> bool {
    state.tool_signals.as_ref().is_some_and(|signals| {
        signals.severity >= 0.7 || signals.repeated_failure || signals.compacted
    })
}

fn removed_tiers(capabilities: &TierCapabilities) -> Vec<&'static str> {
    [
        (capabilities.efficient_vision, "efficient"),
        (capabilities.capable_vision, "capable"),
        (capabilities.reasoner_vision, "reasoner"),
    ]
    .into_iter()
    .filter_map(|(vision, tier)| (vision == Some(false)).then_some(tier))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps(
        efficient: Option<bool>,
        capable: Option<bool>,
        reasoner: Option<bool>,
    ) -> TierCapabilities {
        TierCapabilities {
            efficient_vision: efficient,
            capable_vision: capable,
            reasoner_vision: reasoner,
        }
    }

    #[test]
    fn a_text_request_is_everyone_s_request() {
        // No tier is constrained away, so the chain keeps the full tier order.
        let chain = caps(None, None, None)
            .vision_chain()
            .expect("unconstrained");
        assert_eq!(
            chain,
            vec![Category::Efficient, Category::Capable, Category::Reasoner]
        );
    }

    #[test]
    fn excluding_the_capable_tier_keeps_the_cascade_order() {
        let chain = caps(Some(true), Some(false), Some(true))
            .vision_chain()
            .expect("two tiers remain");
        assert_eq!(chain, vec![Category::Efficient, Category::Reasoner]);
    }

    #[test]
    fn a_reasoner_only_route_leads_with_the_reasoner() {
        let chain = caps(Some(false), Some(false), Some(true))
            .vision_chain()
            .expect("reasoner serves it");
        assert_eq!(chain, vec![Category::Reasoner]);
    }

    #[test]
    fn no_eligible_tier_is_a_configuration_error() {
        let error = caps(Some(false), Some(false), Some(false))
            .vision_chain()
            .expect_err("nobody serves it");
        assert!(error.to_string().contains("no tier accepts"));
    }

    #[test]
    fn unconstrained_tiers_default_to_eligible() {
        let chain = caps(Some(true), None, None).vision_chain().expect("valid");
        assert_eq!(
            chain,
            vec![Category::Efficient, Category::Capable, Category::Reasoner]
        );
    }
}
