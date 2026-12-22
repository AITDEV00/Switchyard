// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-neutral decision questions and answers, separate from LLM messages.
//!
//! Enums use snake-case `type` tags and a `data` payload in serialized form.
//! Fields are public; providers and callers are responsible for valid values.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{ModelId, Usage};

/// Answer probability on a `[0, 1]` scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Probability(pub f64);

/// Position in the request's rubric, including fractional positions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ScoreValue(pub f64);

/// Provider confidence; its scale and meaning are provider-specific.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProviderConfidence(pub f64);

/// Shared input evaluated against independent, named questions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    /// Optional until a target is selected.
    pub model: Option<ModelId>,
    /// Conversation, application state, or other material to evaluate.
    /// Sent as `state` (System One) or `input` (OpenAI Decisions).
    pub input: Value,
    /// Independent questions keyed by their IDs.
    pub questions: BTreeMap<String, DecisionQuestion>,
}

/// Instructions and the expected answer shape for one question.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionQuestion {
    /// Structured or textual instructions shared with the provider.
    pub instructions: Value,
    /// Expected answer shape.
    pub kind: DecisionKind,
}

/// The answer shape and any options or ordered rubric levels.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum DecisionKind {
    /// A Boolean judgment or probability of true.
    Boolean {
        /// Meaning of a true answer, when needed.
        true_description: Option<Value>,
        /// Meaning of a false answer, when needed.
        false_description: Option<Value>,
    },
    /// Select one of the declared options.
    Choice {
        /// Nonempty options with unique IDs, preserving caller order.
        options: Vec<ChoiceOption>,
    },
    /// A position on an ordered rubric, not an arbitrary numeric measurement.
    Score {
        /// At least two levels, ordered low to high and indexed from zero.
        levels: Vec<Value>,
    },
}

/// An identified choice with an optional structured description.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChoiceOption {
    /// Stable identifier used by choice answers and distributions.
    /// System One uses it as the `criteria` key; OpenAI Decisions uses `value`.
    pub id: String,
    /// Meaning of this option, when its ID alone is insufficient.
    /// System One uses it as the `criteria` value; OpenAI Decisions uses `description`.
    pub description: Option<Value>,
}

/// Answers keyed by the matching request's question IDs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionResponse {
    /// Provider-reported response identifier.
    pub id: Option<String>,
    /// Provider-reported model identifier.
    pub model: Option<ModelId>,
    /// Typed answers corresponding to the request's questions.
    pub answers: BTreeMap<String, DecisionAnswer>,
    /// Available token counts; absent counts remain unknown.
    #[serde(default)]
    pub usage: Usage,
}

/// Maximum number of citations a decision answer may carry.
pub const MAX_DECISION_CITATIONS: usize = 8;

/// Maximum bytes in a citation reason code.
pub const MAX_DECISION_CITATION_CODE_BYTES: usize = 64;

/// Maximum bytes in a citation evidence identifier.
pub const MAX_DECISION_CITATION_ID_BYTES: usize = 128;

/// Checks the count and per-field bounds of citations at a protocol boundary.
///
/// Provider adapters call this on decoded answers before returning them, so an
/// oversized citation list or field cannot enter the protocol layer only to be
/// rejected later by an algorithm.
pub fn validate_citations_bounds(
    citations: Option<&[DecisionCitation]>,
) -> Result<(), &'static str> {
    let Some(citations) = citations else {
        return Ok(());
    };
    if citations.len() > MAX_DECISION_CITATIONS {
        return Err("decision answer carries too many citations");
    }
    for citation in citations {
        match citation {
            DecisionCitation::Message { reason_code, .. }
            | DecisionCitation::Evidence { reason_code, .. } => {
                if let Some(reason_code) = reason_code
                    && (reason_code.is_empty()
                        || reason_code.len() > MAX_DECISION_CITATION_CODE_BYTES)
                {
                    return Err("decision citation reason code exceeds bounds");
                }
            }
        }
        if let DecisionCitation::Evidence { id, .. } = citation
            && (id.is_empty() || id.len() > MAX_DECISION_CITATION_ID_BYTES)
        {
            return Err("decision citation evidence id exceeds bounds");
        }
    }
    Ok(())
}

/// A bounded reference to one supplied context item backing an answer.
///
/// Citations name positions or identifiers in the request's input rather than
/// copying its content, so they stay bounded and privacy-safe.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum DecisionCitation {
    /// A supplied input item, optionally narrowed to one content block.
    Message {
        /// Zero-based index into the supplied input items.
        index: u32,
        /// Zero-based content block index within the item, when narrowed.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block: Option<u32>,
        /// Optional bounded reason code for citing this item.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason_code: Option<String>,
    },
    /// A supplied tool call or result, named by its tool-call ID.
    Evidence {
        /// Tool-call ID present in the supplied context.
        id: String,
        /// Optional bounded reason code for citing this evidence.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason_code: Option<String>,
    },
}

/// An answer and separate, optional provider confidence or cited evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecisionAnswer {
    /// The estimate for the matching question.
    pub value: DecisionValue,
    /// Provider-specific confidence, distinct from answer probabilities.
    pub provider_confidence: Option<ProviderConfidence>,
    /// Optional bounded references to supplied context backing the answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub citations: Option<Vec<DecisionCitation>>,
}

/// A typed estimate; missing distributions remain unknown.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum DecisionValue {
    /// A Boolean judgment or probability, without an implicit threshold.
    Boolean(BooleanEstimate),
    /// One selected option with an optional complete distribution.
    Choice {
        /// Must name an option in the matching question.
        selected: String,
        /// Maps every declared option ID to its probability when available.
        probabilities: Option<BTreeMap<String, Probability>>,
    },
    /// A fractional position in the matching request's rubric.
    Score {
        /// Must lie in `0..=N-1` for the request's N levels.
        value: ScoreValue,
        /// Follows the request's level order. Retain that request to interpret it.
        probabilities: Option<Vec<Probability>>,
    },
}

/// Preserves Boolean-only answers without inventing probability or certainty.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "data", rename_all = "snake_case")]
pub enum BooleanEstimate {
    /// A Boolean judgment with no probability supplied.
    Value(bool),
    /// Probability of true; algorithms choose their own thresholds.
    ProbabilityTrue(Probability),
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn answers_without_citations_parse_and_serialize_compatibly() {
        let answer: DecisionAnswer = serde_json::from_value(json!({
            "value": {
                "type": "choice",
                "data": {
                    "selected": "capable",
                    "probabilities": {"capable": 0.9, "efficient": 0.1}
                }
            },
            "provider_confidence": 0.8
        }))
        .expect("an answer without citations must parse");
        assert_eq!(answer.citations, None);
        let encoded = serde_json::to_value(&answer).expect("answer serializes");
        assert!(encoded.get("citations").is_none());
    }

    #[test]
    fn citations_round_trip_and_reject_malformed_shapes() {
        let citations = vec![
            DecisionCitation::Message {
                index: 1,
                block: Some(0),
                reason_code: Some("task_goal".into()),
            },
            DecisionCitation::Evidence {
                id: "call_0".into(),
                reason_code: None,
            },
        ];
        let encoded = serde_json::to_value(&citations).expect("citations serialize");
        assert_eq!(
            serde_json::from_value::<Vec<DecisionCitation>>(encoded).expect("citations parse"),
            citations
        );

        for invalid in [
            json!([{"type": "message", "index": 0, "unexpected": true}]),
            json!([{"type": "message"}]),
            json!([{"type": "unknown", "id": "call_0"}]),
            json!([{"type": "evidence", "id": "call_0", "extra": 1}]),
        ] {
            assert!(
                serde_json::from_value::<Vec<DecisionCitation>>(invalid).is_err(),
                "malformed citation shape must be rejected"
            );
        }
    }
}
