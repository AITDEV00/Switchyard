// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Decision providers preserve optional bounded citations and accept older answers without them.

use std::time::Duration;

use serde_json::json;
use switchyard_llm_client::{LlmClientError, OpenAiDecisionClient, SystemOneClient};
use switchyard_protocol::{
    DecisionCitation, DecisionRequest, MAX_DECISION_CITATION_CODE_BYTES, MAX_DECISION_CITATIONS,
    RoutedDecisionClient,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn decision_request() -> DecisionRequest {
    serde_json::from_value(json!({
        "model": "judge",
        "input": "hello",
        "questions": {
            "route": {
                "instructions": "Choose",
                "kind": {
                    "type": "choice",
                    "data": {
                        "options": [
                            {"id": "capable", "description": "A"},
                            {"id": "efficient", "description": "B"}
                        ]
                    }
                }
            }
        }
    }))
    .expect("decision request parses")
}

fn sample_citations() -> Vec<DecisionCitation> {
    vec![
        DecisionCitation::Message {
            index: 2,
            block: Some(1),
            reason_code: Some("tool_output".into()),
        },
        DecisionCitation::Evidence {
            id: "call_0".into(),
            reason_code: None,
        },
    ]
}

#[tokio::test]
async fn openai_decisions_parses_optional_citations() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let client = OpenAiDecisionClient::new(
        server.uri().parse()?,
        "test-key".into(),
        Duration::from_secs(2),
    )?;
    for expected in [None, Some(sample_citations())] {
        server.reset().await;
        let mut answer = json!({
            "type": "choice",
            "name": "route",
            "choice": "capable",
            "confidence": 0.9,
            "probabilities": [
                {"value": "capable", "probability": 0.9},
                {"value": "efficient", "probability": 0.1}
            ]
        });
        if let Some(expected) = &expected {
            answer["citations"] = serde_json::to_value(expected)?;
        }
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "judge",
                "answers": [answer],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0}
                }
            })))
            .expect(1)
            .mount(&server)
            .await;
        let response = client.call(decision_request()).await?;
        assert_eq!(response.answers["route"].citations, expected);
        server.verify().await;
    }
    Ok(())
}

#[tokio::test]
async fn openai_decisions_rejects_malformed_citations() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let client = OpenAiDecisionClient::new(
        server.uri().parse()?,
        "test-key".into(),
        Duration::from_secs(2),
    )?;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge",
            "answers": [{
                "type": "choice",
                "name": "route",
                "choice": "capable",
                "probabilities": [
                    {"value": "capable", "probability": 0.9},
                    {"value": "efficient", "probability": 0.1}
                ],
                "citations": [{"type": "unknown"}]
            }],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0}
            }
        })))
        .expect(1)
        .mount(&server)
        .await;
    assert!(matches!(
        client.call(decision_request()).await,
        Err(LlmClientError::InvalidResponse { .. })
    ));
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn system_one_parses_optional_citations() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let client = SystemOneClient::new(
        format!("{}/v1/systemone", server.uri()).parse()?,
        "test-key".into(),
        Duration::from_secs(2),
    )?;
    for expected in [None, Some(sample_citations())] {
        server.reset().await;
        let mut answer = json!({
            "type": "choice",
            "choice": "capable",
            "confidence": 0.9,
            "probabilities": {"capable": 0.9, "efficient": 0.1}
        });
        if let Some(expected) = &expected {
            answer["citations"] = serde_json::to_value(expected)?;
        }
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-1.0",
                "answers": {"route": answer},
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&server)
            .await;
        let response = client.call(decision_request()).await?;
        assert_eq!(response.answers["route"].citations, expected);
        server.verify().await;
    }
    Ok(())
}

#[tokio::test]
async fn system_one_rejects_malformed_citations() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let client = SystemOneClient::new(
        format!("{}/v1/systemone", server.uri()).parse()?,
        "test-key".into(),
        Duration::from_secs(2),
    )?;
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-1.0",
            "answers": {"route": {
                "type": "choice",
                "choice": "capable",
                "probabilities": {"capable": 0.9, "efficient": 0.1},
                "citations": [{"type": "message", "index": 1, "unexpected": true}]
            }},
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .expect(1)
        .mount(&server)
        .await;
    assert!(matches!(
        client.call(decision_request()).await,
        Err(LlmClientError::InvalidResponse { .. })
    ));
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn openai_decisions_rejects_citations_over_the_protocol_bounds()
-> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let client = OpenAiDecisionClient::new(
        server.uri().parse()?,
        "test-key".into(),
        Duration::from_secs(2),
    )?;
    let citations: Vec<_> = (0..=MAX_DECISION_CITATIONS)
        .map(|index| json!({"type": "message", "index": index}))
        .collect();
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "judge",
            "answers": [{
                "type": "choice",
                "name": "route",
                "choice": "capable",
                "probabilities": [
                    {"value": "capable", "probability": 0.9},
                    {"value": "efficient", "probability": 0.1}
                ],
                "citations": citations
            }],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0}
            }
        })))
        .expect(1)
        .mount(&server)
        .await;
    assert!(matches!(
        client.call(decision_request()).await,
        Err(LlmClientError::ResponseTranslation(_))
    ));
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn system_one_rejects_oversized_citation_fields() -> Result<(), Box<dyn std::error::Error>> {
    let server = MockServer::start().await;
    let client = SystemOneClient::new(
        format!("{}/v1/systemone", server.uri()).parse()?,
        "test-key".into(),
        Duration::from_secs(2),
    )?;
    let oversized_reason = "x".repeat(MAX_DECISION_CITATION_CODE_BYTES + 1);
    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-1.0",
            "answers": {"route": {
                "type": "choice",
                "choice": "capable",
                "probabilities": {"capable": 0.9, "efficient": 0.1},
                "citations": [{
                    "type": "message",
                    "index": 0,
                    "reason_code": oversized_reason
                }]
            }},
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .expect(1)
        .mount(&server)
        .await;
    assert!(matches!(
        client.call(decision_request()).await,
        Err(LlmClientError::ResponseTranslation(_))
    ));
    server.verify().await;
    Ok(())
}
