// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stage routing with a conditional deep-review gate on the efficient tier.
//!
//! The cascade answers exactly as [`StageRouter`](super::stage::StageRouter)
//! does: the same tool-signal scoring, the same optional capability or
//! decision judge, the same tier holds, through the same
//! [`FallThrough`](super::fall_through::FallThrough) composition. The gate
//! wraps that route and touches one narrow case: a **terminal** turn (no
//! tool calls) that Stage routed to the **efficient** tier. That turn is
//! generated, fully buffered, and shown to the reviewer together with a
//! bounded transcript; a strictly parsed verdict then decides:
//!
//! - `APPROVE` — the buffered candidate is replayed to the client unchanged,
//!   stream events and all, so an approved turn is indistinguishable from
//!   one the gate never saw.
//! - `NEEDS_DEEPER_REASONING` — one bounded reviewer synthesis replaces the
//!   candidate. There is no second review of the revision; the revised turn
//!   is answered regardless, so the reviewer cannot loop on itself.
//!
//! Every other case passes the Stage outcome through untouched: capable-tier
//! turns (already the expensive path), tool-call turns (their obligations
//! have not executed; a revision would have to fabricate or drop tool
//! calls), turns with no session identity (a review budget needs a scope),
//! and turns after the session's review budget is spent.
//!
//! Failure posture mirrors the advisor gate: reviewer errors and unparseable
//! verdicts refund the budget and answer with the original candidate when
//! `fail_open` is set, or surface as an algorithm error otherwise. The
//! per-scope failure cap bounds a down reviewer. A spent budget turns the
//! gate into a passthrough with zero reviewer calls.

use std::sync::Arc;

use async_trait::async_trait;
use regex::Regex;
use switchyard_protocol::{
    Category, ContentBlock, InstructionBlock, LlmRequest, Message, ModelId, OutputParams, Request,
    Response, Role, SamplingParams,
};

use super::advisor_gate::budget::{ReviewBudget, ScopeKey, budget_scope};
use super::advisor_gate::transcript::{Verdict, parse_verdict, review_transcript};
use super::advisor_gate::turn::{has_tool_use, visible_text};
use super::fall_through::FallThrough;
use super::stage::{StageRouterConfig, build_stage_route};
use super::util::buffered_response::{BufferedResponse, buffer_response};
use super::util::robustness::safe_error_summary;

#[cfg(test)]
mod tests;

use crate::core::algorithm::{Algorithm, Driver, RoutingOutcome};
use crate::{LibsyError, Result};

/// The reviewer contract sent as the consult's system prompt. The two
/// verdict tokens are the whole protocol; any other leading text is a parse
/// failure and falls open to the candidate.
pub const REVIEWER_SYSTEM_PROMPT: &str =
    include_str!("../prompts/stage-review/reviewer-system-prompt.md");

/// Anchored verdict parse, mirroring the advisor gate's: optional wrapper
/// characters and an optional "(final) verdict:" label, then one of the two
/// verdict tokens as the first real word. Anchoring matters — an unanchored
/// scan turns "I cannot approve this; NEEDS_DEEPER_REASONING because ..." into
/// APPROVE.
pub const VERDICT_PATTERN: &str = concat!(
    r#"(?i)^[\s*_#>"'(\[`]*(?:(?:final\s+)?verdict\s*:\s*[\s*_#>"'(\[`]*)?"#,
    r#"(APPROVE|NEEDS_DEEPER_REASONING)\b"#
);

/// Gate knobs. Defaults keep the reviewer cheap and the gate narrow.
#[derive(Clone, Debug)]
pub struct StageReviewConfig {
    /// The Stage cascade's own settings, used verbatim.
    pub stage: StageRouterConfig,
    /// System prompt for the reviewer consult; states the verdict contract.
    pub reviewer_system_prompt: String,
    /// Reviews allowed per session scope; a spent budget is a pure passthrough.
    pub max_reviews: u32,
    /// Cap on the reviewer's synthesis output tokens per consult.
    pub review_max_tokens: u64,
    /// Sampling temperature for the consult; `None` omits the field.
    pub review_temperature: Option<f64>,
    /// Character budget on the serialized transcript sent to the reviewer.
    pub transcript_max_chars: usize,
    /// Reviewer failures tolerated per scope before the gate stops consulting.
    pub fail_open: bool,
}

impl StageReviewConfig {
    /// Defaults over the given Stage settings: one review per session, a
    /// bounded synthesis, a large-but-bounded transcript.
    pub fn over(stage: StageRouterConfig) -> Self {
        Self {
            stage,
            reviewer_system_prompt: REVIEWER_SYSTEM_PROMPT.to_string(),
            max_reviews: 1,
            review_max_tokens: 8192,
            review_temperature: None,
            transcript_max_chars: 200_000,
            fail_open: true,
        }
    }
}

/// Stage cascade with a conditional reviewer on efficient terminal turns.
pub struct StageReview {
    route: FallThrough,
    config: StageReviewConfig,
    budget: ReviewBudget,
    verdict_re: Regex,
}

impl StageReview {
    /// Builds the gate over the given Stage cascade. Errors when the Stage
    /// configuration itself is rejected.
    pub fn new(config: StageReviewConfig) -> Result<Self> {
        let route = build_stage_route(config.stage.clone(), false)?;
        let verdict_re =
            Regex::new(VERDICT_PATTERN).map_err(|error| LibsyError::AlgorithmError {
                message: format!("stage_review: invalid verdict pattern: {error}"),
            })?;
        Ok(Self {
            route,
            budget: ReviewBudget::new(config.max_reviews),
            config,
            verdict_re,
        })
    }

    /// Whether the Stage outcome is review-eligible.
    ///
    /// Eligibility is narrow on purpose: the efficient tier's selected model,
    /// a terminal turn (a tool-call turn carries obligations that have not
    /// executed; revising it would fabricate or drop calls), and a session
    /// identity to scope the review budget. Capable-tier turns and spent
    /// budgets short-circuit before any reviewer token is spent.
    fn eligible(&self, driver: &Driver, outcome: &RoutingOutcome) -> bool {
        if outcome.response.is_some() {
            // Stage answered during routing; there is no model call whose
            // output the client would receive, so there is no candidate.
            return false;
        }
        let Ok(selected) = outcome.selected_model_id() else {
            return false;
        };
        if !driver.models_for(&Category::Efficient).contains(selected) {
            return false;
        }
        outcome
            .request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.session_id.as_deref())
            .is_some_and(|session| !session.is_empty())
    }

    /// Serves the Stage candidate, fully buffered, then gates it.
    async fn gate(
        &self,
        driver: &Driver,
        outcome: RoutingOutcome,
        scope: &ScopeKey,
    ) -> Result<RoutingOutcome> {
        let selected = outcome.selected_model_id()?.clone();
        let request = outcome.request;
        let response = driver
            .call_model(request.clone(), outcome.selected_model_ids.clone())
            .await?;
        let turn = buffer_response(selected.as_str(), response).await?;
        if has_tool_use(&turn.agg) {
            // The model asked for tools after all: the turn carries
            // obligations that have not executed. Replay it untouched.
            return Ok(RoutingOutcome::answered(
                selected,
                request,
                turn.into_response(),
            ));
        }
        if !self.budget.try_reserve(scope) {
            return Ok(RoutingOutcome::answered(
                selected,
                request,
                turn.into_response(),
            ));
        }
        let verdict = self.consult(driver, &request, &turn).await;
        match verdict {
            Ok(ConsultOutcome::Approve) => {
                tracing::info!(
                    target: "libsy",
                    "stage_review: APPROVE; candidate released unchanged"
                );
                Ok(RoutingOutcome::answered(
                    selected,
                    request,
                    turn.into_response(),
                ))
            }
            Ok(ConsultOutcome::Replace { revision }) => {
                tracing::info!(
                    target: "libsy",
                    "stage_review: deeper reasoning requested; one bounded revision"
                );
                let reviewer = driver.first_model_for(&Category::Judge)?.clone();
                let response = self
                    .revision_response(driver, &request, revision, reviewer.clone())
                    .await;
                match response {
                    Ok(response) => Ok(RoutingOutcome::answered(reviewer, request, response)),
                    Err(error) => self.fail(scope, error, selected, request, turn),
                }
            }
            Ok(ConsultOutcome::Failed { reason }) => {
                self.budget.refund_failure(scope);
                tracing::warn!(
                    target: "libsy",
                    reason,
                    "stage_review: consult failed; releasing the candidate"
                );
                Ok(RoutingOutcome::answered(
                    selected,
                    request,
                    turn.into_response(),
                ))
            }
            Err(error) => self.fail(scope, error, selected, request, turn),
        }
    }

    /// Fail-open releases the buffered candidate and refunds the review;
    /// fail-closed surfaces the error after the same refund.
    fn fail(
        &self,
        scope: &ScopeKey,
        error: LibsyError,
        selected: ModelId,
        request: Request,
        turn: BufferedResponse,
    ) -> Result<RoutingOutcome> {
        self.budget.refund_failure(scope);
        if self.config.fail_open {
            let summary = safe_error_summary(&error);
            tracing::warn!(
                target: "libsy",
                error = %summary,
                "stage_review: reviewer unavailable; releasing the candidate (fail open)"
            );
            return Ok(RoutingOutcome::answered(
                selected,
                request,
                turn.into_response(),
            ));
        }
        Err(error)
    }

    /// Consults the reviewer over the bounded transcript plus the candidate.
    /// `Ok(Failed)` covers unparseable replies; transport errors return `Err`.
    async fn consult(
        &self,
        driver: &Driver,
        base: &Request,
        turn: &BufferedResponse,
    ) -> Result<ConsultOutcome> {
        let candidate = visible_text(&turn.agg).unwrap_or_default();
        let transcript_messages: Vec<Message> = base
            .llm_request
            .instructions
            .iter()
            .map(|block| Message::new(block.role, block.content.clone()))
            .chain(base.llm_request.messages.iter().cloned())
            .collect();
        let transcript = review_transcript(
            &transcript_messages,
            Some(&candidate),
            self.config.transcript_max_chars,
        );
        let consult_request = Request {
            llm_request: LlmRequest {
                model: base.llm_request.model.clone(),
                instructions: vec![InstructionBlock {
                    role: Role::System,
                    content: vec![ContentBlock::Text {
                        text: self.config.reviewer_system_prompt.clone(),
                    }],
                }],
                messages: vec![Message::text(Role::User, transcript)],
                sampling: SamplingParams {
                    temperature: self.config.review_temperature,
                    ..SamplingParams::default()
                },
                output: OutputParams {
                    max_output_tokens: Some(self.config.review_max_tokens),
                    ..OutputParams::default()
                },
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: base.metadata.clone(),
        };
        let reviewer = driver.first_model_for(&Category::Judge)?.clone();
        // The consult must survive its own transport errors: with recovery
        // left off, a reviewer 4xx/5xx aborts the whole run from the host's
        // serve loop, which answers the client with the reviewer's error and
        // skips the refund and fail-open release below. The advisor gate
        // consults the same way (`call_model_with_error_recovery(.., true)`).
        let reply = driver
            .call_model_with_error_recovery(consult_request, vec![reviewer.clone()], true)
            .await?;
        let agg = reply
            .llm_response
            .into_agg()
            .await
            .map_err(|source| LibsyError::client_call(reviewer.to_string(), source))?;
        let reply_text = visible_text(&agg).unwrap_or_default().trim().to_string();
        match parse_verdict(&self.verdict_re, &reply_text) {
            Some(Verdict::Approve) => Ok(ConsultOutcome::Approve),
            // The advisor's parser names the second arm REDO; here that arm
            // carries the requested deeper synthesis, so the revision is the
            // remainder of the reply after the verdict token.
            Some(Verdict::Redo { plan }) => Ok(ConsultOutcome::Replace { revision: plan }),
            None => Ok(ConsultOutcome::Failed {
                reason: "parse_error",
            }),
        }
    }

    /// One bounded reviewer synthesis replacing the candidate. The consult
    /// budget is not re-charged: the revision is the single follow-up call
    /// the verdict paid for.
    async fn revision_response(
        &self,
        driver: &Driver,
        base: &Request,
        revision: String,
        reviewer: ModelId,
    ) -> Result<Response> {
        let request = Request {
            llm_request: LlmRequest {
                model: base.llm_request.model.clone(),
                instructions: vec![InstructionBlock {
                    role: Role::System,
                    content: vec![ContentBlock::Text { text: revision }],
                }],
                messages: Vec::new(),
                output: OutputParams {
                    max_output_tokens: Some(self.config.review_max_tokens),
                    ..OutputParams::default()
                },
                ..LlmRequest::default()
            },
            raw_request: None,
            metadata: base.metadata.clone(),
        };
        driver.call_model(request, vec![reviewer]).await
    }
}

/// Outcome of one consult; `Failed` covers fail-open errors and unparseable
/// replies, mirroring the advisor gate.
enum ConsultOutcome {
    Approve,
    Replace { revision: String },
    Failed { reason: &'static str },
}

#[async_trait]
impl Algorithm for StageReview {
    fn name(&self) -> &str {
        "stage_review"
    }

    async fn route(self: Arc<Self>, driver: Driver, request: Request) -> Result<RoutingOutcome> {
        let scope = budget_scope(&request);
        let session_final = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.session_final)
            == Some(true);
        let result = self.route_inner(&driver, request, &scope).await;
        if session_final {
            self.budget.evict_scope(&scope);
        }
        result
    }
}

impl StageReview {
    async fn route_inner(
        &self,
        driver: &Driver,
        request: Request,
        scope: &ScopeKey,
    ) -> Result<RoutingOutcome> {
        let outcome = self.route.execute(driver.clone(), request).await?;
        if !self.eligible(driver, &outcome) || self.budget.check_exhausted(scope) {
            return Ok(outcome);
        }
        self.gate(driver, outcome, scope).await
    }
}
