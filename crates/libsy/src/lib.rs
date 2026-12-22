// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![warn(missing_docs)]
#![doc = include_str!("../README.md")]

mod core;
pub use core::algorithm::{
    Algorithm, AnswerSummary, Call, CallDecision, CallModel, Driver, RoutingOutcome, RuntimeModels,
    Step, StepStream, drive,
};
pub use core::classifier::{Classification, Classifier, Score};
pub use core::outcome_metadata::{JudgeDecision, OutcomeMetadata};
pub use core::processor::{Event, Processor};
pub use core::state::{State, StateValue};

mod error;
pub use error::{DriverError, LibsyError, Result};

mod algorithms;
pub use algorithms::advisor_gate::{AdvisorGate, AdvisorGateConfig, GateTrigger};
pub use algorithms::composite::{CompositeJudgeConfig, CompositeRouter};
pub use algorithms::fall_through::session_key as fall_through_session_key;
pub use algorithms::infra::InfraPolicy;
pub use algorithms::llm_class::{
    CapabilityJudgeConfig, CustomClassifierConfig, CustomClassifierPolicy, DEFAULT_UNMATCHED_STEPS,
    DecisionChoice, DecisionJudgeConfig, DirectClassifierConfig, LlmCapabilityConfig,
    LlmClassifierConfig, LlmTaskClassifier, TaskClassifierConfig,
};
pub use algorithms::noop::Noop;
pub use algorithms::passthrough::Passthrough;
pub use algorithms::rand::{Random, RandomClassifier};
pub use algorithms::stage::{LlmFallback, StageRouter, StageRouterConfig};
pub use algorithms::stage_cascade::eligibility::TierCapabilities;
pub use algorithms::stage_cascade::observe::ObservationEmitter;
pub use algorithms::stage_cascade::plan::{
    StageCascadePlan, StageCascadePolicyConfig, StageCascadePolicyMode, StageCascadeShadowConfig,
    StageTierPlan,
};
pub use algorithms::stage_cascade::shadow::{
    SHADOW_PROPOSAL_STATE_KEY, ShadowOutcome, ShadowOutcomeClass, ShadowProposal,
    is_shadow_credential_header, shadow_proposal,
};
pub use algorithms::stage_cascade::{StageCascade, decision_id as stage_cascade_decision_id};
pub use algorithms::stage_review::{StageReview, StageReviewConfig};
pub use algorithms::subagent::{SubagentRouter, SubagentRouterConfig};
pub use algorithms::util::affinity::{AffinityRouter, ClassifyTrigger};
pub use algorithms::util::classifier_contract::{
    ClassifierContractConfig, ClassifierResponseFormat,
};
pub use algorithms::util::escalation::{DeescalationConfig, EscalationJudgeConfig};
pub use algorithms::util::prompts::prepend_system_prompt;
pub use algorithms::util::subagent::{SubagentGate, SubagentOverride};
pub use algorithms::util::tool_signals::{DEFAULT_RECENT_WINDOW, ToolSemantics, ToolSignals};
pub use algorithms::vgr::{
    ACTIVE_APPROVAL, BreakerConfig, KillSwitch, ServingMode, Targets as VgrTargets, Vgr, VgrConfig,
};

// Stage-router scoring and tier selection — the shared signal-driven routing
// core (scorer, picker, and the `StageClassifier`).
pub use algorithms::util::stage::{
    CodingAgentDimensions, DecisionSource, HandoffNoteConfig, PickOutcome, PickerMode, ScoreResult,
    StageClassifier, Tier, clear_fall_open, dimensions_from_signal, pick_tier, score_signal,
    set_fall_open,
};

mod observability;
