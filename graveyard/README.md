# Graveyard

This directory holds Switchyard code that is no longer part of the `adeo/auto` router.

The files were moved out of the build on 2026-12-23. They are kept for reference and git history, and they are not part of any Cargo workspace, route type, or public libsy export.

## Moved from `crates/libsy/src/algorithms`

- `advisor_gate.rs`, `advisor_gate/`
- `composite.rs`
- `stage_review.rs`, `stage_review/`
- `vgr.rs`, `vgr/`
- `subagent.rs`, `subagent_affinity_tests.rs`
- `util/subagent.rs`
- `infra.rs`

## Moved from `crates`

- `crates/prefill-router/`
- `crates/switchyard-runner/tests/composite_profiles.rs`

## Moved prompts and server projections

- `crates/libsy/src/prompts/advisor-gate/`
- `crates/libsy/src/prompts/stage-review/`
- `crates/libsy/src/prompts/vgr/`
- `crates/switchyard-server/src/stats/algorithms/advisor_gate.rs`

## Kept

- `stage_cascade` and `stage_cascade_tiers` with their route plan, eligibility, capacity, ledger, observation, and shadow modules.
- Shared helpers used by the cascade: `stage.rs`, `util/stage.rs`, `util/tool_signals.rs`, `util/semantic_actions.rs`, `util/request_facts.rs`, `util/capacity.rs`, `util/llm_judge.rs`, and `util/classifier_contract.rs`.
- The decision judge path in `llm_class` and `llm_class/decision.rs`, including the `SystemOne` and OpenAI Decisions clients.
- `stage_router` and the small utilities `noop`, `passthrough`, and `random`, which remain used by tests and examples.
- `crates/switchyard-node`, which the TypeScript binding uses for `AlgorithmFactory`; its composite-only `NativeComposite` API was removed.

## Moved docs, examples, and bindings

- `graveyard/docs/routing_algorithms/{advisor_gate,composite,prefill,subagent,vgr}_routing.md`
- `graveyard/docs/recipes/single_provider_coding_agents.md`
- `graveyard/docs/examples/vgr-local-servers.toml`
- `graveyard/docs/scripts/config/composite.toml`
- `graveyard/examples/run_codex.sh`
- `graveyard/examples/claude/`
- `graveyard/examples/dynamo-preproc/`
- `graveyard/examples/pi/`
- `graveyard/experimental/switchyard-desktop/`
- `graveyard/bindings/typescript/test/composite.test.mjs`
- `graveyard/benchmark/routing-profiles/deepswe-v11-composite-astra-luna.toml`
- `graveyard/benchmark/routing-profiles/deepswe-v11-advisor-gate-luna-sol.toml`
