# Cache-aware routing for Stage: scope

When either model can handle a turn, reusing a cached prompt prefix may make it cheaper to stay on the current model. A provider reports cache use after a call; it does not say what the next call would cost on a different model.

| Piece | What we need to establish |
| --- | --- |
| Usage | Which input tokens did the provider report as cached, out of how many total input tokens? A reported zero differs from a missing count. |
| Session history | Which model actually served each earlier call in this session, including after a fallback? Which observations are available before the next routing decision? |
| Input cost | What would the next input cost on each eligible model? Keep that estimate distinct from a charge reported after a call. |
| Stage decision | When both models can handle the turn, can the cost difference justify staying? With cache-aware routing off or the needed evidence missing, keep Stage's usual choice. |
| Evaluation | Run the same tasks with and without cache-aware routing, keeping models and other settings fixed. Compare where Stage switched, whole-session cost, and task success. |

The [Stage routing guide](../routing_algorithms/stage_router_routing.md) describes the existing decision rules. The [cost library](../../crates/switchyard-costs/src/lib.rs) prices completed calls. This scope leaves the estimation method, scoring rule, configuration, and state ownership open.
