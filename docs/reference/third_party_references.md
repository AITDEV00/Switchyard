# Third-party references

The fork's `stage_cascade` implementation uses ideas from eleven open-source
repositories. The repositories are read-only design references. No source code
from them is vendored, imported, or linked into Switchyard.

The pinned URLs, commits, licenses, and affected files live in
`references/third_party_repos.toml` at the repository root. Run the recipe to
check out the exact commits:

```bash
python3 scripts/fetch_third_party_repos.py --target ../thirdparty
```

The script keeps existing checkouts and fetches only the pinned commit.

## Repositories used by the current implementation

| Repository | Pinned commit | License | What informed the implementation |
| --- | --- | --- | --- |
| `pydantic/pydantic-ai` | `5126ee25af8c` | MIT | Loop thresholds and windows, edit-invalidated verification, verification command checks |
| `OpenHands/software-agent-sdk` | `ef9322239aae` | MIT | Error streak and alternating action-observation loop thresholds |
| `puro-software-ark/reflexkit` | `a5ca7e894e5f` | MIT | Same-file churn, failing streak, and conservative progress weighting |
| `vllm-project/semantic-router` | `7e4afb38a04a` | Apache-2.0 | Bounded shadow execution, session switch gate budgets, and judge citations |
| `metauto-ai/agent-as-a-judge` | `43c2fa7b84ef` | MIT | Judge evidence citations checked against the request context |
| `OpenAutoCoder/Agentless` | `5ce5888b9f14` | MIT | Read-before-edit coverage, uncovered edits, and outcome comparison |
| `microsoft/Loopsbench` | `f44331c1b41a` | MIT | Failing-set deltas and progress from distinct verified work |
| `nisaral/DIO` | `67f2e3af7083` | Apache-2.0 | Unknown-capacity admission budget and bounded conservative weighting |
| `helmsman12/STEER` | `04f5ad59bafa` | Apache-2.0 | Consecutive unchanged rounds before a repeated-read loop |
| `automix-llm/automix` | `531af3ee3c4e` | Apache-2.0 | Separating action evidence and verification cost from raw activity |
| `llm-d/llm-d-router` | `525dea403d10` | Apache-2.0 | Capacity headroom, utilization, and snapshot freshness gate |

## Repositories inspected without a carried mechanism

These repositories were cloned during the design review. Their distinctive
signals are not part of the current implementation, so they stay out of the
fetch manifest.

- `vllm-project/aibrix` and `smg-project/smg`: queue, KV cache, and expected
  wait routing. LiteLLM does not expose those signals to Switchyard.
- `vllm-project/production-stack`: prefix-cache and relative-load scoring.
- `TokenRhythm/opensquilla`: streaming repetition guard.
- `SWE-bench/SWE-bench`: the clone was unavailable during the review. Its
  failing-set and suite-ran semantics were covered through `Loopsbench` and
  `Agentless`.
