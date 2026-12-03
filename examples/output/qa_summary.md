# Batch QA summary

- Items: 20 (input sha256 `7f6a3a3668d66b3c`)
- Flagged for review: 2 at a 10% budget, global policy
- Scorer: `conf`, ties broken by `disagree`
- Cutoff score: 0.999840
- Confidential panel: yes

| model | provider | snapshot | prompt |
|---|---|---|---|
| qwen2.5-1.5b | local | `Qwen/Qwen2.5-1.5B-Instruct` | mc-v1 |
| phi-3.5-mini | local | `microsoft/Phi-3.5-mini-instruct` | mc-v1 |

GPU-seconds per item, a 20-item sample, model load excluded:

| model | GPU-seconds per item |
|---|---:|
| qwen2.5-1.5b | 0.11 |
| phi-3.5-mini | 0.17 |

| stratum | items | flagged |
|---|---:|---:|
| chemistry | 5 | 1 |
| geography | 5 | 0 |
| mathematics | 5 | 1 |
| physics | 5 | 0 |

Reviewer verdicts, fixes and review coverage are not part of this summary. The review tooling that records them is design only (docs/SYSTEM_DESIGN.md, section 9).
