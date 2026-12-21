# itemtriage

[![ci](https://github.com/shiv2077/itemtriage/actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Expert review of benchmark answer keys is expensive, and most items do not need it.

itemtriage runs a panel of models over every item and turns their answers into a risk score without reading any
label. It sends the riskiest slice of each batch to experts first, so each expert-hour finds more broken keys.

- **MMLU-Redux.** 13.0% precision at a 10% review budget, against 3.5% for random review. Without virology it ties
  the item-length control.
- **HLE-Verified.** One key-aware verifier call beat the model panel, 39.2% against 16.5% (preregistered H13,
  reversed). Panel disagreement tracks difficulty: a third of the items no panel sample solved have a correct key.
- **A self-hostable verifier (exploratory).** gpt-oss-120b on one GPU reached 21.5% [16.9, 26.6] on HLE-Verified,
  well below the 39.2% verifier. On MMLU-Redux it reached 18.6%, against 13.0% for the local panel.
- **Difficulty filtering (exploratory).** Keeping only the items no panel sample solved concentrates broken keys.
  On HLE-Verified at a 10% base rate, their share rose 2.09 [1.84, 2.40] times. On MMLU-Redux it rose 3.04 times,
  and 2.16 times without virology.
- **No preregistered hypothesis held.** Every one is reported in [docs/RESULTS.md](docs/RESULTS.md).

I found a label leak in my own earlier version, retracted its numbers, and rebuilt with label isolation and
preregistration ([audit](docs/history/report1.md)).

```bash
python -m itemtriage.cli run --items examples/items.jsonl \
  --panel examples/panel.local.yaml --out run1
```

Details: [results](docs/RESULTS.md), [system design](docs/SYSTEM_DESIGN.md), [decisions](docs/DECISIONS.md),
[study design](docs/ARCHITECTURE.md), [related work](docs/related_work.md).

<!-- lede:start -->
On MMLU-Redux 2.0, a confidential panel of five small local models finds an expert-labelled error every 15.4 [11.9, 21.1] expert-minutes, at an assumed 2 minutes per item, against 57.8 [48.4, 69.1] for random review. Those intervals resample items. With whole subjects resampled (exploratory), the panel's is 7.3 to 52.0. Most of that gain comes from one subject, virology, which holds 41 of the 117 errors.
<!-- lede:end -->

Four studies: ranking MMLU-Redux (1), panel size and strength (2), code tasks (3), and telling hard items from
broken ones on HLE-Verified (4).

```bash
pip install ".[gpu]"
itemtriage run --items examples/items.jsonl --panel examples/panel.local.yaml --out run1
cat run1/qa_summary.md
```

More: [system design](docs/SYSTEM_DESIGN.md), [results with intervals](docs/RESULTS.md),
[decisions](docs/DECISIONS.md), [study design](docs/ARCHITECTURE.md).

![itemtriage as a QA stage: batch scoring, human review, learning](docs/system_design.svg)

## Measured performance

Study 1 uses the MMLU-Redux 2.0 test fold, split by subject and frozen before any model ran.

### Review efficiency

<!-- efficiency:start -->
| Review order | Status | Precision at 10% | Expert-minutes per error found | Model cost per 10,000 items |
|---|---|---|---|---|
| Random review | baseline | 3.5% [2.9, 4.1] | 57.8 [48.4, 69.1] | none |
| Local panel, confidential | preregistered metric | 13.0% [9.5, 16.9] | 15.4 [11.9, 21.1] | $0 API, local 6 GB GPU |
| Two API models | exploratory, post-unblinding | 17.8% [13.6, 22.2] | 11.3 [9.0, 14.7] | $3.23 |

![Expert-minutes per error found, by review order](docs/headline_chart.svg)

- **Whole subjects resampled (exploratory).** The table resamples items, as preregistered. By subject, the local panel's precision is 3.8 to 27.4%, its expert-minutes 7.3 to 52.0, and its lead over length -4.1 to +21.9 points (by item, +3.0 to +11.5).
- **Cost of confidentiality, for this panel (exploratory).** The local panel needs 4.1 [1.7, 8.4] more expert-minutes per error found than the API panel. Open-weight models (Llama 3.3 70B, Qwen3 235B, via OpenRouter) reach 18.0%, +6.2 [+3.3, +9.8] points over local confidence (exploratory).
- **Most of the gain is one subject (exploratory).** Virology has 100 items. Without it, the local panel's precision falls to 5.8%, level with the item-length control (5.2%).
- **Within a subject the ranking still works (exploratory).** Average precision within subjects is 0.372 [0.271, 0.464] for the three strongest leaderboard models' confidence, against 0.079 for item length (leaderboard panel, Study 2).
- **`run` uses plain confidence.** It reaches 11.8% on the same panel. The table uses the preregistered IRT-weighted version.
- **Reviewer minutes are assumed.** At 5 or 10 minutes per item, the local panel needs 38.4 or 76.8 ([sensitivity table](docs/SYSTEM_DESIGN.md#6-back-of-envelope)).
<!-- efficiency:end -->

### Panel size and strength

<!-- panel:start -->
Exploratory, post-unblinding. Panels of k models drawn from 335 Open LLM Leaderboard models, scored by the share of the panel that misses the key. Precision at a 10% budget on the MMLU-Redux test fold:

| Panel | k = 1 | k = 3 | k = 10 |
|---|---|---|---|
| strongest k | 8.5% | 10.6% | 13.8% |
| random k | 5.3% | 7.1% | 10.7% |
| weakest k | 3.3% | 3.8% | 4.7% |

All 335 models together reach 12.0%. Intervals are in [docs/RESULTS.md](docs/RESULTS.md#study-2-how-small-can-the-panel-be).

- **Strength matters at every size.** The weakest ten land near the length control (5.6%).
- **Strength against size was inconclusive.** The three strongest models against ten random ones could not be told apart, on the blind platinum GSM8K test or on MMLU-Redux.
<!-- panel:end -->

### What breaks first at scale

<!-- scale:start -->
From [docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md#8-failure-modes-ranked-by-what-breaks-first), section 8:

- **A silent model change.** In the API pass, `gpt-4o`'s backend fingerprint took 9 values over 5,700 calls and `gpt-4o-mini`'s took 41. The manifest records the fingerprints per model.
- **Base-rate shift between batches.** A cutoff fixed on calibration data flagged 12.3% of test items, not 10%. The budget policy flags exactly its budget.
- **Flaws clustered by topic.** A global budget spends much of its review on virology. Per-subject budgets fix coverage, at a cost (exploratory): precision falls from 13.0% to 7.7%.
- **Reviewer error.** A blind check agreed with the expert labels at kappa 0.564. The fix is a double-reviewed share, with kappa tracked per reviewer.
<!-- scale:end -->

## How the numbers were made

<!-- method:start -->
- **Preregistered, with self-recorded times.** `docs/PREREG.md` was committed 20 hours before the first test evaluation, and its amendment 9 hours before (`results/itemtriage/unblinding.json`, ADR-027). `docs/PREREG_2.md` was committed 2.4 hours before the Study 2 results, in the same second as the data commit that already held the platinum labels. Only the platinum `cleaning_status` counts (32 rejected, 1 revised, 300 items) and the text join rate had been seen by then, and no scorer had been evaluated ([docs/PREREG_2.md](docs/PREREG_2.md)). These are the author's own commit times. The first outside timestamp is a CI run after unblinding.
- **An unblinding record.** The test fold was first evaluated on 2 October 2026. Everything added after that is labelled exploratory.
- **A blind second benchmark.** Study 2's confirmatory test ran on 300 platinum GSM8K items, with no choice tuned on them.
<!-- method:end -->
- **Frozen subject splits.** Calibration, validation and test are split by subject, hashed once and never
  changed (ADR-023).
- **Paired intervals.** Every comparison is a paired bootstrap, 2,000 resamples with seed 42.
- **Generated documents.** CI regenerates every number and fails on any byte of difference (ADR-041).

## What the preregistered tests found

<!-- prereg:start -->
| Hypothesis, in plain words | Result | Note |
|---|---|---|
| Precision of the local panel's ranking at a 10% budget (primary metric) | preregistered metric, no decision rule | precision 13.0%, lift 3.76 [2.89, 4.53] (by subject, exploratory: 1.71 to 5.10) |
| Panel confidence beats a vote count and an IRT score (H1a) | did not hold | ahead of the vote by +1.8 points, interval reaching zero, and of IRT by +7.7 |
| The ranking works against an external label set (H1b) | not computable | too few external weak labels: 21, with 100 needed |
| A hidden-state probe adds to the ranking (H2) | did not hold | it changed precision by -2.7 points |
| A fixed cutoff keeps its share on new data (H3) | reported a quantity | flagged 12.3% of test items, not 10% |
| Three strong models beat ten random ones (H4) | inconclusive | platinum GSM8K, confirmatory. MMLU-Redux, exploratory: inconclusive |
| The smallest panel that keeps 80% of the full panel's precision (H5) | exploratory, reported a quantity | none in range |
| A small-panel IRT score overtakes the vote as panels grow (H6) | exploratory, reported a quantity | `irt_small`: no crossing in range. `item_total`: no crossing in range |
| On code, consensus beats solve rate on real errors (H7) | inconclusive | confirmatory, +5.0 points (-12.5 to +22.5) |
| The same, with API models (H8) | inconclusive | +2.5 points (-15.0 to +17.5) |
| The same, on planted errors (H9) | inconclusive (local), reversed (with API) | local -21.2 points (-39.4 to +3.0), with API -27.3 points (-45.5 to -3.0): solve rate beat consensus |
| Cost of confidentiality on code (H10) | no decision rule | API models add +0.0 points (-7.5 to +10.0) on real errors, +3.0 points (+0.0 to +9.1) on planted |
| On HLE-Verified, agreeing on one other answer beats plain disagreement (H11) | inconclusive | confirmatory, +1.9 points (-5.1 to +11.4) |
| The same, minus the key's share (H12) | inconclusive | +6.5 points (-2.1 to +15.4) |
| A panel beats one equal-cost verifier call (H13) | reversed | -22.7 points (-29.9 to -13.8) |

`PREREG.md` set no test against random review, so the first row is a measurement, not a verdict. No added complexity clearly won.
<!-- prereg:end -->

## Requirements

Each value is an assumption until a deployment supplies it
([docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md#2-requirements)).

<!-- requirements:start -->
| Requirement | Assumed value | What it drives |
|---|---|---|
| Batch size | 10,000 items | calls per batch and the overnight call rate |
| Review budget | 10% of the batch | items reviewed, and the cutoff as a batch quantile |
| Reviewer time | 2 minutes per item | expert-hours per batch, the cost that matters |
| Confidentiality | no retention, no training on items | local or zero-retention providers only |
| Cost known before a run | a projection and a cap | the cost gate, which refuses to run over the cap |
| Reproducible | every ranking from stored responses | the cache key: item hash, model snapshot, prompt |
| Turnaround | overnight, 8 hours | 0.69 calls per second for the API panel's 20,000 calls. The rate limit is a configuration input |
<!-- requirements:end -->

## Design decisions

| Decision | Rejected alternative | ADR |
|---|---|---|
| A small panel answering by letter, one token per item | A reasoning-prompted panel | [021](docs/DECISIONS.md#adr-021-itemtriage-uses-a-small-direct-letter-panel-with-confidence-not-a-large-reasoning-panel) |
| Flag a budget share of each batch by its quantile | A single calibrated cutoff | [018](docs/DECISIONS.md#adr-018-budget-policies-use-batch-quantiles-risk-policies-use-calibrated-cutoffs) |
| `conf` when every model returns probabilities, else `disagree` | `disagree` always | [040](docs/DECISIONS.md#adr-040-itemtriage-run-reads-jsonl-with-a-schema-version-and-scores-with-conf-when-it-can) |
| Providers chosen for confidentiality first, a local panel by default | The cheapest provider | [037](docs/DECISIONS.md#adr-037-panel-providers-are-chosen-for-confidentiality-first-and-cost-second) |
| Cache key: item hash, model snapshot, prompt version | `item_id` alone | [036](docs/DECISIONS.md#adr-036-the-response-cache-is-keyed-by-item-hash-model-snapshot-and-prompt-version) |
| A shared cache adds the tenant to its key | A global content-addressed cache | [042](docs/DECISIONS.md#adr-042-a-shared-response-cache-keys-by-tenant) |
| Splits by subject, frozen with a hash | A random item-level split | [023](docs/DECISIONS.md#adr-023-splits-are-by-subject-stratified-by-base-rate-and-frozen-with-a-hash) |
| A global budget by default, per stratum on request | Per stratum by default | [038](docs/DECISIONS.md#adr-038-the-budget-policy-is-a-global-quantile-by-default-per-stratum-on-request) |

## Label quality

What exists:
- **Expert ground truth.** MMLU-Redux 2.0's expert annotation labels every item. Items it marks `expert` are
  excluded, not resolved.
- **Append-only verdicts.** A correction is a new row that supersedes an old one.
<!-- labels:start -->
- **Two blind spot checks.** On 150 itemtriage test items, a blind check agreed with the expert labels at kappa 0.564. On 150 routing rows, it agreed with the two-judge consensus at kappa 0.828.
<!-- labels:end -->
- **Label isolation.** Only an allowlisted loader reads the labels, and scorers are not on the list (ADR-025).

What does not exist yet:
- **Adjudication.** Nothing routes a disagreement to a third person.
- **Expert review of the flagged items.** No expert has reviewed itemtriage's own queue.

## Using itemtriage

### What a reviewer sees

<!-- reviewer:start -->
One real flagged test item, rank 3 of 3,380 by the local panel:

> **conceptual physics.** The phenomenon of beats results from sound
>
> A. reflection.  B. refraction.  C. interference.  D. All of these.
>
> Key: **B**

| Model | Answer | Probability on the key |
|---|---|---|
| qwen2.5-3b | C | under 0.001 |
| qwen2.5-1.5b | C | under 0.001 |
| phi-3.5-mini | C | under 0.001 |
| smollm2-1.7b | C | 0.003 |
| granite-3.1-2b | C | under 0.001 |

MMLU-Redux's expert label: `wrong_groundtruth`. Its suggested answer field reads `2`, which is C as a 0-based index.
<!-- reviewer:end -->

### Quick start

```bash
pip install ".[gpu]"
python3 -m itemtriage.cli run \
  --items examples/items.jsonl \
  --panel examples/panel.local.yaml \
  --out run1
```

Items are JSONL, one per line. `key` is the 0-based index into `options`, so `"key": 1` below means "Nitrogen".

```json
{
  "schema_version": 1,
  "id": "chem-02",
  "question": "Which gas makes up most of Earth's atmosphere?",
  "options": ["Oxygen", "Nitrogen", "Carbon dioxide", "Argon"],
  "key": 1,
  "stratum": "chemistry"
}
```

<!-- run:start -->
From a real run (`examples/output/qa_summary.md`, closing note left out):

```text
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

```

Both planted wrong keys, `chem-04` and `math-05`, were flagged, at ranks 1 and 2. The run took 1,268 seconds, mostly model loading and download.
<!-- run:end -->

More in [examples/README.md](examples/README.md).

## Operations

- **Rerun for free.** Responses are cached, so a stopped run resumes.
- **Cost gate.** `run` projects the API cost first and stops above the panel's ceiling, also when live spend
  passes it. `--yes` raises the ceiling.
- **Blind review.** `--blind` also writes a queue without model answers.
- **Confidential by default.** A panel with an API model must declare `confidential: false`, or `run` refuses
  it (ADR-037).
- **Recalibrate once verdicts exist.** Learn-Then-Test turns verdicts into a risk-controlled cutoff.

## Second application: routing

`routing/` applies the same ranking to model answers. Each answer is returned, escalated to a stronger model, or
sent to a human. The test split is held-out HaluEval questions, labelled by two blind LLM judges:

<!-- routing:start -->
Exploratory. Routing has no preregistration, and some of its methods changed after its test results were known (ADR-033 to ADR-035).

| Result | Value |
|---|---|
| Cheap model's error rate | 47.0% |
| Lift at a 20% review budget, best scorer (`p_true`) | 1.83 |
| Cascade escalating the riskiest 30.3% of answers | 33.2% error at $0.16 per 1,000 queries |
| Human check against the judge consensus, 150 rows | kappa 0.828 |
<!-- routing:end -->

Intervals are in [routing/README.md](routing/README.md).

## Known limitations

<!-- limitations:start -->
1. **Most of the global gain is virology (exploratory).** Without it, the local panel is level with item length.
2. **API results are exploratory.** The API models ran after the test fold was unblinded.
3. **The scorer comparisons did not favour complexity** (H1a, H2 and H4 above).
4. **One annotator.** Every human label, for itemtriage and routing, comes from the author.
5. **Code (Study 3).** MBPP: consensus reaches 55.0% (base 25.4%), +5.0 points over solve rate: H7 inconclusive ([PREREG_3](docs/PREREG_3.md), [RESULTS](docs/RESULTS.md)).
6. **Two regimes.** Study 2's leaderboard models answer 5-shot by log-likelihood, unlike our local panel, so the two are never pooled.
7. **Correlated models.** Leaderboard models share backbones, so k models are fewer than k independent votes.
8. **Subject splits.** 16 of 34 test subjects contain no error, and the split was stratified by error rate.
9. **MMLU is in pretraining data.** A model that memorised a wrong key agrees with it confidently.
<!-- limitations:end -->

## Roadmap

1. Code triage beyond MBPP: larger task sets and planted bugs at scale
   ([docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md#13-coding-tasks), section 13).
2. A second annotator and adjudication.
3. A stronger self-hosted panel, to measure the real cost of confidentiality.
4. A larger blind benchmark.
5. A shared rate limiter, and a review tool with a UI.

## Repository layout

```text
itemtriage/   panel runner, scorers, budget policy, studies, report generators, run command
routing/      risk routing of model answers
scripts/      diagram, chart, system design numbers and routing block generators
config/       model, grader and pricing configuration
data/         items, expert labels, frozen splits, panel responses, human labels
results/      committed outputs of every script
reports/      generated reports
figures/      generated figures
docs/         system design, results, decisions, architecture, preregistrations, history
examples/     an example item set, panel files and one real run's output
tests/        unit, claims, diagram and determinism tests
```

## Data and licences

The code is [MIT](LICENSE). Each dataset keeps its own licence, checked on 3 December 2026:

- **MMLU:** [MIT](https://github.com/hendrycks/test/blob/master/LICENSE).
- **MMLU-Redux 2.0:** [CC BY 4.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0). Files derived
  from it, under `data/itemtriage/` and `results/itemtriage/`, carry that licence.
- **platinum-bench:** [CC BY-SA 4.0](https://huggingface.co/datasets/madrylab/platinum-bench). The derived
  `data/itemtriage/matrix/gsm8k_*.parquet` files are share-alike and are not covered by MIT.
- **tinyBenchmarks:** [MIT](https://github.com/felipemaiapolo/tinyBenchmarks/blob/main/LICENSE). The licence of the
  Open LLM Leaderboard outputs inside it is not confirmed.
- **HaluEval:** [MIT](https://github.com/RUCAIBox/HaluEval/blob/main/LICENSE). The
  [copy used here](https://huggingface.co/datasets/pminervini/HaluEval) lists Apache 2.0.
- **HLE-Verified** ([arXiv 2602.13964](https://arxiv.org/abs/2602.13964)): no stated licence. Its text is not
  committed here.

## Acknowledgements and related work

- **MMLU-Redux.** Gema et al., *Are We Done with MMLU?*, NAACL 2025.
- **platinum-bench.** Vendrow et al., *Do Large Language Model Benchmarks Test Reliability?*, 2025.
- **tinyBenchmarks and the Open LLM Leaderboard**, for Study 2's response matrix.
- **IRT auditing.** Land and Bikel, *Auditing LLM Benchmarks with Item Response Theory*,
  [arXiv 2605.30504](https://arxiv.org/abs/2605.30504).
- **Fantastic Bugs.** Truong, Tu, Hardy et al., *Fantastic Bugs and Where to Find Them in AI Benchmarks*,
  [arXiv 2511.16842](https://arxiv.org/abs/2511.16842).

More in [docs/related_work.md](docs/related_work.md). v1, a withdrawn detector, is in
[docs/history/](docs/history/README.md).

## License

[MIT](LICENSE) © 2026 Shivnarayan S.

## Authors

- itemtriage, Study 2 and routing: Shivnarayan S.
- v1, withdrawn: Shivnarayan S, guided by Dr. R.I. Minu, Department of Computing Technologies,
  SRM Institute of Science and Technology.
