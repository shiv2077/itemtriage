# itemtriage as a system

How itemtriage runs as the QA stage of a dataset-delivery pipeline. `ARCHITECTURE.md` covers the study:
how the experiments ran and why each analysis is there. This document covers the system: what it must do,
what it is made of, what it costs, where it breaks, and which parts exist in this repository today.

![itemtriage as a QA stage: batch scoring, human review, learning](system_design.svg)

## 1. Where itemtriage sits

Experts write items. itemtriage decides which of them experts read a second time. The lab receives the batch.
The scarce resource is expert time, so the system is judged by expert-hours per error found, and model cost is
a second-order term (section 6).

## 2. Requirements

**Functional.**
- Accept a batch of items: multiple choice, and coding tasks with tests (built for Study 3, section 13).
- Run a model panel on every item.
- Score and rank the items under a review budget.
- Produce a review queue.
- Record each reviewer verdict.
- Recalibrate cutoffs and monitor drift from those verdicts.

**Non-functional.**
- A 10,000-item batch is scored overnight. Section 6 gives the call rate this needs.
- The cost of a batch is known before the run. `itemtriage/costs.py` projects it from token counts and
  refuses to run over a cap.
- Every ranking is reproducible from stored responses, without new model calls.
- Every item has an audit trail: which models saw it, under which snapshot and prompt, what they answered,
  its score, whether it was flagged, and who reviewed it.
- Client confidentiality, as a hard requirement (section 3).

## 3. Confidentiality

A private benchmark loses its value once its items reach a model provider's training data or logs. So the
panel may use only endpoints whose terms exclude training on and retention of client items, or models the
team hosts itself. Provider choice is a security decision first and a cost decision second (ADR-037).

The study's own API pass does not meet this bar. OpenAI's data-controls page (read 3 December 2026,
<https://developers.openai.com/api/docs/guides/your-data>) says that by default abuse-monitoring logs are
"retained for up to 30 days", and that Zero Data Retention is available only with prior approval. A client
panel therefore needs an approved zero-retention organisation or a self-hosted panel. The same page does not
say whether log probabilities are returned under zero retention, so that is checked per organisation before
`conf` is relied on.

Section 6 measures the price for the confidential panel tested here, five small local models: it needs more
expert-minutes per error found than the API panel. That gap belongs to this panel, not to confidentiality in
general. A stronger self-hosted panel is untested.

### 3.1 Tenant isolation

Each client is a tenant, and nothing a tenant sends may reach another tenant.

- **Run directory, cache and manifest per tenant.** Built: `itemtriage run` keeps its cache, outputs and
  manifest in the `--out` folder, so separate folders never share a response.
- **A shared cache store keys by tenant.** Design only: once the cache moves to a shared store, its key becomes
  `(tenant_id, item_hash, model_snapshot, prompt_version)` (ADR-042). Two tenants with identical item text get
  no cache hit from each other, because a hit would reveal that another client holds the same item.
- **No item text in shared logs.** Built: the call log (`results/itemtriage/calls.jsonl`) records model,
  purpose, tokens, seconds and cost only. Design only: one call log per tenant, so even call volumes stay
  private.
- **Review access per tenant.** Design only: a reviewer sees the review queue of the tenants they are assigned
  to, and nothing else.

## 4. Components and interfaces

Each component lists its inputs, its outputs, and the module that implements it today.

**Ingest and item schema.** In: a JSONL file, one item per line, with `schema_version`, `id`, `question`,
`options`, `key` and an optional `stratum`. `key` is the 0-based index into `options`. Out: validated items, each with
`item_hash = ingest.text_hash(question, options)`. Built: `itemtriage/run.py` for any item set,
`itemtriage/ingest.py` for MMLU-Redux.

**Panel runner.** In: items and a panel file naming each model's provider, snapshot and prompt version.
Out: one response per (item, model) with option probabilities, tokens, cost and the provider's backend
fingerprint. Built: `itemtriage/run.py`, reusing the request shape of `panel_api.py` and the letter parsing of
`parse.py`. It checks the cache first and projects the cost before any call, from the length of this batch's own
prompts or the mean of past calls, whichever is larger. API calls run four at a time (`--workers`). A rate-limit reply, a server
error, a timeout or a dropped connection is retried with exponential backoff and jitter, and a `Retry-After` header
is obeyed. An item whose call still fails is left out of the ranking and named in the manifest. The rest of the batch
goes on, and the next run asks for that item again. The run stops when its live spend passes the panel's ceiling, or
the repository cap under `--yes`. Local models run one item at a time. `--cache-only` makes no call at all. Design
only: a token-bucket rate limiter shared by several runs.

**Response cache.** Key: `(item_hash, model_snapshot, prompt_version)` (ADR-036). Append-only. A second run on
the same items makes no calls. Built: `itemtriage/run.py` writes `cache/responses.jsonl` beside each run.

**Execution sandbox.** Built for Study 3 (`itemtriage/sandbox.py`). It runs a model's solution to a coding task
against the task's tests and returns a verdict per test unit. The solution cannot write its own verdict (section 13).

**Scorer.** A pure function of the response matrix. `conf` when every model returns probabilities,
`disagree` otherwise, each with its declared tie key (ADR-040). Built: `itemtriage/run.py`, with the study
scorers in `itemtriage/scorers.py`.

**Budget policy.** Flags the top `ceil(budget × n)` items of the batch, by the global quantile or per stratum
(ADR-038). Ties left after the tie key are ordered by a hash of the run seed and the item hash, which is
reproducible and never row order. Built: `itemtriage/rank.py` and `itemtriage/run.py`.

**Review queue.** Built: the files. `run` writes `review_queue.jsonl`, the flagged items with each model's answer and
probability on the key. With `--blind` it also writes `review_queue_blind.jsonl` for the reviewer. That file has the
same items with only `id`, `stratum`, `question`, `options` and `key`, in a seeded order. It shows no model answer,
probability, score or rank, so the reviewer's verdict does not lean on the panel's. Give the reviewer the blind file
and keep the full one for the audit trail. Design only: the tool around it. Out: one verdict per item. Assignment balances reviewers by stratum, and a fixed share of
items goes to two reviewers (section 8).

**Label store.** Append-only verdicts, never edited. A correction is a new row that supersedes an old one.
Built in the study as `data/itemtriage/human_labels.csv` and `data/test_human_labels.csv`.

**Calibration.** Turns stored verdicts into cutoffs once there are enough of them. Learn-Then-Test with a
Hoeffding bound needs a sample size set by the target risk, and the required-n tables in
`results/itemtriage/calibration.json` and `reports/routing_report.md` give it. Until n is large enough, the
budget policy runs alone. Built: `itemtriage/calibrate.py`, `routing/calibrate.py`.

**Monitoring.** Design only. Per batch: the flag rate against the budget, the cutoff against the last
batch's, the parse-failure rate, the share of calls per backend fingerprint, and reviewer agreement on the
double-reviewed sample.

## 5. Data model

| record | fields |
|---|---|
| `items` | `item_hash`, `id`, `schema_version`, `stratum`, `batch` |
| `responses` | `item_hash`, `model_snapshot`, `prompt_version`, `option_probs`, `answer_index`, `input_tokens`, `output_tokens`, `cost_usd`, `latency_ms`, `system_fingerprint` |
| `scores` | `item_hash`, `batch`, `scorer`, `score`, `tie_key` |
| `flags` | `item_hash`, `batch`, `budget`, `policy`, `cutoff`, `inclusion`, `flagged` |
| `verdicts` | `item_hash`, `reviewer`, `time`, `category`, `note`, `supersedes` |

A run's `manifest.json` ties them together: input hash, panel with snapshots, prompt version, scorer, budget,
cutoff, calls, cost and git commit.

## 6. Back-of-envelope

<!-- numbers:start -->

Generated by `scripts/system_design_numbers.py` from committed results. Do not edit by hand.

Batch of 10,000 items (assumption), 10% review budget, so 1,000 items reviewed. Reviewer time is an assumption: 2 minutes per item, or 33.3 expert-hours per batch. The rows assume the batch has the MMLU-Redux test base rate and that each scorer keeps its test precision. Brackets are 95% intervals.

| review order | status | precision at 10% | errors found per batch | expert-minutes per error (2 min per item) | model cost per batch |
|---|---|---|---|---|---|
| random review | Study 1 test fold | 3.5% [2.9, 4.1] | 34.6 [29.0, 41.3] | 57.8 [48.4, 69.1] | none |
| local panel, conf_w (confidential) | Study 1, preregistered metric | 13.0% [9.5, 16.9] | 130.2 [94.7, 168.6] | 15.4 [11.9, 21.1] | $0 API, GPU time not logged |
| API panel, conf | exploratory, post-unblinding | 17.8% [13.6, 22.2] | 177.5 [136.1, 221.9] | 11.3 [9.0, 14.7] | $3.23 |

**Cost of confidentiality, for this panel:** the confidential panel tested here, five small local models, needs 4.1 [1.7, 8.4] more expert-minutes per error found than the API panel, paired over the same bootstrap resamples (exploratory, post-unblinding). That gap belongs to this panel. A stronger self-hosted panel is untested.

**Subject-cluster interval for the local panel.** The table's intervals resample items. With whole subjects resampled (exploratory, post-unblinding), its precision is 13.0% [3.8, 27.4] and its expert-minutes per error are 15.4 [7.3, 52.0].

Sensitivity to the reviewer-minutes assumption, expert-minutes per error found:

| review order | 2 min per item | 5 min per item | 10 min per item |
|---|---|---|---|
| random review | 57.8 [48.4, 69.1] | 144.4 [121.0, 172.6] | 288.9 [242.0, 345.3] |
| local panel, conf_w (confidential) | 15.4 [11.9, 21.1] | 38.4 [29.6, 52.8] | 76.8 [59.3, 105.6] |
| API panel, conf | 11.3 [9.0, 14.7] | 28.2 [22.5, 36.7] | 56.3 [45.1, 73.5] |
| cost of confidentiality | 4.1 [1.7, 8.4] | 10.2 [4.3, 21.0] | 20.5 [8.6, 42.1] |

Expert-hours per batch: 33.3 at 2 minutes per item, 83.3 at 5 minutes per item, 166.7 at 10 minutes per item.

Throughput: the API panel makes 20,000 letter calls per batch. Finishing in 8 hours (assumption) needs 0.69 calls per second.

<!-- numbers:end -->

The system optimises expert-hours per error found, and the model bill is small beside it: $3.23 of API calls
against 33.3 expert-hours for a 10,000-item batch at the assumed 2 minutes per item.

## 7. Scaling

Work is parallel per (item, model). Nothing in panel running or scoring couples two items, so throughput is
bounded by provider rate limits, local GPU time and, for coding tasks, sandbox capacity.

IRT is the one step that couples the whole response matrix. Study 2 shows it does not beat plain
disagreement below large panels (H6, no crossing in range), so the system scores without it.

- **10^5 items.** The cache, the calls and the review queue grow linearly. Ranking stays one sort of the
  batch. The cache moves from one JSONL file to a keyed store.
- **10^6 items.** Scoring shards by stratum. The global quantile comes from a streaming estimator, P-squared or
  a fixed-size reservoir, with a warmup window. During warmup the batch is held, or a calibrated cutoff
  stands in. Calibration refreshes on a fixed cadence, and each calibration file keeps its hash, n and date.

For routing, the same budget policy runs per batch and logs the batch cutoff beside the flag count. A drift
monitor compares the live score distribution with the calibration distribution (a Kolmogorov-Smirnov test, or a
chi-square test on the flagged share), with an alert threshold set for a fixed false-alarm rate. An alert means
"refresh calibration", never "tune the cutoff".

## 8. Failure modes, ranked by what breaks first

1. **A silent model change.** In the study's API pass, every call to `gpt-4o` was served by one dated snapshot,
   but the backend fingerprint took 9 values over 5,700 calls, and `gpt-4o-mini`'s took 41
   (`results/itemtriage/api_snapshots.json`). Pin snapshots in the panel file, record the fingerprint per
   call, and alert when the mix shifts.
2. **Parse failures.** A reply that is not a letter carries no signal. Routing counts its unparsed judge
   replies in `reports/routing_report.md`, and `panel_responses.parquet` records `parse_ok` per response.
   Monitor the rate per model and stop a run that crosses a set rate.
3. **Base-rate shift between batches.** A cutoff fixed on one batch flags a different share of the next. In
   Study 1, a `conf_w` cutoff fixed at the calibration 10% quantile flagged 12.3% of test items. The budget
   policy flags exactly its budget, so a fixed cutoff is used only where Learn-Then-Test qualifies it.
4. **Flaws clustered by topic.** Virology holds 41 of the 117 test errors. A global budget then spends most of
   its review on one subject. Per-stratum budgets fix the coverage, at a measured cost in precision (ADR-038).
5. **Strong models agreeing with wrong keys.** The memorisation table by error type
   (`reports/itemtriage_report.md`) shows stronger models agree more with flagged keys only where the key can
   be defensible. On wrong keys, the strongest decile stays below chance. Watch it per benchmark, because a
   memorised wrong key lowers every response-based score.
6. **Reviewer error.** The non-expert spot check agreed with the expert labels at kappa 0.564, and the routing
   check agreed with the judges at kappa 0.828. Send a fixed share of the queue to two reviewers, track kappa
   per reviewer, and treat a falling kappa as a reason to retrain or re-pair reviewers.
7. **Provider outage.** The cache keeps finished work. A fallback panel, declared in the panel file, finishes
   the batch, and the manifest records which items each panel scored.

## 9. Flaw lifecycle

What happens after a reviewer confirms a flaw, from verdict to delivery:

1. **A reviewer confirms a flaw** and records a verdict with its category. Built: append-only label files.
   Design only: the review tool.
2. **The author fixes the item.** Design only: the hand-off back to the author.
3. **The fixed text gets a new `item_hash`.** Built: `ingest.text_hash` covers the question and every option.
4. **The cache misses for that item only.** Built: the cache key includes the hash, so a rerun calls the panel
   for the changed item and reuses every other response (`tests/itemtriage/test_run.py`).
5. **The item is re-scored** with the same panel, prompt and budget policy. Built: `itemtriage run`.
6. **The batch QA report** lists confirmed flaws, fixes, unresolved items and review coverage per stratum.
   Built: `qa_summary.md`, written by every run, covers items, flags per stratum, scorer, panel snapshots,
   cutoff and cost. Design only: the full QA report with verdicts, fixes and coverage.
7. **The lab receives the batch and its QA report.**

## 10. Built and design only

| built in this repository | design only |
|---|---|
| item schema and validation (`itemtriage/run.py`) | a rate limiter shared by several runs |
| panel runner for OpenAI and local models, with a cost gate, four workers and backoff retries | the review tool and reviewer assignment |
| response cache keyed by hash, snapshot and prompt | streaming quantile for continuous intake |
| scorers, tie keys and the budget policy, global or per stratum | stage-2 checks inside the privacy boundary (the built `verify` uses an API model) |
| execution sandbox for code (`itemtriage/sandbox.py`) and the Study 3 code scorers | |
| stage-2 check of a run's review queue (`itemtriage verify`, not confidential) | |
| run manifest, review queue, blind review queue (`--blind`) and `qa_summary.md` | full QA report with verdicts, fixes and coverage |
| append-only human labels, agreement reports | monitoring dashboards and alerts |
| Learn-Then-Test calibration and required-n tables | scheduled recalibration, and the label store as a service |
| per-run cache and manifest directories | a shared cache keyed by tenant, and per-tenant call logs |

## 11. Whiteboard version

1. Authors write items. They arrive as JSONL with a schema version and a content hash.
2. A panel of models answers every item, inside the privacy boundary, one tenant at a time.
3. Responses are cached by item hash, model snapshot and prompt version.
4. The scorer is pure: `conf` if probabilities exist, else `disagree`.
5. The budget policy flags the top 10% by batch quantile, globally or per stratum.
6. Experts review the flagged items and write verdicts to an append-only store.
7. A confirmed flaw goes back to its author. The fixed item has a new hash, so only it is re-scored.
8. Calibration turns enough verdicts into risk-controlled cutoffs. Monitoring watches fingerprints and kappa.
9. The lab receives the batch with a QA report of flaws, fixes and coverage.
10. The metric is expert-minutes per error found, not model cost.

## 12. Running it

`python3 -m itemtriage.cli run --items items.jsonl --panel panel.yaml --out DIR` runs this pipeline on any
multiple-choice item set. The README's "Quick start" section has a worked example.

## 13. Coding tasks

Built for Study 3 (`itemtriage/sandbox.py`, `code_exec.py`, `code_scores.py`, ADR-045 to ADR-047). Every
model solution, reference, mutant and test runs in a Docker container with no network, a read-only root, a
64 MB tmpfs, 512 MB of memory, one CPU, 96 processes and a timeout.

A solution is untrusted, so it must not be able to forge a pass (ADR-049):
- **Two processes.** The solution runs in one process and the test in another, the grader. Each has its own
  random user id, so the solution cannot read, signal or trace the grader. It never receives the test.
- **Plain data only.** The grader calls the solution through a socket and gets back JSON. It rebuilds plain Python
  values and compares those, so an object with its own `__eq__`, or a patched builtin, has no effect.
- **A token per run.** The host makes a random token for every job. The grader sends it with the verdict, only after
  the last assertion has run. The host accepts no verdict without it. An early exit gives no token, so it is an error.
- **Nothing to overwrite.** The harness is never a file in the container, and each job gets a new empty work folder.

The container starts as root with two capabilities, to change user ids. Every job runs without them. Dataset code,
such as a reference with its own tests or a mutant of it, is trusted and runs as one program. Six attack submissions
run as null submissions in the Study 3 grader checks, and none passes on any task
(`results/itemtriage/sandbox_recheck.json`, `tests/itemtriage/test_sandbox_adversarial.py`).

Tests split into assertion units, and the scorers work per unit: `consensus` flags a unit that samples which
pass the task's other units still fail.

The sandbox returns pass, fail, error or timeout per unit. The scorers count a unit as passed only on pass,
so an error or a timeout counts as a failure (`itemtriage/code_scores.py`).
