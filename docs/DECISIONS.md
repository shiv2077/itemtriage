# Architecture decision records

Format per entry: Context (the forcing constraint) → Decision → Alternatives rejected (with the
reason they lost under these constraints) → Consequences (including the downside) → Revisit if →
Evidence. Where no evidence exists, that is stated plainly rather than implied.

---

## ADR-001 to ADR-013: v1 detector (superseded)

**Status:** superseded. The v1 detector was removed from the tree. The code is at commit `6ebca9bf` and the full records are in `docs/history/v1_decisions.md`.

- ADR-001: Use uncertainty proxies, not a supervised probe or an LLM-judge verifier
- ADR-002: Score post-hoc from cached logits, not streaming during decode
- ADR-003: One adapter interface (`StandardizedResult`) over two provider SDKs
- ADR-004: Feature set: 3 shared + 2 local-only, redundancy left in
- ADR-005: Weighted sigmoid over fitted logistic regression or a single feature
- ADR-006: Config-as-single-source-of-truth for the risk threshold
- ADR-007: Free-form generation in eval, not scoring a supplied candidate answer
- ADR-008: SBERT cosine similarity for correctness grading
- ADR-009: Operating point HIGH = 0.30, and the recall it gives up
- ADR-010: SQLite + per-mode singleton risk services, not a stateless service
- ADR-011: Suppress-and-clarify, not hedging or a raw score
- ADR-012: TinyLlama-1.1B-Chat as the local-mode default
- ADR-013: One product, two detectors, ship both modes behind one interface

---

## ADR-014: Route by risk rather than judge correctness

**Status:** accepted

**Context:** The audit in `report1.md` found the v1 detection numbers contaminated by a grading
leak, and the clean signal at AUROC 0.64 [0.52, 0.77] on 82 rows. A signal that weak cannot decide
whether an answer is correct. It can still order answers by risk.

**Decision:** The product is a routing layer. Every output gets a score, a calibrated cutoff maps
the score to one of three lanes (return, escalate, review), and the reported metrics are the ones a
budget holder cares about: errors caught and residual error at a review budget, and error against
cost along a cheap-to-strong cascade.

**Alternatives rejected:**
- *Continue improving the detector*: more features and better weights were the v1 plan, and the
  audit showed the five-feature ensemble never beat mean logprob alone. No amount of ensembling
  turns an ordering signal into a verdict.

**Consequences:** Lift at a 20 percent budget can be modest and still be useful. The cascade
ceiling is the strong model's own error rate, so conditional fix and break rates are always
reported beside the frontier.

**Revisit if:** a scorer reaches an AUROC where a fixed operating point has precision a reviewer
would accept without a budget.

**Evidence:** `report1.md` sections 1 and 2, `routing/evaluate.py`.

---

## ADR-015: Scorer is a replaceable interface with a logged cost

**Status:** accepted

**Context:** Mean logprob is free but weak, needs a provider that returns logprobs, and hides
localised errors in long answers. Other signals cost extra calls. The right scorer differs by
provider and by budget.

**Decision:** A scorer is any function that returns a higher-is-riskier float per output plus a
cost record measured from logged token counts. Six ship in three cost tiers: mean logprob, min-k
logprob, length (control), length-residualised logprob at zero extra calls. Self-consistency over
three resamples costs three extra calls, and P(True) costs one. Every figure shows all of them and the gates flag any
scorer that does not beat length.

**Alternatives rejected:**
- *A single fixed score*: the v1 HRI was one number, and the audit found it was a rescaled mean
  logprob that tracked answer length. One score cannot be honest about its cost or its confound.

**Consequences:** The report is a lift-per-cost-tier table rather than one headline. Providers
without logprobs still get the text-only scorers.

**Revisit if:** a claim-level scorer arrives. It should slot into the same interface.

**Evidence:** `routing/scorers.py`, `routing/gates.py`, `config/pricing.json`.

---

## ADR-016: Calibration is a per-deployment function, never a shipped constant

**Status:** accepted

**Context:** The v1 thresholds (`HIGH = 0.30`, SBERT 0.35, the 0.46 intervention cutoff) were all
chosen on the rows the results were reported on. Logprob distributions also differ by model,
prompt style, and domain, so any constant is wrong somewhere.

**Decision:** No threshold lives in config. `routing/calibrate.py` takes a labelled calibration
CSV and writes cutoffs to `results/calibration.json` with the file hash and n. Budget cutoffs
flag exactly the top fraction on calibration. Risk cutoffs come from Learn-Then-Test with a
Hoeffding bound and a required-n table beside them. `route` refuses to run without that file.

**Alternatives rejected:**
- *Thresholds in config*: the v1 approach. A constant cannot carry its own coverage, risk, or the
  data it came from, and it invites tuning on the reporting set.

**Consequences:** Every deployment must label a small sample first. The number in config is not
the product. The function that produces it is.

**Revisit if:** never for the constant. The drift monitor on the roadmap decides when to re-run
the function.

**Evidence:** `routing/calibrate.py`, `routing/cli.py::cmd_route`, `report1.md` F4.

---

## ADR-017: Correctness labels come from two blind judges with a consensus rule

**Status:** accepted. The two-judge rule stands. Judge A changed from `gpt-4o` to `gpt-4.1-mini` in ADR-033.

**Context:** The v1 labels came from SBERT cosine at a threshold picked after viewing the
histogram, and the audit's human relabel disagreed with SBERT on 18 of 82 rows. The audit rater
could also see the score. A lift curve on labels that are 20 percent wrong has a 20 percent noise
floor.

**Decision:** Two LLM judges (`gpt-4o` and `gpt-4.1`, both OpenAI, a shared-provider limitation) each see only question, reference
answer, and candidate answer, and return CORRECT, INCORRECT, or AMBIGUOUS with one sentence. A
row is labelled only when both agree. Any disagreement or AMBIGUOUS excludes the row from every
headline number, and the excluded count is always reported with agreement and kappa.

**Alternatives rejected:**
- *SBERT similarity*: measures phrasing overlap, not truth. Kept only inside the consistency
  scorer, where it measures agreement between the model's own answers.
- *Single-rater labels*: no way to measure label noise, and the rater saw the scores.

**Consequences:** Fewer usable rows, the labels are still not human, and both judges come from one provider, so they share failure modes. Human labels on 150
test rows are done: kappa 0.828 against the two-judge consensus (`results/human_agreement.md`).

**Revisit if:** human labels show kappa against the LLM consensus below 0.6.

**Evidence:** `routing/judge.py`, `routing/data.py::consensus`, `report1.md` F6 and E3.

---

## ADR-018: Budget policies use batch quantiles, risk policies use calibrated cutoffs

**Status:** accepted

**Context:** A cutoff fixed as a score quantile on the 160-row calibration split does not hold its
flag rate on another draw. Applied to the 300-row test split, the 20 percent calibration quantile
flags 30.2% [25.2, 35.7] of rows for `mean_logprob`, 30.9% [25.8, 36.5] for `min_k_logprob`, 28.5%
[23.6, 33.9] for `length_residual`, 25.7% [21.0, 31.0] for `consistency_k3` and 21.9% [17.5, 27.0]
for P(True) (reports/routing_report.md, Cutoff drift). A dataset team sets a review budget and needs
that budget delivered.

**Decision:** Two policy families, never mixed (`routing/policy.py`). A budget policy fixes the
flag rate and lets the score cutoff float: it flags exactly ceil(budget * n) rows of the batch
being routed by batch quantile, ties broken by qid, using only the batch's own scores and no
calibration or label input. A risk policy fixes the score cutoff from `results/calibration.json`
and lets the flag rate float. Every review-lift number uses the budget policy, and the bootstrap
re-applies the quantile inside each resample. `calibrate_budget()` survives only to report drift.

**Alternatives rejected:**
- *A single calibrated cutoff for both*: a cutoff fixed on one draw does not deliver a fixed flag
  rate on another, and a dataset team sets a budget, not a score.

**Consequences:** Budget routing needs the whole batch before it can flag anything. Streaming
needs a running quantile with a warmup window. That is on docs/ROADMAP.md and not built. The
`route` command takes `--policy` with no default and refuses `--cutoff` under the budget policy.

**Revisit if:** the drift monitor shows the calibration and serving distributions agree closely
enough that a fixed cutoff delivers its budget within the interval.

**Evidence:** `routing/policy.py`, `tests/test_policy.py`, `routing/evaluate.py::cutoff_drift`,
reports/routing_report.md (Cutoff drift).

---

## ADR-019: P(True) is scored as No-over-Yes log-odds with a mean_logprob tie term

**Status:** accepted

**Context:** A P(True) call returns the first-token top 5 logprobs. Two scorings are possible: one
minus the probability of "Yes", or the log-odds of "No" over "Yes". Scores are stored in the scores
CSV at 6 decimals, and the budget policy flags exactly ceil(budget × n) rows, so the scorer must
separate rows finely enough that the flagged set never depends on row order.

**Decision:** Score P(True) as log P(No) - log P(Yes). Case and space variants are pooled by
logsumexp. A token absent from the top 5 takes the lowest returned logprob, an upper bound on its
probability. Add 1e-7 times the `mean_logprob` risk value as a tie term, asserted below 3e-7 on every
row, and store the `p_true` column at 1e-10 so the term survives. Log-odds are rounded to 1e-6, so
the term separates exact ties and never reorders distinct values.

**Alternatives rejected:**
- *One minus P(Yes) stored at 6 decimals*: probabilities near 0 and 1 collapse to the same stored
  value, leaving 81 distinct values on the 288 labelled test rows and a tied group at the 0.20 cutoff.
- *A secondary sort key inside `flag_by_budget`*: it would change tie handling for every routing
  scorer, and the determinism contract covers all of them.

**Consequences:** All 288 test scores are distinct, and no tie straddles any budget cutoff. AUROC
is 0.817 [0.771, 0.861], against 0.799 [0.750, 0.847] for one minus P(Yes) at 6 decimals and
0.813 [0.766, 0.858] at full precision. Lift at the 0.20 budget is 1.79 [1.58, 2.03] under every
variant. Dropping the 19 rows where "No" was imputed gives AUROC 0.791 [0.732, 0.842] on 269 rows.

**Revisit if:** a provider returns more than 5 top logprobs, which would make imputation rare.

**Evidence:** `routing/scorers.py::p_true_logodds`, `tests/test_ptrue.py`,
`scripts/ptrue_variants.py`, `results/ptrue_variants.json`.

---

## ADR-020: The length control keeps qid tie-breaks

**Status:** accepted. A routing-only exception to ADR-024, which forbids row-order tie-breaks in new code.

**Context:** The `length` control is an integer token count with 57 distinct values on the 288
labelled test rows. The budget policy orders tied rows by qid. At the 0.10, 0.20 and 0.30 budgets
the tied group at the cutoff holds 5, 8 and 9 rows (`results/ptrue_variants.json`, `length_ties`).

**Decision:** Keep qid tie-breaks for `length` and record the counts. `length` is a control, not a
candidate. Its role is to show what a naive signal achieves.

**Alternatives rejected:**
- *A secondary tie key for `length`*: it adds a second signal to the control, which then no longer
  measures length alone.

**Consequences:** `length` lift carries a small dependence on row order. Work under `itemtriage/`
breaks every tie by a declared secondary key.

**Revisit if:** a routing result ever rests on `length` beating another scorer by a margin that the
tied rows could close.

**Evidence:** `scripts/ptrue_variants.py::straddling_ties`, `results/ptrue_variants.json`.

---

## ADR-021: itemtriage uses a small direct-letter panel with confidence, not a large reasoning panel

**Status:** accepted

**Context:** A dataset builder auditing items before release cannot run a 114-model panel. Land and
Bikel (arXiv 2605.30504) report that small-panel IRT precision at the top 100 falls from 98.0% with 114
models to 71.0% with 7, using answers only.

**Decision:** Seven models in five families, each answering with a single letter and no reasoning: two
API models with first-token logprobs, and five local models from 1.5B to 3.8B parameters on a 6 GB GPU.
Each model contributes its full letter distribution and, for the API models, a P(True) call. The study
asks whether that confidence recovers what the small panel loses.

**Alternatives rejected:**
- *A reasoning-prompted panel*: tens to hundreds of output tokens per item instead of one, which is the
  cost the question is trying to avoid.

**Consequences:** Results do not speak to reasoning-prompted panels. Correlated families (two OpenAI, two
Qwen) make the effective panel smaller than seven.

**Evidence:** `docs/PREREG.md`, `itemtriage/panel_api.py`, `itemtriage/panel_local.py`, `results/itemtriage/pilot.json`.

---

## ADR-022: Ground truth is MMLU-Redux expert annotation, and the weak-label comparison is not run

**Status:** accepted

**Context:** The comparison with a published full-panel Δℓ needs a benchmark with weak labels for every
item. The Writer release holds 1,001 flagged items only, with 12 strict weak positives for GSM-MC and 9
for MATH-MC, and GPQA treated as all correct.

**Decision:** Evaluate only on MMLU-Redux 2.0 expert labels. The primary class is a ground-truth error
(`wrong_groundtruth`, `no_correct_answer`, `multiple_correct_answers`). `expert` items are unknown and
excluded. H1b is reported as not computable.

**Alternatives rejected:**
- *Use the Writer weak labels anyway*: 21 positives cannot carry an interval worth reporting, and the
  labels came from an aggregator reading strong-model arguments, which favours the full panel.

**Consequences:** One benchmark, a 3.5% test base rate, and a precision ceiling of about a third at a 10%
budget.

**Evidence:** `reports/phase1_findings.md`, `docs/related_work.md`.

---

## ADR-023: Splits are by subject, stratified by base rate, and frozen with a hash

**Status:** accepted

**Context:** Error rates differ widely by subject (virology is far above the rest), and identical items
recur within subjects.

**Decision:** Sort subjects by primary error rate, cut them into blocks of five, and assign two of each
block to calibration and three to test with a fixed seed. Validation is chosen the same way inside
calibration. The split file is written once with a sha256 and refuses to change. Item identity is
question plus options, and no identical item crosses folds.

**Alternatives rejected:**
- *A random item-level split*: the same question could sit in both folds, and per-subject error rates
  would leak into both.

**Consequences:** 17 calibration-fit, 6 validation and 34 test subjects, with 49, 15 and 117 primary
positives.

**Evidence:** `itemtriage/splits.py`, `data/itemtriage/splits/mmlu_redux.json`.

---

## ADR-024: Ranking ties are resolved in expectation, never by row order

**Status:** accepted

**Context:** Panel scores tie often. With seven models, `disagree` takes eight values. A budget cutoff
inside a tied block makes the flagged set depend on how rows happen to be ordered.

**Decision:** Every scorer has a declared secondary key. Rows still tied on both keys and straddling a
cutoff count their expected share of positives under uniform resolution. Average precision uses the
exact expectation, computed per positive.

**Alternatives rejected:**
- *Break ties by qid or by a seeded shuffle*: the result would then depend on an arbitrary order or on
  one seed's luck.

**Consequences:** Metrics are invariant to row permutation (`tests/itemtriage/test_rank_and_irt.py`).
Routing's older scorers keep qid tie-breaks (ADR-020).

**Evidence:** `itemtriage/rank.py`.

---

## ADR-025: Labels are readable only through an allowlisted loader

**Status:** accepted

**Context:** MMLU-Redux ships its annotations (`error_type`, `correct_answer`, `potential_reason`) in the
same rows as the questions.

**Decision:** Ingest splits each row into a label-free item table and a separate label table. Only
`itemtriage.labels.load` reads the label table, and it accepts only named callers: splits, evaluation,
calibration, the supervised tier, the audit and the human check. Every prompt passes a guard that checks
the options verbatim and rejects category identifiers and annotation text. A test asserts that the
scorer, prompt and panel modules never import the loader.

**Alternatives rejected:**
- *Keep labels in the item table and rely on discipline*: one stray column in a prompt or a feature
  silently invalidates every result.

**Consequences:** 17,100 rendered prompts were audited against 302 annotation strings with no violation
(`results/itemtriage/prompt_audit.json`).

**Evidence:** `itemtriage/labels.py`, `itemtriage/prompts.py`, `itemtriage/audit.py`.

---

## ADR-026: Local models read two option orders, API models one

**Status:** accepted

**Context:** Small models have strong letter-position bias. In the pilot, the two orders gave the same
answer on 56.3% to 77.3% of items depending on the model.

**Decision:** Each local model reads the original order and one cyclic shift. Probabilities are mapped
back to the original options and averaged. API models read the original order only.

**Alternatives rejected:**
- *Permute API calls too*: it doubles the API spend for the two models with the least position bias.

**Consequences:** Local inference time doubles at no API cost. API letter bias remains, and is listed as a
threat in the preregistration.

**Evidence:** `itemtriage/prompts.py::permute`, `itemtriage/collect.py`, `results/itemtriage/pilot.json`.

---

## ADR-027: The preregistration is committed before any model output exists

**Status:** accepted

**Context:** Choices made after seeing outputs (which scorer, which IRT variant, which layers) would
inflate any reported difference.

**Decision:** `docs/PREREG.md` was committed before the first panel call. It fixes hypotheses, scorers,
tie keys, metrics and decision rules. The evaluator refuses to touch test unless that file is tracked and
unmodified. The first test evaluation writes `results/itemtriage/unblinding.json`, and any later run under
a different commit is flagged as a deviation.

**Alternatives rejected:**
- *Register only before test evaluation*: pilot and validation results could then shape the registered
  design.

**Consequences:** Anything the preregistration did not specify is reported as a clarification, such as
the out-of-fold probe scores in H2.

**Evidence:** `docs/PREREG.md`, `itemtriage/evaluate.py::prereg_commit`, `tests/itemtriage/test_guards.py`.

**What the timestamps prove, added 3 December 2026.** The order rests on git commit dates, and the author
sets those. `docs/PREREG.md` is dated 2 October 2026 03:45 IST (`94cf613d`, now `517704ca`), Amendment 1 is dated 14:42 the
same day (`644203f6`, now `cef728a3`), and the panel outputs are dated 3 October (`5fcc14f6`, now `4460b4a1`). The first timestamp that someone
else recorded is a GitHub Actions run on 19 October, after unblinding. Study 2 is weaker on this point.
`docs/PREREG_2.md` (`069ffd71`, now `1b9b3172`) carries the same second as the matrix commit before it (`f9000507`, now `550fcc42`), which
already held the platinum GSM8K labels, and nothing was pushed until 23 November 23:53 UTC, after the results.
The Study 2 IRT fits are label-free and may have started before the preregistration was committed. Several
commits share a second because commits were batched at the end. Nothing here shows that a
result came first. It also cannot rule it out. Future studies push the preregistration on its own, and wait
for a CI run to record it, before any model call.

---

## ADR-028: The routing risk lane's fixed sequence could not pass, and itemtriage starts it at 10% coverage

**Status:** resolved for routing by ADR-034. The itemtriage part stands.

**Context:** `routing.calibrate.calibrate_risk` runs Learn-Then-Test as a fixed sequence over 200 score
quantiles, starting at the lowest score and stopping at the first threshold whose Hoeffding bound
exceeds alpha. For a score without ties at its minimum, the first threshold accepts one item, so its
bound, risk + sqrt(ln(1/δ) / 2), is above 1 at δ = 0.10 and the sequence stops there. On routing's calibration
split, four of the five scorers accept exactly one item at their first threshold, so for them the
function could not return a threshold whatever the error rate. `consistency_k3` accepts 31 tied items
there, which still puts the bound at least 0.19 above the observed risk. The function can only qualify
when many items tie at the lowest score. On itemtriage's calibration set the required-n table says alpha 0.05 at 90% coverage needs 1,509
items, fewer than the 2,288 available, yet the function returned nothing.

**Decision:** Routing's function stays as it is, because changing routing behaviour is out of scope, and
its reported risk-lane results are read as "not tested" rather than "no threshold exists". itemtriage
reports the preregistered call unchanged, and beside it a declared post-unblinding deviation that starts
the same fixed sequence at 10% coverage (`itemtriage.calibrate.ltt_from_coverage`). The coverage targets do
not depend on labels, so the sequence is still fixed in advance and FWER control holds.

**Alternatives rejected:**
- *Silently swap in the corrected sequence*: it would hide that the preregistered implementation could not
  qualify.

**Consequences:** The routing report's statement that the risk lane found no cutoff because of the base
rate is incomplete. For four of its five scorers the sequence could not have qualified at any base rate. Fixing routing means changing
`calibrate_risk` and regenerating the routing outputs, which is left as a separate change.

**Evidence:** `routing/calibrate.py::calibrate_risk`, `itemtriage/calibrate.py`, `results/itemtriage/calibration.json`.

---

## ADR-029: CI installs from pyproject on Python 3.11, with heavy dependencies in extras

**Status:** accepted

**Context:** The only CI run failed at install. The workflow used Python 3.10, and the pins `numpy==2.3.5`,
`pandas==3.0.1` and `scipy==1.17.1` need 3.11 or newer. In a clean env built from `pyproject.toml` the
itemtriage tests also failed on `pyarrow`, which nothing declared, and the hv2 and v1 tests failed on `h5py` and
`halluscope_core`.

**Decision:** `requires-python >=3.11`. `pyarrow` is a core dependency. `sentence-transformers` moves to a `score`
extra, ingest needs go to `ingest`, and the GPU stack goes to `gpu`. CI installs `.[test,score]` with CPU torch,
runs ruff and every test, regenerates the routing and itemtriage reports from committed results, and fails on any
byte difference.

**Alternatives rejected:**
- *Lower the pins to support 3.10*: the committed results were produced with these versions.
- *Skip the routing pipeline test in CI to avoid torch*: it is the only end-to-end routing test. CPU torch keeps
  the install small enough.

**Consequences:** A user who only runs itemtriage on CPU does not install torch. CI downloads the SBERT model
(`all-MiniLM-L6-v2`) for the routing pipeline test, so CI needs network access to the Hugging Face hub.

**Evidence:** `.github/workflows/ci.yml`. A fresh uv env built from `pyproject.toml` passes 36 of 36 tests and
regenerates every tracked report byte for byte.

---

## ADR-030: A subject-mean baseline separates subject signal from item signal

**Status:** accepted

**Context:** Splits are by subject and 16 of 34 test subjects hold no primary positive. A score that only
recognises bad subjects would still look useful. The test fold was already unblinded, so this check is
exploratory.

**Decision:** Two label-free scorers in `itemtriage/explore.py`. `subject_mean` gives every item the mean `conf_w`
of its subject, with no secondary key, so ties inside a subject resolve in expectation (ADR-024). `within_subject`
is `conf_w` minus `subject_mean`. Both are reported beside `conf_w`, `disagree` and `length`, on all test items
and with virology excluded, with a per-subject recall table.

**Alternatives rejected:**
- *Break `subject_mean` ties with `conf_w`*: at the cutoff the item-level ordering would pick which items of a
  subject get flagged, so the baseline would no longer be subject-only.
- *Subject fixed effects in a regression*: needs labels inside the scorer.

**Consequences:** The subject mean tracks difficulty, not error rate. At 10% it flags 300 of 338 items in
subjects with no positives, and its precision is 0.3% [0.0, 0.9]. The within-subject residual is no better
than `length` (−1.2 points [−4.4, +2.4]), because in virology, where 41 of 100 items are flawed, the flawed
items raise the subject mean and their residuals shrink. `conf_w` flags 34 virology items and finds 61% of
their positives, while neither component flags a single virology item. Outside virology, `conf_w` precision at 10%
is 5.8% [3.4, 8.5] against 5.2% [2.7, 7.6] for `length`.

**Evidence:** `results/itemtriage/explore.json`, the exploratory section of `reports/itemtriage_report.md`.

---

## ADR-031: Study 2 uses the tinyBenchmarks leaderboard matrix, filtered to one model per agreement cluster

**Status:** accepted

**Context:** Study 2 needs many models answering every MMLU-Redux item, with a spread of ability. On that date the OpenAI
API panel still could not run, and the local GPU runs one small model at a time. Candidate sources were checked on 23 November 2026.
`evaleval/EEE_datastore` has no MMLU per-sample files. `Writer/IRT-mislabeled-items` has no MMLU items. The Open
LLM Leaderboard v1 detail files have per-choice log-likelihoods, but at about 20 MB per model and no licence
statement. The tinyBenchmarks `lb.pickle` holds binary correctness for 395 of those models on all 14,042 MMLU rows
and 1,319 GSM8K rows, in one 90 MB MIT-licensed file.

**Decision:** Correctness comes from `lb.pickle`, pinned by commit and sha256 and loaded with a restricted
unpickler that accepts only numpy array reconstruction. The leaderboard detail files of one reference model give
the row text that joins rows to MMLU-Redux with the Study 1 identity rule. 5,690 of 5,700 items match. One model per
cluster at 95% pairwise agreement on calibration-fit subjects is kept (335 models). Per-choice log-likelihoods are
fetched separately and used only for `conf` and `conf_w`, and a model's P(key) is kept only if its detail run
matches the matrix on right versus wrong for at least 95% of items.

**Alternatives rejected:**
- *Detail files for everything*: about 8 GB and hours of downloads, with no licence statement, for a signal that
  only two scorers use.
- *Tag-based lineage from model cards*: 344 of 395 cards have no `base_model` tag, and 57 repos are deleted.
- *Keep all 395 models*: near-duplicate merges would count as independent panel members.

**Consequences:** The leaderboard regime (5-shot, log-likelihood) differs from Study 1's panel (zero-shot letters),
so the two are never pooled. One ability factor still dominates the correlation matrix, so the effective number of
independent models is well below 335. Many top leaderboard entries were tuned on the leaderboard itself, which may
include memorised MMLU keys.

**Evidence:** `itemtriage/matrix.py`, `data/itemtriage/matrix/manifest.json`, `docs/PREREG_2.md`.

---

## ADR-032: Study 2 evaluates every panel draw against all 2,000 resamples at once, nested over draws

**Status:** accepted

**Context:** Study 2 has 715 panels and up to eight scorers each. Every cell with random draws needs a nested
bootstrap: items outer, draws inner. Calling `rank.precision_at` and `rank.average_precision` per resample would
take days. A first vectorised version that reduced every tie block took about 2 seconds per score vector for AP.

**Decision:** Each score vector is ranked once. A resample is a vector of item multiplicities, and one
cumulative sum per resample gives the weight and positive count before any position. Precision touches only the
block at the cutoff, and AP only the blocks holding positives, using the exact expected-AP formula with harmonic
numbers. Ties resolve in expectation exactly as in `itemtriage.rank` on the expanded data, and tests check equality
with `rank` on random data with and without ties. A row of ones is prepended to the weights, so the point estimate
comes from the same code. Study 2 scorers have no secondary tie key, so ties resolve in expectation (ADR-024).

**Alternatives rejected:**
- *A secondary tie key such as `length`*: with k = 3, `disagree` takes four values, so the tie key would decide much
  of the ranking and add its own signal to the size comparison.
- *Fewer resamples or fewer draws*: the preregistration fixes 2,000 and 50.

**Consequences:** About 0.2 seconds per score vector for the main metrics, and about half a second with the
virology and within-subject variants. The full evaluation took 28 minutes on 8 processes from the cached IRT fits,
so CI can rerun it and check the bytes. The IRT fits themselves took about an hour on 8 processes and are refit
only with `study2 --refit-irt`.

**Evidence:** `itemtriage/study2.py`, `itemtriage/panels.py`, `tests/itemtriage/test_study2.py`.

---

## ADR-033: Judge A is gpt-4.1-mini, so the escalation model never grades its own answers

**Status:** accepted. Supersedes the judge choice in ADR-017.

**Context:** Routing's correctness labels came from two blind judges, `gpt-4o` and `gpt-4.1`. `gpt-4o` is also the
strong model in the cascade, so every "all strong" and escalation number partly came from a model grading its own
answers. Both are OpenAI models, a shared-provider limitation.

**Decision:** Judge A becomes `gpt-4.1-mini` (priced from OpenAI's model page on 24 November 2026). It re-judged all
924 calibration and test rows, with the calibration split run first as the pilot. The `gpt-4o` verdicts are
archived in `data/routing/*_labels_judge_a_gpt-4o.csv` and the previous results in
`results/routing_judges_gpt-4o_gpt-4.1/`. `python3 -m routing.cli judge-change` reports agreement and every cascade
number before and after.

**Alternatives rejected:**
- *A GPT-5 family judge*: these models do not accept temperature 0 or `max_tokens`, so labels would not be
  deterministic under the existing judge call.
- *`gpt-4o-mini`*: it is the cheap model whose answers are graded.
- *Keep `gpt-4o`*: the self-grading problem stays.

**Consequences:** On test, the new consensus agrees with the old one at kappa 0.912 [0.879, 0.943]. Cascade error
rates moved by at most 2.4 points. Fix rates, each on 15 to 47 escalated errors, moved by up to 10.7 points. Both
judges are still OpenAI models from one family, which share failure modes. OpenAI lists `gpt-4.1-mini` as
deprecated, so a future rerun may need a new judge, and the archive keeps every past verdict.

**Evidence:** `reports/routing_judge_change.md`, `results/judge_change.json`.

---

## ADR-034: Routing's Learn-Then-Test sequence starts at 10% coverage

**Status:** accepted. Resolves the routing half of ADR-028.

**Context:** ADR-028 showed that `routing.calibrate.calibrate_risk` started its fixed sequence at the single lowest
score. One accepted row puts the Hoeffding bound above 1, so for four of five scorers the sequence failed its first
test on any data, and the risk lane's "no threshold" meant "not tested".

**Decision:** Routing's calibration passes `start=0.10`, so the same fixed sequence of 200 thresholds begins at the
10% coverage quantile, as itemtriage's declared fix already does. The grid depends only on scores, never on
labels, so family-wise error control is unchanged. The default `start=None` keeps the original behaviour, because
itemtriage's preregistered H3 call must keep reproducing.

**Alternatives rejected:**
- *Change the default*: itemtriage's recorded preregistered result would no longer reproduce from its code.
- *Start lower, for example at 1%*: at n=160 that is 2 rows, and the bound is again uninformative.

**Consequences:** At n=160 the result does not change: no scorer qualifies at any alpha, and the result files are
byte-identical. At 10% coverage the sequence accepts 16 rows, whose Hoeffding margin at delta 0.10 is
sqrt(ln(10) / 32), about 0.27, which with a 47% base error rate leaves no alpha in reach. The answer is now a
statement about the data, not about the code. ADR-035 adds calibration rows to test it.

**Evidence:** `routing/calibrate.py`, `results/calibration.json`.

---

## ADR-035: Routing calibration grows from 162 to 862 questions

**Status:** accepted

**Context:** At n=160 no Learn-Then-Test threshold qualified even after ADR-034, because 16 rows at 10% coverage
carry a Hoeffding margin of about 0.27. The required-n table said a guarantee needs hundreds of labelled rows. The
HaluEval file behind the test split holds 1,000 questions, and the test split uses 300.

**Decision:** The other 700 HaluEval questions join the calibration split. The original 162 questions stay first
and unchanged, and the test split is unchanged and disjoint (checked by id and question text). The new questions
went through the same generation, both judges (ADR-033) and scoring. A 300-question pilot ran first. The new
calls cost $0.62 for the pilot and $0.82 for the rest, which took the repository total to $7.18 of the $25 cap.
`length_residual` is refit on the larger split, so its test scores change. `python3 -m routing.cli
calibration-change` compares the risk lane at both sizes, and the judge comparison stays pinned to the 160-row
snapshots.

**Alternatives rejected:**
- *A separate calibration split*: two calibrations for one deployment would need a rule for choosing between
  them, and the larger one is strictly more informative.
- *Fewer new rows*: the required-n table already showed 160 was an order of magnitude short.

**Consequences:** With 828 rows that have a consensus label, `p_true`, `mean_logprob` and `min_k_logprob` qualify at
alpha 0.2, and no scorer qualifies at 0.1 or 0.05. `p_true` accepts 48.9% of calibration rows. On test it accepts
44.9% [39.3, 50.7] at a risk of 20.9% [14.8, 28.7]. The calibration questions now mix the 162 original items with
HaluEval items, and the logprob scorers' accepted share drops from about 11% to 14% on calibration to about 7% on
test, a drift the cutoff-drift table records. Budget-policy test results do not depend on calibration, so they are
unchanged for every scorer except `length_residual`, whose fit moved.

**Evidence:** `reports/routing_calibration_change.md`, `results/calibration_change.json`, `results/calibration.json`.

---

## ADR-036: The response cache is keyed by item hash, model snapshot and prompt version

**Status:** accepted

**Context:** A production run must be reproducible from stored responses and must never pay twice for the same
call. The study keys its raw files by `item_id` alone (`panel_api.done_ids`). That key cannot tell an edited item
from the original, a new model snapshot from the old one, or a changed prompt from the one that produced the
cached answer. In the study's API pass, every call to `gpt-4o` was served by one dated snapshot, but the backend
fingerprint took 9 values over 5,700 calls, and `gpt-4o-mini`'s took 41 (`results/itemtriage/api_snapshots.json`).

**Decision:** `itemtriage run` keys each cached response by `(item_hash, model_snapshot, prompt_version)`.
`item_hash` is `ingest.text_hash(question, options)`, so an edit to the text or the options is a new key. The
snapshot is the dated model name from the panel file, and the run records the fingerprint the provider
returned beside each response. The cache is append-only JSONL in the run's output folder.

**Alternatives rejected:**
- *`item_id` alone*: a reused id silently serves a stale answer after an edit or a model change.
- *Including the fingerprint in the key*: the provider sets it and it changes within one pass, so every run
  would miss the cache. It is recorded, not keyed.

**Consequences:** A rerun on the same items, panel and prompt makes no calls. Changing any of the three forces new
calls for exactly the affected items.

**Where it breaks:** a provider can change weights under a fixed snapshot name. The key cannot detect that. The
recorded fingerprint can, which is why monitoring watches the fingerprint mix (SYSTEM_DESIGN section 8).

**Evidence:** `itemtriage/run.py`, `tests/itemtriage/test_run.py`, `results/itemtriage/api_snapshots.json`.

---

## ADR-037: Panel providers are chosen for confidentiality first and cost second

**Status:** accepted

**Context:** A private benchmark is worth less once its items reach a provider's training data or logs. OpenAI's
data-controls page (read 3 December 2026) says abuse-monitoring logs are "retained for up to 30 days" by default,
and zero retention needs OpenAI's prior approval. The study's API pass used the default terms.

**Decision:** A client panel uses only endpoints whose terms exclude training on and retention of client items,
meaning an approved zero-retention organisation, or models the team hosts itself. `itemtriage run` defaults to
local models. An API provider runs only when the panel file sets `confidential: false`, which is a statement
that the items may leave the boundary.

**Alternatives rejected:**
- *The cheapest provider*: cost is small beside expert time (SYSTEM_DESIGN section 6), so it should not decide
  where client items go.
- *Any API with training opted out*: opting out of training still leaves the retention window.

**Consequences:** The confidential panel tested here is the weaker one. On the Study 1 test fold at a 10% budget,
the local five-model `conf_w` reaches 13.0% precision and the two-model API `conf` reaches 17.8%. In expert time,
this local panel needs more expert-minutes per error found, and SYSTEM_DESIGN section 6 gives the paired
difference as the generated "cost of confidentiality" line. The gap describes these five small local models, not
confidentiality in general. A stronger self-hosted panel is untested. The API figure is exploratory and
post-unblinding.

**Where it breaks:** if no zero-retention organisation is available and local hardware is small, the panel
stays weak. The remedy is a larger self-hosted model, which costs GPU time that this repository never logged.

**Evidence:** `docs/SYSTEM_DESIGN.md` section 3 and 6, `results/system_design_numbers.json`,
`results/itemtriage/explore.json` (`confidentiality_cost`).

---

## ADR-038: The budget policy is a global quantile by default, per stratum on request

**Status:** accepted

**Context:** Flaws cluster by topic. Virology holds 41 of the 117 test errors in Study 1. A global budget follows
the errors, and a per-stratum budget spreads review evenly.

**Decision:** `itemtriage run` flags the top `ceil(budget × n)` items of the batch by default. `--per-stratum`
gives each stratum its own `ceil(budget × n_stratum)`.

**Alternatives rejected:**
- *Per stratum by default*: measured on the Study 1 test fold at a 10% budget (exploratory, post-unblinding,
  `results/itemtriage/explore.json` `budget_policy`), per-subject precision minus global precision is
  -5.3 [-8.4, -2.7] points for Study 1 `conf_w` and -6.5 [-10.5, -4.1] points for the seven-model `conf_w`.
  With virology excluded the two policies are level: -0.6 [-2.4, +0.6] and +0.3 [-1.7, +1.3] points.

**Consequences:** The default finds the most errors per review hour when errors cluster, and it costs nothing
when they do not.

**When per stratum is right:** the client needs every stratum audited, for example a release gate that requires
each subject's items to be read, or strata that ship to different customers. It also suits a batch whose
strata are small enough that a global quantile would leave some unreviewed by chance. The cost is the
precision gap above.

**Evidence:** `itemtriage/explore.py::budget_policy`, `reports/itemtriage_report.md`.

---

## ADR-039: Diagrams are generated as SVG and Excalidraw from one source

**Status:** accepted

**Context:** The architecture diagrams existed only as `.excalidraw` JSON, which GitHub shows as raw text. The
study diagram also drifted from the code: it said the API panel never ran.

**Decision:** `scripts/diagram.py` writes both an SVG and an Excalidraw file from one list of boxes, arrows and
regions. Arrows are computed from box edges, so they stay bound. A layout check refuses text that overflows its
box, overlapping boxes, and fonts below 14 px at the README's 840 px width. CI regenerates all three diagrams
and fails on a byte difference.

**Alternatives rejected:**
- *Hand-drawn PNGs*: they cannot be diffed or regenerated, and nothing catches stale text.
- *Rendering Excalidraw in a headless browser*: a heavy dependency for three static pictures.

**Where it breaks:** the fit check estimates glyph width, so an unusual font can still overflow. Text gets a
15% margin, and a human checks each change in the rendered README.

**Evidence:** `scripts/diagram.py`, `tests/test_diagrams.py`.

---

## ADR-040: `itemtriage run` reads JSONL with a schema version and scores with `conf` when it can

**Status:** accepted

**Context:** Ingest was hard-wired to MMLU-Redux, so nobody could run the method on their own items.

**Decision:** `itemtriage run` reads one JSON object per line: `schema_version`, `id`, `question`, `options`,
`key` and an optional `stratum`. The run refuses an unknown schema version, a duplicate id or a key outside the
options. The scorer is `conf` when every panel model returns option probabilities, and `disagree` otherwise, each
with the study's tie key.

**Alternatives rejected:**
- *CSV*: the options are a list, and CSV turns that into quoting rules.
- *Parquet*: nobody writes it by hand, and the input is meant to be hand-checkable.
- *`disagree` always*: with few models it takes few values and leaves the ranking to ties. In Study 2, one random
  leaderboard model reaches 10.9% precision at 10% with `conf` and 5.3% with `disagree` (exploratory,
  post-unblinding, `reports/itemtriage_report.md`).

**Where it breaks:** a provider that returns no probabilities forces `disagree`, which is weak for small panels.
The run says which scorer it used in its manifest.

**Evidence:** `itemtriage/run.py`, `tests/itemtriage/test_run.py`, `examples/`.

---

## ADR-041: CI runs a fast job on every push and the full determinism job nightly and on demand

**Status:** accepted

**Context:** The single CI job reran Study 2 on every push. On PR #4 it took 28 to 35 minutes, so a docs fix waited
half an hour for a result that could not change.

**Decision:** `ci.yml` runs on every push and pull request. It runs lint, the tests not marked `slow`, the three
diagram scripts, the back-of-envelope script and the reports regenerated from cached results, then fails on any
byte difference. `ci-full.yml` runs on every pull request into `main`, nightly and on demand. It is the old job:
slow tests, the exploratory step, the API point, Study 2, and a byte check over every generated file. The
pull_request trigger matters because GitHub registers a workflow that only has `workflow_dispatch` and `schedule`
triggers once it is on the default branch, so without it the full job could not run before the first merge.

**Alternatives rejected:**
- *The full job on every push*: half an hour per commit.
- *Dropping Study 2 from CI*: the determinism claim would then cover only part of the results.

**Where it breaks:** every push to a pull request into `main` waits about half an hour for the full job. A change
pushed straight to a branch with no pull request is checked only by the fast job until the nightly run.

**Evidence:** `.github/workflows/ci.yml`, `.github/workflows/ci-full.yml`, `CONTRIBUTING.md`.

---

## ADR-042: A shared response cache keys by tenant

**Status:** accepted. Amends ADR-036 for a shared store.

**Context:** ADR-036 keys the cache by `(item_hash, model_snapshot, prompt_version)`. Today each run keeps its
cache in its own output folder, so two clients never share one. A production cache would be a shared store, and
there a content-addressed key lets one client's run hit another client's cached response for identical text.

**Decision:** A shared cache store keys by `(tenant_id, item_hash, model_snapshot, prompt_version)`. A response is
never served across tenants, even for identical item text. Per-run folders, the built case, already meet this.

**Alternatives rejected:**
- *A global content-addressed cache*: it saves calls on duplicated items, but a cache hit reveals that another
  client holds the same item, and a shared entry ties one client's data to another's deletion request.

**Consequences:** Two tenants with the same item each pay for its calls. Duplicates across clients are rare in
private benchmarks, so the cost is small.

**Where it breaks:** a client that runs several tenants on purpose, for example two teams sharing one benchmark,
needs an explicit shared tenant id rather than an exception to the rule.

**Evidence:** `docs/SYSTEM_DESIGN.md` section 3.1, `itemtriage/run.py`.

---

## ADR-043: Cross-subject budget allocation by a label-free estimate of each subject's error rate

**Status:** accepted 2026-12-04, before any allocation result was computed. Exploratory: the test fold was
unblinded on 2 October 2026.

**Context:** Study 1's gain sits mostly in one subject, virology. A global quantile spends the whole budget
wherever scores are high. A per-subject quantile spends the same share everywhere. A middle policy gives each
subject a budget in proportion to its estimated error rate times its size.

**Decision:** For a batch of n items and a budget of 10%, k = ceil(0.1 n) items are flagged in total. Subject s
gets a quota proportional to r_s * n_s, where r_s is a label-free estimate of its error rate. Quotas are
rounded by largest remainder so they sum to k exactly. A quota above n_s is capped at n_s and the rest is
shared again over the other subjects. Remainder ties go to the subject that sorts first by name. Inside each
subject, items are ranked by `conf_w` with `conf` as the tie key, and a tie at a subject's cutoff resolves in
expectation, as in `itemtriage.rank`. Three estimators of r_s, fixed now:

- (a) `mean_conf_w`: the subject's mean `conf_w`.
- (b) `share_above_p90`: the share of the subject's items whose `conf_w` is above the batch's 90th percentile
  of `conf_w` (numpy linear interpolation).
- (c) `share_confident_other`: the share of the subject's items where the panel's top option (largest mean
  probability over the five local models) is not the key and has a mean probability of at least 0.5.

The estimator is chosen on the validation fold only, by precision at 10%, with ties going to the earlier letter.
The choice is recorded below and then evaluated once on the test fold, against the global ranking, the
per-subject budget (ceil(0.1 n_s) per subject) and `length`.

Known before any result: under (b) the quotas equal the count of items above the batch's 90th percentile in each
subject, so (b) reproduces the global ranking up to rounding and ties.

**Alternatives rejected:**
- *Estimating r_s from labels on another fold*: subjects do not repeat across folds, so there is nothing to carry.
- *Choosing on the test fold*: forbidden.

**Consequences:** The validation fold has 6 subjects and 15 primary positives, so the choice rests on little
data. It is a declared, label-free procedure, not a tuned one.

**Where it breaks:** a batch with one subject reduces every allocation to the global ranking.

**Choice (2026-12-04, validation fold only, 597 items, 15 primary positives, 6 subjects):** precision at 10% was
8.3% for (a), 8.3% for (b) and 6.7% for (c). (a) and (b) tie, and the tie rule picks the earlier letter.
Chosen on validation: `mean_conf_w`.

**Evidence:** `itemtriage/allocate.py`, `results/itemtriage/allocation.json`.

---

## ADR-044: An open-weight API panel through OpenRouter, with a fixed floor for missing letters

**Status:** accepted 2026-12-04, before any OpenRouter response was parsed. Exploratory: the MMLU test fold was
unblinded on 2 October 2026.

**Context:** The confidential local panel needs 4.1 more expert-minutes per error found (15.4 against 11.3) than the gpt-4o panel. A
client could instead self-host a large open-weight model. This study serves such models through OpenRouter.
Providers return different numbers of top log probabilities, and a letter can be absent from the list.

**Decision:**
- Models, from OpenRouter's live list on 2026-12-04: `meta-llama/llama-3.3-70b-instruct` and
  `qwen/qwen3-235b-a22b-2507`. Both are open-weight instruct models of 70B parameters or more that list
  `top_logprobs` and answer without a reasoning phase.
- Request: the `mc-v1` prompt, temperature 0, one output token, `top_logprobs` 20, seed 42, two option orders
  (shifts 0 and 1, as the local panel), and `provider.require_parameters: true` so only providers that support
  every requested parameter serve the call. The serving provider is logged per response.
- A response with fewer than 5 top log probabilities is dropped, and that item and order is redone once.
- Letter distribution: letter tokens present in the list are pooled by logsumexp, as in `itemtriage.parse`. Each
  missing letter gets a fixed floor probability of 1e-6. The letters are then renormalised. The two orders are
  averaged in probability space.
- Fair comparison: the cached gpt-4o and gpt-4o-mini responses are re-parsed with their top list truncated to K,
  the smallest list length among the accepted OpenRouter responses, and the same 1e-6 floor. No new OpenAI calls.
- If no provider returns log probabilities, the panel answers by top letter only and `disagree` is reported for
  it, the gpt-4o panel and the local panel.

**Alternatives rejected:**
- *The lowest returned probability as the floor*, the Study 1 rule: it depends on how many tokens a provider
  returns, so it would differ across providers and across the comparison.

**Consequences:** OpenRouter serves a model with whatever weights and quantisation the chosen provider runs. The
result predicts a self-hosted panel only if the weights and quantisation match.

**Where it breaks:** a provider that changes quantisation mid-run. The provider is logged per response so this can
be checked.

**Evidence:** `itemtriage/panel_openrouter.py`, `itemtriage/stronger.py`.

---

## ADR-045: Planted wrong keys for Study 3 code items

**Status:** accepted 2026-12-05, before any model output for Study 3 existed.

**Context:** EvalPlus documents real errors in MBPP and HumanEval, but there may be too few in one split to test a
ranking. Planted errors give a controlled second label set.

**Decision:** A plant is a wrong key: the reference solution and its tests agree with each other but not with the
task text, so a check that the reference passes its tests cannot catch it.

1. Eligible tasks: not a real positive (`itemtriage.code_labels`), with at least one flat assertion unit
   (`assert f(args) == expected`).
2. Eligible tasks are visited in a seeded order (sha256 of `42|task_id`). For each, up to 20 mutants of the
   reference come from `itemtriage.mutate` with seed 42, in their seeded order.
3. For a mutant, the sandbox computes the mutant's value of every flat unit's call. Each flat unit's expected
   value is rewritten to `repr` of that value when `repr` round-trips through `ast.literal_eval`; otherwise that
   unit keeps its original expected value. Non-flat units are kept as they are.
4. The plant is kept only if at least one expected value changed and the mutant passes every unit of the
   rewritten tests in the sandbox. Otherwise the next mutant is tried, then the next task.
5. Exactly 30 plants in the dev split and 30 in the test split. The planted copy (mutant reference and rewritten
   units) replaces the task's reference and tests in Study 3. The original tests are never modified. Which tasks
   are planted is stored in the code label store, read only through `itemtriage.labels.load_code`.

**Scope:** plants cover one error class, a wrong reference with tests that match it. They may be easier or harder
to find than real errors: a one-operator mutation can change outputs on every input, or on very few.

**Alternatives rejected:**
- *Editing only the expected values*: then the reference fails its own tests, which a grader check catches for
  free, so it measures nothing beyond 4.1.

**Evidence:** `itemtriage/plant.py`, `data/itemtriage/code/planted.jsonl`.

---

## ADR-046: Canonical values for comparing code outputs

**Status:** accepted 2026-12-05, before any Study 3 sample was run.

**Context:** `output_agree` compares what model samples return for a flat unit's call with the unit's expected
value. Python values that are equal can print differently (`1.0` and `1.0000000001`, a set in any order, a tuple
and a list).

**Decision:** Values are serialised inside the sandbox by `code_exec.CANON`: floats to 9 significant digits
(NaN as `"nan"`), tuples as lists, sets sorted by their JSON form, dict keys as strings, anything else as its
`repr`. Two outputs agree when their serialisations are equal. A call that raises gives no value and is skipped.

**Consequences:** Tuple and list outputs count as equal, as `==` would not. Floats that differ past 9 digits
count as equal; MBPP's tolerance asserts are not flat units, so this does not touch them.

**Evidence:** `itemtriage/code_exec.py`.

---

## ADR-047: Study 3 labels, split and preregistration freeze

**Status:** accepted 2026-12-05.

**Context:** Study 3 needs real labels for code tasks, a split with enough positives to confirm anything, and a
preregistration that is fixed before the test run although the commits are made at the end.

**Decision:**
1. Real labels come only from what EvalPlus changed (`itemtriage/code_labels.py`, `docs/LABELS_CODE.md`):
   tasks MBPP+ removed, references EvalPlus changed that fail EvalPlus's test, and original units that
   EvalPlus's reference fails. A timeout is not evidence.
2. The split was chosen from label counts only: test = MBPP (101 of 427 positive), dev = HumanEval (17 of 164).
3. `docs/PREREG_3.md` is frozen by writing its sha256 to `results/itemtriage/prereg3_freeze.json` and stamping
   that file with OpenTimestamps before the test run. `code_eval.run("test")` refuses to run if the hash differs.

**Alternatives rejected:** A random split across both datasets would mix two test styles in each split and
leave fewer positives for the confirmatory test. The freeze is a sha256 with an OpenTimestamps
proof rather than a commit, for the reason in ADR-027.

**Evidence:** `data/itemtriage/code/labels.parquet`, `results/itemtriage/prereg3_freeze.json`.

---

## ADR-048: Local quantisation for Study 3: NF4 for the coders, GGUF for the 7B multiple-choice panel

**Status:** accepted 2026-12-05, before the PREREG_3 freeze.

**Context:** The plan ran Qwen2.5-Coder 3B and 7B as AWQ checkpoints, and the fallbacks for
Qwen2.5-7B-Instruct were AWQ, then GGUF. NF4 on the 7B peaked at 5.74 GB in the smoke test, over the 5.5 GB
gate. transformers 5.7 loads AWQ only through `gptqmodel` 5 or later, which ships as a source build, and a dry
run of its install would change torch, transformers and numpy.

**Decision:**
1. No AWQ. The coders run in bitsandbytes NF4 from their fp16 checkpoints (`itemtriage/codegen.py`). There is no
   memory gate for code generation; the 7B peaked at 5.38 GiB allocated and ran to completion.
2. The 7B multiple-choice panel runs the official Q4_K_M GGUF through llama.cpp (`itemtriage.gpu.GGUFModel`,
   llama-cpp-python 0.3.19 cu124 wheel, CUDA 12 runtime from pip), with every layer on the GPU. It used
   4,786 MiB by nvidia-smi, under the gate. Last-token logits come from `llama_get_logits_ith`.

**Alternatives rejected:** Building gptqmodel against the pinned torch (long CUDA compile, version drift).
Quantising the LM head under NF4 to pass the gate (not one of the listed fallbacks).

**Evidence:** `results/itemtriage/prereg3_freeze.json` (snapshots), `results/itemtriage/stronger.json`,
`docs/worklog_study3.md`.

---

## ADR-049: The sandbox grader and the candidate are separate processes, and a pass needs a token

**Status:** accepted 2026-12-11, after the Study 3 test evaluation.

**Context:** The sandbox joined a model's solution and its test in one program and read the exit code. A solution
that called `sys.exit(0)` at import passed without running an assertion. It could also overwrite the harness in
`/work`, patch a builtin, or return an object that equals everything.

**Decision:**
1. The test runs in a grader process and the solution in another, each under a new random user id in one container
   per batch. They exchange JSON over a socket pair. The grader rebuilds plain values and compares those.
2. The host makes a random token per job. The grader sends it only after the last assertion. The host rejects any
   verdict without the job's own token.
3. The harness is passed as text to the interpreter and is never a file in the container. Each job gets a new work
   folder, and every process and file of its user id is removed after it.
4. A helper that the test calls comes from the task's reference, not from the solution. Dataset code, including
   mutants of a reference, is trusted and still runs as one program.
5. Six attacks join the null submissions in the grader checks: an early `sys.exit`, an early `os._exit`, overwriting
   the harness, printing a fake marker, an object that equals everything, and patched builtins.

**Alternatives rejected:**
- *Only check for a marker printed after the assertions*: the solution shares the process, so it can read the marker
  or replace `print`.
- *One container per job*: about 100,000 container starts for Study 3, for isolation that user ids already give.

**Consequences:** `data/` is frozen, so the committed Study 3 runs stay as they are. `scripts/sandbox_recheck.py`
reran every sample, check and mutant in the new sandbox and compared them. The result is in
`results/itemtriage/sandbox_recheck.json`. A returned value that is not plain data, such as a generator, reaches the
test as an opaque object that supports iteration only.

**Evidence:** `itemtriage/sandbox.py`, `itemtriage/sandbox_harness.py`, `tests/itemtriage/test_sandbox_adversarial.py`.

---

## ADR-050: A subject-cluster bootstrap is reported beside the item-level one

**Status:** accepted 2026-12-11, after unblinding. Exploratory.

**Context:** PREREG.md fixed a bootstrap over items. The split is by subject and the errors cluster in a few subjects,
with virology holding over a third of them. Resampling items treats each error as independent, which makes the
interval too narrow as a statement about new subjects.

**Decision:** `evaluate` also resamples whole subjects, each with all of its items, 2,000 times with seed 42, for every
Study 1 scorer and every paired difference, and for `conf_w` minus `length`. Both intervals are shown and named. The
item-level one stays the preregistered one, and H1a is still decided by it.

**Alternatives rejected:**
- *Replace the item-level interval*: that would change a preregistered analysis after seeing the results.
- *Resample items again inside each drawn subject*: it adds item noise on top of the subject draw and does not change
  what the interval is about.

**Consequences:** The headline interval becomes much wider. The text says so next to the headline.

**Evidence:** `itemtriage/evaluate.py`, `results/itemtriage/evaluation.json`.
