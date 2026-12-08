# itemtriage Study 3 preregistration: code benchmarks

Frozen before any test-split metric is computed. Its sha256 is written to
`results/itemtriage/prereg3_freeze.json` and timestamped with OpenTimestamps (`.ots` beside it), because the
commits of this work are made together at the end. `itemtriage/code_eval.py` refuses the test split unless this
file still matches that hash. Any later change is a deviation and is recorded with its reason in
`results/itemtriage/study3.json` and in the report.

## Question

Studies 1 and 2 ranked multiple-choice items. Code items differ: the key is a reference solution plus tests,
and a sandbox can run model solutions against each test. Can cheap model samples, run against a task's own
tests, rank the tasks with a wrong reference or a wrong test first, at a fixed review budget? And what does
keeping the items off third-party APIs cost?

## What has already been seen

- **Real labels and their counts.** The EvalPlus evidence and the label counts per dataset (MBPP 101 of 427,
  HumanEval 17 of 164) were seen before this file was written. The split was chosen from those counts only.
- **Dev split.** Every scorer was computed and evaluated on the dev split (HumanEval) to check the code
  (`results/itemtriage/study3_dev.json`), first with the API models only and then with all five models. Nothing
  in this file was tuned on it: the scorers, tie keys and metrics below were fixed in code before the first dev
  run, and the dev runs changed none of them.
- **Generations.** All model samples for both splits were generated and run in the sandbox before this file
  was frozen. They are label-free. No test-split scorer value was joined with a test-split label.

## Data

- MBPP sanitized (427 tasks) and HumanEval (164 tasks), at the revisions in
  `data/itemtriage/code/revisions.json`. Tests are split into assertion units (`docs/LABELS_CODE.md`).
- **Test split:** all 427 MBPP tasks. **Dev split:** all 164 HumanEval tasks.
- **Real labels** (`itemtriage/code_labels.py`): a task is positive if MBPP+ removed it, or if EvalPlus changed
  its reference and the original reference fails or errors on EvalPlus's test, or if EvalPlus's reference fails
  an original assertion unit. Test split: 101 positives.
- **Planted labels** (ADR-045): 30 planted wrong keys per split. Planted tasks replace their originals in
  `data/itemtriage/code/items_study3.jsonl`, which carries no field that marks them.
- Each label set is evaluated without the other set's tasks: real-label metrics drop the 30 planted tasks, and
  planted-label metrics drop the real positives.

## Panels

- Models (`itemtriage/codegen.py`): Qwen2.5-Coder 1.5B, 3B and 7B Instruct run locally; qwen/qwen3-coder
  through OpenRouter and gpt-4o-mini through OpenAI. Per model and task: one greedy sample and five samples at
  temperature 0.8, seeds 42 to 47, at most 512 new tokens, prompt version `code-v1`.
- **local:** the local models. **local_api:** the local models plus the two API models.
- The exact model list per panel is the `panels` field of the freeze file, written at freeze time from the
  models whose generations were complete. A model that could not run is listed there with the reason.

## Scorers

Label-free, higher means riskier (`itemtriage/code_scores.py`). Each has a declared tie key, and a seeded
sha256 hash of the task id orders whatever is still tied.

| scorer | definition | tie key |
|---|---|---|
| `consensus` (primary) | Per unit: among samples that pass at least half of the task's other units (at least 2 such samples), the share that fail this unit. Task score: the maximum over units. One-unit tasks use 1 minus the solve rate. | `solve_rate` |
| `solve_rate` (baseline) | 1 minus the share of samples that pass every unit | hash |
| `output_agree` | Per flat unit: if the samples' most common canonical output differs from the expected value, the share of samples giving it. Task score: the maximum. | `consensus` |
| `grader_flags` | 1 if the reference fails its tests in the sandbox, a null submission passes, or five reference runs disagree | `consensus` |
| `mutation` | 1 minus the share of up to 20 seeded reference mutants the tests kill; 0 when the reference has no mutation site | `consensus` |
| `length` | prompt characters (control) | hash |
| `random` | seeded hash (control) | hash |

## Metrics

- **Primary:** precision of the flagged slice at a 10% budget on the test split, real labels.
- **Secondary:** precision at 5% and 20%, recall, average precision and AUROC; the same on planted labels.
- **Intervals:** 2,000 bootstrap resamples of tasks, seed 42 (`evaluate.boot_indices`), 95% percentile
  intervals. Differences are paired: every scorer uses the same resample.
- Budget metrics resolve any remaining ties in expectation (`itemtriage.rank`).

## Hypotheses and decision rules

"Holds" if the paired 95% interval of the difference lies entirely above 0, "reversed" if entirely below 0,
otherwise "inconclusive".

- **H7, confirmatory.** On the local panel, real labels: precision at 10% of `consensus` minus `solve_rate`.
- **H8.** The same on the local_api panel.
- **H9.** On planted labels, both panels: `consensus` minus `solve_rate`.
- **H10, confidentiality cost.** Precision at 10% of `consensus` on local_api minus on local, real and planted
  labels. Reported with its interval; no pass or fail.
- Reported without a decision rule: `output_agree`, `grader_flags` and `mutation` against `solve_rate`, and
  `consensus` against `length` and `random`.

## Single run

The test evaluation runs once, through `python3 -m itemtriage.cli code-eval --split test`, after the freeze.
Its output is `results/itemtriage/study3.json`. If it fails, the failure is fixed in code that does not touch
scorers, labels or metrics, and the run is repeated; each attempt is logged in `docs/worklog_study3.md`.
The full CI job reruns the same command on committed files to check that it regenerates the same bytes. That
is a determinism check, not a new evaluation.

## Threats

- MBPP+ removals count as errors. Some removed tasks may be ill-posed in ways a model sample cannot reveal.
- `wrong_reference` depends on EvalPlus's own tests, which can be stricter than the task text.
- Plants are one-operator mutations, one error class. They may be easier or harder than real errors.
- The local models are small, and the 3B and 7B run in 4-bit NF4 (bitsandbytes). API models may have seen MBPP.
- 109 of 591 references have no mutation site, so `mutation` scores them 0.
