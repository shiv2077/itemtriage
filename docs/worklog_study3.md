# Study 3 run record

Dated record of the Study 3 runs, 4 to 6 December 2026. Every number below comes from the results file named
beside it. Commits were batched at the end (ADR-027), so each freeze is a sha256 and a UTC time.

## 2026-12-04 Freezes before results

- ADR-043 (cross-subject allocation) was written at 2026-12-04T18:12:04Z, before any allocation number existed.
  `docs/DECISIONS.md` sha256 `a917a564fcab167246181f428ee1ceff969c202c147d932d770f7d87d914df9f`.
- The validation choice for ADR-043 was recorded at 2026-12-04T18:18:48Z, before the test fold was used.
  `docs/DECISIONS.md` sha256 `cb0d1c9c121c4e0e855662bb73f8cd4349e585932435407769447b8bfdcedca6`.
- ADR-044 (open-weight API panel) was written at 18:26:17Z, before any OpenRouter response was parsed.
  `docs/DECISIONS.md` sha256 `7f25cb208cdc2de3fe6723f7821fc1cd5b55a337ed678e46b33351c1850e1897`.

## 2026-12-05 Freezes before Study 3 model output

- ADR-045 (planting protocol) was written at 18:45:26Z, before any Study 3 model output.
  `docs/DECISIONS.md` sha256 `2f9988d772fb246906a7b04e760a9d4be43e67a9a6db68961a0149ecafb10033`.
- The split was fixed from label counts only, before any scorer was computed: test is MBPP (101 real
  positives), dev is HumanEval (17 real positives, scorer checks only). Each split has 30 plants.

## 2026-12-05 AWQ dropped

- The plan ran Qwen2.5-Coder 3B and 7B, and Qwen2.5-7B-Instruct, as AWQ checkpoints. transformers 5.7 loads AWQ
  only through `gptqmodel` 5 or later. It ships as source only, and installing it would have moved torch,
  transformers and numpy away from the versions that produced the committed results. With those pinned, the
  resolver picks an older `gptqmodel` that transformers cannot use.
- The coders ran as NF4 instead. PREREG_3 was not yet frozen, so this is not a deviation (ADR-048).
- Qwen2.5-7B-Instruct in NF4 peaked at 5.74 GB in its smoke test, over the 5.5 GB gate, so the 7B
  multiple-choice panel model moved to GGUF q4_k_m (ADR-048).

## 2026-12-06 PREREG_3 frozen

- Frozen at 2026-12-05T23:53:10Z in `results/itemtriage/prereg3_freeze.json`: PREREG_3 sha256
  `30f97ae8f4d5fcd37fe410352e2f8e9880e9bbe32ad3c455f1bfa2be952aeeda`, the two panels, every model snapshot,
  and the sha256 of the generations and the sandbox results.
- An OpenTimestamps proof of the freeze file is `results/itemtriage/prereg3_freeze.json.ots`.
- `itemtriage/code_eval.py` refuses the test split unless the freeze file still matches.

## 2026-12-06 The single test run

- `python3 -m itemtriage.cli code-eval --split test` ran once after the freeze, with no failure. Output:
  `results/itemtriage/study3.json`.
- MBPP, 427 tasks. Real labels: 397 tasks, 101 positives, base rate 25.4% [21.4, 29.9]. Planted labels: 326
  tasks, 30 positives.
- Precision at 10%, local panel, real labels: `consensus` 55.0% [37.5, 67.5], `solve_rate` 50.0% [32.5, 65.0].
- H7 (local, real, `consensus` minus `solve_rate`): +5.0 [-12.5, +22.5] points, inconclusive.
- H8 (local_api, real): +2.5 [-15.0, +17.5] points, inconclusive.
- H9 (planted): local -21.2 [-39.4, +3.0] points, inconclusive. local_api -27.3 [-45.5, -3.0] points,
  reversed: the solve rate beats consensus on plants.
- H10 (confidentiality cost): real +0.0 [-7.5, +10.0] points, planted +3.0 [+0.0, +9.1] points.

## 2026-12-06 The 7B GGUF bug and its rerun

- The first full pass wrote 1,802 rows. Every row held the same letter log probabilities, because llama-cpp-python
  0.3.19 fills `Llama.scores` only with `logits_all`, and the runner read that unfilled buffer. The smoke test
  rows had the same fault. All of these rows were discarded.
- The fix reads the last token's logits with `llama_get_logits_ith(ctx, -1)`. The unit test's fake now behaves
  like the library.
- The smoke rerun gave 40 distinct rows, and their argmax agreed with the NF4 7B smoke rows on 36 of 40. Peak
  memory was 4.99 GB, under the gate.
- The full rerun wrote 11,400 rows (5,700 items in two option orders).

## 2026-12-06 Final numbers

Stronger panels on the Study 1 MMLU-Redux test fold, exploratory, 3,380 items with 117 positives
(`results/itemtriage/stronger.json`), precision at 10%:

- Open-weight API panel `conf` 18.0% [14.2, 22.8], against the five local models' `conf` +6.2 [+3.3, +9.8]
  points, and against the gpt-4o panel +0.3 [-1.5, +2.4] points.
- Qwen2.5-7B GGUF alone `conf` 14.2% [10.7, 18.0]. Five local models plus the 7B, `conf_w` 13.3% [9.8, 17.2],
  +0.3 [-1.2, +2.4] points over the five alone.

Stage-2 check of the local panel's top 10% (`results/itemtriage/stage2.json`): 338 items holding 44 errors. A
"key wrong" verdict on 126 items held 40 of them, precision 31.7% [24.2, 40.0], +7.1 [+2.1, +12.8] points over
the stage-1 order at the same n.

Study 3 is in `results/itemtriage/study3.json`, and the dev split checks are in `results/itemtriage/study3_dev.json`.

## 2026-12-12 Sandbox recheck

The sandbox was rebuilt so that a solution cannot forge a verdict (ADR-049). `scripts/sandbox_recheck.py` reran all
17,730 samples, the grader checks and the mutants in it, and compared them with the committed files.

- No unit verdict changed (75,150 units), and no grader check or mutation score changed. The published Study 3 files
  stay as they are. H7 to H10 scored from the new runs equal the published numbers.
- None of the six attack submissions passed on any of the 591 tasks.
- The captured outputs differ on 7 tasks: humaneval/100, /123, /129, /139, /157, mbpp/128 and /417. Verdicts and
  scores do not move.
- With 6 workers, 6 units of humaneval/129 went from "fail" to "timeout". Its failing solutions need about 9 of the
  10 seconds allowed. The task's samples were rerun with one worker and gave "fail" again, as published. The saved
  comparison uses that rerun.
