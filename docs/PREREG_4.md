# itemtriage Study 4 preregistration: hard or broken?

Frozen before any test-split model output exists. Its sha256 is written to
`results/itemtriage/prereg4_freeze.json`, which is timestamped with OpenTimestamps (`.ots` beside it). Sampling,
matching and evaluation of the test split all refuse to run unless this file matches that hash, the timestamp proof
exists, and this file is in the current git commit (`itemtriage/hle_data.py`, `require_prereg`). Any later change is a
deviation and is recorded with its reason in the report.

## Question

On a very hard benchmark, models disagree with correct keys all the time. Disagreement alone may not separate an item
that is hard from an item whose key is wrong. Does the shape of the disagreement help? If many samples agree on one
other answer, the key may be broken. If the answers scatter, the item may just be hard.

## What has already been seen

- **Labels.** The label counts per class and category were seen for both splits (`docs/LABELS_HLE.md`).
- **Dev split.** All 481 dev items were sampled, matched and scored (`results/itemtriage/study4_dev.json`). Dev
  fixed the choices listed under "Choices made on dev".
- **Dev results go against H11 and H12.** On dev, precision at 10% was 0.260 for `disagree`, 0.260 for `hard_vs_broken`,
  0.204 for `consensus_against_key` and 0.462 for `single_verifier`. The hypotheses were set before any model output
  and are kept as they were. On this evidence H11 is expected to fail, and the panel is expected to lose H13.
- **Test split.** No model has been called on a test item.

## Data

- HLE-Verified (`skylenage/HLE-Verified`), revision `0bc83643672d4f68a5f89998617a639d85e7318b`, text-only items.
- The item under review is the original question with the original answer, before HLE-Verified's revision.
- Labels come from the dataset's own fields. Gold items are negative. Uncertain items are excluded. Revision items are
  positive as `answer_error` (the original answer was invalid), `statement_error` (the original question was invalid), or
  both. Revision items with neither had only their rationale revised.
- Split: 30% dev and 70% test inside each category and class, seed 42 (`data/itemtriage/hle/split.json`). No item was
  cut for budget.

| class | dev | test |
|---|---:|---:|
| Gold (negative) | 173 | 402 |
| answer error | 157 | 366 |
| statement error | 34 | 72 |
| rationale only | 137 | 315 |
| all items | 481 | 1119 |

The answer and statement rows overlap: 56 items are in both.

## Panel and sampling

- **Models:** `muse-spark-1.3` (Meta Model API), `mistral-large-2512` (Mistral API) and
  `deepseek/deepseek-v4-pro-0813` (open weights, through OpenRouter, fp8 hosts that do not collect prompts).
- **Samples:** 3 per model and item at temperature 0.7, 9 per item. The prompt shows the question only, never the key.
- **Setting `b_visible`:** the least hidden reasoning each model allows (Muse Spark `minimal`, DeepSeek `none`, Mistral
  Large 3 has none), the working written in the reply, a last line "Final answer: ...", and a 4,096-token cap.
- **`single_verifier`:** one Muse Spark call per item at low reasoning effort with an 8,192-token cap. It sees the question
  and the key and returns whether the key is correct, with a confidence from 0 to 100.
- A failed call is retried until it succeeds. A prompt that a provider's content filter refuses is final and counts as a
  sample with no answer. On dev this happened on 6 Muse Spark calls.

The study plan asked for Mistral's strongest general model and a 1,536-token cap. The 20-item pilot
(`results/itemtriage/study4_pilot.json`) changed both. Mistral Large 4 cannot turn hidden reasoning off and finished 9 of
20 answers at 8,192 tokens. At 1,536 tokens with low effort, no model finished more than 5 of 20.

## Answer matching

The text after the last "Final answer:" is normalised (case, whitespace, punctuation, LaTeX wrappers, number format).
Equal strings match, and multiple-choice answers compare by option letter. Every other pair goes to
`opencompass/CompassVerifier-3B` in 8-bit, which sees the question (first 1,024 tokens), the reference and the short
answer, never the reasoning. Answers that match the key form the key cluster. The rest are grouped greedily, most
frequent first.

Validation on dev (`results/itemtriage/study4_matcher.json`): the verifier agreed with the exact rule on 100 of 100 pairs.
On 60 pairs the rule could not decide, judged blind by the coding assistant and not by a domain expert, it agreed on 53.
All 7 errors accepted a different answer as the same, out of 35 accepted. Both 30-pair samples contain more accepted
pairs than the data does.

## Scorers

Label-free, higher means the key is more likely wrong (`itemtriage/hle_scores.py`). Shares are over the 9 samples.

| scorer | definition | tie key |
|---|---|---|
| `disagree` (baseline) | share of samples that do not match the key | hash |
| `consensus_against_key` | share of samples in the largest non-key cluster | `disagree` |
| `scatter` | entropy of the cluster shares, divided by log 9 | `disagree` |
| `hard_vs_broken` | `consensus_against_key` minus the share that matches the key | `disagree` |
| `single_verifier` | the verifier's stated probability that the key is wrong | hash |
| `length` (control) | question characters | hash |
| `random` (control) | seeded hash of the item id | hash |

## Choices made on dev

- **Samples with no parseable answer** (6.6% on dev, mostly Muse Spark at the token cap) are put in one cluster of their
  own. That cluster counts as disagreement and enters `scatter`, but never counts as consensus against the key. Giving
  each its own cluster changed no scorer except `scatter`. Dropping them changed precision by 0.02 or less for every
  scorer except `scatter`, where it changed by 0.04.
- **No verdict from `single_verifier`** (66 of 481 on dev, all at the token cap) scores 0.5.
- **`hard_vs_broken`** is the best on dev of six variants: consensus minus scatter, consensus times (1 minus scatter),
  disagree minus scatter, disagree times (1 minus scatter), consensus minus key share, and consensus alone.
- **The panel's best scorer** is `disagree`. It ties `hard_vs_broken` on precision at 10% and has the higher AP.
- **Matched cost** for H13 uses the first 2 Muse Spark samples per item and no other model. Of all combinations of at
  least 2 samples, it has the highest mean dev cost that does not exceed one `single_verifier` call ($0.0168 against
  $0.0170 per item, list prices).

## Primary evaluation

Answer-error positives against Gold negatives on the test split, at a 10% base rate.

- Draw 1,000 seeded subsets. Each keeps all 402 Gold items and draws 45 of the 366 answer-error items without
  replacement.
- On each subset compute precision in the top 10% (45 items) and average precision. Report the mean over subsets.
- **Primary metric:** precision at 10%. Average precision is reported beside it and decides nothing.
- **Intervals:** 2,000 bootstrap resamples of the items, seed 42, with 25 subsets drawn inside each resample. 95%
  percentile intervals. Every scorer uses the same resamples and subsets, so differences are paired.
- Ties that remain after the tie key resolve in expectation (ADR-024).

## Hypotheses and decision rules

"Holds" if the paired 95% interval of the difference in precision at 10% lies entirely above 0, "reversed" if entirely
below 0, otherwise "inconclusive". The three tests are not corrected for multiplicity.

- **H11.** `consensus_against_key` minus `disagree`.
- **H12.** `hard_vs_broken` minus `disagree`.
- **H13.** The panel's best scorer, `disagree`, on the matched-cost panel, minus `single_verifier`.

## Secondary results, without a decision rule

- **H13 at actual cost:** `disagree` on the full 9-sample panel minus `single_verifier`, with the cost per item of each. On
  dev the panel cost $0.0317 and the verifier $0.0170.
- The natural base rate, with the same scorers: Gold against answer errors, against statement errors, and against all
  Revision items (the full test set).
- The primary evaluation on the categories that contain Revision items. Engineering, Humanities and Other have none.
- Every scorer against `length` and `random`.

## Single run

After this file is committed, the test samples and verifier calls are generated, matched, and evaluated once with
`python3 -m itemtriage.cli hle-eval --split test`. Its output is `results/itemtriage/study4.json`. If it fails, the failure is
fixed in code that does not touch scorers, labels or metrics, and each attempt is logged in `docs/worklog_study4.md`.
A later rerun on committed files is a determinism check, not a new evaluation.

## Contamination and data use

- HLE has been public since 2025 and HLE-Verified since 2026. The API models may have seen the original items, the
  original keys, or the corrected ones. A model that memorised a wrong original key would hide its error. A model that saw
  the correction would make the error look easier to find. Neither can be ruled out here.
- The Meta calls run on free credits, and the owner accepts that Meta may use the content sent and returned. This is a
  known data-use condition. HLE asks that its text stay out of training corpora. This study uses it for evaluation only,
  and the repository publishes no question or answer text.

## Threats

- HLE-Verified used model replication as a diagnostic signal when it was built, so its labels are not independent of model
  behaviour. That could favour every scorer here.
- The panel is weak on these items. On dev, 31% of Muse Spark's samples matched the key, 9% of DeepSeek's and 6% of
  Mistral's. Where no model can solve an item, the panel carries little signal.
- Gold items were checked more heavily, and may differ from Revision items in ways other than a wrong key.
- The matcher's false accepts put some wrong answers in the key cluster and merge some different answers.
- `single_verifier` and one third of the panel are the same model.
- All costs use list prices, not the credits actually charged.
