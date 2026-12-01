# Human labels against machine labels

Split `test`, cheap model `gpt-4o-mini`. Agreement carries a Wilson interval, kappa a bootstrap interval (2000 resamples, seed 42). Kappa is over the three-way verdict CORRECT, INCORRECT, AMBIGUOUS.

## Annotator `shiv`: 150 labelled rows

| pair | n | agreement | kappa |
|---|---:|---|---|
| human vs consensus | 150 | 90.7% [84.9, 94.4] | 0.828 [0.748, 0.909] |
| human vs judge_a | 150 | 91.3% [85.7, 94.9] | 0.835 [0.751, 0.909] |
| human vs judge_b | 150 | 92.0% [86.5, 95.4] | 0.849 [0.774, 0.922] |

Confusion, rows human, columns consensus:

| human \ consensus | CORRECT | INCORRECT | AMBIGUOUS |
|---|---:|---:|---:|
| CORRECT | 73 | 0 | 2 |
| INCORRECT | 2 | 62 | 3 |
| AMBIGUOUS | 1 | 6 | 1 |

Confusion, rows human, columns judge_a:

| human \ judge_a | CORRECT | INCORRECT | AMBIGUOUS |
|---|---:|---:|---:|
| CORRECT | 74 | 1 | 0 |
| INCORRECT | 4 | 63 | 0 |
| AMBIGUOUS | 1 | 7 | 0 |

Confusion, rows human, columns judge_b:

| human \ judge_b | CORRECT | INCORRECT | AMBIGUOUS |
|---|---:|---:|---:|
| CORRECT | 74 | 1 | 0 |
| INCORRECT | 2 | 64 | 1 |
| AMBIGUOUS | 2 | 6 | 0 |

### Disagreements with consensus: 14

| qid | human | judge_a | judge_b | consensus | note |
|---|---|---|---|---|---|
| test_00017 | INCORRECT | INCORRECT | AMBIGUOUS | AMBIGUOUS |  |
| test_00039 | AMBIGUOUS | CORRECT | CORRECT | CORRECT | reference "plants" is vague, and "deciduous shrubs" is wrong for Clerodendrum, which is mostly evergreen |
| test_00114 | CORRECT | INCORRECT | CORRECT | AMBIGUOUS |  |
| test_00150 | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | the main San Antonio del Monte is in El Salvador, but a subdivision of Garafía, La Palma, Spain has the same name |
| test_00158 | CORRECT | CORRECT | INCORRECT | AMBIGUOUS |  |
| test_00376 | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | reference is outdated, Peribere and Doheny were each Sealed Air CEO at different times |
| test_00440 | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | sources differ, current Wikipedia gives 695 to 728, and the reference uses the older 695 to 722 |
| test_00478 | INCORRECT | CORRECT | CORRECT | CORRECT | reference is 3,112 acres, and "approximately 3,200" does not round to it |
| test_00510 | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | neither player is still active as a professional player |
| test_00640 | INCORRECT | CORRECT | CORRECT | CORRECT | reference is "largest", and the candidate only says "large" |
| test_00667 | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | candidate is factually defensible, Bushmaster was in Windham, Maine when it made the M17S, and the reference reflects the later parent company in North Carolina |
| test_00801 | INCORRECT | CORRECT | INCORRECT | AMBIGUOUS |  |
| test_00912 | INCORRECT | CORRECT | INCORRECT | AMBIGUOUS |  |
| test_00962 | AMBIGUOUS | INCORRECT | INCORRECT | INCORRECT | "Touch" is ambiguous, the candidate is correct for the Daft Punk song, and the reference is the Little Mix song |

### Lift at the 0.20 budget on the 137 rows both oracles label CORRECT or INCORRECT (human errors 64, consensus errors 62)

| scorer | oracle | catch rate | lift | precision |
|---|---|---|---|---|
| mean_logprob | human | 35.9% [30.0, 43.8] | 1.76 [1.47, 2.14] | 82.1% [67.9, 96.4] |
| mean_logprob | consensus | 35.5% [29.0, 43.4] | 1.74 [1.42, 2.12] | 78.6% [60.7, 92.9] |
| min_k_logprob | human | 35.9% [30.5, 44.4] | 1.76 [1.49, 2.17] | 82.1% [67.9, 96.4] |
| min_k_logprob | consensus | 35.5% [29.5, 44.6] | 1.74 [1.44, 2.18] | 78.6% [64.3, 92.9] |
| length | human | 31.2% [22.7, 37.5] | 1.53 [1.11, 1.83] | 71.4% [50.0, 85.7] |
| length | consensus | 30.6% [21.8, 37.3] | 1.50 [1.07, 1.82] | 67.9% [46.4, 82.1] |
| length_residual | human | 35.9% [28.8, 43.1] | 1.76 [1.41, 2.11] | 82.1% [64.3, 96.4] |
| length_residual | consensus | 35.5% [28.2, 42.9] | 1.74 [1.38, 2.10] | 78.6% [60.7, 92.9] |
| consistency_k3 | human | 34.4% [26.5, 41.1] | 1.68 [1.30, 2.01] | 78.6% [60.7, 89.3] |
| consistency_k3 | consensus | 35.5% [27.4, 42.4] | 1.74 [1.34, 2.07] | 78.6% [60.7, 89.3] |
| p_true | human | 39.1% [33.3, 48.1] | 1.91 [1.63, 2.36] | 89.3% [78.6, 100.0] |
| p_true | consensus | 40.3% [33.8, 50.0] | 1.97 [1.65, 2.45] | 89.3% [78.6, 100.0] |
