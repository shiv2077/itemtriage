# routing: risk routing of model answers

`routing/` applies the same ranking idea to model-generated answers. Each answer gets a risk score from
the cheapest scorer the provider supports. The layer then returns the answer, escalates it to a stronger
model, or sends it to a human. On a 300-question held-out HaluEval test split, labelled by two blind LLM
judges, the cheap model (`gpt-4o-mini`) has an error rate of 47.0% [41.3, 52.8] on the 287 rows with a
consensus label.

![routing: score each answer, cut, then return, escalate or review](../docs/routing_architecture.svg)

Every routing number is exploratory. Routing has no preregistration, and two of its choices changed after the test
results were known: the judges (ADR-033) and the risk-controlled lane (ADR-034, ADR-035).

| result at a 20% review budget | value |
|---|---|
| Lift, best scorer (`p_true`, one extra call) | 1.83 [1.60, 2.07] |
| Lift, best free scorer (`mean_logprob`) | 1.61 [1.39, 1.86] |
| Precision of the flagged slice (`p_true`) | 86.2% [75.1, 92.8] |
| Residual error in the unreviewed rows (`p_true`) | 37.1% [30.6, 43.7] |

Every review number uses the budget policy (ADR-018): the top ceil(budget * n) rows of the batch by batch
quantile. Full tables are in [`reports/routing_report.md`](../reports/routing_report.md).

## Cost tiers

Extra cost per 1,000 answers, from logged tokens and `config/pricing.json`, and lift at the 20% budget:

| tier | scorer | extra cost per 1,000 | lift |
|---|---|---|---|
| free | `mean_logprob` | $0.00 | 1.61 [1.39, 1.86] |
| one extra call | `p_true` | $0.01 | 1.83 [1.60, 2.07] |
| three extra calls | `consistency_k3` | $0.07 | 1.72 [1.50, 1.99] |

The one-call tier is the one worth paying for on this data. The three-call tier costs more and does not beat it.

## Cascade

The cascade is scored on the 274 test rows where both the cheap and the strong model have a consensus label.
On those rows the cheap model alone has error 46.4% [40.5, 52.3] at $0.02 per 1,000 queries, and the strong
model (`gpt-4o`) alone has 24.8% [20.1, 30.3] at $0.39 [0.38, 0.41]. Escalating the riskiest 30% by `p_true`
gives error 33.2% [27.7, 39.1] at $0.16 [0.13, 0.18]. That closes 61.0% [46.9, 77.1] of the error gap for
35.7% [29.4, 41.8] of the extra cost. Escalation fixes 53.7% [41.9, 65.1] of the escalated errors, and the
strong model's own error rate is the floor no cascade can beat.

## Main caveat: fixed cutoffs drift

A cutoff fixed as the 20% quantile on the calibration split does not flag 20% of a new batch. For
`min_k_logprob` it flagged 30.3% [25.3, 35.9] of test rows. So budget policies take the quantile on the batch
being routed, and fixed cutoffs belong only to the risk policy (ADR-018).

## Labels

The judges are `gpt-4.1-mini` and `gpt-4.1`. Judge A used to be `gpt-4o`, which is also the strong model in the
cascade, so the cascade partly graded its own answers. After replacing it, cascade error rates moved by at most
2.4 points. Fix rates, each measured on 15 to 47 escalated errors, moved by up to 10.7 points. The test consensus
agrees with the old one at kappa 0.912 [0.879, 0.943]
([`reports/routing_judge_change.md`](../reports/routing_judge_change.md), ADR-033).

Both judges come from one provider and one model family. On 150 test rows labelled blind by one human, the
author, agreement with the judge consensus is 90.7% [84.9, 94.4], kappa 0.828 [0.748, 0.909]
([`results/human_agreement.md`](../results/human_agreement.md)).

## Risk-controlled lane

The risk-controlled lane (Learn-Then-Test, delta 0.1) first returned no threshold at n=160, partly because its
fixed sequence started where it could never pass (ADR-028, fixed in ADR-034). With the sequence fixed and the
calibration set grown from 160 to 828 rows with a consensus label, three scorers qualify at alpha 0.2
(`p_true`, `mean_logprob`, `min_k_logprob`) and none at a lower alpha. `p_true` accepts 48.9% of calibration
rows. On test it accepts 44.9% [39.3, 50.7] at a risk of 20.9% [14.8, 28.7], so the test estimate sits at alpha,
inside its interval ([`reports/routing_calibration_change.md`](../reports/routing_calibration_change.md),
ADR-035). Both changes came after the test results existed, so the report shows the old and new results side by
side.

## Running it

The CLI is `python3 -m routing.cli`, also installed as `itemtriage-route`. From the committed CSVs, CPU only and
without API keys, this regenerates the report byte for byte:

```bash
python3 -m routing.cli calibrate && python3 -m routing.cli agreement --split test && python3 -m routing.cli evaluate
python3 scripts/make_routing_block.py
```

To route a batch under the budget policy:

```bash
python3 -m routing.cli route --policy budget --scorer p_true --budget 0.20 --in answers.csv --out routed.csv
```

It flags exactly ceil(0.20 * n) rows, writes `policy`, `cutoff_applied` and `lane`, and never opens
`results/calibration.json`. To redo the API pass from scratch (resumable, needs `OPENAI_API_KEY`), run
`nohup scripts/run_routing_api.sh > /dev/null 2>&1 &`. The total routing API cost so far is $3.1519 over 12,544
calls (`results/calls.jsonl`).

[`CONTRIBUTING.md`](../CONTRIBUTING.md) lists the commands that regenerate every number. The design choices are
ADR-014 to ADR-020 and ADR-033 to ADR-035 in [`docs/DECISIONS.md`](../docs/DECISIONS.md).
