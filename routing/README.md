# routing: risk routing of model answers

`routing/` applies the same ranking idea to model-generated answers. Each answer gets a risk score from
the cheapest scorer the provider supports. The layer then returns the answer, escalates it to a stronger
model, or sends it to a human. On a 300-question held-out HaluEval test split, labelled by two blind LLM
judges (287 rows with a consensus label), the cheap model's error rate is 47.0% [41.3, 52.8].

![routing: score each answer, cut, then return, escalate or review](../docs/routing_architecture.svg)

| result at a 20% review budget | value |
|---|---|
| Lift, best scorer (`p_true`, one extra call) | 1.83 [1.60, 2.07] |
| Lift, best free scorer (`mean_logprob`) | 1.61 [1.39, 1.86] |
| Precision of the flagged slice (`p_true`) | 86.2% [75.1, 92.8] |
| Residual error in the unreviewed rows (`p_true`) | 37.1% [30.6, 43.7] |

The cascade that escalates the riskiest 30% by `p_true` has error 33.2% [27.7, 39.1] at $0.16 [0.13, 0.18]
per thousand queries, against 46.4% [40.5, 52.3] for the cheap model alone and 24.8% [20.1, 30.3] at
$0.39 [0.38, 0.41] for the strong model alone. Full tables are in
[`reports/routing_report.md`](../reports/routing_report.md).

The judges are `gpt-4.1-mini` and `gpt-4.1`. Judge A used to be `gpt-4o`, which is also the strong model in the
cascade, so the cascade partly graded its own answers. After replacing it, cascade error rates moved by at most
2.4 points. Fix rates, each measured on 15 to 47 escalated errors, moved by up to 10.7 points. The test consensus
agrees with the old one at kappa 0.912 [0.879, 0.943]
([`reports/routing_judge_change.md`](../reports/routing_judge_change.md), ADR-033).

The risk-controlled lane (Learn-Then-Test, delta 0.1) first returned no threshold at n=160, partly because its
fixed sequence started where it could never pass (ADR-028, fixed in ADR-034). With the sequence fixed and the calibration
set grown from 160 to 828 rows with a consensus label, three scorers qualify at alpha 0.2 and none at a
lower alpha. `p_true` accepts 48.9% of calibration rows. On test it accepts 44.9% [39.3, 50.7] at a risk of
20.9% [14.8, 28.7], so the test estimate sits at alpha, inside its interval
([`reports/routing_calibration_change.md`](../reports/routing_calibration_change.md), ADR-035). Both changes came after
the test results existed, so the report shows the old and new results side by side.

Both judges come from one provider and one model family. On 150 test rows labelled blind by one human, the
author, agreement with the judge consensus is 90.7% [84.9, 94.4], kappa 0.828 [0.748, 0.909]
([`results/human_agreement.md`](../results/human_agreement.md)).

The routing CLI is `python3 -m routing.cli`. [`HANDOFF.md`](../HANDOFF.md) is the generated one-page summary, and
[`CONTRIBUTING.md`](../CONTRIBUTING.md) lists the commands that regenerate every number. The design choices are
ADR-014 to ADR-020 and ADR-033 to ADR-035 in [`docs/DECISIONS.md`](../docs/DECISIONS.md).
