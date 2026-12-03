# Roadmap

Everything here is deliberately not built. Each item has a reason it waits. The first section is itemtriage,
the second is routing.

## itemtriage

- **Benchmarks without letter answers.** `disagree` needs only a pass or fail per model and item, so it carries
  over to unit-tested coding tasks or graded free-text answers as they are. `conf` needs a probability of the
  key: a sequence log-likelihood of the reference solution, or a P(True) call on it. The ranking, tie and
  budget code does not change. The open question is whether pass/fail from a few strong models separates
  flawed tests from hard tasks, since Study 2 shows that a coarse score with ties resolved at random loses to
  a continuous one.
- **Power for the blind replication.** Platinum GSM8K flags 30 items at 10%, so H4's interval spans about
  ±5.5 points. It rules out a large advantage for strength and nothing finer. A test with 2-point resolution
  needs about eight times the positives.
- **A second benchmark with item-level expert labels.** Platinum GSM8K gives 300 items. A larger multiple-choice
  benchmark with expert error labels and a public response matrix would let H5 and H6 run with real power.
- **Reasoning-prompted panels.** Out of scope: every panel here answers directly. Reasoning may change which
  scorer wins.

## routing

## 1. Claim-level scoring

Mean logprob over a 300-token answer washes out one hallucinated sentence. Dataset items at
production scale are long and multi-claim. Plan: extract atomic claims from the answer, map each
claim to its token span, score each span with the same scorer interface, and route at the claim
level. The extraction step is the hard part and needs its own validity gates.

## 2. Human labels on 150 rows (done)

150 test rows (seed 7) were labelled blind by one annotator. Agreement, kappa per judge, the disagreements and
lift under the human oracle are in `results/human_agreement.md`. A second annotator would give inter-human
agreement, which one annotator cannot.

## 3. Drift monitor

A cutoff calibrated on one score distribution is wrong once the model, prompt style, or domain
moves. Plan: log the score distribution per deployment, compare it to the calibration
distribution with a two-sample test on a rolling window, and flag recalibration when it moves.

## 4. Additional providers

Only OpenAI generation was run. Consistency and P(True) are text-only and already work with any
provider. The logprob scorers need a provider that returns logprobs. Plan: an Anthropic and a
local HuggingFace adapter behind the same `generate.py` role interface, with the router picking
the cheapest scorer the provider supports.

## 5. Tighter alphas for the risk lane

With the sequence start fixed (ADR-034) and 828 calibration rows (ADR-035), three scorers qualify at alpha 0.2 and
none at 0.1 or 0.05. The required-n table in the report says how many calibration rows a
guarantee at each alpha and coverage would need. Plan: label that many rows, then and only then
present the risk-controlled threshold as a guarantee.

## 6. Streaming budget policy

The budget policy (ADR-018) takes a quantile over the whole batch, so it cannot flag a row until
the batch is complete. Plan: a running quantile estimator with a warmup window of a few hundred
rows, during which the layer either holds rows or falls back to the risk policy, plus a report of
the realized flag rate against the budget over time.

## Streaming and production

Design only. Nothing here is built.

- **Batched routing**: the budget policy as shipped. Take the quantile over each batch, flag
  the top ceil(budget * n), and log the batch cutoff beside the flag count so drift is visible
  batch to batch.
- **Streams**: a running quantile estimator (P-squared or a fixed-size reservoir) with a
  warmup window of a few hundred rows. During warmup the layer either holds rows until the
  window fills or falls back to the risk policy with a calibrated cutoff. Report the realized
  flag rate against the budget over a sliding window.
- **Calibration refresh**: re-run `calibrate` on a fixed cadence (weekly, or every N thousand
  routed rows) on a fresh labelled sample, and keep every `calibration.json` with its hash, n,
  and date so a cutoff can always be traced to the sample that produced it.
- **Drift monitor**: a two-sample test (Kolmogorov-Smirnov on the score distribution, or a
  chi-square on the flagged fraction) between the live window and the calibration
  distribution, with the alert threshold chosen for a fixed false-alarm rate. An alert means
  refresh calibration, not tune the cutoff.
