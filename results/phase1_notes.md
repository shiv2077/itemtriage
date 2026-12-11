# Routing notes: data, generations, labels

Agreement carries a Wilson interval; kappa a bootstrap interval (2000 resamples, seed 42). Counts are exact.

## calibration

- Questions: 862. Generation rows: 5172.
- Rows per role: primary=862, resample_1=862, resample_2=862, resample_3=862, strong=862, ptrue=862.
- `gpt-4o`: 862 judged rows, agreement 95.7% [94.1, 96.9], kappa 0.891 [0.854, 0.923], consensus INCORRECT 206, AMBIGUOUS (excluded) 37. Judge A marked 235 INCORRECT, judge B 214.
- `gpt-4o-mini`: 862 judged rows, agreement 96.1% [94.5, 97.2], kappa 0.920 [0.891, 0.944], consensus INCORRECT 350, AMBIGUOUS (excluded) 34. Judge A marked 372 INCORRECT, judge B 362.

## test

- Questions: 300. Generation rows: 1800.
- Rows per role: primary=300, resample_1=300, resample_2=300, resample_3=300, strong=300, ptrue=300.
- `gpt-4o`: 300 judged rows, agreement 94.3% [91.1, 96.4], kappa 0.854 [0.783, 0.920], consensus INCORRECT 70, AMBIGUOUS (excluded) 17. Judge A marked 79 INCORRECT, judge B 78.
- `gpt-4o-mini`: 300 judged rows, agreement 95.7% [92.7, 97.5], kappa 0.913 [0.861, 0.959], consensus INCORRECT 135, AMBIGUOUS (excluded) 13. Judge A marked 139 INCORRECT, judge B 144.

## Cost so far

From results/calls.jsonl, priced on 2026-09-14: 12544 calls, 1445020 input tokens, 345283 output tokens, $3.1519.

- calibration:judge_a: 2048 calls, $0.5005
- calibration:judge_b: 1724 calls, $1.1003
- calibration:primary: 862 calls, $0.0192
- calibration:ptrue: 862 calls, $0.0108
- calibration:resample_1: 862 calls, $0.0192
- calibration:resample_2: 862 calls, $0.0195
- calibration:resample_3: 862 calls, $0.0194
- calibration:strong: 862 calls, $0.3452
- test:judge_a: 1200 calls, $0.5771
- test:judge_b: 600 calls, $0.3886
- test:primary: 300 calls, $0.0070
- test:ptrue: 300 calls, $0.0039
- test:resample_1: 300 calls, $0.0071
- test:resample_2: 300 calls, $0.0070
- test:resample_3: 300 calls, $0.0070
- test:strong: 300 calls, $0.1201

## Limitations

- Two judges from one provider: judge_a is `gpt-4.1-mini` and judge_b is `gpt-4.1`, both OpenAI. Two judges from one provider share more failure modes than two providers would, so agreement overstates label reliability.
- All 162 calibration primary rows were regenerated: the v1 CSVs store only a scalar mean logprob, not per-token logprobs.
- Labels are from LLM judges, not humans.
