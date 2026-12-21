# Worklog: difficulty filtering and a self-hostable strong verifier

A plain dated run record. Everything here is exploratory. No preregistered result changes.

## 2026-12-21

### Step 0. Repo state

- `tests/itemtriage/test_hle.py` held the uncommitted flaky-test fix. It picks the blanked HLE sample by its index.
- `test_match_run_handles_samples_without_an_answer` passed 50 of 50 runs in a loop.
- `review.md` is untracked. It is a private review and is left out of every commit.

### Step 1. Difficulty filtering

- New module `itemtriage/filter_enrichment.py`, CLI `filter-enrichment`. It reads only cached data and makes no call.
- Output: `results/itemtriage/filter_enrichment.json` and a generated section in `docs/RESULTS.md`.
- ci-full now runs `filter-enrichment` before `report`, so the byte-identical check covers it.

Choices:

- **Positives and negatives.** HLE uses the PREREG_4 primary definition: Gold items are negatives and answer
  errors positives. Statement errors are left out. This keeps the analysis comparable with Study 4.
- **Solve rate on HLE.** It is the share of the 9 panel samples whose matched cluster is the key (cluster 0 in
  `clusters.parquet`). A sample with no parseable answer counts as not solved, as the brief asks. 448 of 6,912
  samples have no parseable answer.
- **Bins on HLE.** Solved samples of 9: 0, 1 to 3, 4 to 6, 7 to 9. These are the brief's bins 0, (0, 1/3],
  (1/3, 2/3] and (2/3, 1].
- **Solve rate on MMLU-Redux.** It is `1 - disagree` from Study 1's score table, times 5. `disagree` is already the
  share of the 5 local models whose top answer misses the key, so no new data is needed.
- **Base rate on HLE.** The filters use Study 4's 10% base-rate subset procedure: 1,000 seeded subsets for the
  estimate, 25 subsets inside each of 2,000 item resamples for the interval. The procedure was workable, so the
  natural test set is a secondary block, not a substitute.
- **Pooling.** Rates and ratios use counts pooled over the subsets, not a mean of per-subset ratios. A subset can
  remove no error, and then its odds ratio is undefined. Pooled counts avoid that.
- **Odds ratio.** The odds of an error among kept items divided by the odds among removed items.
- **Bins use the natural base rate.** A Wilson interval needs real counts, so the bin tables use all Gold items and
  all answer errors.
- **Verifier inside the filter.** For each base-rate subset, the items with solve rate at most 1/3 are kept first,
  then the top 10% of those are flagged. Ranks come from the full test set, as in `hle_eval`.
- **MMLU-Redux base rate.** The natural rate, as the brief specifies the subset procedure for HLE only.

Results, in short:

- HLE, keep items no sample solved: kept error rate 21.1% [18.4, 24.0] against 10.1% overall. Enrichment 2.09
  [1.84, 2.40].
- HLE, keep at most 1/3 solved: 686 of 768 items stay, so the filter barely filters. Enrichment 1.16 [1.11, 1.21].
- Inside that set, the Muse Spark verifier reaches 39.9% [32.0, 48.7] precision at 10%, against 11.8% for random.
- MMLU-Redux, keep items no local model solved: 10.5% against 3.5% overall, enrichment 3.04 [2.43, 3.72].
- The same with virology excluded: enrichment 2.16 [1.39, 2.97].

### Step 2. Self-hosted gpt-oss-120b verifier

- Deploy script: `scripts/modal_verifier.py`.
  - It is based on Modal's official example `06_gpu_and_ml/llm-serving/gpt_oss_inference.py`, from
    modal-labs/modal-examples at commit `087de7eb`.
  - The docs URL in the brief now redirects to a library page for Modal's managed endpoint. The example itself
    was removed from the repository on 18 December 2026, so the last version of its file was used.
- Model: `openai/gpt-oss-120b`, revision `b5c939de8f754692c1647ca79fbf85e8c1e70f8a`. vLLM 0.18.1, the example's
  version.

Choices:

- **Changes from the example:**
  - 120b in place of 20b.
  - One H100 (`H100!` pins the type, so the rate is known).
  - No speculative decoding, because the example's speculator is for the 20b model.
  - No fp8 KV cache, as the brief requires.
  - No Blackwell-only MoE kernel flag, because this is a Hopper GPU.
  - Up to 64 concurrent requests.
  - A 5-minute scale-down window, a 60-minute function timeout and at most one container.
- **Weights on CPU.** A separate CPU function downloads the weights into the Modal Volume, so the 65 GB download
  does not bill H100 time.
- **Access control.** The endpoint needs an API key. vLLM reads it from `VLLM_API_KEY`, which a Modal secret
  supplies. The key lives in the git-ignored `data/itemtriage/raw/modal_verifier_token` and is never printed.
- **Same request as Study 4.** The model goes into `hle_panel.MODELS` as `gpt-oss-120b` with provider `modal`.
  So it shares Study 4's client, cache keys, prompt version `hle-verify-v1`, setting `b_effort` (8,192 output
  tokens, temperature 0.7, seed 42), parser and missing-verdict rule.
- **Reasoning effort.** gpt-oss cannot switch reasoning off, so its least effort is `low`. The Muse Spark verifier
  ran at `low` as well.
- **Pilot is excluded.** Study 4's `pilot()` skips the Modal provider, so a rerun of the old pilot never calls it.
- **Fix after the first deploy.** The first deploy attached the secret only when running locally. The container
  then saw a different set of objects and failed to start. The app was stopped at once. The script now uses a named
  Modal secret, `itemtriage-verifier-key`.
- **Attempt 1 of 3 on the H100 ran out of memory.** vLLM repacks the MXFP4 expert weights at load time. On the
  80 GB H100 that needed 1 GB more than was free, with 7 GB reserved but unallocated. Attempt 2 set
  `PYTORCH_ALLOC_CONF=expandable_segments:True`, as PyTorch's error message suggests for fragmentation. It started
  in 164 seconds. Backend B (OpenRouter) was not needed.
- **Pilot.** 20 dev items, one call each, at 20 concurrent requests:
  - 19.5 seconds in all
  - 20 of 20 calls succeeded, and 18 of 20 replies held a valid verdict
  - no reply hit the output cap, and the mean output was 410 tokens.
  - The projection for both test runs was under one H100-hour, far below the 6-hour cap, so every item ran.
- **Runs.**
  - HLE: all 1,119 Study 4 test items in 398 seconds.
  - MMLU-Redux: all 3,380 Study 1 test items in 344 seconds.
  - Both ran at 64 concurrent requests, with no failed call.
  - MMLU uses Study 4 extras' prompt (`mmlu-verify-v1`, setting `b_visible`), as the Mistral verifier did.
- **The app was stopped** at 2026-12-21T18:20:26Z. `modal app list` showed all four runs of `itemtriage-verifier`
  as stopped.
- **Cost from Modal's billing report:**
  - 0.435 H100-hours, $1.87
  - with CPU, memory and network, $2.06
  - this includes the CPU weight download and both failed start-ups.
  - API spend for this task: $0. `results/api_spend.json` lists the Modal calls at $0 token cost, because Modal
    bills GPU time. GPU time is in `results/itemtriage/strong_verifier_run.json`.
- **No tuning after the result.**
  - At the shared `low` effort setting, gpt-oss wrote 489 output tokens per HLE item. Muse Spark wrote 3,853.
  - A higher effort might score better. It was not tried, because choosing a setting after seeing the test result is
    the post-hoc tuning this project rules out. The report states the token gap instead.
- **Tracked data.** `data/itemtriage/hle/strong_verifier_verdicts.parquet` holds one row per item: risk, tokens and
  seconds, with no text. `strong-verifier` without flags regenerates the results from it and makes no call. ci-full
  runs it.

Results, in short:

- HLE-Verified primary procedure: gpt-oss-120b 21.5% [16.9, 26.6] precision at 10%, against 39.2% for the Muse
  Spark verifier. The paired difference is -17.8 [-25.4, -9.0] points. Against random it is +10.9 [+5.2, +17.2].
  The parse rate is 96.9%.
- MMLU-Redux: 18.6% [14.5, 23.1], against 17.8% for the Mistral verifier (+0.9 [-1.5, +3.3], inconclusive) and 13.0%
  for the local panel (+5.6 [+2.4, +8.9]). With virology excluded it is +3.4 [+0.6, +6.1] over the local panel.

### Step 3. README first screen

- The new first screen is 233 words, above the first generated block. Nothing below it was removed.
- **Caps raised.** The README was at exactly its caps, 2,600 words and 12 bracketed intervals. The brief asks for up
  to 300 more words, with intervals on the two new bullets. So `tests/test_readme_shape.py` now allows 2,800 words and
  14 intervals. This is the smallest change that fits the brief.
- **Coverage.** Every number on the first screen is in `reports/itemtriage_report.md` or `results/itemtriage/*.json`.
  `tests/test_readme_claims.py` already checks every README number outside generated blocks, so it covers the new
  ones with no change.
- **Wording.** "Panel disagreement tracks difficulty" is backed by the Step 1 bins: 121 of the 384 HLE items no
  sample solved have a correct key, about a third.
- **Demo command.** The command on the first screen is `python -m itemtriage.cli run ...`, not `itemtriage run`. The
  `itemtriage` script exists only after `pip install`, and the install line comes further down. The module form
  runs from a fresh clone. It was run as written: 2 of 20 items flagged, the planted `chem-04` and `math-05` at
  ranks 1 and 2, 40 calls, $0. The command is split over two lines to fit the README's 100-character code-line cap.

### Step 4. Verify

- `modal app list` showed every `itemtriage-verifier` run as stopped before and after the checks.
- The full ci-full sequence ran twice locally, under `unshare -rn`, so no step could reach any network:
  - lint
  - every test
  - the routing regeneration
  - every itemtriage step, including `filter-enrichment` and `strong-verifier`
  - the report and the diagrams.
- Both passes ended with FULLCHECK CLEAN.
- The sha256 of every file in ci-full's determinism list was the same before pass 1, after pass 1 and after pass 2.
- One fix was needed on the way: a line over the 160-character lint limit in `itemtriage/report.py`.

### Step 5. Interview brief

- Written outside the repository, at `~/itemtriage_review/interview_brief.md`. It is not tracked.
