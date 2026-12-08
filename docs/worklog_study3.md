# Study 3 work log

## 2026-12-04 Start, stopped at step 1

- Branch `hv2/e0-e1`, HEAD `21ddec23`, `git config user.name` is Shivnarayan.
- `git status` shows one change not made in this session: untracked `docs/ITEMTRIAGE_REPORT.md`
  (18,194 bytes, written 2026-12-04 22:52 by an earlier session). Start step 1 says to log this
  and stop. It was not stashed, staged, committed or deleted.
- `.env` is gitignored. It holds `OPENAI_API_KEY` and `OPENROUTER_API_KEY`. The keys were not
  printed or validated.
- `results/api_spend.json` does not exist yet.
- No pull, test run, model call or API call was made.

### Conflicts to settle before a restart

1. `CLAUDE.md` says never run `git commit` or `git push`, and to print the commands for the owner.
   The job asks for a commit and a push at every checkpoint. One of them needs to change.
2. `CLAUDE.md` says only `OPENAI_API_KEY` exists. `.env` now also holds `OPENROUTER_API_KEY`.
   The table in `CLAUDE.md` is out of date.
3. The job's OpenAI cap of $8 must also stay under the repo's $25 cap. The current total in
   `results/calls.jsonl` and `results/itemtriage/calls.jsonl` has not been read yet.

## 2026-12-04 Restart after owner instruction

- Owner instruction: finish every stage first. All commits and pushes happen at the end. So each checkpoint
  in this log records the files to commit, and the commits are made in the final handover. Steps that need a
  commit before a result (ADR freeze before 1.2 results, PREREG_3 before the Study 3 test run) are frozen by
  recording the file's sha256 and UTC time here instead. Each such entry says so.
- `docs/ITEMTRIAGE_REPORT.md` (untracked, from an earlier session) is treated as expected and left untouched.
- `git fetch origin hv2/e0-e1`: local and remote are level, so no pull was needed.

## 2026-12-04 1.0 Recon

- Environment: conda `ml` (`python3`) for CPU work and tests, as CI does. `.venv` for GPU inference
  (torch 2.11.0+cu130, transformers 5.7.0, bitsandbytes 0.50.2). No package installed yet.
- GPU: RTX 3060 Laptop, 6144 MiB, 12 MiB used, 53 C, no other process.
- Disk: 119 GB free of 536 GB. RAM: 22 GB total, 10 GB available.
- `docker run --rm hello-world` works without sudo. `bwrap` exists at /usr/bin/bwrap.
- Test baseline: `pytest tests -m "not slow"` 100 passed, 2 deselected. `ruff check .` clean.
- Spend so far (itemtriage.costs.spent): routing $3.15, itemtriage $4.03, total $7.18 of the $25 repo cap.
  The job's OpenAI cap is $8, which is under the $17.82 left, so $8 applies.
- Folds (evaluate.frame): test 3,400 items (3,380 with a primary label, 117 positives, 34 subjects),
  validation 600 items (6 subjects, 15 positives), calibration_fit 1,700.
- Within-subject AP comes from `itemtriage.study2.metrics` with a `Ctx` that has subjects: AP per subject
  with a positive, averaged, resampled within subject.

## 2026-12-04 1.1 Subject structure (exploratory, test fold)

- New `itemtriage/subjects.py`, allowlisted in `itemtriage/labels.py`, CLI `python3 -m itemtriage.cli subjects`.
  Source of every number below: `results/itemtriage/subjects.json`.
- Choice: scores are combined with their Study 1 tie keys (`evaluate.composite`) before the Study 2 metric,
  because Study 2's metric resolves ties in expectation and Study 1 declared keys. Reason: keep Study 1's rule.
- Within-subject AP (18 test subjects with an error): conf_w 0.353 [0.247, 0.438], conf 0.329, disagree 0.328,
  length 0.079. Study 2's top-3 leaderboard `conf` was 0.372, so the small local panel is close inside subjects.
- Leave one subject out, precision at 10%: all subjects conf_w 13.0% [9.5, 16.9], length 5.6% [3.3, 8.3].
  Without virology conf_w falls to 5.8% [3.4, 8.5], level with length. No other subject moves conf_w by more
  than 0.8 points. For length, removing professional_law moves it most (-3.5 points).
- Batch alarm: virology ranks 6 of 34 by mean conf_w. Spearman (subject mean conf_w, subject error rate)
  0.19 [-0.21, 0.55]; length 0.24 [-0.13, 0.58]. Null: the subject mean does not flag bad subjects.
- Telemetry: `itemtriage/run.py` now writes `model_load_seconds` and `inference_seconds` to `manifest.json`.
  Test `test_manifest_separates_model_load_from_inference`. `examples/output/` not regenerated (no test needs it).

## 2026-12-04 1.2 ADR-043 frozen before results

- ADR-043 written to `docs/DECISIONS.md` at 2026-12-04T18:12:04Z, before any allocation number existed.
  Commits are deferred to the end (owner instruction), so the freeze is this hash: `docs/DECISIONS.md`
  sha256 a917a564fcab167246181f428ee1ceff969c202c147d932d770f7d87d914df9f.

## 2026-12-04 1.2 Cross-subject allocation (exploratory on test)

- `itemtriage/allocate.py`, allowlisted, CLI `allocate [--test]`, unit tests `tests/itemtriage/test_allocate.py`.
  Source: `results/itemtriage/allocation.json`.
- Validation (597 items, 15 positives, 6 subjects), precision at 10%: (a) mean_conf_w 8.3%, (b) share_above_p90
  8.3%, (c) share_confident_other 6.7%. Tie between (a) and (b); the declared rule picks (a). The choice rests on
  5 against 4 errors found, which is thin. Recorded in ADR-043 at 2026-12-04T18:18:48Z,
  `docs/DECISIONS.md` sha256 cb0d1c9c121c4e0e855662bb73f8cd4349e585932435407769447b8bfdcedca6.
  `allocate --test` refuses unless the ADR names the choice.
- Test, once (3,380 items, 117 positives), precision at 10%: allocation 8.9% [6.5, 11.8], global conf_w
  13.0% [9.5, 16.9], per-subject 7.7% [5.1, 10.2], length 5.6% [3.3, 8.3]. Allocation minus global
  -4.1 [-6.5, -1.8] points. Negative: allocation is worse than the plain global ranking. It spreads budget
  away from virology, where conf_w's errors are.

## 2026-12-04 Checkpoint 1

- Done: 1.0 to 1.2. No commits yet (deferred to the end by owner instruction).
- Checks: `ruff check .` clean; `pytest tests -m "not slow"` 104 passed; CI fast regeneration run twice,
  generated files byte-identical (scratchpad checkpoint script; `git diff` cannot be clean while nothing is
  committed, so determinism is checked by hashing two regenerations).
- Files for the Stage 1 commits: itemtriage/subjects.py, itemtriage/allocate.py, itemtriage/labels.py,
  itemtriage/cli.py, itemtriage/report.py, itemtriage/run.py, tests/itemtriage/test_run.py,
  tests/itemtriage/test_allocate.py, results/itemtriage/subjects.json, results/itemtriage/allocation.json,
  docs/DECISIONS.md (ADR-043), docs/RESULTS.md, reports/itemtriage_report.md, docs/worklog_study3.md.
- Key numbers: subjects.json and allocation.json, as above.
- Next: Stage 2 needs the 7B weights (download running) and the OpenRouter key.

## 2026-12-04/05 Stage 2 in progress

- OpenRouter key valid (HTTP 200 on /api/v1/key, usage $0 at start). Not printed. `.env` gitignored.
- ADR-044 written before any OpenRouter response was parsed (18:26:17Z, `docs/DECISIONS.md` sha256
  7f25cb208cdc2de3fe6723f7821fc1cd5b55a337ed678e46b33351c1850e1897). Panel: meta-llama/llama-3.3-70b-instruct,
  qwen/qwen3-235b-a22b-2507. Missing-letter floor 1e-6.
- Live projection (OpenRouter /api/v1/models prices, chars/4 tokens): Llama $0.909, Qwen3 $0.223 for 11,400 calls
  each. 20-item pilot (40 calls each): Llama $0.0015, Qwen3 $0.0005. Pilot finding: Cloudflare served 23 Llama
  calls with no log probabilities despite `require_parameters`. Choice: ignore Cloudflare and try Parasail first
  (fp8; it also serves Qwen3), so both models run at one quantisation where possible. Endpoint quantisations from
  /api/v1/models/<id>/endpoints: Llama on DeepInfra fp8, AkashML fp8, Parasail fp8, Cloudflare fp8, CoreWeave
  fp16; Qwen3 on Parasail fp8 (the only one with top_logprobs).
- Full letter pass running for all 5,700 items x 2 orders, both models (logs/study3_openrouter_*.log).
- 2.1 smoke test, Qwen2.5-7B-Instruct NF4, revision a09a35458c702b33eeacc393d103063234e8bc28, quant
  bnb-nf4 double-quant compute-fp16 (in the snapshot key of every raw row). Before load: 12 MiB used, 58 C, no other
  process. 20 items x 2 orders: 0.222 s per row, peak `torch.cuda.max_memory_allocated` 5.35 GiB (5.74 GB),
  `nvidia-smi` 5,670 MiB after the run. Gate: above 5.5 GB by both measures in decimal GB, and by nvidia-smi in
  GiB, so it fails. Reason, likely: bitsandbytes keeps the 152k-token embedding and LM head in fp16. Moving to
  fallback (a) AWQ. `autoawq==0.2.9` installed in .venv after a dry run showed no change to torch.
- Network: Hub downloads fell from about 3.4 MB/s (7B, 15 GB) to about 260 KB/s, and two AWQ download attempts
  stalled. A download queue now fetches, in order: Qwen2.5-Coder-1.5B-Instruct, Qwen2.5-Coder-3B-Instruct,
  Qwen2.5-7B-Instruct-AWQ, Qwen2.5-Coder-7B-Instruct-AWQ. Stage 4's primary local panel comes first because it
  carries the confirmatory hypothesis; 2.1 is exploratory.
- 2.3 stage-2 check: model openai/gpt-oss-120b (open-weight, reasoning), reasoning max_tokens 1024, max_tokens
  1536. Budget-basis projection $0.099; 20-item pilot $0.00064 (20 of 20 verdicts), so the full 338 projected at
  $0.011. Full run cost $0.0144 (OpenRouter's reported cost). Source `results/itemtriage/stage2.json`:
  queue 338 items, 44 positives (13.0%). Verdict "key wrong" on 126 items holding 40 positives: precision 31.7%
  [24.2, 40.0] against the stage-1 order at the same n 24.6% [17.2, 32.0], paired difference +7.1 [+2.1, +12.8]
  points. Recall in the queue 90.9%. AP over the queue 0.488 against 0.390. No-verdict rate 1 of 338.
  On wrong_groundtruth items with a Redux answer, the proposed answer matches 26 of 33, 78.8% [62.2, 89.3].
  Caveat: MMLU-Redux is public since 2024 and the model may have seen it.
- MMLU-Redux `correct_answer` holds letters or 0-based digits. Checked: on wrong_groundtruth items a digit never
  equals the key (0 of 46), digit - 1 does 13 times, so digits are 0-based.
- `itemtriage verify` added: same `confidential` refusal and a cost gate with `--yes`. Tests use a mocked client.

## 2026-12-05 Stage 3 in progress

- Sandbox: Docker without sudo. `itemtriage/sandbox.py`: --network none, 512m memory (swap equal), 1 CPU,
  pids 64, read-only root, tmpfs /work 64m, user 65534, cap-drop ALL, no-new-privileges, per-program timeout and a
  batch wall-clock timeout. Image `itemtriage-sandbox:1` from `docker/sandbox.Dockerfile` (pinned python:3.11-slim
  digest plus numpy 2.3.5, which EvalPlus tests import). Tests prove network block, timeout kill, memory limit,
  read-only root.
- Datasets pinned (`data/itemtriage/code/revisions.json`): mbpp sanitized 4bb6404f, openai_humaneval 7dce6050,
  humanevalplus d32357cf, mbppplus b2d74c91. MBPP sanitized 427 tasks, HumanEval 164, MBPP+ 378.
- Census (`results/itemtriage/code_census.json`): MBPP 1,248 flat asserts, 39 tolerance, 37 other asserts,
  13 setup lines, no loops or helpers. HumanEval 1,077 flat, 94 other asserts, 5 tolerance, 5 loops, 79 setup,
  no helper functions. Every MBPP task and 160 of 164 HumanEval tasks split into more than one unit.
- HumanEval/33 tests compare `candidate(x)` with `sort_third(x)`, its own entry point, so they always pass.
- ADR-045 (planting protocol) written before any Study 3 model output, 18:45:26Z,
  `docs/DECISIONS.md` sha256 2f9988d772fb246906a7b04e760a9d4be43e67a9a6db68961a0149ecafb10033.

## 2026-12-05 Downloads, local coder panel, Stage 4 preparation

- Bandwidth: curl to Cloudflare 4.3 MB/s, one fresh Hub stream 0.7 MB/s, `snapshot_download` with
  HF_HUB_DISABLE_XET=1 about 0.1 MB/s, with Xet about 1 MB/s. Queue restarted with Xet.
- Local coder panel, decided from memory limits, not results: Qwen2.5-Coder-1.5B-Instruct fp16;
  Qwen2.5-Coder-3B-Instruct as the official AWQ 4-bit checkpoint, because fp16 weights alone are 6.2 GB
  (3.09B x 2 bytes) on a 6 GB card, and the AWQ checkpoint is 2 GB against 6 GB to download at about 1 MB/s;
  Qwen2.5-Coder-7B-Instruct as the official AWQ 4-bit checkpoint (the full checkpoint is 15 GB).
- API coder models: qwen/qwen3-coder (OpenRouter, open-weight) and gpt-4o-mini (OpenAI). OpenAI key valid
  (models.list). 20-call pilots: qwen3-coder $0.0041 (DeepInfra served all), gpt-4o-mini $0.0020. Projection for
  591 tasks x 6 samples: $0.72 and $0.36. Both under the Stage 4 caps. Full runs started.
- Generation settings: greedy sample 0 and 5 samples at temperature 0.8 with seeds 43 to 47, max 512 new tokens,
  one at a time. Local runs override the checkpoint's top_k 20, top_p 0.8 and repetition penalty 1.05, so the
  samples are plain temperature samples. A local sample stops once its code block closes.
- Prompt checker: `codegen.check_code_prompt` refuses a prompt with a line equal to a test assertion. All 591
  real prompts pass. Test `tests/itemtriage/test_codegen.py`.
- Mutator: 109 of 591 references have no mutation site even after adding bitwise swaps. They cannot be planted,
  and `mutation` scores them 0 (no evidence), counted in the results.
- Label isolation: the Study 3 scorer modules never import `labels`, `plant`, `code_labels` or `evaluate`;
  the isolation test now checks this. Planted copies reach the scorers through
  `data/itemtriage/code/items_study3.jsonl`, which has no field that marks them.
- Preregistration freeze, decided now: commits are deferred to the end, so PREREG_3 cannot be committed and
  pushed before the test run. Instead its sha256 goes into `results/itemtriage/prereg3_freeze.json`, and
  `ots stamp` runs on a file holding that hash. `itemtriage/code_eval.py` refuses the test split unless the
  file still matches. `opentimestamps-client==0.8.0` installed in `ml` after a dry run (adds PySocks,
  opentimestamps, pycryptodomex, python-bitcoinlib; changes nothing else).

## 2026-12-05 Real labels and the split (3.3, 3.5)

- Evidence pass finished: 591 tasks (`data/itemtriage/code/evalplus_evidence.jsonl`). `code_labels.run()`:
  118 real positives, MBPP 101 of 427 (49 removed by MBPP+, 52 wrong_reference), HumanEval 17 of 164 (all
  wrong_reference). wrong_test: 0. EvalPlus's reference passes all 2,353 original assertion units it was run on.
  8 tasks where the original reference timed out on EvalPlus's test are not positive (the rule counts fail and
  error only).
- Split, decided from these counts only, before any scorer was computed: test = MBPP (101 real positives, so
  the real labels are confirmatory), dev = HumanEval (17 real positives, scorer checks only). Plants: 30 in
  each split (ADR-045).
- OpenRouter account usage endpoint agrees with the calls log ($0.806 against $0.819 logged, the gap being
  calls in flight). `results/api_spend.json` and `itemtriage.cli spend` added.
- Downloads: the whole link gives about 1 to 1.5 MB/s. Hugging Face single stream 0.14 MB/s, ModelScope single
  stream 0.4 MB/s; eight ModelScope streams together about 1 MB/s while the other download ran. No source is
  much faster, so the 8-part Hugging Face download continues (about 16 GB, several hours).

## 2026-12-05 Planting (3.4) and the stronger MMLU panels (2.2)

- Planting finished (`logs/study3_plant.log`): 30 plants in dev (32 tasks tried, 138 eligible) and 30 in test
  (41 tried, 309 eligible). `items_study3.jsonl` written, 591 tasks.
- OpenRouter MC passes finished. Qwen3-235B: 11,354 calls, 170 dropped for too few log probabilities and
  redone (167 calls). Llama-3.3-70B: redo found nothing left. Served by Parasail for Qwen3 (all items) and
  Parasail for Llama on 5,692 items (AkashML 45, CoreWeave 4). Spend on these passes $0.497.
- Fix: identical-text items share one cached call (the cache is keyed by item hash), so `stronger` now looks
  rows up by item hash. Before the fix 3 and 6 items had no row.
- `results/itemtriage/stronger.json`, MMLU-Redux test fold, exploratory (post-unblinding), 3,380 items with 117 positives,
  primary class. Precision at 10%: OpenRouter panel `conf` 18.0% [14.2, 22.8], `conf_w` 18.6% [14.5, 23.4];
  GPT-4o panel `conf` 17.8% [13.6, 22.2]; local five `conf_w` 13.0% [9.5, 16.9], `conf` 11.8% [8.6, 15.4].
  Paired: OpenRouter `conf` minus local `conf` +6.2 points [+3.3, +9.8]; minus GPT-4o panel +0.3 [-1.5, +2.4]
  (null); local `conf_w` minus OpenRouter `conf` -5.0 [-8.3, -2.4]. GPT-4o panel cut to the top 20 letters
  with the 1e-6 floor: unchanged (17.8%). Within-subject AP: OpenRouter `conf` 0.510 [0.389, 0.595] against
  local `conf_w` 0.353 [0.247, 0.438].
- Downloads split: Coder 1.5B and 3B AWQ from Hugging Face; 7B-Instruct-AWQ and Coder-7B-AWQ weights from
  ModelScope (`MIRROR=modelscope`), config and tokenizer files from Hugging Face at the pinned revision.
  Every weight file is checked against the Hugging Face LFS sha256 for that revision, so the bytes are the
  pinned ones whatever the mirror.

## 2026-12-05 Reviewer timing tooling (5.1), related work (5.2), ADRs

- `itemtriage/human.py`: `build_session(annotator)` freezes a 100-item timed session: the next 50 items by
  `conf_w` in the judgeable test subjects and 50 random items, none already labelled, seed 42. `label --session`
  records seconds per item. No human session was run. The owner runs:
  `python3 -m itemtriage.cli label-session --annotator shiv` then
  `python3 -m itemtriage.cli label --annotator shiv --session`. Test `tests/itemtriage/test_timing_session.py`.
- `docs/related_work.md`: a Study 3 section with EvalPlus (arXiv 2305.01210) and Parsewave's SWE-sweep,
  AutomationBench Verified and OSWorld 2.0 Verified pages, each read on 5 December 2026 and quoted only for what
  the page says.
- ADR-046 (canonical output values) and ADR-047 (Study 3 labels, split and freeze) added.
- `pyproject.toml`: `autoawq==0.2.9` in the `gpu` extra; new `study3` extra with `httpx==0.28.1` and
  `opentimestamps-client==0.8.0`.
- Full CI now regenerates subjects, allocation, stage2, stronger, spend, code docs and both Study 3
  evaluations, and checks `docs/LABELS_CODE.md` for determinism.

## 2026-12-05 Grader checks and mutation (4.1, 4.2), label-free summaries

- `exec_checks.jsonl` and `exec_mutation.jsonl`: 591 tasks each, all in the sandbox. No labels joined.
- Shipped references (planted copies included) pass their tests on all 591 tasks, and none is flaky over five
  runs. A null submission passes on 4 dev tasks (zero 2, empty list 1, first argument 1) and 4 test tasks
  (zero 3, first argument 1).
- Mutation: undefined (no mutation site) on 10 dev and 99 test tasks. Mean share of mutants killed 0.875 (dev),
  0.862 (test).

## 2026-12-05 API generation done, local generation started (4.3)

- qwen3-coder: 3,546 samples, 78 errors on the first pass all redone, $0.661. gpt-4o-mini: 3,546 samples,
  $0.342. `results/api_spend.json`: OpenRouter $1.18 of $12, OpenAI Study 3 $0.34 of $8.
- Download fix: a part that ran out of its 20 retries stopped the 7B download. Retries raised to 500 (each
  resumes the part); no bytes lost.
- Coder-1.5B downloaded and sha256-verified at revision 2e1fd397. Local generation started under GpuLock with
  expandable segments (nvidia-smi before: 12 MiB used, 44 C). About 4 s per sample, so about 4 hours for
  3,546 samples. transformers warns that `top_k` is not a valid flag on the greedy sample; on sampled calls
  top_k=0 disables the top-k filter.

## 2026-12-05 API sample runs, dev check, AWQ dropped (4.3, 4.4)

- Sandbox runs of the API samples done: 7,092 rows in `data/itemtriage/code/exec_samples.jsonl` (591 tasks x 2
  models x 6 samples).
- `code-eval --split dev` ran as a code check (`results/itemtriage/study3_dev.json`). The local panel had no
  samples yet, so its scores are ties and only exercise the tie path. local_api (API samples only so far),
  precision at 10%: real labels (134 tasks, 17 positives) consensus 0.21 [0.00, 0.50], solve_rate 0.21
  [0.00, 0.43]; planted (147 tasks, 30 positives) consensus 0.93 [0.60, 1.00], solve_rate 0.93 [0.80, 1.00],
  solve_rate AP 0.961. Nothing was changed after it.
- AWQ is not usable. transformers 5.7 loads AWQ through `gptqmodel` (>= 5 for its hooks). gptqmodel ships
  only source tarballs that compile CUDA kernels, and a dry run of the unpinned install would move torch
  2.11.0 to 2.15.0, transformers 5.7.0 to 5.23.0 and numpy 2.4.4 to 2.2.6. With those pinned the resolver
  picks gptqmodel 4.2.5, also source only and older than transformers' AWQ path. Not installed. `autoawq` stays
  in .venv but is removed from pyproject and the AWQ load path is deleted.
- Coder-3B and Coder-7B switch to NF4 (bitsandbytes, already working) from the fp16 checkpoints, downloading
  now (Coder-7B weights via ModelScope, Coder-3B via the Hub, both sha256-checked). PREREG_3 is not frozen,
  so this is not a deviation; its threats line now says NF4.
- GPU queue (`logs/study3_gpu_queue.log`): after coder-1.5b, coder-3b then coder-7b, one process at a time,
  nvidia-smi logged before each load, one retry, then the sandbox runs of all samples.
- 2.1 (7B MC, exploratory): NF4 failed the 5.5 GB gate, AWQ is blocked as above. GGUF is next.

## 2026-12-05 coder-1.5b done, coder-3b running, 7B GGUF prepared (4.3, 2.1)

- coder-1.5b: 3,546 samples, 5.05 s per sample, peak allocated 2.92 GiB, load 5.3 s
  (`data/itemtriage/raw/codegen_coder-1.5b.jsonl`). Its sandbox runs started on CPU.
- coder-3b NF4 at revision 488639f1 (fp16 checkpoint sha256-verified): nvidia-smi before load 12 MiB, 70 C.
  About 11 s per sample (NF4 decoding is slower than fp16), so about 11 hours. coder-7b follows.
- 2.1 fallback (b), GGUF: Qwen/Qwen2.5-7B-Instruct-GGUF q4_k_m at revision bb5d59e0, both shards
  sha256-verified. Runner: `itemtriage.gpu.GGUFModel`, llama.cpp with every layer on the GPU, behind the same
  last-position logits call; tokenizer from Qwen/Qwen2.5-7B-Instruct. llama-cpp-python 0.3.19 (cu124 wheel,
  sha256-verified) plus nvidia-cuda-runtime-cu12 and nvidia-cublas-cu12 in .venv; the dry run changed no
  torch, numpy or transformers version. Queued after the coders: 20-item smoke test, gate 5.5 GB by nvidia-smi,
  then the full pass (`logs/study3_7b_gguf.log`).

## 2026-12-05 README and RESULTS generators (5.2)

- `itemtriage/readme.py`: the cost-of-confidentiality bullet now reads `results/itemtriage/stronger.json`
  (OpenRouter open-weight panel, conf, precision at 10% 18.0% [14.2, 22.8], +6.2 points [+3.3, +9.8] over local5
  conf, exploratory). Limitation 5 now points to PREREG_3. Its final wording waits for the test result.
- Regenerated the report, README blocks and docs/RESULTS.md (Study 3 dev and stronger sections). The README
  went to 2,615 words against the 2,600 cap, so both new sentences were shortened. Claims and shape tests pass.
- coder-3b at 873 of 3,546 at 16:35 (12.1 s per sample with thermal pauses).

## 2026-12-05 coder-3b done, coder-7b running (4.3)

- coder-3b NF4: 3,546 samples, 9.43 s per sample, peak allocated 2.01 GiB, load 12.0 s. Sandbox runs started.
- coder-7b NF4 at revision c03e6d35 (fp16 checkpoint sha256-verified): nvidia-smi before load 12 MiB, 82 C.
  First 32 samples average 7.8 s; nvidia-smi 5,680 MiB of 6,144 while generating. About 8 hours.

## 2026-12-06 all generations done, dev check, PREREG_3 frozen (4.4, 4.5)

- coder-7b NF4: 3,546 samples, 6.41 s per sample, peak allocated 5.38 GiB, load 26.1 s. Sandbox runs of all
  five models done: 17,730 rows in `exec_samples.jsonl` (591 x 5 x 6). Empty extracted code: coder-1.5b 8,
  coder-7b 1, others 0 (they count as failing samples).
- Dev check with all five models (`study3_dev.json`), precision at 10%, real labels (134 tasks, 17 positives):
  local consensus 0.29 [0.07, 0.57], solve_rate 0.21 [0.00, 0.50]; local_api consensus 0.29 [0.07, 0.57],
  solve_rate 0.14 [0.00, 0.43]. Planted (147, 30): consensus 0.87 local, 0.93 local_api; solve_rate 0.93 both.
  Nothing changed after it. PREREG_3's "already seen" bullet now says the dev runs used API-only and then all
  five models.
- Frozen at 2026-12-05T23:53:10Z: `results/itemtriage/prereg3_freeze.json`, PREREG_3 sha256 30f97ae8f4d5...,
  panels local (3 coders) and local_api (plus qwen3-coder, gpt-4o-mini), every model complete, snapshots and the
  sha256 of generations.parquet and exec_samples.jsonl. `ots stamp` submitted to three calendars
  (`prereg3_freeze.json.ots`); `ots upgrade` can complete the proof after a Bitcoin block.

## 2026-12-06 Study 3 test evaluation, the single run (4.6)

- `python3 -m itemtriage.cli code-eval --split test`, run once after the freeze, attempt 1, no failure.
  Output `results/itemtriage/study3.json`. Test split MBPP, 427 tasks: real labels 397 tasks, 101 positives
  (base rate 25.4% [21.4, 29.9]); planted 326 tasks, 30 positives (9.2% [6.5, 12.8]).
- Precision at 10%, local panel, real: consensus 55.0% [37.5, 67.5], solve_rate 50.0% [32.5, 65.0], random
  30.0% [17.5, 45.0], length 40.0%, mutation 22.5%. local_api: consensus 55.0% [37.5, 70.0], solve_rate 52.5%.
- H7 (local, real, consensus minus solve_rate) +5.0 [-12.5, +22.5] points: inconclusive. H8 (local_api)
  +2.5 [-15.0, +17.5]: inconclusive. H9 planted: local -21.2 [-39.4, +3.0] inconclusive, local_api
  -27.3 [-45.5, -3.0] reversed (solve_rate beats consensus on plants). H10 confidentiality cost: real
  +0.0 [-7.5, +10.0], planted +3.0 [+0.0, +9.1] points.
- Without a decision rule: mutation minus solve_rate -27.5 [-42.5, -2.5] (local, real), below; output_agree is
  the best planted-label scorer (local_api 63.6% [42.4, 78.8], AUROC 0.950) but -7.5 [-22.5, +10.0] on real.
  consensus minus random +25.0 [+0.0, +42.5] (local), +25.0 [+2.5, +42.5] (local_api).
- grader_flags marks 4 test tasks. By design (ADR-045) a plant keeps reference and tests consistent, so it cannot
  catch plants; its planted precision comes from its tie key.
- Reports, README blocks, RESULTS, LABELS_CODE and api_spend regenerated. README limitation 5 now states the H7
  result from `study3.json`; claims and shape tests pass (word cap and the 12-interval cap both bound).

## 2026-12-06 7B GGUF: a bug found and fixed (2.1)

- First full pass wrote 1,802 rows, then failed on a prompt over 512 tokens. Inspection: llama-cpp-python 0.3.19
  fills `Llama.scores` only with `logits_all`, so every row held the zero buffer (all letter logprobs
  -11.238909, one distinct value). The smoke test passed the memory gate but its rows were invalid too. All
  rows moved out of `data/` (not used). The unit test's fake had copied my wrong assumption; it now mimics
  the library.
- Fix: `GGUFModel` reads the last token's logits with `llama_get_logits_ith(ctx, -1)`. Smoke rerun: 40 rows, 40
  distinct, top-1 token a letter in 40, letter mass 1.0, argmax agrees with the NF4 7B smoke rows on 36 of 40;
  nvidia-smi 4,760 MiB (4.99 GB), under the 5.5 GB gate, 0.097 s per row. Full pass running.
- `stronger.SEVEN_B` now names `qwen2.5-7b-gguf`.

## 2026-12-06 final checkpoint

- Determinism: spend, code-docs, report, system_design_numbers, fill_handoff, code-eval --split test (the CI
  determinism rerun, not a new evaluation) and stronger, run twice: README, RESULTS, the itemtriage report,
  LABELS_CODE, api_spend, SYSTEM_DESIGN, HANDOFF, study3.json and stronger.json byte-identical.
- Tests: routing and v1 59 passed; itemtriage 74 passed; tests/hv2 has no tests (removed in 100729cb). ruff
  clean. README claims and shape tests pass.
- 7B GGUF full pass: 11,400 rows (5,700 x 2 orders), 0.258 s per row, nvidia-smi 4,786 MiB. stronger.json
  (exploratory, MMLU test, 3,380 items), precision at 10%: qwen2.5-7b-gguf conf 14.2% [10.7, 18.0], local6
  conf_w 13.3% [9.8, 17.2], local5 conf_w 13.0% [9.5, 16.9], openrouter conf 18.0% [14.2, 22.8]. Paired: 7B
  minus local5 conf +2.4 [+0.0, +5.0], local6 minus local5 conf_w +0.3 [-1.2, +2.4] points. Orders agree on
  82.4% of the 7B's items.
- .gitignore now tracks `results/api_spend.json`, `results/itemtriage/openrouter_calls.jsonl` and the freeze's
  `.ots` proof. ADR-048 records the quantisation choices.

## 2026-12-06 handover

**Spend against caps** (`results/api_spend.json`): OpenRouter $1.18 of $12 (stage 2 $0.51 of $7: MC panel
$0.497, verify $0.014; stage 4 codegen $0.665 of $5). OpenAI Study 3 $0.34 of $8 (stage 4 codegen; stage 2 used
none). Repository OpenAI total $7.52 of $25.

**Three most important findings**
1. Study 3, preregistered: on MBPP real errors, sample consensus flags 55.0% [37.5, 67.5] at a 10% budget
   against a 25.4% base rate, but does not beat the plain solve rate: H7 +5.0 [-12.5, +22.5] points,
   inconclusive; H8 inconclusive. On planted wrong keys the solve rate beats consensus (H9 reversed on local_api,
   -27.3 [-45.5, -3.0]).
2. Confidentiality costs nothing measurable on code: adding the two API models to the local coders changes
   consensus by +0.0 [-7.5, +10.0] points (real) and +3.0 [+0.0, +9.1] (planted) (H10).
3. On MMLU (exploratory), larger open-weight models via OpenRouter beat the local panel by +6.2 [+3.3, +9.8]
   points and match the gpt-4o panel (+0.3 [-1.5, +2.4]); a local 7B adds little (+0.3 [-1.2, +2.4] to the
   five-model panel).

**Negative and null results:** H7, H8 and H9 (local) inconclusive, H9 (local_api) reversed. `mutation` is below
the solve rate on real labels (-27.5 [-42.5, -2.5]). AWQ could not run; the first 7B GGUF pass produced invalid
rows, discarded and redone.

**Failures and skips:** AWQ dropped (ADR-048). First 7B GGUF pass invalid (logits read from an unfilled buffer),
fixed and rerun. No step skipped.

**What the owner must do**
- Make the commits and the push of `hv2/e0-e1`: a session hook blocked commits, so the commands are printed at
  the end of the session. Nothing touches main or the pull request.
- Run `ots upgrade results/itemtriage/prereg3_freeze.json.ots` after a Bitcoin block confirms, then commit the
  upgraded proof, and `ots verify` it.
- `.venv` gained llama-cpp-python 0.3.19 and nvidia CUDA 12 runtime and cuBLAS; record them if the lock matters.
- `docs/ITEMTRIAGE_REPORT.md` was left untracked and untouched.
