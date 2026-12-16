# Study 4 run record

Dated record of the Study 4 runs ("hard or broken?" on HLE-Verified). Every number comes from the command or
file named beside it. No key value is printed or logged anywhere.

## 2026-12-13 Step 1: discovery

- Keys found in `.env`: `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `MISTRAL_API_KEY`, `LLAMA_API_KEY`. Names only.
- Prerequisites, from the files: `data/itemtriage/human_labels.csv` holds 150 rows, columns item_id, annotator, verdict, note, timestamp. Commit `ab8ae7a`
  holds the sandbox, API runner, cost gate and subject-cluster fixes.
- **Meta.** `GET https://api.llama.com/v1/models` and `GET https://api.llama.com/compat/v1/models` both returned
  HTTP 401 `invalid_api_key`. The key in `.env` has no quotes or whitespace. It is 49 characters of letters,
  digits and underscores. Llama API keys are expected to start with `LLM|`, so this may not be a Llama API key.
  The key was not sent to any other service. Meta's documentation site could not be fetched from this machine,
  so the variable name `LLAMA_API_KEY` is not yet confirmed there. Work stops here until a working Meta key
  exists. No other provider is substituted.
- **Mistral.** `GET https://api.mistral.ai/v1/models` returned 200 with an OpenAI-style list. The candidate
  general models are `mistral-large-latest` (alias with `mistral-large-4`, `mistral-large-4-0`, reasoning true,
  context 1,048,576) and `mistral-medium-3.5` (reasoning true). The listing carries no prices and no log
  probability flag. Both get checked in the pilot.
- **OpenRouter.** Public model list, read 2026-12-13. Open-weight candidates from a third family, with live
  prices per million tokens (input, output) and flags:
  - `deepseek/deepseek-v4-pro-0813`: $0.55, $2.00, reasoning yes, log probabilities yes.
  - `qwen/qwen3.5-397b-a17b`: $0.45, $3.00, reasoning yes, log probabilities yes.
  - `deepseek/deepseek-v4.1-flash`: $0.15, $0.20, reasoning yes, log probabilities yes.
- No chat completion was sent to any provider. Spend this step: $0.
- Second Meta key, same day. It is 48 characters of letters, digits, `-` and `_`, with no `LLM|` prefix. Both
  `https://api.llama.com/v1/models` and `https://api.llama.com/compat/v1/models` again returned HTTP 401
  `invalid_api_key`. Still blocked. No call to any other service.
- **Correction.** The Meta key was never a Llama API key. It belongs to Meta's Model API (dev.meta.ai), base URL
  `https://api.meta.ai/v1`. The two 401 results above came from testing the wrong service.
- **Meta works.** `POST /v1/chat/completions`, model `muse-spark-1.3`, "Reply with OK", `max_tokens` 16: HTTP 200.
  Usage: 11 prompt tokens, 16 completion tokens, of which 14 reasoning. The content was null because hidden
  reasoning used the cap. The owner names the key variable `META_MODEL_API_KEY`. At the time of this call `.env` on
  disk still held it as `LLAMA_API_KEY`, so the call read that name.
- **Data-use condition.** The Meta calls run on free credits. The owner accepts that Meta may use the content sent
  and returned. This also goes in PREREG_4.md.
- **API shape,** from 14 short arithmetic calls. Both APIs take OpenAI-style requests and return `choices` and
  `usage`, with reasoning tokens in `usage.completion_tokens_details.reasoning_tokens`, inside `completion_tokens`.

  | | `muse-spark-1.3` | `mistral-large-latest` |
  |---|---|---|
  | temperature 0.7 | accepted | accepted |
  | seed | `seed` accepted | `random_seed` accepted |
  | reasoning effort | minimal to max, cannot be turned off | low, medium, high, cannot be turned off |
  | log probabilities | refused (HTTP 400) | refused (HTTP 400) |
  | content | string, or null when the cap is hit | list of `thinking` and `text` blocks, needs a small adapter |

- **List prices** per million tokens (input, output): `muse-spark-1.3` $1.25, $4.25 (dev.meta.ai pricing page, as quoted
  by search results); Mistral Large 4 $0.70, $2.10 (docs.mistral.ai/inference/pricing). Reasoning is billed as output.
- The Mistral response headers report rate limits but no remaining credit, so the $40 cap applies.
- OpenRouter model: `deepseek/deepseek-v4-pro-0813`, open weights on Hugging Face. Requests go only to fp8 hosts
  that do not collect prompts.

## 2026-12-13 Step 2: data and split

- `skylenage/HLE-Verified` at revision `0bc83643672d4f68a5f89998617a639d85e7318b`. Counts and the field mapping are in
  `docs/LABELS_HLE.md`. The release marks answer and statement errors, so both classes are used.
- 452 Revision items had only their rationale revised. Their question and key were not wrong. They count as
  positives only in the all-Revision set.
- Engineering, Humanities and Other have no Revision items, so the category alone carries label signal.
- HLE text stays in the git-ignored `data/itemtriage/raw/`.

## 2026-12-13 Step 3: settings pilot

20 dev items, one sample per model and setting (`results/itemtriage/study4_pilot.json`). Settings: `a` answer only, 64
tokens. `b` reasoning at low effort, 1,536 tokens. `b_effort` low effort, 8,192 tokens. `b_visible` the model's least hidden
reasoning with the working shown in the reply, 4,096 tokens.

| model | a | b | b_effort | b_visible |
|---|---|---|---|---|
| Muse Spark 1.3 | 0/20, $0.0007 | 4/20, $0.0064 | 15/20, $0.0188 | 17/20, $0.0078 |
| Mistral Large 4 | 0/20, $0.0004 | 4/20, $0.0032 | 9/20, $0.0124 | 4/20, $0.0077 |
| DeepSeek V4 Pro | 11/20, $0.0003 | 5/20, $0.0022 | 7/20, $0.0102 | 20/20, $0.0011 |
| Mistral Large 3 (2512) | not run | not run | not run | 20/20, $0.0009 |

Cells are answers that parse and cost per call. Hidden reasoning uses up the cap in most failures. Muse Spark's least
effort is `minimal`, DeepSeek's is `none`, Mistral Large 4's is `low`. Mistral Large 3 has no hidden reasoning.

Decisions after the pilot, approved by the owner:

- The panel uses Mistral Large 3 (2512), not Mistral Large 4. The brief asked for Mistral's strongest general model. Large 4
  cannot turn hidden reasoning off and left more than half of its answers unfinished.
- The setting is `b_visible`, a 4,096-token cap in place of the brief's 1,536, for all three models.
- All 481 dev and 1,119 test items fit the caps, so no items are cut.
- The single verifier is Muse Spark at low effort with an 8,192-token cap.

## 2026-12-13 Step 4: dev

- **Samples.** 4,329 panel samples (481 items, 3 models, 3 each) and 481 `single_verifier` calls. 286 samples had no parseable
  answer: 237 Muse Spark, 47 Mistral, 2 DeepSeek. 66 verifier calls hit the cap without a verdict.
- **Pilot rule.** The repository asks for a 300-item pilot before a full pass. This dev pass ran in full before any test call
  and serves as that pilot.
- **Mistral rate limit.** The key allows 30 requests a minute. The first dev run lost calls to it, so the client now paces
  Mistral at 28 a minute. Failed calls are not cached as answers and were made again.
- **Content filter.** Meta refused 6 Muse Spark sample calls on dev. A refusal is final and counts as no answer.
- **Failed matching run.** The first dev matching run stopped after 100 pairs, because pandas stores a missing answer as NaN
  and the clustering expected None. Fixed, with a test. The cached verdicts were kept.
- **Matcher validation** (`results/itemtriage/study4_matcher.json`). 100 of 100 against the exact rule. On pairs the rule cannot
  decide, 26 of 30 and then 27 of 30 on a fresh sample. All 7 errors were false accepts. The judgments were made by the coding
  assistant before seeing the verdicts, not by a domain expert.
- **Tried and dropped.** Requiring the verifier to agree in both directions gave 26 of 30 on each sample and rejected some true
  matches. The single-direction matcher stays.
- **Scorers** (`results/itemtriage/study4_dev.json`). All ran. The unparsed rule, the `hard_vs_broken` variant, the best panel
  scorer and the matched-cost panel were fixed and are listed in PREREG_4.md. On dev `consensus_against_key` was below `disagree`,
  and `single_verifier` was above every panel scorer.
- **Spend so far** (`results/api_spend.json`, list prices): Meta $20.80, Mistral $2.33, OpenRouter $1.55. About 20 tiny probe calls
  made during discovery are not in the log.
- **Projection for test:** Meta $47.79, Mistral $4.44, OpenRouter $5.95. All stay under their caps, so no item is cut.

## 2026-12-13 Step 5: PREREG_4 frozen

- `docs/PREREG_4.md` was frozen with `python3 -m itemtriage.cli hle-freeze` and the freeze file stamped with OpenTimestamps. The
  hash and the UTC time are in `results/itemtriage/prereg4_freeze.json`.
- No model has been called on a test item. Work stops here until the file is committed and the owner says go.

## 2026-12-13 and 2026-12-14 Step 6: test sampling

- The owner committed PREREG_4 (commit `4f5cce8`) and said go. Sampling started at about 23:50 IST on 13 December.
- **DeepSeek.** 3,357 calls, no errors, $3.11.
- **Muse Spark, incomplete.** 3,112 sample calls succeeded and Meta's content filter refused 11. After that Meta answered every call
  with "Your access has been restricted due to repeated policy violations." 234 samples are missing.
- **`single_verifier`, not run.** No test item has a verifier call. The account was already restricted when the pass started.
- **Likely cause.** Dev and test together had 17 filter refusals on HLE questions. Meta gave no detail, so this is an inference.
- **A fault in the client.** It treated the restriction as an ordinary error and sent 474 calls after it began, before its error
  limits stopped the runs. It also exited with code 0. It now stops at the first such reply with a failing exit code. Tested.
- The evaluation now refuses to run while any sample or verifier call is missing. Tested. Scorers, labels and metrics are unchanged.
- No test label has been joined to any model output. No test result exists. Nothing more has been sent to Meta.
- **Mistral.** 3,357 calls, no errors, $4.31.
- **Matching, partial.** The matcher was started on the answers that exist, to fill its verdict cache only. `clusters.parquet` has no
  test rows yet.
- **Matching restarted, 2026-12-14.** The first matching run ended with its terminal session after 154 of 1,119 items. Its cached
  verdicts were kept and it was restarted.
- **Appeal route.** Meta's help centre says enforcement details are sent by email and appeals go through `https://dev.meta.ai/support`. Its
  acceptable use policy forbids using another account to get around a restriction, so no other key or account is used.

## 2026-12-14 Step 6: Meta access back, and two deviations

- The owner received no email from Meta. At 20:48 IST the same account answered normally in Meta's Playground with the same model, so
  the restriction was taken as over. The owner had made a new key on the same account and said to continue. Meta gave no reason.
- **Deviation 1.** PREREG_4 sends every test item to `single_verifier`. A question that Meta's filter refused in the sampling pass is now
  never sent to Meta again. Its missing sample counts as no answer and its missing verifier call as no verdict (0.5), which are
  PREREG_4's rules for a refusal. This covers 4 test items. Reason: repeated refusals probably caused the restriction.
- **Deviation 2.** Because of the gap, 234 Muse Spark samples and all verifier calls were made about 19 hours after the rest.
- Both were written here before any test label was joined to a model output.
- **Meta finished.** A probe, 233 samples and 1,115 verifier calls, no errors and no new refusals. 4 items were not sent.
- **Matching.** 10,071 test samples, 742 with no parseable answer.
- **The evaluation ran once**, with `python3 -m itemtriage.cli hle-eval --split test`, at its first attempt. H11 inconclusive, H12
  inconclusive, H13 reversed. Numbers are in `results/itemtriage/study4.json`.
- **Spend after step 6:** Meta $68.55, Mistral $6.64, OpenRouter $4.66.

## 2026-12-14 Step 7: extras, exploratory

- Prompts were checked on 5 Mistral calls each, then a 300-item batch, then the rest.
- **Muse Spark re-judge.** The owner approved the 600 Meta calls. All done. 49 calls were first turned away for rising traffic and
  were made again more slowly. No restriction.
- **Mistral extras.** 600 routing answers and 3,380 MMLU-Redux items, no errors, $1.45. Results are in
  `results/itemtriage/study4_extras.json`. Both extras are exploratory.
- **Matched cost on MMLU-Redux.** The brief asked for a comparison with the local panel at matched cost. The local panel has no API
  cost, so no verifier run can match it in dollars. They are compared at the same 10% review budget instead.
- **README.** Its 2,600-word limit forced cuts, including two rows of the design decisions table (ADR-039 and ADR-041). Both
  decisions stay in `docs/DECISIONS.md`.
- **Final spend** (`results/api_spend.json`, list prices): Meta $69.15 of $90, Mistral $8.09 of $40, OpenRouter $4.66 of $12, OpenAI $0.

## 2026-12-15 Step 8: full check

- `ruff check .`, `pytest tests -q` and the ci-full steps run locally, logged to `/tmp/fullcheck4.log`.
- All clean. Every generated file was byte-identical after the rerun.
