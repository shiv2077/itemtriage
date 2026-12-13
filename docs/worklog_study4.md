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
