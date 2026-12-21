"""Study 4 API panel: Meta Model API, Mistral and OpenRouter, all OpenAI-style chat endpoints. Label-free.

Panel samples see the question only, never the key. The single verifier sees the question and the key. Every
response is appended as it arrives to the git-ignored data/itemtriage/raw/hle_<slug>.jsonl, so a stopped run
resumes and a finished one makes no call. Spend goes to results/itemtriage/study4_calls.jsonl. A batch is refused
if its projected cost would pass its provider's cap, and stops early if actual spend does.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext

from . import hle_data, panel_openrouter, paths

CALLS = paths.RESULTS / "study4_calls.jsonl"
CAPS = {"meta": 90.0, "mistral": 40.0, "openrouter": 12.0, "modal": 0.0}  # USD of token spend. Modal bills GPU time
# instead, capped in strong_verifier.
MODELS = {
    # USD per million tokens (input, output), list prices read 2026-12-13. OpenRouter's are read live.
    "muse-spark": {"provider": "meta", "model": "muse-spark-1.3", "price": (1.25, 4.25), "effort": "low",
                   "least": "minimal", "seed": "seed", "source": "https://dev.meta.ai/docs/pricing-rate-limits"},
    "mistral-large": {"provider": "mistral", "model": "mistral-large-4-0", "price": (0.70, 2.10), "effort": "low",
                      "least": "low", "seed": "random_seed", "source": "https://docs.mistral.ai/inference/pricing"},
    "deepseek-pro": {"provider": "openrouter", "model": "deepseek/deepseek-v4-pro-0813", "price": None,
                     "effort": "low", "least": "none", "seed": None},
    # Piloted as an alternative: no hidden reasoning at all, so it takes no effort setting.
    "mistral-large-3": {"provider": "mistral", "model": "mistral-large-2512", "price": (0.50, 1.50), "effort": None,
                        "least": None, "seed": "random_seed", "per_minute": 28, "source": "https://mistral.ai/pricing/"},
    # Self-hosted on one Modal GPU with vLLM (scripts/modal_verifier.py), for strong_verifier only. No token price.
    # gpt-oss cannot switch reasoning off, so its least effort is low.
    "gpt-oss-120b": {"provider": "modal", "model": "openai/gpt-oss-120b", "price": (0.0, 0.0), "effort": "low",
                     "least": "low", "seed": "seed"},
}
URLS = {"meta": "https://api.meta.ai/v1/chat/completions", "mistral": "https://api.mistral.ai/v1/chat/completions",
        "openrouter": panel_openrouter.URL, "modal": None}  # the Modal URL is set at run time by strong_verifier
KEYS = {"meta": ("META_MODEL_API_KEY", "LLAMA_API_KEY"), "mistral": ("MISTRAL_API_KEY",), "openrouter": ("OPENROUTER_API_KEY",),
        "modal": ("MODAL_VERIFIER_TOKEN",)}
# One precision, hosts that do not collect prompts, and a price ceiling (USD per million tokens).
ROUTING = {"require_parameters": True, "data_collection": "deny", "quantizations": ["fp8"], "sort": "price",
           "max_price": {"prompt": 1.4, "completion": 2.7}}
SETTINGS = {"a": {"max_tokens": 64, "effort": "least"}, "b": {"max_tokens": 1536, "effort": "effort"},
            "b_effort": {"max_tokens": 8192, "effort": "effort"},
            "b_visible": {"max_tokens": 4096, "effort": "least"}}  # least hidden reasoning, working shown in the reply
EXTRA = {"judge": {"max_tokens": 2048, "effort": "least", "temperature": 0.0}}  # study4_extras only, never piloted
PANEL = ("muse-spark", "mistral-large-3", "deepseek-pro")  # chosen after the pilot
SETTING = "b_visible"
JUDGE, JUDGE_SETTING = "muse-spark", "b_effort"  # the single verifier
TEMPERATURE, N_SAMPLES, SEED, WORKERS, TIMEOUT = 0.7, 3, 42, 16, 600
PROMPT_VERSION = "hle-v1"
VERIFY_VERSION = "hle-verify-v1"
VERSIONS = {"sample": PROMPT_VERSION, "verify": VERIFY_VERSION, "judge": "routing-judge-v1", "verify_mc": "mmlu-verify-v1"}
ANSWER_ONLY = "{q}\n\nReply with the final answer only, on one line, in the form:\nFinal answer: <answer>"
REASONED = ("{q}\n\nWork out the answer, keeping any explanation short. End with one line in exactly this form:\n"
            "Final answer: <answer>")
VERIFY = ("Below are an exam question and its recorded answer key. Keys are sometimes wrong. Solve the question yourself, "
          "then decide whether the recorded key is correct.\n\nQuestion:\n{q}\n\nRecorded key:\n{k}\n\n"
          'End with one JSON object on its own line: {{"key_correct": true or false, "confidence": <0 to 100>}}\n'
          "confidence is how sure you are of that verdict.")
_lock = threading.Lock()


def key(provider: str) -> str:
    """The provider's key from the environment or .env. Never printed or logged."""
    from dotenv import load_dotenv

    load_dotenv(paths.ROOT / ".env")
    for name in KEYS[provider]:
        if os.environ.get(name):
            return os.environ[name]
    raise SystemExit(f"{KEYS[provider][0]} is missing")


def price(slug: str) -> tuple[float, float]:
    m = MODELS[slug]
    if m["price"]:
        return m["price"]
    a, b = panel_openrouter.prices(m["model"])
    return max(a * 1e6, ROUTING["max_price"]["prompt"]), max(b * 1e6, ROUTING["max_price"]["completion"])


def spent(provider: str) -> float:
    if not CALLS.exists():
        return 0.0
    rows = map(json.loads, filter(str.strip, CALLS.read_text().splitlines()))
    return sum(r["cost_usd"] or 0.0 for r in rows if r["provider"] == provider)


def raw_path(slug: str):
    return paths.RAW / f"hle_{slug}.jsonl"


def rows(slug: str) -> list[dict]:
    """Cached responses. A line cut short by an interrupted run is skipped, so its call is made again."""
    out = []
    if raw_path(slug).exists():
        for x in filter(str.strip, raw_path(slug).read_text().splitlines()):
            try:
                out.append(json.loads(x))
            except json.JSONDecodeError:
                continue
    return out


NOT_SENT = "not sent: the provider's content filter refused this question before"


def filtered(r: dict) -> bool:
    """The provider's content filter refused the prompt. Final: a retry gives the same refusal."""
    return "content management policy" in (r["error"] or "") or r["error"] == NOT_SENT


def skip_refused(slug: str, kind: str, setting: str, todo: list[tuple[dict, int]]) -> list[tuple[dict, int]]:
    """Drop calls whose question this model's provider has refused before, and cache each as refused, at no cost."""
    refused = {r["item_id"] for r in rows(slug) if filtered(r)}
    skip = [(i, s) for i, s in todo if i["item_id"] in refused]
    with open(raw_path(slug), "a") if skip else nullcontext() as fh:
        for i, s in skip:
            fh.write(json.dumps({
                "item_id": i["item_id"], "item_hash": i["item_hash"], "model": MODELS[slug]["model"], "kind": kind,
                "prompt_version": VERSIONS[kind], "setting": setting, "sample": s, "text": "", "finish_reason": None,
                "response_model": None, "host": None, "input_tokens": None, "output_tokens": None, "cost_usd": 0.0,
                "seconds": 0.0, "reasoning_tokens": None, "error": NOT_SENT}) + "\n")
    return [(i, s) for i, s in todo if i["item_id"] not in refused]


def blocked(r: dict) -> bool:
    """The provider has restricted the account. Every further call fails, so the run must stop at once."""
    return "access has been restricted" in (r["error"] or "")


def usable(r: dict) -> bool:
    return r["error"] is None or filtered(r)


def cache_key(r: dict) -> tuple:
    return r["item_hash"], r["model"], r["prompt_version"], r["setting"], r["sample"]


def text_of(message: dict) -> str:
    """Visible text. Mistral returns a list of `thinking` and `text` blocks, the others a string or null."""
    c = message.get("content")
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if b.get("type") == "text")
    return c or ""


def body(slug: str, setting: str, text: str, sample: int) -> dict:
    m, s = MODELS[slug], (SETTINGS | EXTRA)[setting]
    b = {"model": m["model"], "messages": [{"role": "user", "content": text}], "temperature": s.get("temperature", TEMPERATURE),
         "max_tokens": s["max_tokens"]}
    effort = m[s["effort"]]
    if m["provider"] == "openrouter":
        b |= {"reasoning": {"effort": effort}, "provider": ROUTING, "usage": {"include": True}}
    elif effort:
        b["reasoning_effort"] = effort
    if m["seed"]:
        b[m["seed"]] = SEED + sample
    return b


def render(kind: str, setting: str, item: dict) -> str:
    if kind == "judge":
        return item["question"]
    if kind in ("verify", "verify_mc"):
        return VERIFY.format(q=item["question"], k=item["key"])
    return (ANSWER_ONLY if setting == "a" else REASONED).format(q=item["question"])


class Pace:
    """Spaces call starts so that a model stays under its requests-per-minute limit."""

    def __init__(self, per_minute: float | None):
        self.gap, self.next, self.lock = 60 / per_minute if per_minute else 0.0, 0.0, threading.Lock()

    def wait(self) -> None:
        with self.lock:
            at = max(self.next, time.monotonic())
            self.next = at + self.gap
        time.sleep(max(at - time.monotonic(), 0))


def ask(slug: str, kind: str, setting: str, item: dict, sample: int, purpose: str, p: tuple[float, float],
        pace: Pace) -> dict:
    m = MODELS[slug]
    pace.wait()
    resp, sec = panel_openrouter.post(URLS[m["provider"]], key(m["provider"]),
                                      body(slug, setting, render(kind, setting, item), sample), TIMEOUT)
    u = resp.get("usage") or {}
    ch = (resp.get("choices") or [{}])[0]
    ti, to = u.get("prompt_tokens"), u.get("completion_tokens")
    usd = u.get("cost")
    if usd is None and ti is not None:
        usd = (ti * p[0] + (to or 0) * p[1]) / 1e6
    err = resp.get("error") or (None if resp.get("choices") else resp.get("message") or "no choices")
    use = {"input_tokens": ti, "output_tokens": to, "cost_usd": usd, "seconds": round(sec, 2),
           "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")}
    row = {"item_id": item["item_id"], "item_hash": item["item_hash"], "model": m["model"], "kind": kind,
           "prompt_version": VERSIONS[kind], "setting": setting,
           "sample": sample, "text": text_of(ch.get("message") or {}), "finish_reason": ch.get("finish_reason"),
           "response_model": resp.get("model"), "host": resp.get("provider"), **use,
           "error": None if err is None else str(err.get("message") if isinstance(err, dict) else err)[:300]}
    with _lock:
        raw_path(slug).parent.mkdir(parents=True, exist_ok=True)
        for path, rec in ((raw_path(slug), row), (CALLS, {"provider": m["provider"], "model": m["model"],
                                                           "purpose": purpose, "error": err is not None, **use})):
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
    return row


def measured(slug: str, kind: str, setting: str) -> tuple[float, float] | None:
    """Mean (input, output) tokens of cached calls. Output includes reasoning tokens."""
    r = [x for x in rows(slug) if x["error"] is None and x["kind"] == kind and x["setting"] == setting and x["output_tokens"]]
    return (sum(x["input_tokens"] for x in r) / len(r), sum(x["output_tokens"] for x in r) / len(r)) if len(r) >= 20 else None


def project(slug: str, kind: str, setting: str, items: list[dict], n_calls: int) -> float:
    """USD for n_calls over these items: counted prompt length, and measured output or else the full cap."""
    p = price(slug)
    tin = sum(len(render(kind, setting, i)) for i in items) / max(len(items), 1) / 3  # 3 characters per token
    m = measured(slug, kind, setting)
    return n_calls * (max(tin, m[0] if m else 0) * p[0] + (m[1] if m else (SETTINGS | EXTRA)[setting]["max_tokens"]) * p[1]) / 1e6


def run(slug: str, ids: list[str], kind: str = "sample", setting: str = SETTING, n: int = N_SAMPLES, purpose: str = "") -> dict:
    """HLE calls. Any test item requires the committed preregistration."""
    if set(ids) - set(hle_data.split_ids("dev")):
        hle_data.require_prereg()
    return run_items(slug, hle_data.items(ids), kind, setting, n, purpose)


def run_items(slug: str, items: list[dict], kind: str, setting: str, n: int, purpose: str = "") -> dict:
    """Make every call not yet cached, behind the provider's cost gate."""
    prov, p = MODELS[slug]["provider"], price(slug)
    done = {cache_key(r) for r in rows(slug) if usable(r)}
    version = VERSIONS[kind]
    todo = [(i, s) for s in range(n) for i in items
            if (i["item_hash"], MODELS[slug]["model"], version, setting, s) not in done]
    todo = skip_refused(slug, kind, setting, todo)
    usd, before = project(slug, kind, setting, [i for i, _ in todo], len(todo)), spent(prov)
    print(f"{slug} {kind} {setting}: {len(todo)} calls, projected ${usd:.2f}; {prov} spent ${before:.2f} of "
          f"${CAPS[prov]:.0f}", file=sys.stderr, flush=True)
    if before + usd > CAPS[prov]:
        raise SystemExit(f"cost gate: {prov} would reach ${before + usd:.2f}, over its ${CAPS[prov]:.0f} cap")
    t0, errors, total, pace = time.time(), 0, before, Pace(MODELS[slug].get("per_minute"))
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(ask, slug, kind, setting, i, s, purpose or f"{kind}:{setting}", p, pace) for i, s in todo]
        for k, f in enumerate(as_completed(futs), 1):
            r = f.result()
            errors += not usable(r)
            total += r["cost_usd"] or 0.0
            if total > CAPS[prov] * 0.98 or errors > max(20, 0.2 * len(todo)) or blocked(r):
                ex.shutdown(wait=False, cancel_futures=True)
                raise SystemExit(f"{slug}: stopped early, ${total:.2f} spent, {errors} errors. Last: {r['error']}")
            if k % 100 == 0:
                print(f"{slug} {kind}: {k}/{len(todo)}, ${total - before:.2f}, {errors} errors", file=sys.stderr, flush=True)
    return {"slug": slug, "calls": len(todo), "errors": errors, "usd": round(spent(prov) - before, 4),
            "minutes": round((time.time() - t0) / 60, 1)}


FINAL = re.compile(r"final answer\s*[:：]\s*\**\s*(.*)", re.I)


def final_answer(text: str) -> str | None:
    """The text after the last "Final answer:", or None if there is none or it is empty."""
    hits = [h.strip().strip("*").strip() for h in FINAL.findall(text or "")]
    return hits[-1] if hits and hits[-1] else None


def verdict(text: str) -> float | None:
    """Verifier risk in [0, 1]: its probability that the key is wrong. None if there is no valid JSON verdict."""
    for m in reversed(re.findall(r"\{[^{}]*\}", text or "")):
        try:
            d = json.loads(m)
            c = min(max(float(d["confidence"]) / 100, 0.0), 1.0)
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(d["key_correct"], bool):
            return (1 - c) if d["key_correct"] else c
    return None


def pilot_ids(n: int = 20) -> list[str]:
    return sorted(random.Random(SEED).sample(hle_data.split_ids("dev"), n))


def pilot() -> dict:
    """20 dev items, one sample per model and setting."""
    ids, out = pilot_ids(), {}
    for slug in (m for m in MODELS if MODELS[m]["provider"] != "modal"):
        for s in SETTINGS if MODELS[slug]["effort"] else ("b_visible",):
            run(slug, ids, setting=s, n=1, purpose=f"pilot:{s}")
            got = {r["item_id"]: r for r in rows(slug) if r["error"] is None and r["setting"] == s and r["sample"] == 0
                   and r["kind"] == "sample" and r["item_id"] in set(ids)}
            v, n = list(got.values()), max(len(got), 1)
            out[f"{slug}:{s}"] = {
                "items": len(v), "usd_per_call": round(sum(r["cost_usd"] for r in v) / n, 5),
                "parsed": sum(final_answer(r["text"]) is not None for r in v),
                "hit_cap": sum(r["finish_reason"] == "length" for r in v),
                "mean_output_tokens": round(sum(r["output_tokens"] for r in v) / n),
                "mean_reasoning_tokens": round(sum(r["reasoning_tokens"] or 0 for r in v) / n),
                "mean_seconds": round(sum(r["seconds"] for r in v) / n, 1)}
    (paths.RESULTS / "study4_pilot.json").write_text(json.dumps({"item_ids": ids, "settings": SETTINGS, "results": out},
                                                                indent=1, sort_keys=True) + "\n")
    return out
