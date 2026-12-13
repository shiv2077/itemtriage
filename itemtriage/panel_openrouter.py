"""Open-weight models through OpenRouter. Exploratory. Label-free.

Each call asks OpenRouter to route only to providers that support every requested parameter
(`provider.require_parameters`). Every response is appended as it arrives to
data/itemtriage/raw/openrouter_<slug>_<purpose>.jsonl with the model id, prompt version, item hash, shift, the
provider that served it, its system_fingerprint and OpenRouter's reported cost, so a stopped run resumes and
every number regenerates on CPU. The spend is also appended to results/itemtriage/openrouter_calls.jsonl.
Panels that use this module are not confidential (ADR-037): only public benchmark items are sent.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from . import ingest, paths, prompts

URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_URL = "https://openrouter.ai/api/v1/models"
CALLS = paths.RESULTS / "openrouter_calls.jsonl"
PROMPT_VERSION = "mc-v1"
TOP_LOGPROBS, MIN_TOP_LOGPROBS, SEED = 20, 5, 42
# Cloudflare returned no log probabilities for Llama 3.3 70B in the pilot despite require_parameters. Parasail
# serves both models in fp8 and is tried first, so both panel models run at one quantisation where possible.
ROUTING = {"require_parameters": True, "order": ["Parasail"], "ignore": ["Cloudflare"]}
WORKERS = 8
RETRIES = 3
_lock = threading.Lock()


def key() -> str:
    """The key from the environment or .env. Never printed or logged."""
    if not os.environ.get("OPENROUTER_API_KEY"):
        from dotenv import load_dotenv

        load_dotenv(paths.ROOT / ".env")
    k = os.environ.get("OPENROUTER_API_KEY")
    if not k:
        raise SystemExit("OPENROUTER_API_KEY is missing")
    return k


def raw_path(slug: str, purpose: str):
    return paths.RAW / f"openrouter_{slug}_{purpose}.jsonl"


def rows(slug: str, purpose: str) -> list[dict]:
    p = raw_path(slug, purpose)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def usable(r: dict) -> bool:
    """No error, and for letter calls at least MIN_TOP_LOGPROBS top log probabilities (ADR-044)."""
    return r.get("error") is None and (r.get("top_logprobs") is None or len(r["top_logprobs"]) >= MIN_TOP_LOGPROBS)


def done(slug: str, purpose: str, model: str, version: str) -> set:
    return {(r["item_hash"], r["shift"]) for r in rows(slug, purpose) if r["model"] == model and r["prompt_version"] == version
            and usable(r)}


def prices(model: str) -> tuple[float, float]:
    """Live USD per token (prompt, completion) from OpenRouter's model list."""
    data = httpx.get(MODELS_URL, timeout=60).json()["data"]
    p = next(m["pricing"] for m in data if m["id"] == model)
    return float(p["prompt"]), float(p["completion"])


def spent() -> float:
    if not CALLS.exists():
        return 0.0
    return sum(json.loads(x).get("cost_usd") or 0.0 for x in CALLS.read_text().splitlines() if x.strip())


def call(body: dict) -> tuple[dict, float]:
    """POST one chat completion to OpenRouter. Retries transient errors. Returns (json, seconds)."""
    return post(URL, key(), body)


def post(url: str, api_key: str, body: dict, timeout: float = 180) -> tuple[dict, float]:
    """The same for any OpenAI-compatible endpoint."""
    h = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    for attempt in range(RETRIES):
        t0 = time.time()
        try:
            r = httpx.post(url, headers=h, json=body, timeout=timeout)
        except httpx.HTTPError as e:
            err = {"error": {"message": f"request failed: {type(e).__name__}"}}
        else:
            err = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"error": {"message": r.text[:200]}}
            if r.is_success and "error" not in err:
                return err, time.time() - t0
            if r.status_code in (400, 401, 402, 403, 404):
                return err, time.time() - t0
        time.sleep(2 ** attempt)
    return err, time.time() - t0


def record(slug: str, purpose: str, item: dict, shift: int, model: str, version: str, tag: str, resp: dict,
           seconds: float, extra: dict) -> dict:
    """Append one keyed response row and its spend line."""
    usage = resp.get("usage") or {}
    row = {"item_id": item["item_id"], "item_hash": item["item_hash"], "shift": shift, "model": model,
           "prompt_version": version, "tag": tag, "provider": resp.get("provider"),
           "system_fingerprint": resp.get("system_fingerprint"), "response_model": resp.get("model"),
           "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
           "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
           "cost_usd": usage.get("cost"), "seconds": round(seconds, 3),
           "error": (resp.get("error") or {}).get("message"), **extra}
    with _lock:
        paths.RAW.mkdir(parents=True, exist_ok=True)
        with open(raw_path(slug, purpose), "a") as fh:
            fh.write(json.dumps(row) + "\n")
        CALLS.parent.mkdir(parents=True, exist_ok=True)
        with open(CALLS, "a") as fh:
            fh.write(json.dumps({"model": model, "purpose": f"{purpose}:{tag}", "provider": row["provider"],
                                 "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
                                 "cost_usd": row["cost_usd"]}) + "\n")
    return row


def mc_item(slug: str, model: str, tag: str, item: dict, shift: int) -> dict:
    text, order = prompts.mc_prompt(item, shift)
    prompts.check_prompt(text, item, order)
    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 1,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS, "seed": SEED, "provider": ROUTING}
    resp, sec = call(body)
    ch = (resp.get("choices") or [{}])[0]
    lp = ((ch.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
    top = [{"token": a["token"], "logprob": a["logprob"]} for a in lp]
    return record(slug, "mc", item, shift, model, PROMPT_VERSION, tag, resp, sec,
                  {"order": order, "text": (ch.get("message") or {}).get("content"), "top_logprobs": top})


def item_dicts(ids: list[str]) -> list[dict]:
    import pandas as pd

    items = pd.read_parquet(paths.ITEMS).set_index("item_id").loc[ids].reset_index()
    out = items.to_dict("records")
    for it in out:
        it["options"] = list(it["options"])
        it["item_hash"] = ingest.text_hash(it["question"], it["options"])
    return out


def run_mc(slug: str, model: str, ids: list[str], tag: str, shifts=(0, 1), cap_usd: float | None = None) -> dict:
    """Direct-letter calls for every (item, shift) not yet cached. Stops when the OpenRouter spend passes cap_usd."""
    items = item_dicts(ids)
    d = done(slug, "mc", model, PROMPT_VERSION)
    todo = [(it, s) for it in items for s in shifts if (it["item_hash"], s) not in d]
    start = spent()
    n_err = 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(mc_item, slug, model, tag, it, s) for it, s in todo]
        for k, f in enumerate(as_completed(futs), 1):
            if not usable(f.result()):
                n_err += 1
            if cap_usd is not None and k % 200 == 0 and spent() > cap_usd:
                for g in futs:
                    g.cancel()
                print(f"{slug}: stopped at the ${cap_usd:.2f} cap", file=sys.stderr, flush=True)
                break
            if k % 500 == 0:
                print(f"{slug} {tag}: {k}/{len(todo)}, ${spent() - start:.3f}", file=sys.stderr, flush=True)
    return {"slug": slug, "model": model, "calls": len(todo), "errors": n_err, "usd": spent() - start}
