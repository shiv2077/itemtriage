"""itemtriage run: rank any multiple-choice item set for expert review under a budget.

    python3 -m itemtriage.cli run --items items.jsonl --panel panel.yaml --out DIR [--budget 0.1] [--per-stratum]
        [--blind] [--cache-only] [--workers 4]

Items are JSONL, one object per line: schema_version (1), id, question, options (list), key (index), and an
optional stratum. The panel file names each model's provider (local, openai or fake), snapshot and prompt
version. Responses are cached in DIR/cache/responses.jsonl by (item_hash, snapshot, prompt_version), so a rerun
makes no calls (ADR-036). API providers run only when the panel sets `confidential: false` (ADR-037).

API calls run `workers` at a time. The OpenAI client retries 429, 5xx, timeouts and dropped connections with
exponential backoff and jitter, and obeys Retry-After. An item whose call still fails is left out of the ranking,
named in the manifest, and asked again by the next run. The run stops when its live spend passes the ceiling that the
projection was accepted under.

Writes DIR/ranked.csv, DIR/review_queue.jsonl and DIR/manifest.json. --blind adds DIR/review_queue_blind.jsonl, the
queue without model answers, probabilities, scores or ranks. Never reads labels: the key is the item's
claimed answer, which the panel is checked against.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import costs, ingest, parse, paths, prompts, rank

SCHEMA_VERSION = 1
PROMPT_VERSION = "mc-v1"        # prompts.mc_prompt, the study's direct-letter prompt
PROVIDERS = ("local", "openai", "fake")
DEFAULT_STRATUM = "general knowledge"
TOP_LOGPROBS, SEED = 20, 42
DEFAULT_USD_WITHOUT_YES = 1.0
BLIND_FIELDS = ("id", "stratum", "question", "options", "key")
WORKERS, MAX_RETRIES, CALL_TIMEOUT = 4, 6, 60.0
CALLS = {"n": 0}                # provider calls made in this process, for tests and the manifest
TIMING = {"model_load_seconds": 0.0}  # download plus load, added by providers that load a model


# ------------------------------------------------------------------ inputs
def load_items(path: Path) -> list[dict]:
    """Validate and normalise the item file. Raises ValueError on the first bad line."""
    items, seen = [], set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"line {n}: schema_version must be {SCHEMA_VERSION}")
        for f, t in (("id", str), ("question", str), ("options", list), ("key", int)):
            if not isinstance(r.get(f), t):
                raise ValueError(f"line {n}: field {f!r} must be {t.__name__}")
        opts = r["options"]
        if not 2 <= len(opts) <= len(paths.LETTERS) or not all(isinstance(o, str) for o in opts):
            raise ValueError(f"line {n}: options must be 2 to {len(paths.LETTERS)} strings")
        if not 0 <= r["key"] < len(opts):
            raise ValueError(f"line {n}: key {r['key']} is outside the options. key is the 0-based index into "
                             f"options, so it must be 0 to {len(opts) - 1}")
        if r["id"] in seen:
            raise ValueError(f"line {n}: duplicate id {r['id']!r}")
        seen.add(r["id"])
        stratum = r.get("stratum") or DEFAULT_STRATUM
        items.append({"id": r["id"], "item_id": r["id"], "question": r["question"], "options": opts, "key": r["key"],
                      "n_options": len(opts), "stratum": stratum, "subject": stratum,
                      "item_hash": ingest.text_hash(r["question"], opts)})
    if not items:
        raise ValueError("no items")
    return items


def load_panel(path: Path) -> dict:
    import yaml

    p = yaml.safe_load(Path(path).read_text())
    models = p.get("models") or []
    if not models:
        raise ValueError("panel needs at least one model")
    for m in models:
        if m.get("provider") not in PROVIDERS:
            raise ValueError(f"{m.get('name')}: provider must be one of {PROVIDERS}")
        if not m.get("name") or not m.get("snapshot"):
            raise ValueError("every model needs a name and a pinned snapshot")
        m.setdefault("prompt_version", PROMPT_VERSION)
        if m["prompt_version"] != PROMPT_VERSION:
            raise ValueError(f"{m['name']}: only prompt_version {PROMPT_VERSION} exists")
    p["confidential"] = p.get("confidential", True)
    if p["confidential"] is not False and any(m["provider"] == "openai" for m in models):
        raise SystemExit("API providers keep prompts outside the privacy boundary. Set `confidential: false` in the "
                         "panel file to state that these items may leave it (ADR-037).")
    p.setdefault("max_usd_without_yes", DEFAULT_USD_WITHOUT_YES)
    return p


# ------------------------------------------------------------------ cache
def cache_key(item: dict, m: dict) -> str:
    return f"{item['item_hash']}|{m['snapshot']}|{m['prompt_version']}"


def read_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    out = {}
    for x in path.read_text().splitlines():
        try:
            r = json.loads(x)
        except ValueError:      # a blank line, or a line cut short when a run was killed: the call is made again
            continue
        out.setdefault(f"{r['item_hash']}|{r['snapshot']}|{r['prompt_version']}", r)
    return out


def _softmax(lp: list[float]) -> list[float]:
    mx = max(lp)
    e = [math.exp(v - mx) for v in lp]
    return [v / sum(e) for v in e]


def _row(item, m, probs, **extra) -> dict:
    return {"item_hash": item["item_hash"], "model": m["name"], "provider": m["provider"], "snapshot": m["snapshot"],
            "prompt_version": m["prompt_version"], "option_probs": None if probs is None else [round(p, 8) for p in probs],
            "answer_index": None if probs is None else int(np.argmax(probs)), **extra}


# ------------------------------------------------------------------ providers
def fake_responses(m: dict, items: list[dict]):
    """Deterministic test provider, never used for real items. It treats the option whose text is "right" as true
    and puts skill-weighted mass on it, with noise seeded by the item hash. `probabilities: false` drops them."""
    for it in items:
        CALLS["n"] += 1
        rng = np.random.RandomState(int(hashlib.sha256((m["snapshot"] + it["item_hash"]).encode()).hexdigest()[:8], 16))
        z = rng.normal(0, 1, it["n_options"])
        for j, o in enumerate(it["options"]):
            if o == "right":
                z[j] += 4 * float(m.get("skill", 0.8))
        probs = _softmax(z.tolist())
        row = _row(it, m, probs, input_tokens=0, output_tokens=0, cost_usd=0.0, latency_ms=0, system_fingerprint="fake")
        if m.get("probabilities") is False:
            row["option_probs"] = None
        yield row


def pooled(fn, m: dict, items: list[dict], workers: int, stop: threading.Event):
    """fn(m, item) for every item, at most `workers` at a time, yielded as each finishes. An exception becomes an
    {"error"} row for its item. Once `stop` is set no new call starts, and the calls in flight are still yielded."""
    left = iter(items)
    with ThreadPoolExecutor(workers) as ex:
        live: dict = {}
        while True:
            while len(live) < workers and not stop.is_set() and (it := next(left, None)) is not None:
                live[ex.submit(fn, m, it)] = it
            if not live:
                return
            for f in wait(live, return_when=FIRST_COMPLETED).done:
                it = live.pop(f)
                try:
                    yield f.result()
                except Exception as e:
                    yield {"item_hash": it["item_hash"], "model": m["name"], "error": f"{type(e).__name__}: {e}"[:300],
                           "cost_usd": getattr(e, "cost_usd", 0.0), "fatal": getattr(e, "status_code", None) in (401, 403, 404)}


def openai_client():
    import openai

    costs.rcost.require_keys("OPENAI_API_KEY")
    return openai.OpenAI(max_retries=MAX_RETRIES, timeout=CALL_TIMEOUT)


def openai_responses(m: dict, items: list[dict], workers: int = WORKERS, stop: threading.Event | None = None):
    """One direct-letter call per item, the study's request shape (panel_api): temperature 0, one token, top 20."""
    client = openai_client()

    def one(m, it):
        text, order = prompts.mc_prompt(it, 0)
        prompts.check_prompt(text, it, order)
        t0 = time.time()
        with costs.log_call(m["snapshot"], "run:mc") as rec:
            r = client.chat.completions.create(model=m["snapshot"], messages=[{"role": "user", "content": text}],
                                               temperature=0, max_tokens=1, logprobs=True, top_logprobs=TOP_LOGPROBS,
                                               seed=SEED)
            rec["input_tokens"], rec["output_tokens"] = r.usage.prompt_tokens, r.usage.completion_tokens
        usd = costs.cost_usd(m["snapshot"], r.usage.prompt_tokens, r.usage.completion_tokens)
        try:
            top = [{"token": a.token, "logprob": a.logprob} for a in r.choices[0].logprobs.content[0].top_logprobs]
            lp, _missing, _ = parse.letter_logprobs(top, it["n_options"])
        except Exception as e:
            e.cost_usd = usd        # a reply without usable probabilities was still paid for
            raise
        return _row(it, m, _softmax(lp), input_tokens=r.usage.prompt_tokens, output_tokens=r.usage.completion_tokens,
                    cost_usd=usd, latency_ms=round(1000 * (time.time() - t0)), system_fingerprint=r.system_fingerprint,
                    response_model=r.model)

    for r in pooled(one, m, items, workers, stop or threading.Event()):
        CALLS["n"] += 1
        yield r


def local_responses(m: dict, items: list[dict]):
    """The study's local scoring (panel_local): two option orders, letter log-softmax, mean probability. GPU lock held."""
    import torch

    from . import panel_local
    from .gpu import GpuLock, load_model

    _repo, quant, _family = panel_local.MODELS[m["name"]]
    with GpuLock(wait=True):
        t_load = time.monotonic()
        model, tok = load_model(m["snapshot"], quant)
        TIMING["model_load_seconds"] += time.monotonic() - t_load
        with torch.inference_mode():
            for it in items:
                lids = panel_local.letter_token_ids(tok, it["n_options"])
                per_order = []
                t0 = time.time()
                for shift in panel_local.SHIFTS:
                    text, order = prompts.mc_prompt(it, shift)
                    prompts.check_prompt(text, it, order)
                    x = torch.tensor([panel_local._chat_ids(tok, text)], device=model.device)
                    lp = torch.log_softmax(model(input_ids=x).logits[0, -1].float(), dim=-1)
                    letter = [float(torch.logsumexp(lp[lids[L]], dim=0)) for L in paths.LETTERS[: it["n_options"]]]
                    per_order.append(_softmax(parse.unpermute(letter, order)))
                CALLS["n"] += 1
                probs = np.mean(per_order, axis=0).tolist()
                yield _row(it, m, probs, input_tokens=int(x.shape[1]), output_tokens=0, cost_usd=0.0,
                           latency_ms=round(1000 * (time.time() - t0)), system_fingerprint=None)
        del model


PROVIDER_FN = {"fake": fake_responses, "openai": openai_responses, "local": local_responses}


def project_cost(panel: dict, todo: dict) -> dict:
    plan = [{"model": m["snapshot"], "purpose": "run:mc", "n_calls": len(todo[m["name"]]),
             "est_input_tokens": sum(len(prompts.mc_prompt(i, 0)[0]) for i in todo[m["name"]]) / max(len(todo[m["name"]]), 1) / 4
             + costs.CHAT_OVERHEAD_TOKENS, "est_output_tokens": 1}
            for m in panel["models"] if m["provider"] == "openai"]
    return costs.gate(plan) if plan else {"projected_usd": 0.0}


# ------------------------------------------------------------------ scoring and flags
def score(items: list[dict], panel: dict, resp: dict) -> tuple[str, np.ndarray, np.ndarray, list]:
    """conf when every response has probabilities, else disagree, each with the other as its tie key (ADR-040)."""
    rows = [[resp[cache_key(it, m)] for m in panel["models"]] for it in items]
    key = np.array([it["key"] for it in items])
    wrong = np.array([[r["answer_index"] != k for r in rs] for rs, k in zip(rows, key)], float)
    disagree = wrong.mean(axis=1)
    if all(r["option_probs"] is not None for rs in rows for r in rs):
        conf = np.array([np.mean([1 - r["option_probs"][k] for r in rs]) for rs, k in zip(rows, key)])
        return "conf", conf, disagree, rows
    return "disagree", disagree, np.zeros(len(items)), rows


def flag(items: list[dict], s1: np.ndarray, s2: np.ndarray, budget: float, per_stratum: bool, seed: int) -> tuple:
    """Expected-inclusion flags. Items still tied at a cutoff are ordered by sha256(seed, item_hash): reproducible,
    label-free and never row order (ADR-024)."""
    n = len(items)
    incl = np.zeros(n)
    flagged = np.zeros(n, bool)
    tieh = np.array([int(hashlib.sha256(f"{seed}|{it['item_hash']}".encode()).hexdigest()[:12], 16) for it in items], float)
    groups = [np.array([it["stratum"] for it in items])] if per_stratum else [np.array(["all"] * n)]
    g = groups[0]
    for u in sorted(set(g)):
        idx = np.flatnonzero(g == u)
        k = rank.budget_k(len(idx), budget)
        incl[idx] = rank.inclusion(s1[idx], s2[idx], k)
        order = idx[np.lexsort((-tieh[idx], -s2[idx], -s1[idx]))]
        flagged[order[:k]] = True
    order = np.lexsort((-tieh, -s2, -s1))
    ranks = np.empty(n, int)
    ranks[order] = np.arange(1, n + 1)
    return incl, flagged, ranks


# ------------------------------------------------------------------ run
def _git_commit() -> str | None:
    r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.ROOT)
    return r.stdout.strip() or None


def _todo(items: list[dict], m: dict, cache: dict) -> list[dict]:
    """Items that this model has not answered. Items with the same text share one call, so the first one asks it."""
    return list({cache_key(it, m): it for it in reversed(items) if cache_key(it, m) not in cache}.values())[::-1]


def ask(panel: dict, todo: dict, cache_path: Path, limit_usd: float, workers: int) -> tuple[list[dict], list[dict]]:
    """Call every model on its open items. Each response is cached as it arrives, so a run stopped partway resumes
    without repeating a call. Failed calls are returned, never cached. Stops when the spend passes limit_usd."""
    new, failed, usd, stop = [], [], 0.0, threading.Event()
    if cache_path.exists() and not cache_path.read_bytes().endswith(b"\n"):
        with open(cache_path, "a") as fh:       # the last line was cut short: keep the next response on its own line
            fh.write("\n")
    with open(cache_path, "a") as fh:
        for m in panel["models"]:
            if not todo[m["name"]]:
                continue
            kw = {"workers": workers, "stop": stop} if m["provider"] == "openai" else {}
            fatal = None
            for r in PROVIDER_FN[m["provider"]](m, todo[m["name"]], **kw):
                usd += r.get("cost_usd") or 0.0
                if "error" in r:
                    failed.append(r)
                    print(f"error: {m['name']}: {r['error']}", file=sys.stderr)
                    if r.get("fatal"):
                        fatal = r["error"]
                        stop.set()
                else:
                    fh.write(json.dumps(r, sort_keys=True) + "\n")
                    fh.flush()
                    new.append(r)
                if usd > limit_usd:
                    stop.set()
            if fatal:
                raise SystemExit(f"stopped: {m['name']} cannot be called: {fatal}")
            if usd > limit_usd:
                raise SystemExit(f"stopped: live spend ${usd:.4f} passed the ${limit_usd:.4f} limit. Every response so far is "
                                 "cached. Rerun to continue, with --yes to raise the limit to the repository cap.")
    return new, failed


def run(items_path: Path, panel_path: Path, out: Path, budget: float = 0.1, per_stratum: bool = False,
        yes: bool = False, seed: int = SEED, blind: bool = False, cache_only: bool = False, workers: int = WORKERS) -> dict:
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t_start = time.monotonic()
    items = load_items(items_path)
    panel = load_panel(panel_path)
    out = Path(out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    cache_path = out / "cache" / "responses.jsonl"
    cache = read_cache(cache_path)
    todo = {m["name"]: _todo(items, m, cache) for m in panel["models"]}
    if cache_only and any(todo.values()):
        raise SystemExit(f"--cache-only: {sum(map(len, todo.values()))} responses are not in {cache_path}")
    pr = project_cost(panel, todo)
    if pr["projected_usd"] > 0:
        print(costs.render(pr), file=sys.stderr)
        if pr["projected_usd"] > panel["max_usd_without_yes"] and not yes:
            raise SystemExit(f"projected ${pr['projected_usd']:.2f} is over the panel's ${panel['max_usd_without_yes']:.2f} "
                             "ceiling. Rerun with --yes to accept it.")
    room = costs.CAP_USD - pr.get("total_usd", 0.0)
    limit = room if yes else min(room, panel["max_usd_without_yes"])
    calls_before = CALLS["n"]
    load_before = TIMING["model_load_seconds"]
    t_calls = time.monotonic()
    new, failed = ask(panel, todo, cache_path, limit, workers)
    load_s = TIMING["model_load_seconds"] - load_before
    infer_s = time.monotonic() - t_calls - load_s
    cache = read_cache(cache_path)
    every = items
    items = [it for it in every if all(cache_key(it, m) in cache for m in panel["models"])]
    unscored = sorted({it["id"] for it in every} - {it["id"] for it in items})
    if not items:
        raise SystemExit("no item has a response from every model, so there is nothing to rank")
    scorer, s1, s2, rows = score(items, panel, cache)
    incl, flagged, ranks = flag(items, s1, s2, budget, per_stratum, seed)

    with open(out / "ranked.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "stratum", "score", "tie_key", "rank", "inclusion", "flagged"])
        for i in np.argsort(ranks):
            it = items[i]
            w.writerow([it["id"], it["stratum"], f"{s1[i]:.6f}", f"{s2[i]:.6f}", ranks[i], f"{incl[i]:.6f}", int(flagged[i])])
    with open(out / "review_queue.jsonl", "w") as fh:
        for i in np.argsort(ranks):
            if not flagged[i]:
                continue
            it = items[i]
            models = [{"model": r["model"], "snapshot": r["snapshot"], "answer_index": r["answer_index"],
                       "p_key": None if r["option_probs"] is None else r["option_probs"][it["key"]]} for r in rows[i]]
            fh.write(json.dumps({"id": it["id"], "stratum": it["stratum"], "question": it["question"],
                                 "options": it["options"], "key": it["key"], "score": round(float(s1[i]), 6),
                                 "rank": int(ranks[i]), "models": models}) + "\n")
    blind_path = out / "review_queue_blind.jsonl"
    if blind:       # for the reviewer: no model answer, probability, score or rank, and an order that shows none of them
        show = sorted(np.flatnonzero(flagged), key=lambda i: hashlib.sha256(f"blind|{seed}|{items[i]['id']}".encode()).hexdigest())
        blind_path.write_text("".join(json.dumps({k: items[i][k] for k in BLIND_FIELDS}) + "\n" for i in show))
    else:
        blind_path.unlink(missing_ok=True)      # an old blind queue would not match this run
    fps = {m["name"]: sorted({str(r["system_fingerprint"]) for rs in rows for r in rs if r["model"] == m["name"]})
           for m in panel["models"]}
    manifest = {
        "input_sha256": hashlib.sha256(Path(items_path).read_bytes()).hexdigest(), "items": len(items),
        "failed_items": unscored, "blind_queue": blind, "max_usd_without_yes": panel["max_usd_without_yes"],
        "schema_version": SCHEMA_VERSION,
        "panel": [{"name": m["name"], "provider": m["provider"], "snapshot": m["snapshot"],
                   "prompt_version": m["prompt_version"], "fingerprints": fps[m["name"]]} for m in panel["models"]],
        "confidential": panel["confidential"], "scorer": scorer, "tie_key": "disagree" if scorer == "conf" else None,
        "budget": budget, "policy": "per_stratum" if per_stratum else "global", "seed": seed,
        "flagged": int(flagged.sum()), "cutoff": float(s1[flagged].min()) if flagged.any() else None,
        "calls_made": CALLS["n"] - calls_before, "cached_responses_used": len(every) * len(panel["models"]) - len(new) - len(failed),
        "cost_usd": round(math.fsum(r.get("cost_usd") or 0.0 for r in new + failed), 6), "git_commit": _git_commit(),
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": round(time.monotonic() - t_start, 1), "model_load_seconds": round(load_s, 1),
        "inference_seconds": round(infer_s, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    (out / "qa_summary.md").write_text(qa_summary(manifest, items, flagged, rows))
    return manifest


def qa_summary(manifest: dict, items: list[dict], flagged: np.ndarray, rows: list | None = None) -> str:
    """The built part of the batch QA report: what was run and what was flagged. No verdicts and no timestamps,
    so the same inputs give the same file. The full report with verdicts and fixes is design only."""
    L = ["# Batch QA summary", "",
         f"- Items: {manifest['items']} (input sha256 `{manifest['input_sha256'][:16]}`)",
         *([f"- Items without a score, because a call failed: {len(manifest['failed_items'])}"] if manifest.get("failed_items") else []),
         f"- Flagged for review: {manifest['flagged']} at a {100 * manifest['budget']:g}% budget, {manifest['policy']} policy",
         f"- Scorer: `{manifest['scorer']}`" + (f", ties broken by `{manifest['tie_key']}`" if manifest["tie_key"] else ""),
         f"- Cutoff score: {manifest['cutoff']:.6f}" if manifest["cutoff"] is not None else "- Cutoff score: none",
         f"- Confidential panel: {'yes' if manifest['confidential'] is not False else 'no'}", "",
         "| model | provider | snapshot | prompt |", "|---|---|---|---|"]
    L += [f"| {m['name']} | {m['provider']} | `{m['snapshot']}` | {m['prompt_version']} |" for m in manifest["panel"]]
    local = [m["name"] for m in manifest["panel"] if m["provider"] == "local"]
    if rows and local:
        # From the cached per-response latency, so a rerun from the cache writes the same numbers.
        L += ["", f"GPU-seconds per item, a {len(items)}-item sample, model load excluded:", "",
              "| model | GPU-seconds per item |", "|---|---:|"]
        for name in local:
            ms = [r["latency_ms"] for rs in rows for r in rs if r["model"] == name]
            L.append(f"| {name} | {sum(ms) / 1000 / len(ms):.2f} |")
    L += ["", "| stratum | items | flagged |", "|---|---:|---:|"]
    strata = sorted({it["stratum"] for it in items})
    for u in strata:
        idx = [i for i, it in enumerate(items) if it["stratum"] == u]
        L.append(f"| {u} | {len(idx)} | {int(flagged[idx].sum())} |")
    L += ["", "Reviewer verdicts, fixes and review coverage are not part of this summary. The review tooling that "
          "records them is design only (docs/SYSTEM_DESIGN.md, section 9).", ""]
    return "\n".join(L)
