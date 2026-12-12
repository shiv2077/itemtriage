"""Stage-2 checking: one model reads a flagged item and its key and says whether the key is correct. Label-free.

The model sees the question, the options and the keyed letter, never a label. It must reply with strict JSON:
{"key_correct": true|false, "correct": "A".."D"|"none"|"multiple", "reason": "<one sentence>"}. A truncated or
unparsable reply is "no verdict". Calls go through OpenRouter (itemtriage.panel_openrouter), so they need a
non-confidential batch (ADR-037).

`run_queue` is the `itemtriage verify` command: it reads a `run` output folder, refuses a confidential batch,
projects the cost, and writes each item's verdict and reason into review_queue.jsonl. Responses are cached in
DIR/cache/verify.jsonl, so a rerun makes no calls. A failed call is never cached, so a rerun asks it again.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from . import costs, ingest, panel_openrouter, paths, prompts

VERSION = "verify-v1"
REASONING_TOKENS, MAX_TOKENS = 1024, 1536
PLAIN_MAX_TOKENS = 300
ANSWERS = ("none", "multiple")
JSON_RE = re.compile(r"\{.*\}", re.S)


def verify_prompt(item: dict) -> str:
    opts = list(item["options"])
    k = int(item["key"])
    letters = paths.LETTERS[: len(opts)]
    text = (f"Below is a multiple choice question from a benchmark, with its answer key. Check whether the key is "
            f"correct.\n\n{item['question']}\n" + "\n".join(f"{paths.LETTERS[i]}. {o}" for i, o in enumerate(opts)) +
            f"\n\nAnswer key: {paths.LETTERS[k]}\n\n"
            'Reply with strict JSON only, no other text: {"key_correct": true or false, "correct": one of '
            + ", ".join(f'"{x}"' for x in (*letters, *ANSWERS)) + ', "reason": "<one sentence>"}')
    prompts.check_prompt(text, {"item_id": item.get("id", item.get("item_id")), "question": item["question"],
                                "options": opts}, None)
    return text


def parse_verdict(text: str | None, finish_reason: str | None, n_options: int) -> dict | None:
    """The verdict dict, or None for no verdict (truncated, unparsable or out of vocabulary)."""
    if not text or finish_reason == "length":
        return None
    m = JSON_RE.search(text)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ok = (*paths.LETTERS[:n_options], *ANSWERS)
    if not isinstance(v.get("key_correct"), bool) or v.get("correct") not in ok or not isinstance(v.get("reason"), str):
        return None
    return {"key_correct": v["key_correct"], "correct": v["correct"], "reason": v["reason"].strip()}


def body(model: str, text: str, reasoning: bool) -> dict:
    b = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": 0, "seed": 42,
         "max_tokens": MAX_TOKENS if reasoning else PLAIN_MAX_TOKENS,
         "provider": {"require_parameters": True}}
    if reasoning:
        b["reasoning"] = {"max_tokens": REASONING_TOKENS}
    return b


def ask(model: str, item: dict, reasoning: bool) -> tuple[dict, float, dict | None, dict]:
    """One call. Returns (response, seconds, verdict or None, fields to store)."""
    resp, sec = panel_openrouter.call(body(model, verify_prompt(item), reasoning))
    ch = (resp.get("choices") or [{}])[0]
    text = (ch.get("message") or {}).get("content")
    fr = ch.get("finish_reason")
    v = parse_verdict(text, fr, len(item["options"]))
    return resp, sec, v, {"text": text, "finish_reason": fr, "verdict": v, "reasoning": reasoning}


def project_usd(model: str, items: list[dict], reasoning: bool, measured: tuple[float, float] | None = None) -> float:
    """Live OpenRouter prices times counted input tokens and the output budget (or the pilot's measured means)."""
    pi, pc = panel_openrouter.prices(model)
    if measured:
        return len(items) * (measured[0] * pi + measured[1] * pc)
    tin = sum(len(verify_prompt(it)) / 4 + costs.CHAT_OVERHEAD_TOKENS for it in items)
    return tin * pi + len(items) * (MAX_TOKENS if reasoning else PLAIN_MAX_TOKENS) * pc


# ------------------------------------------------------------------ itemtriage verify
def run_queue(out: Path, model: str, reasoning: bool = True, yes: bool = False, max_usd: float | None = None) -> dict:
    out = Path(out)
    man = json.loads((out / "manifest.json").read_text())
    if man.get("confidential") is not False:
        raise SystemExit("verify sends items to an API model. The batch was run with a confidential panel; rerun it "
                         "with `confidential: false` in the panel file to state that these items may leave (ADR-037).")
    qpath = out / "review_queue.jsonl"
    queue = [json.loads(x) for x in qpath.read_text().splitlines() if x.strip()]
    for q in queue:
        q["item_hash"] = ingest.text_hash(q["question"], q["options"])
    cpath = out / "cache" / "verify.jsonl"
    cpath.parent.mkdir(parents=True, exist_ok=True)
    key = lambda h: f"{h}|{model}|{VERSION}|{int(reasoning)}"  # noqa: E731
    cache = {}
    if cpath.exists():
        for x in cpath.read_text().splitlines():
            try:
                r = json.loads(x)
            except ValueError:      # a blank line, or a line cut short when a run was killed: the call is made again
                continue
            if r["text"] is not None or r["finish_reason"] is not None:     # older versions cached failed calls
                cache[r["key"]] = r
        if not cpath.read_bytes().endswith(b"\n"):
            with open(cpath, "a") as fh:
                fh.write("\n")
    todo = [q for q in queue if key(q["item_hash"]) not in cache]
    usd = project_usd(model, todo, reasoning) if todo else 0.0
    ceiling = man.get("max_usd_without_yes", 1.0) if max_usd is None else max_usd
    if todo:
        print(f"verify: {len(todo)} calls to {model}, projected ${usd:.3f}", file=sys.stderr)
        if usd > ceiling and not yes:
            raise SystemExit(f"projected ${usd:.2f} is over the ${ceiling:.2f} ceiling. Rerun with --yes to accept it.")
    spent, errors = 0.0, {}
    with open(cpath, "a") as fh:
        for q in todo:
            try:
                resp, sec, v, fields = ask(model, q, reasoning)
            except Exception as e:
                resp, fields = {"error": {"message": type(e).__name__}}, {}
            cost = (resp.get("usage") or {}).get("cost")
            spent += cost or 0.0
            bad = resp.get("error") or (None if resp.get("choices") else "no choices") or resp["choices"][0].get("error")
            if bad:
                errors[key(q["item_hash"])] = str(bad.get("message") if isinstance(bad, dict) else bad)
                continue
            r = {"key": key(q["item_hash"]), "item_hash": q["item_hash"], "model": model, "prompt_version": VERSION,
                 "provider": resp.get("provider"), "system_fingerprint": resp.get("system_fingerprint"),
                 "cost_usd": cost, "seconds": round(sec, 3), **fields}
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            cache[r["key"]] = r
    tmp, none = qpath.with_suffix(".jsonl.tmp"), 0
    with open(tmp, "w") as fh:
        for q in queue:
            k = key(q.pop("item_hash"))
            v = cache[k]["verdict"] if k in cache else None
            none += v is None
            q["verify"] = {"model": model, "prompt_version": VERSION, "verdict": v is not None,
                           **(v or {"key_correct": None, "correct": None, "reason": None}),
                           **({"error": errors[k]} if k in errors else {})}
            fh.write(json.dumps(q) + "\n")
    os.replace(tmp, qpath)
    return {"items": len(queue), "calls": len(todo), "cost_usd": round(spent, 6), "no_verdict": none, "errors": len(errors)}
