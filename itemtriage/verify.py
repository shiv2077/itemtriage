"""Stage-2 checking: one model reads a flagged item and its key and says whether the key is correct. Label-free.

The model sees the question, the options and the keyed letter, never a label. It must reply with strict JSON:
{"key_correct": true|false, "correct": "A".."D"|"none"|"multiple", "reason": "<one sentence>"}. A truncated or
unparsable reply is "no verdict". Calls go through OpenRouter (itemtriage.panel_openrouter), so they need a
non-confidential batch (ADR-037).

`run_queue` is the `itemtriage verify` command: it reads a `run` output folder, refuses a confidential batch,
projects the cost, and writes each item's verdict and reason into review_queue.jsonl. Responses are cached in
DIR/cache/verify.jsonl, so a rerun makes no calls.
"""

from __future__ import annotations

import json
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
            if x.strip():
                r = json.loads(x)
                cache[r["key"]] = r
    todo = [q for q in queue if key(q["item_hash"]) not in cache]
    usd = project_usd(model, todo, reasoning) if todo else 0.0
    ceiling = man.get("max_usd_without_yes", 1.0) if max_usd is None else max_usd
    if todo:
        print(f"verify: {len(todo)} calls to {model}, projected ${usd:.3f}", file=sys.stderr)
        if usd > ceiling and not yes:
            raise SystemExit(f"projected ${usd:.2f} is over the ${ceiling:.2f} ceiling. Rerun with --yes to accept it.")
    spent = 0.0
    with open(cpath, "a") as fh:
        for q in todo:
            resp, sec, v, fields = ask(model, q, reasoning)
            cost = (resp.get("usage") or {}).get("cost")
            spent += cost or 0.0
            r = {"key": key(q["item_hash"]), "item_hash": q["item_hash"], "model": model, "prompt_version": VERSION,
                 "provider": resp.get("provider"), "system_fingerprint": resp.get("system_fingerprint"),
                 "cost_usd": cost, "seconds": round(sec, 3), **fields}
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            cache[r["key"]] = r
    with open(qpath, "w") as fh:
        for q in queue:
            v = cache[key(q["item_hash"])]["verdict"]
            q.pop("item_hash")
            q["verify"] = {"model": model, "prompt_version": VERSION, "verdict": v is not None,
                           **(v or {"key_correct": None, "correct": None, "reason": None})}
            fh.write(json.dumps(q) + "\n")
    return {"items": len(queue), "calls": len(todo), "cost_usd": round(spent, 6),
            "no_verdict": sum(1 for q in queue if cache[key(ingest.text_hash(q["question"], q["options"]))]["verdict"] is None)}
