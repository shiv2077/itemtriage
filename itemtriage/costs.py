"""Spend accounting and the cost gate. Prices and summaries come from routing.cost; calls log to
results/itemtriage/calls.jsonl.

The $25 cap covers the whole repository: routing's results/calls.jsonl plus itemtriage's log.
Before a pass, project its cost from token counts (rendered characters / 4 before a pilot, measured mean
tokens per call after one, whichever is larger) and refuse if projection plus spend so far would exceed the cap.
"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager

from routing import cost as rcost

from . import paths

CAP_USD = 25.0
CHAT_OVERHEAD_TOKENS = 7  # per-message framing tokens added by the chat format
CALLS = paths.RESULTS / "calls.jsonl"
cost_usd = rcost.cost_usd
_lock = threading.Lock()


@contextmanager
def log_call(model: str, purpose: str):
    """Same record format as routing.cost.log_call, written to the itemtriage call log."""
    rec = {"model": model, "purpose": purpose, "input_tokens": None, "output_tokens": None, "t_start": time.time()}
    try:
        yield rec
    finally:
        rec["seconds"] = round(time.time() - rec.pop("t_start"), 3)
        if rec["input_tokens"] is not None:
            rec["cost_usd"] = cost_usd(model, rec["input_tokens"], rec["output_tokens"])
        CALLS.parent.mkdir(parents=True, exist_ok=True)
        with _lock, open(CALLS, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


def spent() -> dict:
    r = rcost.summary(paths.ROUTING_CALLS)
    i = rcost.summary(CALLS)
    return {"routing_usd": r["cost_usd"], "itemtriage_usd": i["cost_usd"], "total_usd": r["cost_usd"] + i["cost_usd"],
            "itemtriage_calls": i["n_calls"], "priced_on": rcost.priced_on()}


def measured_tokens(model: str, purpose_prefix: str) -> tuple[float, float] | None:
    """Mean input and output tokens per call for this model and purpose, from the itemtriage log."""
    if not CALLS.exists():
        return None
    rows = [json.loads(x) for x in CALLS.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["model"] == model and r["purpose"].startswith(purpose_prefix) and r.get("input_tokens") is not None]
    if not rows:
        return None
    return (sum(r["input_tokens"] for r in rows) / len(rows), sum(r["output_tokens"] for r in rows) / len(rows))


def project(plan: list[dict]) -> dict:
    """plan rows: {model, purpose, n_calls, est_input_tokens, est_output_tokens}. Each token count is the larger of the
    estimate and the measured mean, so a batch with longer prompts than past batches is never projected too low."""
    lines, total = [], 0.0
    for p in plan:
        m = measured_tokens(p["model"], p["purpose"])
        ti, to = (max(a, b) for a, b in zip((p["est_input_tokens"], p["est_output_tokens"]), m or (0, 0)))
        usd = p["n_calls"] * cost_usd(p["model"], ti, to) if p["n_calls"] else 0.0
        lines.append({**p, "input_tokens_per_call": round(ti, 1), "output_tokens_per_call": round(to, 2),
                      "basis": "measured" if m and ti == m[0] else "estimate", "usd": usd})
        total += usd
    s = spent()
    return {"lines": lines, "projected_usd": total, **s, "after_usd": s["total_usd"] + total, "cap_usd": CAP_USD,
            "within_cap": s["total_usd"] + total <= CAP_USD}


def gate(plan: list[dict]) -> dict:
    pr = project(plan)
    if not pr["within_cap"]:
        raise SystemExit(f"cost gate: projected ${pr['projected_usd']:.2f} plus spent ${pr['total_usd']:.2f} "
                         f"exceeds the ${CAP_USD:.0f} cap")
    return pr


def render(pr: dict) -> str:
    L = [f"Cost projection (prices from config/pricing.json, priced_on {pr['priced_on']}):",
         f"{'model':<12} {'purpose':<22} {'calls':>7} {'in/call':>8} {'out/call':>8} {'basis':<9} {'usd':>8}"]
    for x in pr["lines"]:
        L.append(f"{x['model']:<12} {x['purpose']:<22} {x['n_calls']:>7} {x['input_tokens_per_call']:>8} "
                 f"{x['output_tokens_per_call']:>8} {x['basis']:<9} {x['usd']:>8.3f}")
    L.append(f"projected ${pr['projected_usd']:.2f}; spent so far ${pr['total_usd']:.2f} "
             f"(routing ${pr['routing_usd']:.2f}, itemtriage ${pr['itemtriage_usd']:.2f}); "
             f"after ${pr['after_usd']:.2f} of ${pr['cap_usd']:.0f}; within cap: {pr['within_cap']}")
    return "\n".join(L)


# Study 3 spend caps, per provider and stage.
STUDY3_CAPS = {"openrouter": {"total": 12.0, "stage2": 7.0, "stage4": 5.0},
               "openai": {"total": 8.0, "stage2": 1.0}}


def _by_stage(path, stage_of) -> dict:
    out: dict = {}
    if not path.exists():
        return out
    for r in map(json.loads, filter(str.strip, path.read_text().splitlines())):
        s = stage_of(r["purpose"])
        if s:
            out[s] = out.get(s, 0.0) + (r.get("cost_usd") or 0.0)
    return out


def study4_spend(path, caps: dict) -> dict:
    """USD, calls and tokens per provider. Output tokens include the reasoning tokens."""
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    out = {}
    for p, cap in caps.items():
        r = [x for x in rows if x["provider"] == p]
        by: dict = {}
        for x in r:
            by[x["purpose"]] = by.get(x["purpose"], 0.0) + (x["cost_usd"] or 0.0)
        out[p] = {"usd": round(sum(by.values()), 4), "cap_usd": cap, "calls": len(r), "failed_calls": sum(x["error"] for x in r),
                  "output_tokens": sum(x["output_tokens"] or 0 for x in r),
                  "reasoning_tokens": sum(x["reasoning_tokens"] or 0 for x in r),
                  "by_purpose": {k: round(v, 4) for k, v in sorted(by.items())}}
    return out


def api_spend() -> dict:
    """Study 3 and Study 4 spend per provider from the calls logs. Writes results/api_spend.json."""
    from . import hle_panel, panel_openrouter

    orr = _by_stage(panel_openrouter.CALLS, lambda p: "stage4" if p.startswith("study3:") else "stage2")
    oai = _by_stage(CALLS, lambda p: "stage4" if p.startswith("study3:") else None)
    out = {"openrouter": {"by_stage": {k: round(v, 4) for k, v in sorted(orr.items())}, "total": round(sum(orr.values()), 4)},
           "openai": {"by_stage": {k: round(v, 4) for k, v in sorted(oai.items())}, "total": round(sum(oai.values()), 4),
                      "repo_total_including_before_study3": round(spent()["total_usd"], 4), "repo_cap": CAP_USD},
           "study4": study4_spend(hle_panel.CALLS, hle_panel.CAPS),
           "caps": STUDY3_CAPS, "source": ["results/itemtriage/openrouter_calls.jsonl", "results/itemtriage/calls.jsonl",
                                           "results/calls.jsonl",
                                           "results/itemtriage/study4_calls.jsonl"]}
    (paths.ROOT / "results" / "api_spend.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out
