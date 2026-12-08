"""Exploratory, post-unblinding: stage-2 checking of the local panel's flagged queue on the MMLU test fold.

The queue is the top 10% of the test fold by the Study 1 local panel's conf_w (tie key conf). One OpenRouter model
checks each queued item's key (itemtriage.verify). Responses are cached in
data/itemtriage/raw/openrouter_<slug>_verify.jsonl and committed as data/itemtriage/stage2_verdicts.parquet.
Labels join only in evaluate. Writes results/itemtriage/stage2.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from routing import stats

from . import evaluate, ingest, panel_openrouter, paths, rank, verify
from . import labels as labels_mod

VERDICTS = paths.DATA / "stage2_verdicts.parquet"
OUT = paths.RESULTS / "stage2.json"
LABEL = "Exploratory, post-unblinding: run in December 2026 on the test fold unblinded on 2 October 2026."


def queue() -> pd.DataFrame:
    """Test-fold items with a primary label, in stage-1 order, the flagged top 10% marked. Reads labels only to
    restrict to the Study 1 evaluation set, never to order it."""
    f = evaluate.frame(caller="itemtriage.stage2")
    t = f[(f["fold"] == "test") & f["flaw_primary"].notna()]
    t = t.iloc[np.lexsort((-t["conf"].to_numpy(), -t["conf_w"].to_numpy()))].reset_index(drop=True)
    t["stage1_rank"] = np.arange(1, len(t) + 1)
    return t.head(rank.budget_k(len(t), evaluate.PRIMARY_BUDGET))


def items_for(ids: list[str]) -> list[dict]:
    it = pd.read_parquet(paths.ITEMS).set_index("item_id").loc[ids].reset_index()
    out = []
    for r in it.to_dict("records"):
        r["options"], r["key"] = list(r["options"]), int(r["key_index"])
        r["item_hash"] = ingest.text_hash(r["question"], r["options"])
        out.append(r)
    return out


def call_items(slug: str, model: str, items: list[dict], tag: str, reasoning: bool) -> list[dict]:
    done = {r["item_hash"] for r in panel_openrouter.rows(slug, "verify") if r["model"] == model and r.get("error") is None
            and r.get("reasoning") == reasoning}
    out = []
    for it in items:
        if it["item_hash"] in done:
            continue
        resp, sec, _v, fields = verify.ask(model, it, reasoning)
        out.append(panel_openrouter.record(slug, "verify", it, 0, model, verify.VERSION, tag, resp, sec, fields))
    return out


def collect(slug: str, model: str, reasoning: bool) -> pd.DataFrame:
    rows = {}
    for r in panel_openrouter.rows(slug, "verify"):
        if r["model"] == model and r.get("error") is None and r.get("reasoning") == reasoning:
            rows.setdefault(r["item_id"], r)
    df = pd.DataFrame([{"item_id": i, "model": model, "provider": r["provider"], "reasoning": reasoning,
                        "verdict": r["verdict"] is not None,
                        "key_correct": None if r["verdict"] is None else r["verdict"]["key_correct"],
                        "correct": None if r["verdict"] is None else r["verdict"]["correct"],
                        "reason": None if r["verdict"] is None else r["verdict"]["reason"],
                        "finish_reason": r["finish_reason"], "output_tokens": r["output_tokens"],
                        "reasoning_tokens": r["reasoning_tokens"], "cost_usd": r["cost_usd"]}
                       for i, r in sorted(rows.items())])
    df.to_parquet(VERDICTS, index=False)
    return df


def redux_letter(v: str) -> str | None:
    """MMLU-Redux correct_answer as a letter. Digits are 0-based: on wrong_groundtruth items a digit never equals
    the key, while digit - 1 does 13 times, so a 1-based reading would point at the wrong key."""
    if len(v) == 1 and v in "ABCDEFGHIJ":
        return v
    if v.isdigit():
        return "ABCDEFGHIJ"[int(v)]
    return None


def _stats(y, tier, s1rank):
    n_false = int((tier == 2).sum())
    out = {"n_false": n_false}
    if n_false:
        f2 = rank.expected_flagged(y, tier, -s1rank, n_false)[0]
        f1 = rank.expected_flagged(y, -s1rank, np.zeros(len(y)), n_false)[0]
        out |= {"verdict_precision": f2 / n_false, "stage1_precision_same_n": f1 / n_false,
                "verdict_recall_in_queue": f2 / y.sum() if y.sum() else np.nan}
    out["ap_verdict_order"] = rank.average_precision(y, tier, -s1rank)
    out["ap_stage1_order"] = rank.average_precision(y, -s1rank, np.zeros(len(y)))
    return out


def evaluate_verdicts(df: pd.DataFrame) -> dict:
    q = queue().merge(df, on="item_id", how="left")
    lab = labels_mod.load(caller="itemtriage.stage2").set_index("item_id")
    y = q["flaw_primary"].to_numpy(float)
    tier = np.where(q["verdict"].fillna(False) & (q["key_correct"] == False), 2,  # noqa: E712
                    np.where(q["verdict"].fillna(False), 0, 1)).astype(float)
    s1 = q["stage1_rank"].to_numpy(float)
    point = _stats(y, tier, s1)
    reps = [_stats(y[i], tier[i], s1[i]) for i in evaluate.boot_indices(len(y))]
    res = {}
    for k in ("verdict_precision", "stage1_precision_same_n", "verdict_recall_in_queue", "ap_verdict_order", "ap_stage1_order"):
        if k in point:
            res[k] = evaluate._ci(point[k], [r.get(k) for r in reps])
    for a, b, nm in (("verdict_precision", "stage1_precision_same_n", "precision_verdict_minus_stage1"),
                     ("ap_verdict_order", "ap_stage1_order", "ap_verdict_minus_stage1")):
        if a in point:
            d = [r[a] - r[b] for r in reps if r.get(a) is not None and r.get(b) is not None]
            res[nm] = evaluate._ci(point[a] - point[b], d)
            res[nm]["share_resamples_at_or_below_zero"] = float(np.mean(np.asarray(d) <= 0))
    nv = int((~q["verdict"].fillna(False).astype(bool)).sum())
    flagged_false = q[tier == 2]
    total_pos = int(evaluate.frame(caller="itemtriage.stage2").query("fold == 'test'")["flaw_primary"].sum())
    out = {"queue_items": len(q), "queue_positives": int(y.sum()), "test_positives": total_pos,
           "stage1_queue_precision": stats.wilson(int(y.sum()), len(q)),
           "no_verdict": stats.wilson(nv, len(q)), "verdict_false": int(len(flagged_false)),
           "verdict_false_positives": int(flagged_false["flaw_primary"].sum()),
           "recall_of_all_test_positives": stats.wilson(int(flagged_false["flaw_primary"].sum()), total_pos),
           "bootstrap": res}
    w = q[q["item_id"].map(lab["error_type_raw"]) == "wrong_groundtruth"]
    ca = w["item_id"].map(lab["correct_answer_raw"]).astype(str).str.strip().map(redux_letter)
    usable = w[(w["key_correct"] == False) & ca.notna()]  # noqa: E712
    match = usable["correct"] == ca.loc[usable.index]
    out["wrong_groundtruth"] = {"in_queue": len(w), "verdict_false": int((w["key_correct"] == False).sum()),  # noqa: E712
                                "verdict_false_with_a_redux_answer": len(usable),
                                "field": "correct_answer_raw: a letter, or a 0-based option index; empty when none given",
                                "proposed_matches_redux": stats.wilson(int(match.sum()), len(usable))}
    return out


def run(slug: str, model: str, reasoning: bool, n_items: int | None = None) -> dict:
    raw = panel_openrouter.raw_path(slug, "verify").exists()
    df = collect(slug, model, reasoning) if raw else pd.read_parquet(VERDICTS)
    q = queue()
    if n_items is not None:
        df = df[df["item_id"].isin(q["item_id"].head(n_items))]
    out = {"label": LABEL, "model": model, "reasoning": reasoning, "verify_version": verify.VERSION,
           "reasoning_tokens_cap": verify.REASONING_TOKENS if reasoning else None,
           "max_tokens": verify.MAX_TOKENS if reasoning else verify.PLAIN_MAX_TOKENS,
           "providers": df["provider"].value_counts().to_dict(), "cost_usd": float(df["cost_usd"].fillna(0).sum()),
           **evaluate_verdicts(df)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out
