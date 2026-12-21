"""Exploratory: a strong open-weight verifier that can run on your own hardware. Not part of PREREG_4.

gpt-oss-120b, served by vLLM on one Modal GPU (scripts/modal_verifier.py), reads Study 4's single-verifier prompt with
the same prompt version, settings, parser and missing-verdict rule (0.5) as the Muse Spark verifier. It runs on every
Study 4 test item and, budget permitting, on the Study 1 MMLU-Redux test fold with Study 4 extras' prompt.

Calls go through hle_panel's client and cache. `sample` needs the running endpoint. `collect` writes the tracked verdict
table, which holds no text. `run` reads only tracked files, so regeneration makes no call. Labels join here only.
Writes results/itemtriage/strong_verifier.json.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from . import evaluate, hle_data, hle_eval, hle_match, hle_panel, hle_scores, paths, scorers, stronger, study2, study4_extras
from . import labels as labels_mod

SLUG = "gpt-oss-120b"
CALLER = "itemtriage.strong_verifier"
OUT = paths.RESULTS / "strong_verifier.json"
RUN = paths.RESULTS / "strong_verifier_run.json"  # serving facts, written by hand-run steps, never by `run`
VERDICTS = hle_data.DIR / "strong_verifier_verdicts.parquet"
URL_FILE = paths.RAW / "modal_verifier_url"
TOKEN_FILE = paths.RAW / "modal_verifier_token"
LABEL = "Exploratory, post-unblinding: run in December 2026, outside PREREG_4."
WORKERS = 64  # concurrent requests, so vLLM can batch
JOBS = {"hle": ("verify", hle_panel.JUDGE_SETTING), "mmlu": ("verify_mc", hle_panel.SETTING)}


def connect() -> None:
    """Point hle_panel at the Modal endpoint. The token stays in the process environment, never in output."""
    hle_panel.URLS["modal"] = URL_FILE.read_text().strip().rstrip("/") + "/v1/chat/completions"
    os.environ["MODAL_VERIFIER_TOKEN"] = TOKEN_FILE.read_text().strip()


def items(part: str, ids: list[str] | None = None) -> list[dict]:
    if part == "hle":
        return hle_data.items(ids or hle_data.split_ids("test"))
    return study4_extras.mmlu_items(ids or study4_extras.test_frame()["item_id"].tolist())


def sample(part: str, ids: list[str] | None = None) -> dict:
    """Make the calls not yet cached. Returns calls, errors and wall-clock minutes."""
    connect()
    kind, setting = JOBS[part]
    hle_panel.WORKERS = WORKERS
    t0 = time.time()
    r = hle_panel.run_items(SLUG, items(part, ids), kind, setting, 1, f"strong_verifier:{part}")
    return r | {"seconds": round(time.time() - t0, 1)}


def cached(part: str, ids: list[str] | None = None) -> pd.DataFrame:
    """One row per item: risk (None without a valid verdict), tokens and seconds. Items with identical text share a call."""
    kind, setting = JOBS[part]
    m = hle_panel.MODELS[SLUG]["model"]
    by = {r["item_hash"]: r for r in hle_panel.rows(SLUG) if r["kind"] == kind and r["model"] == m and hle_panel.usable(r)
          and r["setting"] == setting and r["prompt_version"] == hle_panel.VERSIONS[kind]}
    return pd.DataFrame([{"item_id": i["item_id"], "set": part, "risk": hle_panel.verdict(by[i["item_hash"]]["text"]),
                          "output_tokens": by[i["item_hash"]]["output_tokens"], "seconds": by[i["item_hash"]]["seconds"],
                          "finish_reason": by[i["item_hash"]]["finish_reason"]}
                         for i in items(part, ids) if i["item_hash"] in by])


def collect() -> pd.DataFrame:
    """Rebuild the tracked verdict table from the raw cache."""
    v = pd.concat([cached(p) for p in JOBS], ignore_index=True).astype({"risk": float})
    v = v.sort_values(["set", "item_id"]).reset_index(drop=True)
    v.to_parquet(VERDICTS, index=False)
    return v


def describe(v: pd.DataFrame, n_items: int) -> dict:
    return {"items": n_items, "answered": len(v), "no_verdict": int(v["risk"].isna().sum()),
            "parse_rate": float(v["risk"].notna().mean()) if len(v) else None,
            "hit_token_cap": int((v["finish_reason"] == "length").sum()),
            "mean_output_tokens": float(v["output_tokens"].mean()) if len(v) else None}


def hle(v: pd.DataFrame) -> dict:
    """Study 4 primary procedure, with gpt-oss-120b beside the Muse Spark verifier. Unanswered items score 0.5."""
    ids = hle_data.split_ids("test")
    t = pd.read_parquet(hle_match.META)
    t = t[t["item_id"].isin(ids)].rename(columns={"verifier_risk": "single_verifier"})
    t["single_verifier"] = t["single_verifier"].fillna(hle_eval.NO_VERDICT)
    t = t.merge(v[["item_id", "risk"]].rename(columns={"risk": "gpt_oss"}), on="item_id", how="left", validate="1:1")
    t["gpt_oss"] = t["gpt_oss"].fillna(hle_eval.NO_VERDICT)
    t["random"] = t["item_id"].map(hle_scores.hashed)
    t = t.merge(labels_mod.load_hle(caller=CALLER), on="item_id", validate="1:1")
    t, y = hle_eval.subset(t.sort_values("item_id").reset_index(drop=True), "answer_error")
    S = {n: (t[n].to_numpy(float).round(9), t["random"].to_numpy(float).round(9)) for n in ("gpt_oss", "single_verifier")}
    S["random"] = hle_scores.keyed(t, "random")
    pairs = [("gpt_oss", "single_verifier"), ("gpt_oss", "random")]
    return {"primary": hle_eval.base_rate_eval(y, S, pairs), **describe(v, len(ids))}


def mmlu(v: pd.DataFrame) -> dict | None:
    """Study 1 test fold against the Mistral verifier and the local panel, at the same review budget."""
    if v.empty:
        return None
    f = evaluate.frame(caller=CALLER)
    t = f[(f["fold"] == "test") & f["flaw_primary"].notna()].sort_values("item_id").reset_index(drop=True)
    ids = t["item_id"].to_numpy()
    tie = np.array([hle_scores.hashed(i) for i in ids])
    risk = v.set_index("item_id")["risk"].reindex(ids)
    mis = pd.read_parquet(study4_extras.VERIFIED).set_index("item_id")["risk"].reindex(ids)
    local = pd.read_parquet(scorers.SCORES).set_index("item_id")
    S = {"gpt_oss": evaluate.composite(risk.fillna(hle_eval.NO_VERDICT).to_numpy(float).round(9), tie),
         "mistral_verifier": evaluate.composite(mis.fillna(hle_eval.NO_VERDICT).to_numpy(float).round(9), tie),
         "local5:conf_w": stronger.keyed(local, "conf_w", ids)}
    c = study2.Ctx(t["flaw_primary"].to_numpy(float), None, t["subject"].to_numpy())
    res, raw = stronger.metric_block(t, S, c)
    nv = "virology_excluded_0.1"
    for k in S:
        res[k][nv] = study2.ci(raw[k][nv][0], raw[k][nv][1:])
    pairs = (("gpt_oss", "mistral_verifier"), ("gpt_oss", "local5:conf_w"))
    return {"positives": int(t["flaw_primary"].sum()), "scorers": res,
            "paired_precision_diff": {f"{a}-{b}": stronger.paired(raw, a, b) for a, b in pairs},
            "paired_virology_excluded_diff": {f"{a}-{b}": stronger.paired(raw, a, b, nv) for a, b in pairs},
            **describe(v, len(t))}


def run() -> dict:
    v = pd.read_parquet(VERDICTS)
    out = {"label": LABEL, "model": hle_panel.MODELS[SLUG]["model"], "serving": json.loads(RUN.read_text()),
           "hle": hle(v[v["set"] == "hle"]), "mmlu": mmlu(v[v["set"] == "mmlu"])}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out
