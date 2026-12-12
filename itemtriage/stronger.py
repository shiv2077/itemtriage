"""Exploratory, post-unblinding: stronger panels on the Study 1 MMLU-Redux test fold (Study 3).

Two additions to the five-model local panel: a local Qwen2.5-7B-Instruct as a llama.cpp GGUF (ADR-048), and an open-weight API
panel served by OpenRouter (ADR-044). `responses` builds their per-item letter distributions from the raw
caches into data/itemtriage/study3_responses.parquet, which is committed so everything below regenerates on CPU.
`run` scores them with Study 1's scorers and tie keys and evaluates them with the Study 2 metrics.
Labels join only in run. Writes results/itemtriage/stronger.json.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import collect, evaluate, ingest, panel_api, panel_local, panel_openrouter, paths, scorers, study2

RESPONSES = paths.DATA / "study3_responses.parquet"
OUT = paths.RESULTS / "stronger.json"
# The IRT fits behind conf_w are cached: L-BFGS-B lands on slightly different optima across BLAS builds, which moved
# printed digits between machines. CI reads the cache. Refit with `stronger --refit-irt`.
IRT_SCORES = paths.RESULTS / "stronger_irt.parquet"
SEVEN_B = "qwen2.5-7b-gguf"   # GGUF q4_k_m: NF4 failed the 5.5 GB gate, AWQ needs gptqmodel
OR_MODELS = {"llama-3.3-70b": "meta-llama/llama-3.3-70b-instruct", "qwen3-235b": "qwen/qwen3-235b-a22b-2507"}
FLOOR = 1e-6          # ADR-044: probability of a letter missing from the top list
LABEL = ("Exploratory, post-unblinding: these panels ran in December 2026, after the test fold was unblinded on "
         "2 October 2026.")
NAMES = ("conf", "conf_w", "disagree")


# ------------------------------------------------------------------ parsing, label-free
def letter_probs(top: list[dict], n: int, k: int | None = None, floor: float = FLOOR) -> list[float]:
    """Letter distribution from the first k entries of a top list (largest first), fixed floor for missing letters."""
    top = sorted(top, key=lambda t: -t["logprob"])[:k]
    out = []
    for L in "ABCDEFGHIJ"[:n]:
        v = [t["logprob"] for t in top if t["token"].strip().upper() == L]
        out.append(sum(math.exp(x) for x in v) if v else floor)
    z = sum(out)
    return [x / z for x in out]


def _row(iid: str, model: str, probs: list[list[float]], key: int, access: str, extra: dict) -> dict:
    p = [sum(c) / len(probs) for c in zip(*probs)]
    am = [max(range(len(q)), key=lambda j: (q[j], -j)) for q in probs]
    return {"item_id": iid, "model": model, "access": access, "p_options": p, "p_key": p[key],
            "argmax_index": max(range(len(p)), key=lambda j: (p[j], -j)), "n_orders": len(probs),
            "orders_agree": len(set(am)) == 1, **extra}


def openrouter_rows(items: pd.DataFrame) -> tuple[list[dict], int | None]:
    out, ks = [], []
    for slug, model in OR_MODELS.items():
        by: dict = {}
        for r in panel_openrouter.rows(slug, "mc"):
            if r["model"] == model and panel_openrouter.usable(r):
                by.setdefault(r["item_hash"], {}).setdefault(r["shift"], r)
        # Items with identical text share one cached call (the cache is keyed by item hash).
        for iid in sorted(items.index):
            rs = by.get(ingest.text_hash(items.loc[iid, "question"], list(items.loc[iid, "options"])), {})
            if len(rs) < 2:
                continue
            n, key = int(items.loc[iid, "n_options"]), int(items.loc[iid, "key_index"])
            probs = []
            for s in sorted(rs):
                r = rs[s]
                ks.append(len(r["top_logprobs"]))
                q = letter_probs(r["top_logprobs"], n)
                probs.append([q[r["order"].index(j)] for j in range(n)])
            out.append(_row(iid, slug, probs, key, "openrouter",
                            {"providers": sorted({rs[s]["provider"] for s in rs}),
                             "system_fingerprints": sorted({str(rs[s]["system_fingerprint"]) for s in rs})}))
    return out, (min(ks) if ks else None)


def truncated_openai_rows(items: pd.DataFrame, k: int) -> list[dict]:
    """The cached gpt-4o and gpt-4o-mini letter calls re-parsed with their top list cut to k and the fixed floor."""
    out = []
    for m in panel_api.API_MODELS:
        seen = set()
        for x in panel_api.raw_path(m, "mc").read_text().splitlines():
            r = json.loads(x)
            if not x.strip() or r["item_id"] in seen or not r["top_logprobs"]:
                continue
            seen.add(r["item_id"])
            iid = r["item_id"]
            q = letter_probs(r["top_logprobs"], int(items.loc[iid, "n_options"]), k)
            out.append(_row(iid, f"{m}@top{k}", [q], int(items.loc[iid, "key_index"]), "api",
                            {"system_fingerprints": [str(r.get("system_fingerprint"))]}))
    return out


def responses() -> pd.DataFrame:
    """Rebuild data/itemtriage/study3_responses.parquet from the raw caches (needs data/itemtriage/raw)."""
    items = pd.read_parquet(paths.ITEMS).set_index("item_id")
    raw = [json.loads(x) for x in panel_local.raw_path(SEVEN_B).read_text().splitlines() if x.strip()] \
        if panel_local.raw_path(SEVEN_B).exists() else []
    rows = []
    if raw:
        local, _ = collect.collect(api_models=(), local_slugs=(SEVEN_B,))
        snaps = sorted({r.get("snapshot") for r in raw})
        rows = local.assign(access="local", snapshot="; ".join(snaps)).to_dict("records")
    orr, k = openrouter_rows(items)
    rows += orr
    if k is not None:
        rows += truncated_openai_rows(items, k)
    df = pd.DataFrame(rows).sort_values(["item_id", "model"]).reset_index(drop=True)
    df.to_parquet(RESPONSES, index=False)
    return df


# ------------------------------------------------------------------ evaluation
def _complete(pr: pd.DataFrame, models: list[str], n_items: int) -> bool:
    return all((pr["model"] == m).sum() == n_items for m in models)


def panel_scores(models: list[str], pr: pd.DataFrame, irt: bool) -> pd.DataFrame:
    """conf, conf_w (with irt) and disagree for one panel, via scorers.build when every item has a response."""
    if irt:
        return scorers.build(models, pr)[0].set_index("item_id")
    items = pd.read_parquet(paths.ITEMS).set_index("item_id")
    pk = pr[pr["model"].isin(models)].pivot(index="item_id", columns="model", values="p_key")[models].dropna()
    am = pr[pr["model"].isin(models)].pivot(index="item_id", columns="model", values="argmax_index").loc[pk.index, models]
    key = items["key_index"].loc[pk.index].to_numpy()
    return pd.DataFrame({"conf": (1 - pk).mean(axis=1), "disagree": (am.to_numpy() != key[:, None]).mean(axis=1)}, index=pk.index)


def irt_scores(panel: str, models: list[str], pr: pd.DataFrame, refit: bool) -> pd.DataFrame:
    """panel_scores with IRT, from the cache unless refit is asked for or the panel is missing. Refuses a stale cache."""
    old = pd.read_parquet(IRT_SCORES) if IRT_SCORES.exists() else pd.DataFrame({"panel": []})
    hit = old[old["panel"] == panel]
    if refit or hit.empty:
        new = panel_scores(models, pr, irt=True)[list(NAMES)].reset_index()
        pd.concat([old[old["panel"] != panel], new.assign(panel=panel)], ignore_index=True).to_parquet(IRT_SCORES, index=False)
        return new.set_index("item_id")
    hit = hit.set_index("item_id")
    now = panel_scores(models, pr, irt=False)
    if not np.allclose(hit["conf"].reindex(now.index), now["conf"], rtol=0, atol=1e-9):
        raise SystemExit(f"{IRT_SCORES.name} does not match the responses of {panel}. Run `stronger --refit-irt`.")
    return hit


def metric_block(t: pd.DataFrame, S: dict[str, np.ndarray], c: study2.Ctx) -> tuple[dict, dict]:
    """Metrics with intervals, and the raw arrays (row 0 point, rows 1+ resamples) for paired differences."""
    raw = {k: study2.metrics(v, c) for k, v in S.items()}
    res = {}
    for k, m in raw.items():
        p = m[f"precision_{study2.PRIMARY}"]
        with np.errstate(divide="ignore"):
            ipe = np.where(p > 0, 1 / p, np.nan)
        res[k] = {"precision_0.1": study2.ci(p[0], p[1:]), "ap": study2.ci(m["ap"][0], m["ap"][1:]),
                  "within_subject_ap": study2.ci(m["within_subject_ap"][0], m["within_subject_ap"][1:]),
                  "items_per_error": study2.ci(ipe[0], ipe[1:]),
                  "expert_minutes_per_error_assumed": study2.ci(evaluate.REVIEW_MINUTES_ASSUMED * ipe[0],
                                                                evaluate.REVIEW_MINUTES_ASSUMED * ipe[1:])}
    return res, raw


def paired(raw: dict, a: str, b: str, metric: str = f"precision_{study2.PRIMARY}") -> dict:
    d = raw[a][metric] - raw[b][metric]
    return {**study2.ci(d[0], d[1:]), "share_resamples_at_or_below_zero": float(np.mean(d[1:] <= 0))}


def paired_ipe(raw: dict, a: str, b: str) -> dict:
    pa, pb = raw[a][f"precision_{study2.PRIMARY}"], raw[b][f"precision_{study2.PRIMARY}"]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where((pa > 0) & (pb > 0), 1 / pa - 1 / pb, np.nan)
    return study2.ci(d[0], d[1:])


def keyed(sc: pd.DataFrame, name: str, ids) -> np.ndarray:
    s = sc.loc[ids]
    return evaluate.composite(s[name].to_numpy(float), s[scorers.TIE_KEY[name]].to_numpy(float))


def run(refit: bool = False) -> dict:
    pr = pd.read_parquet(RESPONSES)
    base = pd.read_parquet(collect.PANEL_OUT)
    f = evaluate.frame(caller="itemtriage.stronger")
    t = f[(f["fold"] == "test") & f["flaw_primary"].notna()].sort_values("item_id").reset_index(drop=True)
    ids = t["item_id"].to_numpy()
    n_items = len(pd.read_parquet(paths.ITEMS))
    c = study2.Ctx(t["flaw_primary"].to_numpy(float), None, t["subject"].to_numpy())
    five = scorers.panel_models()
    s1 = pd.read_parquet(scorers.SCORES).set_index("item_id")
    S = {f"local5:{k}": keyed(s1, k, ids) for k in NAMES}
    api2 = pd.read_parquet(collect.PANEL_OUT)
    a = panel_scores(list(panel_api.API_MODELS), api2, irt=False)
    S["gpt4o_panel:conf"] = keyed(a, "conf", ids)
    S["gpt4o_panel:disagree"] = keyed(a, "disagree", ids)
    out = {"label": LABEL, "items": len(t), "positives": int(t["flaw_primary"].sum()), "floor": FLOOR,
           "review_minutes_per_item_assumed": evaluate.REVIEW_MINUTES_ASSUMED, "panels": {"local5": five,
           "gpt4o_panel": list(panel_api.API_MODELS)}}
    pairs = []
    if _complete(pr, [SEVEN_B], n_items):
        both = pd.concat([base[base["model"].isin(five)], pr[pr["model"] == SEVEN_B]], ignore_index=True)
        six = irt_scores("local6", five + [SEVEN_B], both, refit)
        alone = panel_scores([SEVEN_B], pr, irt=False)
        S[f"{SEVEN_B}:conf"] = keyed(alone, "conf", ids)
        for k in NAMES:
            S[f"local6:{k}"] = keyed(six, k, ids)
        out["panels"]["local6"] = five + [SEVEN_B]
        out["seven_b"] = {"snapshot": pr.loc[pr["model"] == SEVEN_B, "snapshot"].iloc[0],
                          "orders_agree_share": float(pr.loc[pr["model"] == SEVEN_B, "orders_agree"].mean())}
        pairs += [("local6:conf_w", "local5:conf_w"), (f"{SEVEN_B}:conf", "local5:conf")]
    orm = list(OR_MODELS)
    have = [m for m in orm if (pr["model"] == m).any()]
    if have:
        full = _complete(pr, have, n_items)
        o = irt_scores("openrouter", have, pr, refit) if full else panel_scores(have, pr, irt=False)
        sub = o.reindex(ids)
        if sub["conf"].notna().all():
            for k in (NAMES if full else ("conf", "disagree")):
                S[f"openrouter:{k}"] = keyed(o, k, ids)
            out["panels"]["openrouter"] = have
            q = pr[pr["model"].isin(have)]
            out["openrouter"] = {"models": {m: OR_MODELS[m] for m in have}, "all_items": full,
                                 "providers": {m: pd.Series([p for ps in q.loc[q["model"] == m, "providers"] for p in ps]).value_counts().to_dict()
                                               for m in have},
                                 "spend_usd": round(sum(r.get("cost_usd") or 0.0 for r in map(json.loads, filter(
                                     str.strip, panel_openrouter.CALLS.read_text().splitlines())) if r["purpose"].startswith("mc:")), 4)}
            pairs += [("openrouter:conf", "gpt4o_panel:conf"), ("openrouter:conf", "local5:conf"),
                      ("local5:conf_w", "openrouter:conf")]
        trunc = [m for m in pr["model"].unique() if "@top" in m]
        if trunc:
            tr = panel_scores(sorted(trunc), pr, irt=False)
            S["gpt4o_panel_truncated:conf"] = keyed(tr, "conf", ids)
            out["truncation_k"] = int(sorted(trunc)[0].split("@top")[1])
            pairs += [("openrouter:conf", "gpt4o_panel_truncated:conf")]
    res, raw = metric_block(t, S, c)
    out["scorers"] = res
    out["paired_precision_diff"] = {f"{x}-{y}": paired(raw, x, y) for x, y in pairs}
    out["paired_items_per_error_diff"] = {f"{x}-{y}": paired_ipe(raw, x, y) for x, y in pairs}
    out["within_subject_ap_subjects"] = len(c.subjects)
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out

