"""Study 4 evaluation under docs/PREREG_4.md. Labels join here only. The test split needs the committed prereg.

Primary: answer errors against Gold at a 10% base rate. Each of 1,000 seeded subsets keeps every Gold item and draws
answer errors without replacement to reach 10%. The estimate is the mean over subsets. For the interval, items are
resampled 2,000 times (seed 42, shared by all scorers, so differences are paired), with SUBSETS_PER_BOOT subsets drawn
inside each resample. Remaining ties resolve in expectation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import evaluate, hle_data, hle_match, hle_panel, hle_scores, paths, rank
from . import labels as labels_mod

OUT = paths.RESULTS / "study4.json"
DEV_OUT = paths.RESULTS / "study4_dev.json"
BASE_RATE, BUDGET = 0.10, 0.10
N_SUBSETS, SUBSETS_PER_BOOT, SUBSET_SEED = 1000, 25, 42
PANEL_SCORERS = ("consensus_against_key", "disagree", "hard_vs_broken", "scatter")
NO_VERDICT = 0.5  # single_verifier score when its reply has no valid verdict


def dense(s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    """Integer rank of (score, tie key), equal only when both are equal. Higher is riskier."""
    return np.unique(np.column_stack([s1, s2]), axis=0, return_inverse=True)[1].ravel()


def fast_metrics(r: np.ndarray, y: np.ndarray, k: int) -> tuple[float, float]:
    """Expected precision in the top k and expected AP, the same quantities as rank.precision_at and
    rank.average_precision, without a Python loop over tied blocks."""
    o = np.argsort(-r, kind="stable")
    rs, ys = r[o], y[o].astype(float)
    first = np.r_[True, rs[1:] != rs[:-1]]
    b = np.cumsum(first) - 1
    start = np.flatnonzero(first)
    m = np.diff(np.r_[start, len(rs)])
    p = np.bincount(b, ys)
    above = np.cumsum(p) - p
    j = b[k - 1]
    prec = (above[j] + (k - start[j]) * p[j] / m[j]) / k
    t = np.arange(len(rs)) - start[b] + 1
    inc = (t - 1) * (p[b] - 1) / np.maximum(m[b] - 1, 1)
    ap = np.sum(p[b] / m[b] * (above[b] + 1 + inc) * (p[b] > 0) / np.arange(1, len(rs) + 1)) / ys.sum()
    return float(prec), float(ap)


def n_positives(n_neg: int, n_pos: int) -> int:
    return min(n_pos, round(n_neg * BASE_RATE / (1 - BASE_RATE)))


def subset_means(R: np.ndarray, y: np.ndarray, rng: np.random.RandomState, n: int) -> np.ndarray:
    """Mean (precision, AP) per scorer over n base-rate subsets. R: scorers x items, dense ranks."""
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    take = n_positives(len(neg), len(pos))
    k = rank.budget_k(len(neg) + take, BUDGET)
    out = np.zeros((len(R), 2))
    for _ in range(n):
        ix = np.r_[neg, rng.choice(pos, take, replace=False)]
        for i, r in enumerate(R):
            out[i] += fast_metrics(r[ix], y[ix], k)
    return out / n


def base_rate_eval(y: np.ndarray, S: dict[str, tuple], pairs: list[tuple[str, str]]) -> dict:
    names = list(S)
    R = np.stack([dense(*S[n]) for n in names])
    est = subset_means(R, y, np.random.RandomState(SUBSET_SEED), N_SUBSETS)
    rng = np.random.RandomState(SUBSET_SEED + 1)
    boot = np.stack([subset_means(R[:, ix], y[ix], rng, SUBSETS_PER_BOOT) for ix in evaluate.boot_indices(len(y))])

    def ci(e, v):
        return {"est": float(e), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}

    res = {n: {m: ci(est[i, j], boot[:, i, j]) for j, m in enumerate(("precision_0.1", "ap"))} for i, n in enumerate(names)}
    diff = {}
    for a, b in pairs:
        i, j = names.index(a), names.index(b)
        diff[f"{a}-{b}"] = {m: ci(est[i, q] - est[j, q], boot[:, i, q] - boot[:, j, q])
                            for q, m in enumerate(("precision_0.1", "ap"))}
    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    return {"scorers": res, "paired": diff, "negatives": neg, "positives_available": pos,
            "positives_per_subset": n_positives(neg, pos)}


def decision(c: dict) -> str:
    return "holds" if c["lo"] > 0 else "reversed" if c["hi"] < 0 else "inconclusive"


def take(clusters: pd.DataFrame, counts: dict[str, int]) -> pd.DataFrame:
    """The first counts[model] samples of each model."""
    return clusters[clusters["sample"] < clusters["model"].map(counts)]


def matched_counts(clusters: pd.DataFrame, meta: pd.DataFrame) -> dict[str, int]:
    """Samples per model whose mean cost per item is the highest that does not pass one single_verifier call."""
    limit = meta["verifier_cost_usd"].mean()
    per = clusters.groupby("model")["cost_usd"].mean()
    best = max((c for c in itertools.product(range(hle_panel.N_SAMPLES + 1), repeat=len(hle_panel.PANEL)) if sum(c) >= 2
                and sum(n * per[m] for n, m in zip(c, hle_panel.PANEL)) <= limit),
               key=lambda c: sum(n * per[m] for n, m in zip(c, hle_panel.PANEL)))
    return dict(zip(hle_panel.PANEL, best))


def frame(split: str, rule: str, counts: dict[str, int] | None = None) -> pd.DataFrame:
    ids = hle_data.split_ids(split)
    c = pd.read_parquet(hle_match.CLUSTERS)
    c = c[c["item_id"].isin(ids)]
    need = len(ids) * len(hle_panel.PANEL) * hle_panel.N_SAMPLES
    if len(c) != need:
        raise SystemExit(f"{split}: {len(c)} of {need} samples matched; finish hle-sample and hle-match first")
    t = hle_scores.table(take(c, counts) if counts else c, rule)
    m = pd.read_parquet(hle_match.META)
    t = t.merge(m, on="item_id", validate="1:1").rename(columns={"verifier_risk": "single_verifier"})
    if t["verifier_cost_usd"].isna().any():
        raise SystemExit(f"{split}: {int(t['verifier_cost_usd'].isna().sum())} items have no verifier call; finish hle-sample --verify")
    t["single_verifier"] = t["single_verifier"].fillna(NO_VERDICT)
    t = t.merge(labels_mod.load_hle(caller="itemtriage.hle_eval"), on="item_id", validate="1:1")
    if len(t) != len(ids):
        raise SystemExit(f"{split}: {len(t)} of {len(ids)} items have scores; finish hle-sample and hle-match first")
    return t


def keys(t: pd.DataFrame, names) -> dict:
    return {n: hle_scores.keyed(t, n) for n in names}


SETS = {"answer_error": "answer_error", "statement_error": "statement_error", "all_revision": "revision"}


def subset(t: pd.DataFrame, label: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Gold negatives plus the positives of one class."""
    t = t.assign(revision=(t["subset"] == "revision").astype(int))
    t = t[(t["subset"] == "gold") | (t[SETS[label]] == 1)].reset_index(drop=True)
    return t, (t["subset"] != "gold").to_numpy(int)


def score(split: str, rule: str, counts: dict[str, int], best: str) -> dict:
    names = (*PANEL_SCORERS, "single_verifier", "length", "random")
    pairs = [("consensus_against_key", "disagree"), ("hard_vs_broken", "disagree"), (best, "single_verifier"),
             (best, "length"), (best, "random"), ("single_verifier", "random")]
    full = frame(split, rule)
    t, y = subset(full, "answer_error")
    S = keys(t, names)
    m, _ = subset(frame(split, rule, counts), "answer_error")
    S["matched_panel"] = hle_scores.keyed(m, best)
    out = {"primary": base_rate_eval(y, S, [*pairs, ("matched_panel", "single_verifier")]), "natural_base_rate": {}}
    both = set(full.loc[full["subset"] == "revision", "category"])
    s = t["category"].isin(both).to_numpy()
    out["shared_categories"] = {"categories": sorted(both),
                                **base_rate_eval(y[s], {k: (a[s], b[s]) for k, (a, b) in S.items()}, pairs[:3])}
    for label in SETS:
        u, yu = subset(full, label)
        out["natural_base_rate"][label] = evaluate.evaluate_scorers(yu.astype(float), keys(u, names),
                                                                     evaluate.boot_indices(len(u)), pairs[:3])
    c = pd.read_parquet(hle_match.CLUSTERS)
    c = c[c["item_id"].isin(full["item_id"])]
    out["describe"] = {
        "items": len(full), "unparsed_share": {k: float(v) for k, v in (c["cluster"] == -1).groupby(c["model"]).mean().items()},
        "key_match_share": {k: float(v) for k, v in (c["cluster"] == 0).groupby(c["model"]).mean().items()},
        "usd_per_item": {"panel": float(c["cost_usd"].sum() / len(full)), "matched_panel": float(
            take(c, counts)["cost_usd"].sum() / len(full)), "single_verifier": float(full["verifier_cost_usd"].mean())},
        "verifier_without_verdict": int(pd.read_parquet(hle_match.META).set_index("item_id").loc[
            full["item_id"], "verifier_risk"].isna().sum())}
    return out


def dev() -> dict:
    """Scorer checks and the choices the prereg fixes: unparsed rule table, best panel scorer, matched counts."""
    ids = hle_data.split_ids("dev")
    c, m = pd.read_parquet(hle_match.CLUSTERS), pd.read_parquet(hle_match.META)
    counts = matched_counts(c[c["item_id"].isin(ids)], m[m["item_id"].isin(ids)])
    rules = {}
    for rule in hle_scores.RULES:
        t, y = subset(frame("dev", rule), "answer_error")
        R = np.stack([dense(*hle_scores.keyed(t, n)) for n in PANEL_SCORERS])
        e = subset_means(R, y, np.random.RandomState(SUBSET_SEED), N_SUBSETS)
        rules[rule] = {n: {"precision_0.1": float(e[i, 0]), "ap": float(e[i, 1])} for i, n in enumerate(PANEL_SCORERS)}
    return {"matched_counts": counts, "unparsed_rules": rules}


def freeze() -> dict:
    """Write the freeze file once: the prereg hash and every choice the test evaluation reads back."""
    if hle_data.FREEZE.exists():
        raise SystemExit(f"{hle_data.FREEZE.name} already exists; a frozen preregistration is not rewritten")
    d = json.loads(DEV_OUT.read_text())
    f = {"prereg": "docs/PREREG_4.md", "prereg_sha256": hashlib.sha256(hle_data.PREREG.read_bytes()).hexdigest(),
         "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "choices": d["choices"],
         "split_sha256": json.loads(hle_data.SPLIT.read_text())["sha256"], "dataset_revision": hle_data.REVISION,
         "panel": {s: hle_panel.MODELS[s]["model"] for s in hle_panel.PANEL}, "setting": hle_panel.SETTING,
         "samples_per_model": hle_panel.N_SAMPLES, "single_verifier": [hle_panel.MODELS[hle_panel.JUDGE]["model"],
                                                                        hle_panel.JUDGE_SETTING],
         "matcher": f"{hle_match.VERIFIER}@{hle_match.VERIFIER_REVISION}|bnb-int8"}
    hle_data.FREEZE.write_text(json.dumps(f, indent=1, sort_keys=True) + "\n")
    return f


def run(split: str) -> dict:
    if split == "test":
        f = hle_data.require_prereg()
        ch = f["choices"]
        out = {"label": "Study 4, preregistered in docs/PREREG_4.md", "prereg": f}
    else:
        d = dev()
        ch = {"rule": hle_scores.UNPARSED_RULE, "matched_counts": d["matched_counts"], "best_panel_scorer": hle_scores.BEST}
        out = {"label": "Dev split: scorer checks only, not a result", "dev": d, "choices": ch}
    out |= {"split": split, "results": score(split, ch["rule"], ch["matched_counts"], ch["best_panel_scorer"])}
    if split == "test":
        p, b = out["results"]["primary"]["paired"], ch["best_panel_scorer"]
        out["hypotheses"] = {"H11": decision(p["consensus_against_key-disagree"]["precision_0.1"]),
                             "H12": decision(p["hard_vs_broken-disagree"]["precision_0.1"]),
                             "H13": decision(p["matched_panel-single_verifier"]["precision_0.1"]),
                             "H13_actual_cost": decision(p[f"{b}-single_verifier"]["precision_0.1"])}
    path = OUT if split == "test" else DEV_OUT
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out
