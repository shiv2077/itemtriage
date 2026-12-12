"""Exploratory: cross-subject budget allocation by a label-free estimate of each subject's error rate (ADR-043).

Each subject gets a share of the batch budget proportional to (estimated error rate x size), rounded by largest
remainder so the total is exact. Items are ranked by conf_w (tie key conf) inside each subject. The estimator is
chosen on the validation fold and evaluated once on the test fold, which was unblinded on 2 October 2026.
Labels join only in evaluate_policy. Writes results/itemtriage/allocation.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import collect, evaluate, paths, rank, scorers, study2

OUT = paths.RESULTS / "allocation.json"
ESTIMATORS = ("mean_conf_w", "share_above_p90", "share_confident_other")
CONFIDENT = 0.5
P90 = 90
LABEL = "Exploratory. Estimator chosen on validation; test fold evaluated once, after its 2 October 2026 unblinding."


# ------------------------------------------------------------------ label-free parts
def confident_other(item_ids: np.ndarray) -> np.ndarray:
    """1 where the panel's top option (largest mean probability) is not the key and has mean probability >= 0.5."""
    pr = pd.read_parquet(collect.PANEL_OUT)
    pr = pr[pr["model"].isin(scorers.panel_models())]
    key = pd.read_parquet(paths.ITEMS).set_index("item_id")["key_index"]
    mean_p = pr.groupby("item_id")["p_options"].apply(lambda s: np.mean(np.vstack(s.to_list()), axis=0))
    out = []
    for i in item_ids:
        p = mean_p[i]
        top = int(np.argmax(p))
        out.append(float(top != key[i] and p[top] >= CONFIDENT))
    return np.asarray(out)


def estimate(name: str, subj: np.ndarray, conf_w: np.ndarray, other: np.ndarray) -> dict:
    """Estimated error rate per subject for one batch."""
    if name == "mean_conf_w":
        v = conf_w
    elif name == "share_above_p90":
        v = (conf_w > np.percentile(conf_w, P90)).astype(float)
    elif name == "share_confident_other":
        v = other
    else:
        raise ValueError(name)
    return {s: float(v[subj == s].mean()) for s in sorted(set(subj))}


def quotas(rate: dict, size: dict, k: int) -> dict:
    """Largest-remainder quotas proportional to rate x size, capped at size, summing to k (or to the total size)."""
    q = {s: 0 for s in rate}
    open_ = [s for s in sorted(rate) if size[s] > 0]
    left = min(k, sum(size.values()))
    while left > 0 and open_:
        w = np.array([rate[s] * size[s] for s in open_], float)
        if w.sum() <= 0:
            w = np.array([size[s] for s in open_], float)
        share = left * w / w.sum()
        base = np.floor(share).astype(int)
        rem = left - int(base.sum())
        order = sorted(range(len(open_)), key=lambda i: (-(share[i] - base[i]), open_[i]))
        for i in order[:rem]:
            base[i] += 1
        for s, b in zip(open_, base):
            q[s] += int(b)
        over = {s: q[s] - size[s] for s in open_ if q[s] > size[s]}
        for s, o in over.items():
            q[s] = size[s]
        left = sum(over.values())
        open_ = [s for s in open_ if q[s] < size[s]]
    return q


# ------------------------------------------------------------------ evaluation
def found_allocated(y, s1, s2, subj, q: dict) -> float:
    return sum(rank.expected_flagged(y[subj == s], s1[subj == s], s2[subj == s], q[s])[0] for s in q)


def policies(y, cw, cf, ln, subj, other, est: list[str], budget: float) -> dict:
    """Precision and recall at the budget for each policy on one (possibly resampled) batch."""
    n, P = len(y), float(y.sum())
    k = rank.budget_k(n, budget)
    size = {s: int((subj == s).sum()) for s in sorted(set(subj))}
    out = {}
    for e in est:
        f = found_allocated(y, cw, cf, subj, quotas(estimate(e, subj, cw, other), size, k))
        out[f"alloc:{e}"] = (f / k, f / P if P else np.nan)
    g = rank.expected_flagged(y, cw, cf, k)[0]
    out["global_conf_w"] = (g / k, g / P if P else np.nan)
    ps = {s: rank.budget_k(size[s], budget) for s in size}
    f = found_allocated(y, cw, cf, subj, ps)
    out["per_subject_conf_w"] = (f / sum(ps.values()), f / P if P else np.nan)
    L = rank.expected_flagged(y, ln, cf, k)[0]
    out["global_length"] = (L / k, L / P if P else np.nan)
    return out


def evaluate_fold(t: pd.DataFrame, est: list[str], budget: float, pairs: list[tuple[str, str]]) -> dict:
    y = t["flaw_primary"].to_numpy(float)
    cols = (t["conf_w"].to_numpy(float), t["conf"].to_numpy(float), t["length"].to_numpy(float),
            t["subject"].to_numpy(), t["other"].to_numpy(float))
    point = policies(y, *cols, est, budget)
    reps = [policies(y[i], *(c[i] for c in cols), est, budget) for i in evaluate.boot_indices(len(y))]
    res = {}
    for p in point:
        res[p] = {"precision": study2.ci(point[p][0], np.array([r[p][0] for r in reps])),
                  "recall": study2.ci(point[p][1], np.array([r[p][1] for r in reps]))}
    diffs = {}
    for a, b in pairs:
        d = np.array([r[a][0] - r[b][0] for r in reps])
        diffs[f"{a}-{b}"] = {**study2.ci(point[a][0] - point[b][0], d),
                             "share_resamples_at_or_below_zero": float(np.mean(d <= 0))}
    return {"n": len(y), "positives": int(y.sum()), "subjects": int(t["subject"].nunique()), "policies": res,
            "paired_precision_diff": diffs}


def run(test: bool = False, budget: float = evaluate.PRIMARY_BUDGET) -> dict:
    """test=False chooses the estimator on validation. test=True evaluates the choice once on the test fold and
    refuses unless allocation.json already records that choice from an earlier validation run (ADR-043)."""
    recorded = json.loads(OUT.read_text()).get("chosen") if OUT.exists() else None
    f = evaluate.frame(caller="itemtriage.allocate")
    f = f[f["flaw_primary"].notna()].sort_values("item_id").reset_index(drop=True)
    f["other"] = confident_other(f["item_id"].to_numpy())
    val, tst = f[f["fold"] == "validation"], f[f["fold"] == "test"]
    v = evaluate_fold(val, list(ESTIMATORS), budget, [])
    vp = {e: v["policies"][f"alloc:{e}"]["precision"]["est"] for e in ESTIMATORS}
    chosen = max(ESTIMATORS, key=lambda e: (vp[e], -ESTIMATORS.index(e)))
    out = {"label": LABEL, "budget": budget, "estimators": list(ESTIMATORS), "adr": "ADR-043",
           "validation": v, "validation_precision": vp, "chosen": chosen}
    if test:
        if chosen != recorded:
            raise SystemExit(f"{OUT.name} records {recorded!r} as the validation choice, not {chosen!r}. Run `allocate` "
                             "without --test first")
        a = f"alloc:{chosen}"
        out["test"] = evaluate_fold(tst, [chosen], budget,
                                    [(a, "global_conf_w"), (a, "per_subject_conf_w"), (a, "global_length")])
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out
