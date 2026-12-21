"""Exploratory, post-hoc: does keeping the items that models fail concentrate broken items?

Dataset builders often keep only the items that strong models fail. A wrong key also makes a model fail, so this
difficulty filter may raise the share of broken items. Two data sets, both from cached responses, no new calls:

- HLE-Verified, the Study 4 test split. Gold items are negatives and answer errors positives, as in PREREG_4. Solve
  rate is the share of the 9 panel samples whose matched cluster is the key. A sample with no parseable answer counts
  as not solved. The filter is evaluated with Study 4's primary procedure: 1,000 seeded subsets at a 10% base rate,
  and 25 subsets inside each of 2,000 item resamples (seed 42). Counts are pooled over the subsets.
- MMLU-Redux, the Study 1 test fold. Solve rate is the share of the 5 local models whose top answer is the key. It
  is evaluated at its natural base rate, with all subjects and with virology excluded.

The odds ratio compares the odds of an error among kept items with the odds among removed items. Labels join here
only. Writes results/itemtriage/filter_enrichment.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from routing.stats import wilson

from . import evaluate, hle_data, hle_eval, hle_match, hle_scores, paths, rank
from . import labels as labels_mod

OUT = paths.RESULTS / "filter_enrichment.json"
CALLER = "itemtriage.filter_enrichment"
LABEL = ("Exploratory, post-hoc: added in December 2026, after every test split here was unblinded. "
         "No preregistration and no decision rule.")
HLE_SAMPLES = 9
HLE_BINS = (("0", 0, 0), ("(0, 1/3]", 1, 3), ("(1/3, 2/3]", 4, 6), ("(2/3, 1]", 7, 9))  # solved samples of 9
HLE_KEEP = (("0", 0), ("1/3", 3))  # keep items with at most this many solved samples
MMLU_MODELS = 5
MMLU_KEEP = (("0/5", 0), ("1/5", 1))
INSIDE = "1/3"  # the HLE filter inside which the verifier is checked


def bin_table(solved: np.ndarray, y: np.ndarray, edges) -> list[dict]:
    """Per bin of solved counts (inclusive bounds): items, errors and the error rate with a Wilson interval."""
    out = []
    for name, lo, hi in edges:
        m = (solved >= lo) & (solved <= hi)
        out.append({"bin": name, "n": int(m.sum()), "errors": int(y[m].sum()), "error_rate": wilson(int(y[m].sum()), int(m.sum()))})
    return out


def ratios(kept_err: float, kept_n: float, all_err: float, all_n: float) -> dict:
    """Kept and overall error rates, their ratio, and the odds ratio of kept against removed. None where undefined."""
    rem_err, rem_n = all_err - kept_err, all_n - kept_n
    kept = kept_err / kept_n if kept_n else None
    overall = all_err / all_n if all_n else None
    odds_k = kept_err / (kept_n - kept_err) if kept_n > kept_err else None
    odds_r = rem_err / (rem_n - rem_err) if rem_n > rem_err else None
    return {"kept_rate": kept, "overall_rate": overall,
            "enrichment": kept / overall if kept is not None and overall else None,
            "odds_ratio": odds_k / odds_r if odds_k is not None and odds_r else None}


def interval(est: float | None, reps: list) -> dict | None:
    v = np.array([np.nan if r is None else r for r in reps], float)
    if est is None or np.isnan(v).all():
        return None
    return {"est": float(est), "lo": float(np.nanpercentile(v, 2.5)), "hi": float(np.nanpercentile(v, 97.5)),
            "undefined_resamples": int(np.isnan(v).sum())}


def with_intervals(est: dict, reps: list[dict]) -> dict:
    return {k: interval(est[k], [r[k] for r in reps]) for k in est}


def natural_filter(solved: np.ndarray, y: np.ndarray, keep: int) -> dict:
    """The filter at the natural base rate, with a 2,000-resample item bootstrap."""
    def one(ix):
        k = solved[ix] <= keep
        return ratios(float(y[ix][k].sum()), float(k.sum()), float(y[ix].sum()), float(len(ix)))
    k = solved <= keep
    est = one(np.arange(len(y)))
    return {"kept_items": int(k.sum()), "kept_errors": int(y[k].sum()),
            **with_intervals(est, [one(ix) for ix in evaluate.boot_indices(len(y))])}


def subset_counts(kept: np.ndarray, y: np.ndarray, rng: np.random.RandomState, n: int) -> tuple[float, float, float, float]:
    """Counts pooled over n Study 4 base-rate subsets: kept errors, kept items, errors, items."""
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    take = hle_eval.n_positives(len(neg), len(pos))
    ke = kn = 0.0
    for _ in range(n):
        p = rng.choice(pos, take, replace=False)
        ke += kept[p].sum()
        kn += kept[neg].sum() + kept[p].sum()
    return ke, kn, float(n * take), float(n * (len(neg) + take))


def inside_means(R: np.ndarray, kept: np.ndarray, y: np.ndarray, rng: np.random.RandomState, n: int) -> np.ndarray:
    """Mean precision at 10% per scorer over n base-rate subsets, each cut to its kept items before ranking."""
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    take = hle_eval.n_positives(len(neg), len(pos))
    out = np.zeros(len(R))
    for _ in range(n):
        ix = np.r_[neg, rng.choice(pos, take, replace=False)]
        ix = ix[kept[ix]]
        k = rank.budget_k(len(ix), hle_eval.BUDGET)
        out += [hle_eval.fast_metrics(r[ix], y[ix], k)[0] for r in R]
    return out / n


def hle_frame() -> pd.DataFrame:
    """Study 4 test items, Gold and answer errors, with solved counts, the verifier and the random control."""
    ids = hle_data.split_ids("test")
    c = pd.read_parquet(hle_match.CLUSTERS)
    c = c[c["item_id"].isin(ids)]
    if len(c) != len(ids) * HLE_SAMPLES:
        raise SystemExit(f"{len(c)} of {len(ids) * HLE_SAMPLES} test samples matched; finish hle-match first")
    g = c.groupby("item_id")["cluster"]
    t = pd.DataFrame({"solved": g.apply(lambda s: int((s == hle_match.KEY).sum())),
                      "unparsed": g.apply(lambda s: int((s == hle_match.UNPARSED).sum()))}).reset_index()
    m = pd.read_parquet(hle_match.META)[["item_id", "verifier_risk"]]
    t = t.merge(m, on="item_id", validate="1:1").rename(columns={"verifier_risk": "single_verifier"})
    t["single_verifier"] = t["single_verifier"].fillna(hle_eval.NO_VERDICT)
    t["random"] = t["item_id"].map(hle_scores.hashed)
    t = t.merge(labels_mod.load_hle(caller=CALLER), on="item_id", validate="1:1")
    t, _ = hle_eval.subset(t, "answer_error")
    return t.sort_values("item_id").reset_index(drop=True)


def hle() -> dict:
    t = hle_frame()
    y, solved = (t["subset"] != "gold").to_numpy(int), t["solved"].to_numpy()
    out = {"items": len(t), "gold": int((y == 0).sum()), "answer_errors": int(y.sum()),
           "samples_unparsed": int(t["unparsed"].sum()), "samples": len(t) * HLE_SAMPLES,
           "bins": bin_table(solved, y, HLE_BINS), "filters": {}}
    boots = evaluate.boot_indices(len(y))
    for name, keep in HLE_KEEP:
        kept = solved <= keep
        est = ratios(*subset_counts(kept, y, np.random.RandomState(hle_eval.SUBSET_SEED), hle_eval.N_SUBSETS))
        rng = np.random.RandomState(hle_eval.SUBSET_SEED + 1)
        reps = [ratios(*subset_counts(kept[ix], y[ix], rng, hle_eval.SUBSETS_PER_BOOT)) for ix in boots]
        out["filters"][name] = {"kept_items": int(kept.sum()), "kept_gold": int((kept & (y == 0)).sum()),
                                "kept_answer_errors": int((kept & (y == 1)).sum()),
                                "base_rate_0.1": with_intervals(est, reps), "natural": natural_filter(solved, y, keep)}
    kept = solved <= dict(HLE_KEEP)[INSIDE]
    R = np.stack([hle_eval.dense(*hle_scores.keyed(t, n)) for n in ("single_verifier", "random")])
    est = inside_means(R, kept, y, np.random.RandomState(hle_eval.SUBSET_SEED), hle_eval.N_SUBSETS)
    rng = np.random.RandomState(hle_eval.SUBSET_SEED + 1)
    reps = np.stack([inside_means(R[:, ix], kept[ix], y[ix], rng, hle_eval.SUBSETS_PER_BOOT) for ix in boots])
    out["verifier_inside_filter"] = {
        "filter": INSIDE, **{n: interval(est[i], list(reps[:, i])) for i, n in enumerate(("single_verifier", "random"))},
        "single_verifier-random": interval(est[0] - est[1], list(reps[:, 0] - reps[:, 1]))}
    return out


def mmlu_block(solved: np.ndarray, y: np.ndarray) -> dict:
    return {"items": len(y), "errors": int(y.sum()),
            "bins": bin_table(solved, y, [(f"{k}/{MMLU_MODELS}", k, k) for k in range(MMLU_MODELS + 1)]),
            "filters": {name: natural_filter(solved, y, keep) for name, keep in MMLU_KEEP}}


def mmlu() -> dict:
    f = evaluate.frame(caller=CALLER)
    f = f[(f["fold"] == "test") & f["flaw_primary"].notna()].sort_values("item_id").reset_index(drop=True)
    solved = np.rint(MMLU_MODELS * (1 - f["disagree"].to_numpy())).astype(int)
    y = f["flaw_primary"].to_numpy(int)
    v = (f["subject"] != "virology").to_numpy()
    return {"all": mmlu_block(solved, y), "virology_excluded": mmlu_block(solved[v], y[v])}


def run() -> dict:
    out = {"label": LABEL, "hle": hle(), "mmlu": mmlu(),
           "caveats": ["Post-hoc and exploratory.",
                       "HLE-Verified labels were partly built with model replication, so they are not independent of model failure.",
                       "HLE was itself built by adversarial filtering against frontier models.",
                       "MMLU-Redux errors are concentrated in virology."]}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out
