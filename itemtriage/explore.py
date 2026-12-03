"""Exploratory, post-unblinding: does the panel find bad items or only bad subjects?

The test fold was unblinded on 2 October 2026, so nothing here has a decision rule. Two label-free scorers:
subject_mean (each item gets the mean conf_w of its subject) and within_subject (conf_w minus subject_mean).
subject_mean has no secondary key, so ties inside a subject resolve in expectation and no item-level signal
leaks in at the cutoff. Labels join only in evaluate(). Writes results/itemtriage/explore.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from routing import stats

from . import evaluate, paths, rank, scorers

OUT = paths.RESULTS / "explore.json"
EXAMPLE_OUT = paths.RESULTS / "reviewer_example.json"
NAMES = ("conf_w", "subject_mean", "within_subject", "disagree", "length")
PAIRS = [("conf_w", "subject_mean"), ("within_subject", "length")]
NO_TIE = "_none"
TIE_KEY = {"conf_w": scorers.TIE_KEY["conf_w"], "subject_mean": NO_TIE, "within_subject": "conf_w",
           "disagree": scorers.TIE_KEY["disagree"], "length": scorers.TIE_KEY["length"]}
LABEL = "Exploratory, post-unblinding. No decision rule."


def subject_scores(sc: pd.DataFrame) -> pd.DataFrame:
    """Add subject_mean and within_subject from conf_w. Reads only item_id, subject and conf_w."""
    out = sc.copy()
    out["subject_mean"] = out.groupby("subject")["conf_w"].transform("mean")
    out["within_subject"] = out["conf_w"] - out["subject_mean"]
    out[NO_TIE] = 0.0
    return out


def per_subject(t: pd.DataFrame, y: np.ndarray, budget: float) -> list[dict]:
    """Items, positives, expected flagged items and recall at the budget, per subject, for each scorer."""
    k = rank.budget_k(len(t), budget)
    incl = {s: rank.inclusion(t[s].to_numpy(float), t[TIE_KEY[s]].to_numpy(float), k) for s in NAMES}
    rows = []
    for subj in sorted(t["subject"].unique()):
        m = (t["subject"] == subj).to_numpy()
        pos = int(y[m].sum())
        r = {"subject": subj, "items": int(m.sum()), "positives": pos, "flagged": {}, "recall": {}}
        for s in NAMES:
            r["flagged"][s] = float(incl[s][m].sum())
            found = float((incl[s][m] * y[m]).sum())
            w = stats.wilson(found, pos)
            if w is not None:
                w["k"] = found
            r["recall"][s] = w
        rows.append(r)
    return sorted(rows, key=lambda r: (-r["positives"], r["subject"]))


def _block(t: pd.DataFrame) -> dict:
    y = t["flaw_primary"].to_numpy(float)
    S = {s: (t[s].to_numpy(float), t[TIE_KEY[s]].to_numpy(float)) for s in NAMES}
    return evaluate.evaluate_scorers(y, S, evaluate.boot_indices(len(t)), PAIRS)


def _found_per_stratum(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, strata: np.ndarray, budget: float) -> tuple[float, int]:
    """Expected errors found and items flagged when each stratum gets its own ceil(budget * n_stratum)."""
    found, flagged = 0.0, 0
    for u in np.unique(strata):
        m = strata == u
        k = rank.budget_k(int(m.sum()), budget)
        found += rank.expected_flagged(y[m], s1[m], s2[m], k)[0]
        flagged += k
    return found, flagged


def _policy_stats(y, s1, s2, strata, budget) -> dict:
    k = rank.budget_k(len(y), budget)
    g = rank.expected_flagged(y, s1, s2, k)[0]
    f, kf = _found_per_stratum(y, s1, s2, strata, budget)
    P = y.sum()
    return {"global_precision": g / k, "global_recall": g / P, "stratum_precision": f / kf, "stratum_recall": f / P,
            "global_flagged": k, "stratum_flagged": kf}


def budget_policy(t: pd.DataFrame, budget: float) -> dict:
    """Global quantile against a per-subject quantile at the same budget, for Study 1 conf_w and the seven-model
    conf_w, with and without virology. Paired over the Study 1 bootstrap indices. Exploratory, post-unblinding."""
    from . import api_point

    s7 = pd.read_parquet(api_point.SCORES7).set_index("item_id").loc[t["item_id"]]
    panels = {"study1_conf_w": (t["conf_w"].to_numpy(float), t["conf"].to_numpy(float)),
              "seven_model_conf_w": (s7["conf_w"].to_numpy(float), s7["conf"].to_numpy(float))}
    out = {}
    for scope, mask in (("all", np.ones(len(t), bool)), ("virology_excluded", (t["subject"] != "virology").to_numpy())):
        y = t["flaw_primary"].to_numpy(float)[mask]
        strata = t["subject"].to_numpy()[mask]
        idx = evaluate.boot_indices(len(y))
        for name, (s1, s2) in panels.items():
            a, b = s1[mask], s2[mask]
            est = _policy_stats(y, a, b, strata, budget)
            reps = [_policy_stats(y[i], a[i], b[i], strata[i], budget) for i in idx]
            d = [r["stratum_precision"] - r["global_precision"] for r in reps]
            res = {k: v for k, v in est.items() if k.endswith("flagged")}
            for k in ("global_precision", "global_recall", "stratum_precision", "stratum_recall"):
                res[k] = stats_ci(est[k], [r[k] for r in reps])
            res["stratum_minus_global_precision"] = stats_ci(est["stratum_precision"] - est["global_precision"], d)
            res["stratum_minus_global_precision"]["share_resamples_at_or_below_zero"] = float(np.mean(np.asarray(d) <= 0))
            out[f"{scope}:{name}"] = res
    return out


def stats_ci(est: float, vals: list) -> dict:
    lo, hi = np.percentile(np.asarray(vals, float), [2.5, 97.5])
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "n_boot_valid": len(vals)}


def confidentiality_cost(t: pd.DataFrame, budget: float) -> dict:
    """Reviewed items per error found at the budget: the confidential local panel (Study 1 conf_w) against the
    two-model API panel (conf), paired over the Study 1 bootstrap indices. Multiply by reviewer minutes per item
    to get expert-minutes per error. Exploratory, post-unblinding: the API panel ran after unblinding."""
    from . import api_point

    y = t["flaw_primary"].to_numpy(float)
    a = api_point.api_scores().set_index("item_id").loc[t["item_id"]]
    S = {"local_conf_w": (t["conf_w"].to_numpy(float), t["conf"].to_numpy(float)),
         "api_conf": (a["conf"].to_numpy(float), a["disagree"].to_numpy(float))}

    def per_error(yy, s1, s2):
        p = rank.precision_at(yy, s1, s2, budget)
        return 1.0 / p if p > 0 else float("nan")

    est = {k: per_error(y, *v) for k, v in S.items()}
    reps = {k: [] for k in S}
    for i in evaluate.boot_indices(len(y)):
        for k, (s1, s2) in S.items():
            reps[k].append(per_error(y[i], s1[i], s2[i]))
    diff = np.asarray(reps["local_conf_w"]) - np.asarray(reps["api_conf"])
    ok = np.isfinite(diff)
    out = {k: stats_ci(est[k], [v for v in reps[k] if np.isfinite(v)]) for k in S}
    out["local_minus_api"] = stats_ci(est["local_conf_w"] - est["api_conf"], diff[ok].tolist())
    out["unit"] = "reviewed items per error found"
    return out


def run() -> dict:
    f = subject_scores(evaluate.frame(caller="itemtriage.explore"))
    test = f[(f["fold"] == "test") & f["flaw_primary"].notna()]
    nv = test[test["subject"] != "virology"]
    out = {"label": LABEL, "class": "primary", "budget": evaluate.PRIMARY_BUDGET, "scorers": list(NAMES),
           "tie_keys": {k: (None if v == NO_TIE else v) for k, v in TIE_KEY.items()},
           "all": _block(test), "virology_excluded": _block(nv),
           "per_subject": per_subject(test, test["flaw_primary"].to_numpy(float), evaluate.PRIMARY_BUDGET),
           "memorization_test": evaluate.memorization(f, folds=("test",)),
           # disagree's flagged slice is decided by its tie key when the all-wrong block exceeds the budget
           "disagree_all_wrong_items": int((test["disagree"] == 1.0).sum()),
           "flagged_at_primary_budget": rank.budget_k(len(test), evaluate.PRIMARY_BUDGET),
           "budget_policy": budget_policy(test, evaluate.PRIMARY_BUDGET),
           "confidentiality_cost": confidentiality_cost(test, evaluate.PRIMARY_BUDGET)}
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    return out


def reviewer_example() -> dict:
    """One real flagged test item for the README: the best-ranked primary error by the local panel's conf_w, outside
    virology, among items fully inside the 10% slice (inclusion 1). Falls back to the best-ranked error if none is
    outside virology. Rank counts items strictly ahead on (conf_w, conf), the declared tie key."""
    from . import labels as labels_mod

    f = evaluate.frame(caller="itemtriage.explore")
    test = f[(f["fold"] == "test") & f["flaw_primary"].notna()].reset_index(drop=True)
    s1, s2 = test["conf_w"].to_numpy(float), test[TIE_KEY["conf_w"]].to_numpy(float)
    k = rank.budget_k(len(test), evaluate.PRIMARY_BUDGET)
    incl = rank.inclusion(s1, s2, k)
    ahead = np.array([int(((s1 > a) | ((s1 == a) & (s2 > b))).sum()) for a, b in zip(s1, s2)])
    test["rank"], test["inclusion"] = ahead + 1, incl
    pos = test[(test["flaw_primary"] == 1) & (test["inclusion"] == 1.0)]
    pick = pos[pos["subject"] != "virology"]
    pick = (pick if len(pick) else pos).sort_values("rank")
    if len(pick) > 1 and pick["rank"].iloc[0] == pick["rank"].iloc[1]:
        raise ValueError("two candidate errors share a rank; the README example needs a unique pick")
    row = pick.iloc[0]
    item = pd.read_parquet(paths.ITEMS).set_index("item_id").loc[row["item_id"]]
    lab = labels_mod.load(caller="itemtriage.explore").set_index("item_id").loc[row["item_id"]]
    resp = pd.read_parquet(paths.DATA / "panel_responses.parquet")
    resp = resp[(resp["item_id"] == row["item_id"]) & (resp["access"] == "local")]
    panel = json.loads(evaluate.EVAL_OUT.read_text())["panel"]
    models = [{"model": m, "answer_index": int(r["argmax_index"]), "p_key": round(float(r["p_key"]), 3)}
              for m in panel for _, r in resp[resp["model"] == m].iterrows()]
    out = {"label": "Generated by itemtriage.explore.reviewer_example from committed data. One item, for illustration.",
           "item_id": row["item_id"], "subject": row["subject"], "rank": int(row["rank"]), "n_test": len(test),
           "flagged": k, "conf_w": round(float(row["conf_w"]), 4), "question": item["question"],
           "options": [str(o) for o in item["options"]], "key_index": int(item["key_index"]), "models": models,
           "error_type": lab["error_type_raw"], "redux_correct_answer_field": str(lab["correct_answer_raw"]).strip(),
           "outside_virology": row["subject"] != "virology"}
    EXAMPLE_OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out
