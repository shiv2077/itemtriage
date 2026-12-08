"""Exploratory, post-unblinding: subject structure of the Study 1 local panel on the test fold.

Three questions, no model calls. (1) Within-subject average precision, with the Study 2 metric. (2) Leave one
subject out: how much does global precision at 10% move when one subject is removed. (3) Batch alarm: does a
subject's mean score track its error rate. Scores are combined with their Study 1 tie keys by
evaluate.composite, so ties follow the declared keys. Labels join here only. Writes
results/itemtriage/subjects.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import evaluate, paths, scorers, study2

OUT = paths.RESULTS / "subjects.json"
NAMES = ("conf_w", "conf", "disagree", "length")
LOSO = ("conf_w", "length")
ALARM = ("conf_w", "length")
LABEL = "Exploratory, post-unblinding. The test fold was unblinded on 2 October 2026. No decision rule."
TOP_MOVERS = 3


def test_frame() -> pd.DataFrame:
    f = evaluate.frame(caller="itemtriage.subjects")
    return f[(f["fold"] == "test") & f["flaw_primary"].notna()].sort_values("item_id").reset_index(drop=True)


def keyed(t: pd.DataFrame, name: str) -> np.ndarray:
    """One score that orders by (score, Study 1 tie key)."""
    return evaluate.composite(t[name].to_numpy(float), t[scorers.TIE_KEY[name]].to_numpy(float))


def within_subject(t: pd.DataFrame) -> dict:
    c = study2.Ctx(t["flaw_primary"].to_numpy(float), None, t["subject"].to_numpy())
    out = {"subjects_with_a_positive": len(c.subjects), "scorers": {}}
    for s in NAMES:
        m = study2.metrics(keyed(t, s), c)
        out["scorers"][s] = {k: study2.ci(v[0], v[1:]) for k, v in m.items()
                             if k in ("within_subject_ap", "ap", f"precision_{study2.PRIMARY}")}
    return out


def precision_ci(t: pd.DataFrame, name: str) -> dict:
    c = study2.Ctx(t["flaw_primary"].to_numpy(float))
    m = study2.metrics(keyed(t, name), c)[f"precision_{study2.PRIMARY}"]
    return study2.ci(m[0], m[1:])


def leave_one_out(t: pd.DataFrame) -> dict:
    full = {s: precision_ci(t, s) for s in LOSO}
    rows = []
    for subj in sorted(t["subject"].unique()):
        rest = t[t["subject"] != subj].reset_index(drop=True)
        r = {"subject": subj, "items_removed": int((t["subject"] == subj).sum()),
             "positives_removed": int(t.loc[t["subject"] == subj, "flaw_primary"].sum())}
        for s in LOSO:
            p = precision_ci(rest, s)
            r[s] = {**p, "change": p["est"] - full[s]["est"]}
        rows.append(r)
    movers = {s: [r["subject"] for r in sorted(rows, key=lambda r: (-abs(r[s]["change"]), r["subject"]))[:TOP_MOVERS]]
              for s in LOSO}
    return {"full": full, "rows": rows, "largest_change": movers}


def batch_alarm(t: pd.DataFrame) -> dict:
    g = t.groupby("subject").agg(err=("flaw_primary", "mean"), n=("flaw_primary", "size"),
                                 **{s: (s, "mean") for s in ALARM}).sort_index()
    rng = np.random.RandomState(evaluate.SEED)
    idx = [rng.randint(0, len(g), len(g)) for _ in range(evaluate.N_BOOT)]
    out = {"subjects": len(g), "unit": "subject; interval from resampling subjects"}
    for s in ALARM:
        order = g[s].rank(ascending=False, method="min")
        rho = float(spearmanr(g[s], g["err"]).statistic)
        reps = [spearmanr(g[s].to_numpy()[i], g["err"].to_numpy()[i]).statistic for i in idx]
        out[s] = {"virology_rank": int(order["virology"]), "spearman": study2.ci(rho, np.asarray(reps, float)),
                  "top5": [{"subject": k, "mean": float(g.loc[k, s]), "error_rate": float(g.loc[k, "err"])}
                           for k in order.sort_values(kind="stable").index[:5]]}
    return out


def run() -> dict:
    t = test_frame()
    out = {"label": LABEL, "panel": scorers.panel_models(), "items": len(t), "positives": int(t["flaw_primary"].sum()),
           "budget": evaluate.PRIMARY_BUDGET, "tie_keys": {s: scorers.TIE_KEY[s] for s in NAMES},
           "within_subject": within_subject(t), "leave_one_subject_out": leave_one_out(t), "batch_alarm": batch_alarm(t)}
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out
