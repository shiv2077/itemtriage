"""Study 3 evaluation under docs/PREREG_3.md. Labels join here only.

Refuses to run the test split unless docs/PREREG_3.md, the generations and the sandbox results match the sha256
values frozen in results/itemtriage/prereg3_freeze.json, written (and timestamped with OpenTimestamps) before any test number.
Bootstrap: 2,000 resamples, seed 42, shared across scorers so differences are paired. Budget metrics resolve any
remaining ties in expectation (itemtriage.rank), and each scorer's tie key already folds in a seeded hash.
Writes results/itemtriage/study3_dev.json (dev split, scorer checks only) and results/itemtriage/study3.json.
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from . import code_exec, code_scores, codegen, evaluate, paths
from . import labels as labels_mod

PREREG = paths.ROOT / "docs" / "PREREG_3.md"
FREEZE = paths.RESULTS / "prereg3_freeze.json"
OUT = paths.RESULTS / "study3.json"
DEV_OUT = paths.RESULTS / "study3_dev.json"
LABEL_SETS = ("real", "planted")
LOCAL = ("coder-1.5b", "coder-3b", "coder-7b")
API = ("qwen3-coder", "gpt-4o-mini")


def frozen() -> dict:
    f = json.loads(FREEZE.read_text())
    for path, k in ((PREREG, "prereg_sha256"), (codegen.GENERATIONS, "generations_sha256"),
                    (code_exec.SAMPLES, "exec_samples_sha256")):
        if hashlib.sha256(path.read_bytes()).hexdigest() != f[k]:
            raise SystemExit(f"{path.name} differs from the frozen preregistration; refusing the test evaluation")
    return f


def frame(split: str, models: list[str]) -> pd.DataFrame:
    df = code_scores.build(models)
    df = df[df["split"] == split].reset_index(drop=True)
    lab = labels_mod.load_code(caller="itemtriage.code_eval").set_index("task_id")
    df["real"] = df["task_id"].map(lab["positive"]).fillna(0).astype(int)
    df["planted"] = df["task_id"].map(lab["planted"]).fillna(0).astype(int)
    return df


def block(df, label: str, pairs: list[tuple[str, str]]) -> dict:
    other = "planted" if label == "real" else "real"
    t = df[df[other] == 0].reset_index(drop=True)      # each label set is scored without the other set's items
    y = t[label].to_numpy(float)
    S = {n: code_scores.keys(t, n) for n in code_scores.NAMES}
    r = evaluate.evaluate_scorers(y, S, evaluate.boot_indices(len(t)), pairs)
    r["excluded_other_label_items"] = int(len(df) - len(t))
    return r


def run(split: str = "test", panels: dict | None = None) -> dict:
    f = frozen() if split == "test" else None
    out = score_split(split, panels or (f["panels"] if f else {"local": list(LOCAL), "local_api": [*LOCAL, *API]}), f)
    path = OUT if split == "test" else DEV_OUT
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out


def score_split(split: str, panels: dict, f: dict | None) -> dict:
    out = {"split": split, "panels": panels, "label": "Study 3, preregistered in docs/PREREG_3.md" if f else
           "Dev split: scorer checks only, not a result", "prereg": f, "results": {}}
    for pname, models in panels.items():
        df = frame(split, models)
        pairs = [("consensus", "solve_rate"), ("output_agree", "solve_rate"), ("grader_flags", "solve_rate"),
                 ("mutation", "solve_rate"), ("consensus", "length"), ("consensus", "random")]
        out["results"][pname] = {"describe": code_scores.describe(df),
                                 **{ls: block(df, ls, pairs) for ls in LABEL_SETS}}
    if len(panels) == 2:
        a, b = (frame(split, m) for m in panels.values())
        for ls in LABEL_SETS:
            other = "planted" if ls == "real" else "real"
            ka, kb = a[a[other] == 0].reset_index(drop=True), b[b[other] == 0].reset_index(drop=True)
            y = ka[ls].to_numpy(float)
            S = {"consensus_local": code_scores.keys(ka, "consensus"), "consensus_local_api": code_scores.keys(kb, "consensus")}
            out.setdefault("confidentiality_cost", {})[ls] = evaluate.evaluate_scorers(
                y, S, evaluate.boot_indices(len(y)), [("consensus_local_api", "consensus_local")])
    return out

