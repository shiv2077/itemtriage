"""Study 3 scorers. Label-free: they read only the shipped items and the sandbox results. Higher is riskier.

- solve_rate (baseline): 1 minus the share of samples that pass every unit, so unsolved tasks come first.
- consensus (primary): per unit, among samples that pass at least half of the task's other units (at least 2 of
  them), the share that fail the unit. Task score is the maximum over units. One-unit tasks use 1 - solve rate.
- output_agree: per flat unit, the samples' most common canonical output, when it differs from the expected value,
  scores the share of samples giving it. Task score is the maximum.
- grader_flags: 1 if the reference fails its tests, a null submission passes, or the reference is flaky.
- mutation: 1 minus the share of reference mutants the tests kill. NaN when the reference has no mutation site.
  `keys` ranks those tasks last, at 0, as PREREG_3 fixed.
- length (prompt characters) and random: controls.
Each scorer has a declared tie key (TIE), and a seeded hash orders anything still tied, never row order.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from . import code_data, code_exec, codegen

SEED = 42
NAMES = ("consensus", "solve_rate", "output_agree", "grader_flags", "mutation", "length", "random")
TIE = {"consensus": "solve_rate", "solve_rate": "hash", "output_agree": "consensus", "grader_flags": "consensus",
       "mutation": "consensus", "length": "hash", "random": "hash"}


def seeded_hash(task_id: str, tag: str = "tie") -> float:
    return int(hashlib.sha256(f"{SEED}|{tag}|{task_id}".encode()).hexdigest()[:12], 16) / 16 ** 12


def passes(units: list[str]) -> np.ndarray:
    return np.array([s == "pass" for s in units], bool)


def consensus(M: np.ndarray) -> tuple[float, bool]:
    """M: samples x units pass matrix. Returns (score, single_unit_fallback)."""
    n_s, n_u = M.shape
    if n_u == 1:
        return 1.0 - float(M.all(axis=1).mean()) if n_s else 0.0, True
    best = 0.0
    for u in range(n_u):
        other = np.delete(M, u, axis=1)
        ok = other.mean(axis=1) >= 0.5
        if ok.sum() >= 2:
            best = max(best, float((~M[ok, u]).mean()))
    return best, False


def output_agree(outs: list[list | None], expected: list | None) -> float:
    """outs: per sample, the canonical outputs of the flat calls (None for a failed run, or None per call)."""
    if not expected:
        return 0.0
    best = 0.0
    for j, exp in enumerate(expected):
        vals = [o[j] for o in outs if o is not None and o[j] is not None]
        if not vals or exp is None:
            continue
        c = Counter(vals)
        top = max(c.values())
        mode = min(v for v, k in c.items() if k == top)
        if mode != exp:
            best = max(best, top / len(vals))
    return best


def build(models: list[str], items: list[dict] | None = None) -> pd.DataFrame:
    """One row per shipped item with every scorer for the panel `models`."""
    items = items or code_data.items3()
    samples = pd.DataFrame(code_exec.load(code_exec.SAMPLES))
    samples = samples[samples["model"].isin(models)]
    checks = {r["task_id"]: r for r in code_exec.load(code_exec.CHECKS)}
    mut = {r["task_id"]: r for r in code_exec.load(code_exec.MUTATION)}
    rows = []
    for t in items:
        s = samples[samples["task_id"] == t["task_id"]]
        M = np.vstack([passes(u) for u in s["units"]]) if len(s) else np.zeros((0, len(t["units"])), bool)
        sr = float(M.all(axis=1).mean()) if len(M) else 0.0
        cons, single = consensus(M)
        ch = checks.get(t["task_id"], {})
        flags = int((not ch.get("reference_passes", True)) or bool(ch.get("flaky")) or
                    any(v for v in (ch.get("null_passes") or {}).values()))
        ms = (mut.get(t["task_id"]) or {}).get("score")
        rows.append({"task_id": t["task_id"], "split": t["split"], "dataset": t["dataset"], "samples": len(s),
                     "solve_rate": 1.0 - sr, "consensus": cons, "single_unit": single,
                     "output_agree": output_agree(list(s["outputs"]), ch.get("expected_canon")),
                     "grader_flags": flags, "mutation": np.nan if ms is None else 1.0 - ms, "mutation_defined": ms is not None,
                     "length": float(len(codegen.prompt(t))), "random": seeded_hash(t["task_id"], "random"),
                     "hash": seeded_hash(t["task_id"])})
    return pd.DataFrame(rows)


def keys(df: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(score, tie key) with the seeded hash folded into the tie key, so no exact ties remain."""
    tie = TIE[name]
    s1 = df[name].to_numpy(float)
    if name == "mutation":
        s1 = np.where(df["mutation_defined"], s1, 0.0)  # no mutant to kill is no evidence of a weak test: rank last
    if np.isnan(s1).any():
        raise ValueError(f"{name} is undefined for {int(np.isnan(s1).sum())} tasks")
    h = df["hash"].to_numpy(float)
    if tie == "hash":
        return s1, h
    order = np.lexsort((h, df[tie].to_numpy(float)))     # by the tie scorer, then the hash
    s2 = np.empty(len(df))
    s2[order] = np.arange(len(df), dtype=float)
    return s1, s2


def describe(df: pd.DataFrame) -> dict:
    return {"items": len(df), "single_unit_tasks": int(df["single_unit"].sum()),
            "mutation_undefined": int((~df["mutation_defined"]).sum()),
            "grader_flagged": int(df["grader_flags"].sum()), "samples_per_item": json.loads(df["samples"].describe().to_json())}
