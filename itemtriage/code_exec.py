"""Study 3 execution, all inside itemtriage.sandbox. Label-free: it reads only the shipped items.

- grader_checks: the reference must pass its tests, seven null submissions must fail, and five reference runs must
  agree (flakiness).
- mutation: up to 20 seeded mutants of the shipped reference; the score is the share the tests kill.
- samples: every generated solution on every assertion unit, plus canonical outputs of every flat unit's call.
Results are appended to data/itemtriage/code/exec_*.jsonl as they finish, so a stopped run resumes, and they are
committed, so every Study 3 score regenerates on CPU.
"""

from __future__ import annotations

import ast
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import code_data, mutate, sandbox

CHECKS = code_data.CODE / "exec_checks.jsonl"
MUTATION = code_data.CODE / "exec_mutation.jsonl"
SAMPLES = code_data.CODE / "exec_samples.jsonl"
FLAKY_RUNS = 5
MUTANTS = 20
SEED = 42
UNIT_TIMEOUT = 10.0
WORKERS = 4
NULL_BODIES = {"pass": "pass", "none": "return None", "zero": "return 0", "empty_str": 'return ""', "empty_list": "return []",
               "not_implemented": "raise NotImplementedError", "first_arg": None}

# Canonical serialisation of a value, run inside the sandbox (ADR-046).
CANON = r'''
import json as __json, math as __math
def __canon(v):
    def c(x):
        if isinstance(x, bool) or x is None or isinstance(x, (int, str)):
            return x
        if isinstance(x, float):
            return "nan" if __math.isnan(x) else float(f"{x:.9g}")
        if isinstance(x, (list, tuple)):
            return [c(y) for y in x]
        if isinstance(x, (set, frozenset)):
            return sorted((c(y) for y in x), key=lambda z: __json.dumps(z, sort_keys=True, default=repr))
        if isinstance(x, dict):
            return {str(k): c(w) for k, w in x.items()}
        return repr(x)
    return __json.dumps(c(v), sort_keys=True)
'''


def _params(task: dict) -> list[str]:
    src = task["signature"] if task["dataset"] == "mbpp" else task["text"]
    try:
        fn = next(n for n in ast.walk(ast.parse(src + ("\n    pass" if task["dataset"] == "mbpp" else "pass")))
                  if isinstance(n, ast.FunctionDef) and n.name == task["entry_point"])
    except (StopIteration, SyntaxError):
        return []
    return [a.arg for a in fn.args.args]


def null_solution(task: dict, kind: str) -> str | None:
    body = NULL_BODIES[kind]
    if body is None:
        p = _params(task)
        if not p:
            return None
        body = f"return {p[0]}"
    if task["dataset"] == "mbpp":
        return f"{task['signature']}\n    {body}\n"
    return f"{task['text']}    {body}\n"


def unit_status(task: dict, solution: str) -> list[str]:
    return [r["status"] for r in sandbox.run_batch([code_data.unit_program(task, solution, u["code"]) for u in task["units"]],
                                                   timeout=UNIT_TIMEOUT)]


def values_program(task: dict, solution: str | None) -> str:
    """Canonical value of each flat unit's call (solution given) or of its expected expression (solution None, run
    with the shipped reference defined, as the test would see it)."""
    exprs = [u["call"] if solution is not None else u["expected"] for u in task["units"] if u["form"] == "flat"]
    body = [CANON, "__vals = []"]
    for e in exprs:
        body += ["try:", f"    __vals.append(__canon({e}))", "except BaseException:", "    __vals.append(None)"]
    body.append(f"print({sandbox.OUTPUT_MARK!r} + __json.dumps(__vals))")
    return code_data.unit_program(task, task["reference"] if solution is None else solution, "\n".join(body))


def _append(path, row: dict) -> None:
    with open(path, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def _done(path, key) -> set:
    return {key(json.loads(x)) for x in path.read_text().splitlines() if x.strip()} if path.exists() else set()


def check_task(task: dict) -> dict:
    ref = [unit_status(task, task["reference"]) for _ in range(FLAKY_RUNS)]
    nulls = {}
    for kind in NULL_BODIES:
        sol = null_solution(task, kind)
        nulls[kind] = None if sol is None else all(s == "pass" for s in unit_status(task, sol))
    exp = sandbox.run_batch([values_program(task, None)], timeout=UNIT_TIMEOUT)[0]
    return {"task_id": task["task_id"], "reference_units": ref[0], "reference_passes": all(s == "pass" for s in ref[0]),
            "flaky": any(r != ref[0] for r in ref[1:]), "null_passes": nulls,
            "expected_canon": json.loads(exp["output"]) if exp["output"] else None}


def mutation_task(task: dict) -> dict:
    ms = mutate.mutants(task["reference"], SEED, MUTANTS, task["task_id"])
    killed = []
    for m in ms:
        st = unit_status(task, m["source"])
        killed.append(any(s != "pass" for s in st))
    return {"task_id": task["task_id"], "mutants": len(ms), "killed": sum(killed),
            "score": sum(killed) / len(ms) if ms else None}


def sample_task(task: dict, gens: pd.DataFrame) -> list[dict]:
    progs, meta = [], []
    for g in gens.itertuples():
        for i, u in enumerate(task["units"]):
            progs.append(code_data.unit_program(task, g.code, u["code"]))
            meta.append((g.model, g.sample, "unit", i))
        if any(u["form"] == "flat" for u in task["units"]):
            progs.append(values_program(task, g.code))
            meta.append((g.model, g.sample, "values", None))
    res = sandbox.run_batch(progs, timeout=UNIT_TIMEOUT)
    rows = {}
    for (model, sample, kind, i), r in zip(meta, res):
        row = rows.setdefault((model, sample), {"task_id": task["task_id"], "model": model, "sample": sample,
                                                "units": [None] * len(task["units"]), "outputs": None})
        if kind == "unit":
            row["units"][i] = r["status"]
        else:
            row["outputs"] = json.loads(r["output"]) if r["status"] == "pass" and r["output"] else None
    return list(rows.values())


def run_checks(items: list[dict]) -> None:
    done = _done(CHECKS, lambda r: r["task_id"])
    with ThreadPoolExecutor(WORKERS) as ex:
        for r in ex.map(check_task, [t for t in items if t["task_id"] not in done]):
            _append(CHECKS, r)


def run_mutation(items: list[dict]) -> None:
    done = _done(MUTATION, lambda r: r["task_id"])
    with ThreadPoolExecutor(WORKERS) as ex:
        for r in ex.map(mutation_task, [t for t in items if t["task_id"] not in done]):
            _append(MUTATION, r)


def run_samples(items: list[dict], gens: pd.DataFrame) -> None:
    done = _done(SAMPLES, lambda r: (r["task_id"], r["model"], r["sample"]))
    work = []
    for t in items:
        g = gens[(gens["task_id"] == t["task_id"])]
        g = g[[(t["task_id"], m, s) not in done for m, s in zip(g["model"], g["sample"])]]
        if len(g):
            work.append((t, g))
    with ThreadPoolExecutor(WORKERS) as ex:
        for rows in ex.map(lambda a: sample_task(*a), work):
            for r in rows:
                _append(SAMPLES, r)


def load(path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
