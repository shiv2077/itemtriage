"""Planted wrong keys for Study 3 (ADR-045). All code runs in itemtriage.sandbox.

For an eligible task, a seeded mutant of the reference replaces it, and every flat unit whose value the mutant
changes gets the mutant's value as its expected value. A plant is kept only if at least one value changed and the
mutant passes every rewritten unit. Writes data/itemtriage/code/planted.jsonl and marks the planted tasks in the
code label store.
"""

from __future__ import annotations

import ast
import hashlib
import json

import pandas as pd

from . import code_data, code_labels, mutate, sandbox

PLANTED = code_data.CODE / "planted.jsonl"   # a label file: says which tasks are planted
PER_SPLIT = 30
MUTANTS_PER_TASK = 20
SEED = 42
UNIT_TIMEOUT = 10.0


def values_program(task: dict, solution: str) -> str:
    """Prints the repr of each flat unit's call, or null when the call raises."""
    calls = [u["call"] for u in task["units"] if u["form"] == "flat"]
    body = ["__vals = []"]
    for c in calls:
        body += ["try:", f"    __vals.append(repr({c}))", "except BaseException:", "    __vals.append(None)"]
    body.append(f"import json as __j\nprint({sandbox.OUTPUT_MARK!r} + __j.dumps(__vals))")
    return code_data.unit_program(task, solution, "\n".join(body))


def literal(s: str | None) -> bool:
    if s is None:
        return False
    try:
        ast.literal_eval(s)
        return True
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return False


def try_plant(task: dict) -> dict | None:
    ref = sandbox.run_batch([values_program(task, task["reference"])], timeout=UNIT_TIMEOUT)[0]
    if ref["status"] != "pass" or ref["output"] is None:
        return None
    ref_vals = json.loads(ref["output"])
    flat = [i for i, u in enumerate(task["units"]) if u["form"] == "flat"]
    ms = mutate.mutants(task["reference"], SEED, MUTANTS_PER_TASK, task["task_id"])
    if not ms:
        return None
    runs = sandbox.run_batch([values_program(task, m["source"]) for m in ms], timeout=UNIT_TIMEOUT)
    for m, r in zip(ms, runs):
        if r["status"] != "pass" or r["output"] is None:
            continue
        vals = json.loads(r["output"])
        units = [dict(u) for u in task["units"]]
        changed = []
        for j, i in enumerate(flat):
            if vals[j] != ref_vals[j] and literal(vals[j]):
                units[i]["code"] = f"assert {units[i]['call']} == {vals[j]}"
                units[i]["expected"] = vals[j]
                changed.append(i)
        if not changed:
            continue
        planted = dict(task, reference=m["source"], units=units)
        check = sandbox.run_batch([code_data.unit_program(planted, m["source"], u["code"]) for u in units], timeout=UNIT_TIMEOUT)
        if all(c["status"] == "pass" for c in check):
            return {"task_id": task["task_id"], "mutant_index": m["index"], "mutant_kind": m["kind"],
                    "reference": m["source"], "units": units, "changed_units": changed}
    return None


def order(ids: list[str]) -> list[str]:
    return sorted(ids, key=lambda t: hashlib.sha256(f"{SEED}|{t}".encode()).hexdigest())


def run(split_of: dict[str, str], real_positive: set[str]) -> dict:
    """split_of: task_id -> dev or test. Resumes from planted.jsonl."""
    tasks = {t["task_id"]: t for t in code_data.tasks()}
    have = [json.loads(x) for x in PLANTED.read_text().splitlines() if x.strip()] if PLANTED.exists() else []
    tried = {r["task_id"] for r in have}
    out = {}
    for split in ("dev", "test"):
        kept = [r for r in have if r["split"] == split and r["planted"]]
        elig = [t for t in order([k for k, s in split_of.items() if s == split]) if t not in real_positive
                and any(u["form"] == "flat" for u in tasks[t]["units"])]
        for tid in elig:
            if len(kept) >= PER_SPLIT:
                break
            if tid in tried:
                continue
            p = try_plant(tasks[tid])
            row = {"task_id": tid, "split": split, "planted": p is not None, **(p or {})}
            with open(PLANTED, "a") as fh:
                fh.write(json.dumps(row, sort_keys=True) + "\n")
            if p:
                kept.append(row)
        out[split] = {"planted": len(kept), "eligible": len(elig)}
    lab = pd.read_parquet(code_labels.LABELS)
    planted = {json.loads(x)["task_id"] for x in PLANTED.read_text().splitlines() if x.strip() and json.loads(x)["planted"]}
    lab["planted"] = lab["task_id"].isin(planted).astype(int)
    lab.to_parquet(code_labels.LABELS, index=False)
    write_items(split_of)
    return out


def write_items(split_of: dict[str, str]) -> None:
    """data/itemtriage/code/items_study3.jsonl: every task in the two splits as shipped to the scorers, with each
    planted copy in place of its original reference and tests, and no field that says which."""
    rows = {json.loads(x)["task_id"]: json.loads(x) for x in PLANTED.read_text().splitlines() if x.strip()}
    out = []
    for t in code_data.tasks():
        if t["task_id"] not in split_of:
            continue
        p = rows.get(t["task_id"])
        if p and p["planted"]:
            t = dict(t, reference=p["reference"], units=p["units"])
        out.append(dict(t, split=split_of[t["task_id"]]))
    code_data.ITEMS3.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in out))
