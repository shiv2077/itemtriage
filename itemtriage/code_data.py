"""Study 3 code items: MBPP (sanitized) and HumanEval, with EvalPlus's MBPP+ and HumanEval+ as evidence. Label-free.

`build` downloads the four datasets at the revisions pinned in data/itemtriage/code/revisions.json and writes one
record per task to data/itemtriage/code/tasks.jsonl: the task text, the signature, the reference solution and the
test split into assertion units. Nothing here executes dataset code; parsing uses `ast` only.

Assertion units (docs/LABELS_CODE.md): each top-level `assert` is one unit. A loop, `with`, `if` or `try` block that
contains an assert is one unit. Every other top-level statement is setup and runs before each unit. A test that
does not parse is one unit for the whole task. A unit is flat when it is `assert f(args) == expected` with f the
task's function, and `expected` is then recomputable.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter, defaultdict

from . import paths

CODE = paths.DATA / "code"
REVISIONS = CODE / "revisions.json"
TASKS = CODE / "tasks.jsonl"
ITEMS3 = CODE / "items_study3.jsonl"   # tasks as shipped to Study 3's scorers, planted copies substituted
CENSUS = paths.RESULTS / "code_census.json"
MBPP, HUMANEVAL = "google-research-datasets/mbpp", "openai/openai_humaneval"
MBPP_PLUS, HUMANEVAL_PLUS = "evalplus/mbppplus", "evalplus/humanevalplus"
BLOCKS = (ast.For, ast.While, ast.With, ast.If, ast.Try)
EXAMPLES = 3


def _has_assert(n: ast.AST) -> bool:
    return any(isinstance(x, ast.Assert) for x in ast.walk(n))


def _tolerance(n: ast.AST) -> bool:
    s = ast.unparse(n)
    return "isclose" in s or ("abs(" in s and "<" in s)


def form(stmt: ast.stmt, fnames: set[str]) -> str:
    """flat, tolerance, other_assert, loop, block, helper (a def holding asserts), or setup."""
    if isinstance(stmt, ast.Assert):
        t = stmt.test
        if _tolerance(t):
            return "tolerance"
        if (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq) and isinstance(t.left, ast.Call)
                and isinstance(t.left.func, ast.Name) and t.left.func.id in fnames):
            return "flat"
        return "other_assert"
    if isinstance(stmt, (ast.For, ast.While)) and _has_assert(stmt):
        return "loop"
    if isinstance(stmt, BLOCKS) and _has_assert(stmt):
        return "block"
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _has_assert(stmt):
        return "helper"
    return "setup"


def split_units(stmts: list[ast.stmt], fnames: set[str]) -> tuple[list[str], list[dict]]:
    """(setup statements, units). Each unit: {code, form, call, expected} with call and expected for flat units."""
    setup, units = [], []
    for s in stmts:
        f = form(s, fnames)
        if f == "setup" or f == "helper":
            setup.append(ast.unparse(s))
            continue
        u = {"code": ast.unparse(s), "form": f, "call": None, "expected": None}
        if f == "flat":
            u["call"], u["expected"] = ast.unparse(s.test.left), ast.unparse(s.test.comparators[0])
        units.append(u)
    return setup, units


def _defs(code: str) -> list[str]:
    try:
        return [n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    except SyntaxError:
        return []


def mbpp_record(r: dict) -> dict:
    defs = _defs(r["code"])
    called = [n.func.id for t in r["test_list"] for n in ast.walk(ast.parse(t)) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Name) and n.func.id in defs]
    entry = called[0] if called else (defs[-1] if defs else None)
    sig = next((ln.strip() for ln in r["code"].splitlines() if re.match(rf"def\s+{entry}\s*\(", ln.strip())), None)
    stmts = [s for t in r["test_list"] for s in ast.parse(t).body]
    setup, units = split_units(stmts, {entry} if entry else set())
    setup = [*r["test_imports"], *setup]
    return {"task_id": f"mbpp/{r['task_id']}", "dataset": "mbpp", "source_id": r["task_id"], "text": r["prompt"].strip(),
            "signature": sig, "entry_point": entry, "reference": r["code"], "setup": setup, "units": units,
            "candidate_alias": None, "raw_tests": list(r["test_list"]), "test_imports": list(r["test_imports"])}


def humaneval_record(r: dict) -> dict:
    m = ast.parse(r["test"])
    module_setup = [ast.unparse(n) for n in m.body if not (isinstance(n, ast.FunctionDef) and n.name == "check")]
    chk = next(n for n in m.body if isinstance(n, ast.FunctionDef) and n.name == "check")
    setup, units = split_units(chk.body, {"candidate", r["entry_point"]})
    return {"task_id": r["task_id"].lower(), "dataset": "humaneval", "source_id": r["task_id"], "text": r["prompt"],
            "signature": None, "entry_point": r["entry_point"], "reference": r["prompt"] + r["canonical_solution"],
            "setup": [*module_setup, *setup], "units": units, "candidate_alias": "candidate", "raw_tests": [r["test"]],
            "test_imports": []}


def unit_job(task: dict, solution: str, unit: str) -> dict:
    """A sandbox job: one unit, with the test setup, against an untrusted solution. The test never reaches the
    solution's process, and the helpers that it uses come from the task's reference."""
    from . import sandbox

    return sandbox.job(solution, "\n".join([*task["setup"], unit, ""]), task["entry_point"], task["reference"],
                       task["candidate_alias"])


def unit_program(task: dict, solution: str, unit: str) -> str:
    """A whole program: the solution, the test setup, then one unit. For dataset code in the sandbox only: a solution
    in the same program as its test could lie about the result. Untrusted solutions use unit_job."""
    alias = f"{task['candidate_alias']} = {task['entry_point']}\n" if task["candidate_alias"] else ""
    return "\n".join([solution, "", alias + "\n".join(task["setup"]), unit, ""])


def load_hf(rid: str):
    from datasets import concatenate_datasets, load_dataset

    rev = json.loads(REVISIONS.read_text())[rid]
    ds = load_dataset(rid, "sanitized" if rid == MBPP else None, revision=rev)
    return concatenate_datasets([ds[k] for k in sorted(ds)])


def build() -> dict:
    out = [mbpp_record(r) for r in load_hf(MBPP)] + [humaneval_record(r) for r in load_hf(HUMANEVAL)]
    out.sort(key=lambda t: (t["dataset"], int(str(t["source_id"]).split("/")[-1])))
    CODE.mkdir(parents=True, exist_ok=True)
    TASKS.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in out))
    return {"tasks": len(out)}


def tasks() -> list[dict]:
    return [json.loads(x) for x in TASKS.read_text().splitlines() if x.strip()]


def items3() -> list[dict]:
    return [json.loads(x) for x in ITEMS3.read_text().splitlines() if x.strip()]


def census() -> dict:
    """Counts of each test form per dataset, three real examples each, and the share of tasks with more than one unit."""
    counts, ex = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    multi = Counter()
    n = Counter()
    for t in tasks():
        d = t["dataset"]
        n[d] += 1
        multi[d] += len(t["units"]) > 1
        for u in t["units"]:
            counts[d][u["form"]] += 1
            if len(ex[d][u["form"]]) < EXAMPLES:
                ex[d][u["form"]].append(f"{t['task_id']}: {u['code']}")
        for s in t["setup"]:
            f = "helper" if s.startswith("def ") and "assert" in s else "setup"
            counts[d][f] += 1
            if len(ex[d][f]) < EXAMPLES:
                ex[d][f].append(f"{t['task_id']}: {s}")
    out = {d: {"tasks": n[d], "forms": dict(sorted(counts[d].items())), "examples": {k: v for k, v in sorted(ex[d].items())},
               "tasks_with_more_than_one_unit": multi[d], "share_more_than_one_unit": multi[d] / n[d]} for d in sorted(n)}
    CENSUS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out
