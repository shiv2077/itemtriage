"""Real labels for Study 3 from what EvalPlus changed. Writes data/itemtriage/code/labels.parquet and the evidence.

Three kinds of positive, each with its evidence (docs/LABELS_CODE.md):
- removed: an MBPP sanitized task that MBPP+ dropped as ill-formed.
- wrong_reference: EvalPlus's reference differs from the original (by AST) and the original reference fails
  EvalPlus's test (status fail or error, never timeout).
- wrong_test: EvalPlus's reference fails or errors on at least one original assertion unit.
All execution happens in itemtriage.sandbox. This module writes labels; only itemtriage.labels reads them.
"""

from __future__ import annotations

import ast
import json

import pandas as pd

from . import code_data, paths, sandbox

LABELS = code_data.CODE / "labels.parquet"
EVIDENCE = code_data.CODE / "evalplus_evidence.jsonl"
EVALPLUS_TIMEOUT = 60.0
UNIT_TIMEOUT = 10.0


def _ast_same(a: str, b: str) -> bool:
    try:
        return ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))
    except SyntaxError:
        return a.strip() == b.strip()


def plus_tasks() -> dict[str, dict]:
    """EvalPlus records keyed by our task_id."""
    out = {}
    for r in code_data.load_hf(code_data.MBPP_PLUS):
        out[f"mbpp/{int(str(r['task_id']).split('/')[-1])}"] = {"reference": r["code"], "test": r["test"],
                                                                  "entry_point": None, "kind": "mbpp"}
    for r in code_data.load_hf(code_data.HUMANEVAL_PLUS):
        out[r["task_id"].lower()] = {"reference": r["prompt"] + r["canonical_solution"], "test": r["test"],
                                     "entry_point": r["entry_point"], "kind": "humaneval"}
    return out


def evalplus_program(task: dict, plus: dict, solution: str) -> str:
    """EvalPlus's own test run against `solution`. MBPP+ tests call the entry point by name; HumanEval+ use check()."""
    if plus["kind"] == "humaneval":
        return f"{solution}\n\n{plus['test']}\n\ncheck({plus['entry_point']})\n"
    return f"{solution}\n\n{plus['test']}\n"


def evidence() -> list[dict]:
    """Run the comparisons for every task, in the sandbox, appending one evidence row per task. Resumes."""
    done = set()
    if EVIDENCE.exists():
        done = {json.loads(x)["task_id"] for x in EVIDENCE.read_text().splitlines() if x.strip()}
    plus = plus_tasks()
    for t in code_data.tasks():
        if t["task_id"] in done:
            continue
        p = plus.get(t["task_id"])
        row = {"task_id": t["task_id"], "in_evalplus": p is not None}
        if p is not None:
            row["reference_changed"] = not _ast_same(t["reference"], p["reference"])
            orig_on_plus = sandbox.run_batch([evalplus_program(t, p, t["reference"])], timeout=EVALPLUS_TIMEOUT)[0]
            row["original_reference_on_evalplus_test"] = orig_on_plus["status"]
            units = sandbox.run_batch([code_data.unit_program(t, p["reference"], u["code"]) for u in t["units"]],
                                      timeout=UNIT_TIMEOUT)
            row["evalplus_reference_on_original_units"] = [u["status"] for u in units]
        with open(EVIDENCE, "a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return [json.loads(x) for x in EVIDENCE.read_text().splitlines() if x.strip()]


def label_rows(ev: list[dict]) -> pd.DataFrame:
    rows = []
    for e in sorted(ev, key=lambda e: e["task_id"]):
        removed = e["task_id"].startswith("mbpp/") and not e["in_evalplus"]
        wrong_ref = bool(e.get("reference_changed")) and e.get("original_reference_on_evalplus_test") in ("fail", "error")
        bad_units = [i for i, s in enumerate(e.get("evalplus_reference_on_original_units", [])) if s in ("fail", "error")]
        kinds = [k for k, v in (("removed", removed), ("wrong_reference", wrong_ref), ("wrong_test", bool(bad_units))) if v]
        rows.append({"task_id": e["task_id"], "positive": int(bool(kinds)), "kinds": ",".join(kinds),
                     "bad_units": json.dumps(bad_units), "source": "evalplus"})
    return pd.DataFrame(rows)


def run() -> dict:
    df = label_rows(evidence())
    df.to_parquet(LABELS, index=False)
    return {"tasks": len(df), "positives": int(df["positive"].sum()),
            "by_kind": df["kinds"].str.split(",").explode().replace("", None).dropna().value_counts().to_dict(),
            "by_dataset": df.assign(d=df["task_id"].str.split("/").str[0]).groupby("d")["positive"].sum().to_dict(),
            "path": str(LABELS.relative_to(paths.ROOT))}


DOC = paths.ROOT / "docs" / "LABELS_CODE.md"
FORMS = ("flat", "tolerance", "other_assert", "loop", "block", "helper", "setup")
KIND_TEXT = {"removed": "MBPP+ dropped the task", "wrong_reference": "the original reference fails EvalPlus's test, "
             "and EvalPlus changed the reference", "wrong_test": "EvalPlus's reference fails an original unit"}


def doc() -> str:
    """docs/LABELS_CODE.md from committed files: the test-form census, the unit rule, and every positive with its
    evidence. Run by `itemtriage.cli code-docs`."""
    c = json.loads(code_data.CENSUS.read_text())
    revs = json.loads(code_data.REVISIONS.read_text())
    L = ["# Study 3 code labels", "",
         "Generated by `python3 -m itemtriage.cli code-docs` from `results/itemtriage/code_census.json`, "
         "`data/itemtriage/code/evalplus_evidence.jsonl` and `data/itemtriage/code/labels.parquet`.", "",
         "## Sources", "", "| dataset | revision |", "|---|---|"]
    L += [f"| `{k}` | `{v}` |" for k, v in sorted(revs.items())]
    L += ["", "## Test forms", "",
          "Counted with `ast` over MBPP's `test_list` statements and the body of HumanEval's `check(candidate)`. "
          "`flat` is `assert f(args) == expected` with `f` the task's function; `tolerance` uses `math.isclose` or "
          "`abs(...) <`; `loop` and `block` are compound statements holding asserts; `setup` is any other statement.", "",
          "| dataset | tasks | " + " | ".join(FORMS) + " | tasks with more than one unit |", "|---|---:|" + "---:|" * (len(FORMS) + 1)]
    for d, v in c.items():
        L.append(f"| {d} | {v['tasks']} | " + " | ".join(str(v["forms"].get(f, 0)) for f in FORMS)
                 + f" | {v['tasks_with_more_than_one_unit']} ({100 * v['share_more_than_one_unit']:.1f}%) |")
    L += ["", "Three real examples of each form:", ""]
    for d, v in c.items():
        for f, ex in v["examples"].items():
            L.append(f"**{d}, {f}**")
            L += ["", "```python", *[e.replace("\n", "\n    ") for e in ex], "```", ""]
    L += ["## Assertion units", "",
          "Each top-level `assert` is one unit. A loop, `with`, `if` or `try` block that contains an assert is one unit. "
          "Every other top-level statement is setup and runs before each unit. A test that does not parse would be one "
          "unit for the whole task; none failed to parse. HumanEval/33's tests compare `candidate(x)` with "
          "`sort_third(x)`, the task's own entry point, so they pass for any solution that runs.", ""]
    if LABELS.exists() and EVIDENCE.exists():
        lab = pd.read_parquet(LABELS)
        ev = {json.loads(x)["task_id"]: json.loads(x) for x in EVIDENCE.read_text().splitlines() if x.strip()}
        pos = lab[lab["positive"] == 1]
        L += ["## Real positives", "",
              "A task is positive when EvalPlus's own data shows it was wrong. All execution ran in the sandbox "
              "(`itemtriage/sandbox.py`). Kinds: " + "; ".join(f"`{k}`: {v}" for k, v in KIND_TEXT.items()) + ".", "",
              "| dataset | tasks | positives | removed | wrong_reference | wrong_test |", "|---|---:|---:|---:|---:|---:|"]
        lab["dataset"] = lab["task_id"].str.split("/").str[0]
        for d, g in lab.groupby("dataset"):
            k = g["kinds"].str.split(",")
            L.append(f"| {d} | {len(g)} | {int(g['positive'].sum())} | " + " | ".join(
                str(int(k.apply(lambda x, kk=kk: kk in x).sum())) for kk in KIND_TEXT) + " |")
        L += ["", "| task | kinds | evidence |", "|---|---|---|"]
        for r in pos.itertuples():
            e = ev[r.task_id]
            if not e["in_evalplus"]:
                why = "absent from MBPP+"
            else:
                bad = json.loads(r.bad_units)
                why = (f"original reference on EvalPlus test: {e['original_reference_on_evalplus_test']}; reference changed: "
                       f"{e['reference_changed']}; EvalPlus reference fails original units {bad}" if bad else
                       f"original reference on EvalPlus test: {e['original_reference_on_evalplus_test']}; reference changed: "
                       f"{e['reference_changed']}")
            L.append(f"| {r.task_id} | {r.kinds} | {why} |")
        if "planted" in lab:
            L += ["", "## Planted errors", "", f"{int(lab['planted'].sum())} tasks carry a planted wrong key (ADR-045). "
                  "Which ones is a label, stored in `data/itemtriage/code/labels.parquet` and `planted.jsonl`, and read "
                  "only through `itemtriage.labels.load_code`.", ""]
    text = "\n".join(L).rstrip() + "\n"
    DOC.write_text(text)
    return text
