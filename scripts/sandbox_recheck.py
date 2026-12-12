"""Rerun the Study 3 sandbox stage and compare it with the committed results. Needs Docker. No model calls.

    python3 scripts/sandbox_recheck.py --work /tmp/sandbox_recheck

data/ is frozen, so the new runs go to --work (resumable) and nothing in data/ changes. Writes
results/itemtriage/sandbox_recheck.json: every changed verdict by task, the attack submissions of the grader checks,
and the H7 to H10 differences scored from the new runs next to the published ones.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from itemtriage import code_data, code_eval, code_exec, codegen, paths  # noqa: E402

OUT = paths.RESULTS / "sandbox_recheck.json"
FILES = {"SAMPLES": "samples.jsonl", "CHECKS": "checks.jsonl", "MUTATION": "mutation.jsonl"}
ADDRESS = re.compile(r"0x[0-9a-f]+")


def by_key(rows: list[dict]) -> dict:
    return {(r["task_id"], r.get("model"), r.get("sample")): r for r in rows}


def compare_samples(old: dict, new: dict) -> dict:
    status, passes, outputs, units = {}, set(), set(), 0
    for k, n in new.items():
        o = old[k]
        for a, b in zip(o["units"], n["units"], strict=True):
            units += 1
            if a != b:
                name = f"{a} to {b}"
                status.setdefault(k[0], {}).setdefault(name, 0)
                status[k[0]][name] += 1
            if (a == "pass") != (b == "pass"):
                passes.add(k[0])
        if ADDRESS.sub("", json.dumps(o["outputs"])) != ADDRESS.sub("", json.dumps(n["outputs"])):
            outputs.add(k[0])
    return {"samples": len(new), "unit_verdicts": units, "status_changed_by_task": status,
            "tasks_where_pass_changed": sorted(passes), "tasks_where_captured_output_changed": sorted(outputs)}


def compare_checks(old: dict, new: dict) -> dict:
    fields = ("reference_units", "reference_passes", "flaky", "expected_canon")
    changed = sorted({k[0] for k, n in new.items() for f in fields if old[k][f] != n[f]} |
                     {k[0] for k, n in new.items() for a, v in old[k]["null_passes"].items() if n["null_passes"][a] != v})
    return {"tasks": len(new), "tasks_changed": changed,
            "attack_submissions": {a: {"run": len(new), "passed": sorted(k[0] for k, n in new.items() if n["null_passes"][a])}
                                   for a in code_exec.ATTACKS}}


def hypotheses(r: dict) -> dict:
    """The paired precision differences that PREREG_3's rules read."""
    d = {f"{h} ({p}, {ls})": r["results"][p][ls]["paired_precision_diff"]["consensus-solve_rate"]
         for h, p, ls in (("H7", "local", "real"), ("H8", "local_api", "real"), ("H9", "local", "planted"), ("H9", "local_api", "planted"))}
    return d | {f"H10 ({ls})": r["confidentiality_cost"][ls]["paired_precision_diff"]["consensus_local_api-consensus_local"]
                for ls in code_eval.LABEL_SETS}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--workers", type=int, default=code_exec.WORKERS, help="too many make slow solutions hit the timeout")
    a = p.parse_args()
    work, code_exec.WORKERS = a.work, a.workers
    work.mkdir(parents=True, exist_ok=True)
    old = {k: by_key(code_exec.load(getattr(code_exec, k))) for k in FILES}
    frozen = code_eval.frozen()
    for k, name in FILES.items():
        setattr(code_exec, k, work / name)
    items = code_data.items3()
    code_exec.run_samples(items, pd.read_parquet(codegen.GENERATIONS))
    code_exec.run_checks(items)
    code_exec.run_mutation(items)
    new = {k: by_key(code_exec.load(getattr(code_exec, k))) for k in FILES}
    h_old = hypotheses(json.loads(code_eval.OUT.read_text()))
    h_new = hypotheses(json.loads(json.dumps(code_eval.score_split("test", frozen["panels"], frozen), default=float)))
    out = {"samples": compare_samples(old["SAMPLES"], new["SAMPLES"]), "checks": compare_checks(old["CHECKS"], new["CHECKS"]),
           "mutation": {"tasks": len(new["MUTATION"]),
                        "tasks_changed": sorted(k[0] for k, n in new["MUTATION"].items() if old["MUTATION"][k] != n)},
           "hypotheses": {k: {"published": h_old[k], "rechecked": h_new[k], "same": h_old[k] == h_new[k]} for k in h_old}}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
