"""Back-of-envelope numbers for docs/SYSTEM_DESIGN.md, from committed results only.

Reads results/itemtriage/{evaluation,api_point,explore}.json and the reviewer-minutes assumption in
itemtriage/evaluate.py. Writes results/system_design_numbers.json and the block between the numbers markers
in docs/SYSTEM_DESIGN.md.
Every assumption is a named field labelled "assumption". No timestamps, so a rerun is byte-identical.
Run: python3 scripts/system_design_numbers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from itemtriage.evaluate import REVIEW_MINUTES_ASSUMED  # noqa: E402

RES = ROOT / "results" / "itemtriage"
OUT_JSON = ROOT / "results" / "system_design_numbers.json"
DOC = ROOT / "docs" / "SYSTEM_DESIGN.md"
START, END = "<!-- numbers:start -->", "<!-- numbers:end -->"

BATCH_ITEMS = 10_000          # assumption: one delivery batch
BUDGET = 0.10                 # the preregistered primary budget
SENSITIVITY_MINUTES = (5.0, 10.0)
OVERNIGHT_HOURS = 8           # assumption: the window for "scored overnight"


def scale(d: dict, f: float) -> dict:
    return {"est": d["est"] * f, "lo": d["lo"] * f, "hi": d["hi"] * f}


def invert(d: dict) -> dict:
    """1/x of a positive interval: the bounds swap."""
    return {"est": 1 / d["est"], "lo": 1 / d["hi"], "hi": 1 / d["lo"]}


def build() -> dict:
    full = json.loads((RES / "evaluation.json").read_text())
    ev = full["classes"]["primary"]
    cluster = full["subject_cluster"]["scorers"]["conf_w"]["precision_0.1"]
    api = json.loads((RES / "api_point.json").read_text())
    cc = json.loads((RES / "explore.json").read_text())["confidentiality_cost"]
    reviewed = BATCH_ITEMS * BUDGET
    base = ev["base_rate"]
    panels = {
        "random review": {"precision": base, "items_per_error": invert(base), "source": "evaluation.json base_rate",
                          "status": "Study 1 test fold"},
        "local panel, conf_w (confidential)": {"precision": ev["scorers"]["conf_w"]["precision_0.1"],
                                               "items_per_error": cc["local_conf_w"],
                                               "source": "evaluation.json conf_w, explore.json confidentiality_cost",
                                               "status": "Study 1, preregistered metric"},
        "API panel, conf": {"precision": api["panel2"]["result"]["scorers"]["conf"]["precision_0.1"],
                            "items_per_error": cc["api_conf"], "source": "api_point.json panel2, explore.json",
                            "status": "exploratory, post-unblinding"},
    }
    rows = {}
    for name, p in panels.items():
        rows[name] = {"status": p["status"], "source": p["source"], "precision_at_10": p["precision"],
                      "errors_found": scale(p["precision"], reviewed),
                      "expert_minutes_per_error": {str(m): scale(p["items_per_error"], m)
                                                   for m in (REVIEW_MINUTES_ASSUMED, *SENSITIVITY_MINUTES)}}
    # The same headline row with whole subjects resampled. 1/x of the precision bounds, so the percentiles carry over.
    rows["local panel, conf_w (confidential)"]["subject_cluster"] = {
        "status": "exploratory, post-unblinding", "precision_at_10": cluster,
        "expert_minutes_per_error": {str(m): scale(invert(cluster), m) for m in (REVIEW_MINUTES_ASSUMED, *SENSITIVITY_MINUTES)}}
    usd_1000 = api["cost"]["api_panel_mc_usd_per_1000_items"]
    return {
        "assumptions": {
            "batch_items": {"value": BATCH_ITEMS, "label": "assumption"},
            "budget": {"value": BUDGET, "label": "preregistered primary budget"},
            "reviewer_minutes_per_item": {"value": REVIEW_MINUTES_ASSUMED, "label": "assumption",
                                          "sensitivity": list(SENSITIVITY_MINUTES)},
            "transfer": {"label": "assumption",
                         "value": "the batch has the MMLU-Redux test base rate and each scorer keeps its test precision"},
        },
        "items_reviewed": reviewed,
        "expert_hours": {str(m): reviewed * m / 60 for m in (REVIEW_MINUTES_ASSUMED, *SENSITIVITY_MINUTES)},
        "model_cost_usd": {"API panel, conf": usd_1000 * BATCH_ITEMS / 1000,
                           "local panel, conf_w (confidential)": 0.0},
        "local_gpu_seconds": "not logged",
        "throughput": {"overnight_hours": {"value": OVERNIGHT_HOURS, "label": "assumption"},
                       "api_letter_calls": BATCH_ITEMS * len(api["panel2"]["models"]),
                       "calls_per_second": BATCH_ITEMS * len(api["panel2"]["models"]) / (OVERNIGHT_HOURS * 3600)},
        "panels": rows,
        "cost_of_confidentiality_minutes_per_error": {str(m): scale(cc["local_minus_api"], m)
                                                      for m in (REVIEW_MINUTES_ASSUMED, *SENSITIVITY_MINUTES)},
    }


def iv(d: dict, k: int = 1, pct: bool = False) -> str:
    f = 100 if pct else 1
    u = "%" if pct else ""
    return f"{f * d['est']:.{k}f}{u} [{f * d['lo']:.{k}f}, {f * d['hi']:.{k}f}]"


def markdown(n: dict) -> str:
    m = str(n["assumptions"]["reviewer_minutes_per_item"]["value"])
    t = n["throughput"]
    L = [START, "", "Generated by `scripts/system_design_numbers.py` from committed results. Do not edit by hand.", "",
         f"Batch of {n['assumptions']['batch_items']['value']:,} items (assumption), {100 * BUDGET:.0f}% review budget, "
         f"so {n['items_reviewed']:,.0f} items reviewed. Reviewer time is an assumption: {float(m):g} minutes per item, "
         f"or {n['expert_hours'][m]:.1f} expert-hours per batch. The rows assume the batch has the MMLU-Redux test "
         "base rate and that each scorer keeps its test precision. Brackets are 95% intervals.", "",
         f"| review order | status | precision at 10% | errors found per batch | expert-minutes per error ({float(m):g} min per item) "
         "| model cost per batch |", "|---|---|---|---|---|---|"]
    cost = {"random review": "none", "local panel, conf_w (confidential)": "$0 API, GPU time not logged",
            "API panel, conf": f"${n['model_cost_usd']['API panel, conf']:.2f}"}
    for name, r in n["panels"].items():
        L.append(f"| {name} | {r['status']} | {iv(r['precision_at_10'], pct=True)} | {iv(r['errors_found'])} | "
                 f"{iv(r['expert_minutes_per_error'][m])} | {cost[name]} |")
    c = n["cost_of_confidentiality_minutes_per_error"]
    lc = n["panels"]["local panel, conf_w (confidential)"]["subject_cluster"]
    L += ["", f"**Cost of confidentiality, for this panel:** the confidential panel tested here, five small local models, "
          f"needs {iv(c[m])} more expert-minutes per error found than the API panel, paired over the same bootstrap "
          "resamples (exploratory, post-unblinding). That gap belongs to this panel. A stronger self-hosted panel is "
          "untested.", "",
          f"**Subject-cluster interval for the local panel.** The table's intervals resample items. With whole subjects "
          f"resampled (exploratory, post-unblinding), its precision is {iv(lc['precision_at_10'], pct=True)} and its "
          f"expert-minutes per error are {iv(lc['expert_minutes_per_error'][m])}.", "",
          "Sensitivity to the reviewer-minutes assumption, expert-minutes per error found:", "",
          "| review order | " + " | ".join(f"{float(k):g} min per item" for k in n["expert_hours"]) + " |",
          "|---|" + "---|" * len(n["expert_hours"])]
    for name, r in n["panels"].items():
        L.append(f"| {name} | " + " | ".join(iv(v) for v in r["expert_minutes_per_error"].values()) + " |")
    L.append("| cost of confidentiality | " + " | ".join(iv(v) for v in c.values()) + " |")
    L += ["", "Expert-hours per batch: " + ", ".join(f"{h:.1f} at {float(k):g} minutes per item"
                                                     for k, h in n["expert_hours"].items()) + ".", "",
          f"Throughput: the API panel makes {t['api_letter_calls']:,} letter calls per batch. Finishing in "
          f"{t['overnight_hours']['value']} hours (assumption) needs {t['calls_per_second']:.2f} calls per second.", "", END]
    return "\n".join(L)


def main() -> None:
    n = build()
    OUT_JSON.write_text(json.dumps(n, indent=1, sort_keys=True) + "\n")
    text = DOC.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{DOC} needs the {START} and {END} markers")
    a, b = text.index(START), text.index(END) + len(END)
    DOC.write_text(text[:a] + markdown(n) + text[b:])
    print(f"wrote {OUT_JSON.relative_to(ROOT)} and the numbers block in {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
