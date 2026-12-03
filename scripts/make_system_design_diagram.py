"""Generate docs/system_design.svg and .excalidraw. Run: python3 scripts/make_system_design_diagram.py

Grey boxes are outside the system (authors, the expert, the lab). Dashed boxes are design only and must match
the design-only column of docs/SYSTEM_DESIGN.md section 10 (tests/test_diagrams.py checks this).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagram import Arrow, Box, Diagram, Region, Rule, Text, write  # noqa: E402

STEM = Path(__file__).resolve().parent.parent / "docs" / "system_design"
SCORE, REVIEW, LEARN, PRIVATE = "#d0ebff", "#ffe8cc", "#e5dbff", "#fff3bf"
FS = 18  # larger than the 17 default: this diagram leads the README


def build() -> Diagram:
    d = Diagram(w=1000, h=900)
    d.texts += [Text(20, 34, "1  batch scoring", bold=True), Text(20, 512, "2  human review", bold=True),
                Text(20, 706, "3  learning", bold=True)]
    d.rules += [Rule(480), Rule(680)]
    d.boxes += [
        Box("authors", 20, 70, 120, 90, ["authors", "write", "items"], fs=FS, external=True),
        Box("items", 175, 70, 140, 90, ["items", "JSONL v1"], SCORE, fs=FS),
        Box("runner", 355, 70, 210, 90, ["panel runner", "cost gate,", "cache lookup"], PRIVATE, fs=FS),
        Box("scorer", 615, 70, 150, 90, ["scorer", "conf or", "disagree"], SCORE, fs=FS),
        Box("budget", 795, 70, 185, 90, ["budget policy", "global or", "per stratum"], SCORE, fs=FS),
        Box("cache", 20, 200, 300, 90, ["response cache", "key: hash, model,", "prompt"], SCORE, fs=FS),
        Box("limiter", 355, 200, 210, 90, ["workers, rate", "limits, retries", "design only"], PRIVATE, dashed=True, fs=FS),
        Box("providers", 355, 330, 210, 80, ["model providers", "ZDR or local"], PRIVATE, fs=FS),
        Box("queue", 20, 540, 170, 90, ["review queue", "design only"], REVIEW, dashed=True, fs=FS),
        Box("expert", 220, 540, 140, 90, ["expert", "reviewer"], fs=FS, external=True),
        Box("verdicts", 390, 540, 170, 90, ["verdicts", "append-only"], REVIEW, fs=FS),
        Box("report", 590, 540, 170, 90, ["QA report", "flaws, fixes", "design only"], REVIEW, dashed=True, fs=FS),
        Box("lab", 790, 540, 190, 90, ["lab receives", "batch, report"], fs=FS, external=True),
        Box("monitor", 20, 720, 180, 80, ["monitoring", "fingerprints,", "kappa, drift"], LEARN, dashed=True, fs=FS),
        Box("labels", 390, 720, 170, 80, ["label store"], LEARN, fs=FS),
        Box("calib", 600, 720, 200, 80, ["calibration", "Learn-Then-Test"], LEARN, fs=FS),
    ]
    d.regions.append(Region(340, 55, 245, 375, "privacy boundary"))
    d.arrows += [
        Arrow("authors", "items"), Arrow("items", "runner"),
        Arrow("runner", "limiter", label="calls", at=(510, 180)), Arrow("limiter", "providers"),
        Arrow("runner", "cache", label="read, write"), Arrow("runner", "scorer"), Arrow("scorer", "budget"),
        Arrow("budget", "queue", via=[(887, 470), (105, 470)], label="flagged items", at=(700, 470)),
        Arrow("queue", "expert"), Arrow("expert", "verdicts"),
        Arrow("verdicts", "report"), Arrow("report", "lab"),
        Arrow("verdicts", "authors", via=[(445, 655), (8, 655), (8, 115)], label="fix the item", at=(220, 655)),
        Arrow("verdicts", "labels"), Arrow("labels", "calib"),
        Arrow("labels", "monitor", label="kappa"),
        Arrow("calib", "budget", via=[(992, 760), (992, 115)], dashed=True, label="cutoffs", at=(896, 760)),
    ]
    d.texts += [Text(600, 845, "grey box: outside the system"), Text(600, 869, "dashed box: design only"),
                Text(600, 893, "dashed arrow: cutoffs")]
    return d


if __name__ == "__main__":
    write(build(), STEM, "scripts/make_system_design_diagram.py")
