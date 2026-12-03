"""Generate docs/system_design.svg and .excalidraw. Run: python3 scripts/make_system_design_diagram.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagram import Arrow, Box, Diagram, Region, Rule, Text, write  # noqa: E402

STEM = Path(__file__).resolve().parent.parent / "docs" / "system_design"
SCORE, REVIEW, LEARN, PRIVATE = "#d0ebff", "#ffe8cc", "#e5dbff", "#fff3bf"


def build() -> Diagram:
    d = Diagram(w=1000, h=840)
    d.texts += [Text(20, 34, "1  batch scoring", bold=True), Text(20, 434, "2  human review", bold=True),
                Text(20, 624, "3  learning", bold=True)]
    d.rules += [Rule(400), Rule(590)]
    d.boxes += [
        Box("items", 20, 90, 170, 80, ["items", "JSONL v1"], SCORE),
        Box("runner", 250, 90, 190, 80, ["panel runner", "retry, limits"], PRIVATE),
        Box("scorer", 530, 90, 190, 80, ["scorer", "conf, disagree"], SCORE),
        Box("budget", 780, 90, 200, 80, ["budget policy", "global, stratum"], SCORE),
        Box("cache", 20, 240, 190, 100, ["response cache", "key: item hash,", "model, prompt"], SCORE),
        Box("providers", 250, 250, 190, 80, ["model providers", "ZDR or local"], PRIVATE),
        Box("queue", 780, 460, 200, 80, ["review queue", "design only"], REVIEW, dashed=True),
        Box("expert", 530, 460, 190, 80, ["expert reviewer"], REVIEW),
        Box("verdicts", 250, 460, 190, 80, ["verdicts", "append-only"], REVIEW),
        Box("labels", 250, 660, 190, 80, ["label store"], LEARN),
        Box("calib", 530, 660, 190, 80, ["calibration", "Learn-Then-Test"], LEARN),
        Box("monitor", 20, 660, 190, 100, ["monitoring", "drift, kappa", "design only"], LEARN, dashed=True),
    ]
    d.regions.append(Region(232, 60, 226, 290, "privacy boundary"))
    d.arrows += [
        Arrow("items", "runner"), Arrow("runner", "scorer"), Arrow("scorer", "budget"),
        Arrow("runner", "cache"), Arrow("runner", "providers"),
        Arrow("budget", "queue"), Arrow("queue", "expert"), Arrow("expert", "verdicts"),
        Arrow("verdicts", "labels"), Arrow("labels", "calib"), Arrow("labels", "monitor"),
        Arrow("calib", "budget", via=[(992, 700), (992, 130)], dashed=True),
        Arrow("cache", "monitor"),
    ]
    d.texts += [Text(760, 780, "solid box: built here"), Text(760, 806, "dashed box: design only"),
                Text(760, 832, "dashed arrow: cutoffs")]
    return d


if __name__ == "__main__":
    write(build(), STEM, "scripts/make_system_design_diagram.py")
