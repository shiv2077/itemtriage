"""Generate docs/routing_architecture.svg and .excalidraw. Run: python3 scripts/make_routing_diagram.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagram import Arrow, Box, Diagram, Text, write  # noqa: E402

STEM = Path(__file__).resolve().parent.parent / "docs" / "routing_architecture"
DATA, TIER, SCORE, CUT, GOOD, MID, BAD, CAL, GATE = ("#e9ecef", "#fff3bf", "#d3f9d8", "#d0ebff", "#d3f9d8", "#ffe8cc",
                                                     "#ffc9c9", "#e5dbff", "#fff0f6")


def build() -> Diagram:
    d = Diagram(w=1000, h=560)
    d.texts += [Text(20, 30, "Routing: score each answer, cut, then act", bold=True)]
    d.boxes += [
        Box("output", 20, 180, 180, 90, ["model output", "answer, tokens"], DATA),
        Box("tier", 230, 160, 200, 130, ["scorer tier", "free: logprob", "1 call: P(True)", "3 calls: sample"], TIER),
        Box("score", 460, 185, 160, 80, ["risk score", "cost logged"], SCORE),
        Box("cutoff", 650, 170, 190, 110, ["cutoff", "budget: batch", "quantile, or", "calibrated"], CUT),
        Box("ret", 870, 70, 120, 70, ["return"], GOOD),
        Box("esc", 870, 190, 120, 70, ["escalate", "to gpt-4o"], MID),
        Box("rev", 870, 310, 120, 70, ["review", "human"], BAD),
        Box("gates", 230, 360, 200, 160, ["validity gates", "template check", "split disjoint", "power, min n",
                                          "beats length"], GATE),
        Box("labels", 460, 400, 160, 100, ["labelled", "sample, two", "blind judges"], CAL),
        Box("calib", 650, 400, 190, 100, ["calibrate()", "cutoffs, n,", "file hash"], CAL),
    ]
    d.arrows += [
        Arrow("output", "tier"), Arrow("tier", "score"), Arrow("score", "cutoff"),
        Arrow("cutoff", "ret", via=[(855, 225), (855, 105)]), Arrow("cutoff", "esc"),
        Arrow("cutoff", "rev", via=[(855, 225), (855, 345)]),
        Arrow("gates", "tier"), Arrow("labels", "calib"), Arrow("calib", "cutoff"),
    ]
    return d


if __name__ == "__main__":
    write(build(), STEM, "scripts/make_routing_diagram.py")
