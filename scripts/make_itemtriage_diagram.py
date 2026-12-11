"""Generate docs/itemtriage_architecture.svg and .excalidraw. Run: python3 scripts/make_itemtriage_diagram.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagram import Arrow, Box, Diagram, Text, write  # noqa: E402

STEM = Path(__file__).resolve().parent.parent / "docs" / "itemtriage_architecture"
DATA, PANEL, SCORE, RANK, EVAL, OUT = "#e9ecef", "#fff3bf", "#d3f9d8", "#d0ebff", "#e5dbff", "#ffc9c9"


def build() -> Diagram:
    d = Diagram(w=1000, h=620)
    d.texts += [Text(20, 28, "Study pipeline: label-free until evaluation", bold=True)]
    d.boxes += [
        Box("mmlu", 20, 160, 190, 100, ["MMLU-Redux 2.0", "labels stored", "apart"], DATA),
        Box("gsm", 20, 330, 190, 80, ["platinum GSM8K", "blind H4 test"], DATA),
        Box("own", 250, 40, 210, 100, ["local panel", "5 local models", "zero-shot"], PANEL),
        Box("api", 250, 160, 210, 100, ["API panel", "gpt-4o, mini", "post-unblinding"], PANEL),
        Box("matrix", 250, 280, 210, 100, ["leaderboard", "395 models,", "335 kept"], PANEL),
        Box("sampler", 510, 290, 200, 90, ["panel sampler", "top, bottom,", "random, lineage"], SCORE),
        Box("scorers", 510, 50, 200, 130, ["scorers", "disagree, conf,", "conf_w, irt,", "ptrue_key,",
                                            "length (control)"], SCORE),
        Box("rank", 770, 80, 210, 90, ["rank by budget", "ties in", "expectation"], RANK),
        Box("review", 770, 230, 210, 80, ["expert review", "top of ranking"], OUT),
        Box("labels", 510, 460, 200, 90, ["labels loader", "allowlist only"], EVAL),
        Box("evaluate", 770, 440, 210, 130, ["evaluate", "precision at", "5, 10, 20%", "PREREG checked"], EVAL),
    ]
    d.arrows += [
        Arrow("mmlu", "own", via=[(236, 90)]), Arrow("mmlu", "api"), Arrow("mmlu", "matrix", via=[(236, 330)]), Arrow("gsm", "matrix"),
        Arrow("own", "scorers"), Arrow("api", "scorers"), Arrow("matrix", "sampler"), Arrow("sampler", "scorers"),
        Arrow("scorers", "rank"), Arrow("rank", "review"),
        Arrow("rank", "evaluate", via=[(992, 125), (992, 505)]),
        Arrow("mmlu", "labels", via=[(222, 210), (222, 505)]),
        Arrow("labels", "evaluate"),
    ]
    return d


if __name__ == "__main__":
    write(build(), STEM, "scripts/make_itemtriage_diagram.py")
