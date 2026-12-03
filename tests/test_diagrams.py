"""The three architecture diagrams: layout faults, arrow binding, readability at README width, byte stability."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diagram  # noqa: E402

SCRIPTS = ("make_system_design_diagram", "make_itemtriage_diagram", "make_routing_diagram")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("name", SCRIPTS)
def test_layout_has_no_faults(name):
    assert diagram.problems(_load(name).build()) == []


@pytest.mark.parametrize("name", SCRIPTS)
def test_every_arrow_ends_on_a_box_edge(name):
    d = _load(name).build()
    for a in d.arrows:
        pts = diagram.path(d, a)
        for end, bid in ((pts[0], a.a), (pts[-1], a.b)):
            b = d.box(bid)
            on_x = end[0] in (b.x, b.x + b.w) and b.y <= end[1] <= b.y + b.h
            on_y = end[1] in (b.y, b.y + b.h) and b.x <= end[0] <= b.x + b.w
            assert on_x or on_y, f"{name}: {a.a}->{a.b} does not end on {bid}"


@pytest.mark.parametrize("name", SCRIPTS)
def test_outputs_match_the_committed_files_byte_for_byte(name):
    mod = _load(name)
    d = mod.build()
    assert diagram.svg(d) == mod.STEM.with_suffix(".svg").read_text()
    assert diagram.excalidraw(d, f"scripts/{name}.py") == mod.STEM.with_suffix(".excalidraw").read_text()


def test_checks_catch_a_bad_layout():
    d = diagram.Diagram(w=1000, h=400, boxes=[diagram.Box("a", 0, 0, 60, 40, ["far too long a label"]),
                                              diagram.Box("b", 30, 10, 60, 40, ["x"], fs=10)])
    bad = " ".join(diagram.problems(d))
    assert "wide" in bad and "overlaps" in bad and "px" in bad


def test_design_only_boxes_match_the_design_doc():
    """Every dashed box in the system design diagram is listed as design only in SYSTEM_DESIGN section 10."""
    text = (ROOT / "docs" / "SYSTEM_DESIGN.md").read_text()
    section = text[text.index("## 10. Built and design only"):text.index("## 11.")]
    design_only = " ".join(line.split("|")[2] for line in section.splitlines()
                           if line.startswith("|") and line.count("|") >= 3 and "---" not in line).lower()
    for b in _load("make_system_design_diagram").build().boxes:
        if b.dashed:
            assert b.lines[0].rstrip(",").lower() in design_only, f"dashed box {b.id!r} is not design only in section 10"


def test_headline_chart_is_current_readable_and_fits():
    import json
    import re

    mod = _load("make_headline_chart")
    svg = mod.build(json.loads(mod.SRC.read_text()))
    assert svg == mod.OUT.read_text()
    sizes = [float(s) for s in re.findall(r'font-size="([\d.]+)"', svg)]
    assert min(sizes) >= 14
    # the same width estimate as diagram.problems: 0.6 x font size per character
    texts = re.findall(r'<text x="([\d.]+)" y="[\d.]+" font-size="([\d.]+)"([^>]*)>([^<]*)</text>', svg)
    assert len(texts) > 10
    for x, fs, attrs, text in texts:
        anchor = (re.findall(r'text-anchor="(\w+)"', attrs) or ["start"])[0]
        w = 0.6 * float(fs) * len(text)
        left = float(x) - (w if anchor == "end" else w / 2 if anchor == "middle" else 0)
        assert 0 <= left and left + w <= mod.W, text
