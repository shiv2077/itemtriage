"""The README keeps a fixed section order (results first, then requirements, design and use) and its length limits,
and every relative link in the top-level docs resolves."""

import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Raised from 2600 words and 12 intervals for the first screen (docs/worklog_enrichment.md, 21 December 2026).
MIN_WORDS, MAX_WORDS, MAX_INTERVALS, MAX_CODE_LINE = 1800, 2800, 14, 100
INTERVAL = re.compile(r"\[[+-]?\d[\d.,]*%?, [+-]?\d[\d.,]*%?\]")
SECTIONS = ["Measured performance", "How the numbers were made", "What the preregistered tests found", "Requirements",
            "Design decisions", "Label quality", "Using itemtriage", "Operations", "Second application: routing",
            "Known limitations", "Roadmap", "Repository layout", "Data and licences",
            "Acknowledgements and related work", "License", "Authors"]
LINK = re.compile(r"\]\(([^)\s]+)\)")
DOCS = ["README.md", "CONTRIBUTING.md", "routing/README.md", "examples/README.md", "docs/RESULTS.md",
        "docs/SYSTEM_DESIGN.md", "docs/ARCHITECTURE.md", "docs/ROADMAP.md", "docs/history/README.md"]


README = (ROOT / "README.md").read_text()
CODE = re.compile(r"```.*?```", re.S)


def test_readme_length_and_interval_cap():
    words = len(re.findall(r"\S+", CODE.sub("", README)))
    assert MIN_WORDS <= words <= MAX_WORDS, f"README.md has {words} words outside code, want {MIN_WORDS} to {MAX_WORDS}"
    n = len(INTERVAL.findall(README))
    assert n <= MAX_INTERVALS, f"README.md has {n} bracketed intervals, the cap is {MAX_INTERVALS}"
    assert "resamples at or below zero" not in README


def test_readme_sections_follow_the_fixed_order():
    heads = re.findall(r"^## (.+)$", CODE.sub("", README), re.M)
    assert heads == SECTIONS


def test_readme_prose_has_no_em_dash_or_semicolon():
    prose = re.sub(r"\]\([^)]*\)|https?://\S+", "", CODE.sub("", README))
    assert "\u2014" not in README
    assert not [ln for ln in prose.splitlines() if ";" in ln]


def test_code_block_lines_fit():
    long = [ln for block in CODE.findall(README) for ln in block.splitlines() if len(ln) > MAX_CODE_LINE]
    assert not long, long


def test_layout_paths_exist():
    block = re.search(r"## Repository layout\n\n```text\n(.*?)```", README, re.S)[1]
    tracked = set(subprocess.run(["git", "ls-files"], capture_output=True, text=True, cwd=ROOT).stdout.split())
    for line in block.splitlines():
        path = line.split()[0]
        assert any(t == path.rstrip("/") or t.startswith(path) for t in tracked), f"{path} is not a tracked path"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", s)).lower()


def test_rejected_alternatives_quote_their_adr():
    adr = {m[0]: _norm(m[1]) for m in re.findall(r"^## ADR-(\d+):(.*?)(?=^## |\Z)",
                                                  (ROOT / "docs" / "DECISIONS.md").read_text(), re.S | re.M)}
    table = README.split("## Design decisions")[1].split("\n## ")[0]
    rows = [r for r in table.splitlines() if r.startswith("| ") and not r.startswith("| Decision")]
    assert len(rows) >= 8
    for r in rows:
        _, alt, refs = [c.strip() for c in r.strip("|").split("|")]
        nums = re.findall(r"\[(\d+)\]", refs)
        assert nums and any(_norm(alt) in adr[n].split("alternatives rejected", 1)[-1] for n in nums), alt


def test_readme_blocks_are_current():
    from itemtriage import readme

    assert readme.render(README) == README, "README blocks are stale: run python3 -m itemtriage.cli report"
    ex = readme.EXAMPLES_DOC.read_text()
    assert readme.fill(ex, "outcome", readme.example_outcome()) == ex


@pytest.mark.parametrize("name", DOCS)
def test_relative_links_resolve(name):
    doc = ROOT / name
    broken = []
    for target in LINK.findall(doc.read_text()):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        path = unquote(target.split("#", 1)[0])
        resolved = (doc.parent / path).resolve()
        if ROOT not in resolved.parents and resolved != ROOT:
            continue  # GitHub routes such as ../../actions or ../../tree/<sha>, outside the working tree
        if not resolved.exists():
            broken.append(target)
    assert not broken, f"{name}: broken links {broken}"
