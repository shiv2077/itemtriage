"""The README stays short, and every relative link in the top-level docs points at a file that exists."""

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAX_WORDS = 700
LINK = re.compile(r"\]\(([^)\s]+)\)")
DOCS = ["README.md", "CONTRIBUTING.md", "routing/README.md", "examples/README.md", "docs/RESULTS.md",
        "docs/SYSTEM_DESIGN.md", "docs/ARCHITECTURE.md", "docs/ROADMAP.md", "docs/history/README.md"]


def test_readme_is_short_and_has_no_resample_shares():
    text = (ROOT / "README.md").read_text()
    words = len(re.findall(r"\S+", text))
    assert words <= MAX_WORDS, f"README.md has {words} words, the limit is {MAX_WORDS}"
    assert "resamples at or below zero" not in text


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
