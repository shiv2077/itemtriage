"""Every number in the README and in docs/SYSTEM_DESIGN.md must appear, as written, in a generated report, a
committed results file, or a generated block. Design constants that are labelled assumptions are listed in
DESIGN_CONSTANTS and skipped, so they cannot pass by matching an unrelated number."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUMBER = re.compile(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?![\d.])|(?<![\w.])\d+(?:\.\d+)?%?")
BLOCK = re.compile(r"<!-- numbers:start -->.*?<!-- numbers:end -->", re.S)
# README blocks are generated from results and checked against a fresh render by tests/test_readme_shape.py.
README_BLOCK = re.compile(r"<!-- (\w+):start -->.*?<!-- \1:end -->", re.S)
# Not results: dates, schema facts and the batch size assumption, each labelled where it appears.
DESIGN_CONSTANTS = {"SYSTEM_DESIGN.md": {"2026", "10,000"}, "README.md": {"2025", "2026"}}


def _numbers(name: str) -> set[str]:
    text = ROOT.joinpath(*name.split("/")).read_text()
    text = BLOCK.sub("", text)                                  # generated, checked by its own script
    text = README_BLOCK.sub("", text)
    text = re.sub(r"```.*?```", "", text, flags=re.S)          # commands
    text = re.sub(r"\]\([^)]*\)|https?://\S+|<https?://[^>]*>", "", text)  # links and badges
    text = re.sub(r"\[arXiv [\d.]+", "", text)                 # citation ids
    out = set()
    for tok in NUMBER.findall(text):
        # decimals, percents, and counts of 100 or more (with or without thousands commas)
        if "." in tok or tok.endswith("%") or int(tok.replace(",", "")) >= 100:
            out.add(tok)
    return out - DESIGN_CONSTANTS.get(Path(name).name, set())


def _sources() -> str:
    files = [*ROOT.glob("reports/*.md"), *ROOT.glob("results/*.json"), *ROOT.glob("results/*.md"),
             *ROOT.glob("results/itemtriage/*.json"), ROOT / "HANDOFF.md"]
    blocks = BLOCK.findall(ROOT.joinpath("docs", "SYSTEM_DESIGN.md").read_text())
    return "\n".join([*(p.read_text() for p in files if p.exists()), *blocks])


def _found(n: str, src: str) -> bool:
    forms = {n, n.replace(",", "")} if "," in n else {n, f"{int(n):,}"} if n.isdigit() else {n}
    return any(re.search(r"(?<![\d.,])" + re.escape(f) + r"(?![\d])", src) for f in forms)


@pytest.mark.parametrize("name", ["README.md", "docs/RESULTS.md", "docs/SYSTEM_DESIGN.md", "routing/README.md", "CONTRIBUTING.md"])
def test_every_number_is_in_a_generated_source(name):
    src = _sources()
    missing = sorted(n for n in _numbers(name) if not _found(n, src))
    assert not missing, f"{name} numbers not found in reports/, results/ or a generated block: {missing}"


def test_system_design_block_is_current():
    import subprocess
    import sys

    doc = ROOT / "docs" / "SYSTEM_DESIGN.md"
    before = doc.read_text()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "system_design_numbers.py")], check=True, capture_output=True)
    assert doc.read_text() == before, "docs/SYSTEM_DESIGN.md numbers block is stale; rerun scripts/system_design_numbers.py"
