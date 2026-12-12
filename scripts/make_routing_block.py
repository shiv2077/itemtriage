"""Write the routing block of README.md from reports/routing_report.md and results/human_agreement.md.

Every value is parsed from those files, so a rerun is byte-identical. Run: python3 scripts/make_routing_block.py
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "routing_report.md"
HUMAN = ROOT / "results" / "human_agreement.md"
README = ROOT / "README.md"
A, B = "<!-- routing:start -->", "<!-- routing:end -->"


def section(text: str, header: str) -> str:
    m = re.search(rf"^{re.escape(header)}\n(.*?)(?=^#{{1,3}} |\Z)", text, re.M | re.S)
    if not m:
        raise SystemExit(f"section not found: {header}")
    return m.group(1)


def table(text: str) -> list[list[str]]:
    rows = [ln for ln in text.splitlines() if ln.startswith("|")]
    body = [r for r in rows[2:] if not re.match(r"^\|\s*-", r)]
    return [[c.strip() for c in r.strip().strip("|").split("|")] for r in body]


def quoted(pattern: str, text: str) -> str:
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"pattern not found: {pattern}")
    return m.group(1)


def est(cell: str) -> float:
    """Point estimate of a '36.0% [31.7, 40.8]', '1.79 [1.58, 2.03]' or '$0.16 [0.13, 0.18]' cell."""
    return float(re.match(r"\$?(-?[\d.]+)", cell).group(1))


def point(cell: str) -> str:
    return cell.split(" [")[0]


def rows(report: str, human: str | None) -> list[str]:
    summary = section(report, "## Summary")
    best = quoted(r"the best scorer is `(\w+)`", summary)
    base_err = quoted(r"error rate of ([\d.]+% \[[\d., ]+\])", summary)
    lift = {(r[0].rstrip(" *"), r[1]): r for r in table(section(report, "## Review lift"))}
    casc = [r for r in table(section(report, "## Cascade frontier")) if r[0].rstrip(" *") == best and r[1] == "budget"]
    bp = min(casc, key=lambda r: est(r[5]))        # the best scorer's lowest-error budget point
    out = ["Exploratory. Routing has no preregistration, and some of its methods changed after its test results were known "
           "(ADR-033 to ADR-035).", "", "| Result | Value |", "|---|---|",
           f"| Cheap model's error rate | {point(base_err)} |",
           f"| Lift at a 20% review budget, best scorer (`{best}`) | {point(lift[(best, '0.20')][5])} |",
           f"| Cascade escalating the riskiest {point(bp[4])} of answers | {point(bp[5])} error at {point(bp[6])} per 1,000 "
           "queries |"]
    if human:
        m = re.search(r"\| human vs consensus \| (\d+) \| ([\d.]+% \[[\d., ]+\]) \| ([\d.]+ \[[\d., ]+\]) \|", human)
        if m:
            out.append(f"| Human check against the judge consensus, {m.group(1)} rows | kappa {point(m.group(3))} |")
    return out


def main() -> None:
    block = rows(REPORT.read_text(), HUMAN.read_text() if HUMAN.exists() else None)
    text = README.read_text()
    if A in text and B in text:
        i, j = text.index(A) + len(A), text.index(B)
        README.write_text(text[:i] + "\n" + "\n".join(block) + "\n" + text[j:])
        print(f"wrote the routing block of {README.name}")


if __name__ == "__main__":
    main()
