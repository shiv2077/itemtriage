"""Generate docs/headline_chart.svg: expert-minutes per error found for each review order, with 95% interval whiskers.
Run: python3 scripts/make_headline_chart.py

Reads results/system_design_numbers.json. Plain SVG with fixed coordinates, so the bytes are stable. The canvas is
840 wide, the README width, so font sizes are the rendered pixel sizes.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "results" / "system_design_numbers.json"
OUT = ROOT / "docs" / "headline_chart.svg"
W, ROW, TOP, LEFT, RIGHT = 840, 64, 56, 280, 90
FS, FS_SMALL = 17, 14
ROWS = (("random review", "Random review", "baseline", "#adb5bd"),
        ("local panel, conf_w (confidential)", "Local panel, confidential", "preregistered metric", "#4c6ef5"),
        ("API panel, conf", "Two API models", "exploratory, post-unblinding", "#a5b4fc"))


def build(n: dict) -> str:
    m = str(n["assumptions"]["reviewer_minutes_per_item"]["value"])
    vals = [n["panels"][k]["expert_minutes_per_error"][m] for k, *_ in ROWS]
    top = max(v["hi"] for v in vals)
    step = 10 if top <= 100 else 50
    xmax = step * -(-top // step)
    sx = (W - LEFT - RIGHT) / xmax
    h = TOP + ROW * len(ROWS) + 56
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
           'font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{h}" fill="#ffffff"/>',
           f'<text x="20" y="30" font-size="{FS}" font-weight="bold" fill="#212529">Expert-minutes per error found, '
           'with 95% intervals. Lower is better.</text>']
    for t in range(0, int(xmax) + 1, step):
        x = LEFT + t * sx
        out.append(f'<line x1="{x:.1f}" y1="{TOP - 6}" x2="{x:.1f}" y2="{TOP + ROW * len(ROWS)}" stroke="#e9ecef"/>')
        out.append(f'<text x="{x:.1f}" y="{TOP + ROW * len(ROWS) + 22}" font-size="{FS_SMALL}" fill="#495057" '
                   f'text-anchor="middle">{t}</text>')
    for i, ((_, name, status, color), v) in enumerate(zip(ROWS, vals)):
        y = TOP + i * ROW
        mid = y + 22
        out += [f'<text x="{LEFT - 12}" y="{mid - 2}" font-size="{FS}" fill="#212529" text-anchor="end">{name}</text>',
                f'<text x="{LEFT - 12}" y="{mid + 17}" font-size="{FS_SMALL}" fill="#495057" text-anchor="end">'
                f'{status}</text>',
                f'<rect x="{LEFT}" y="{y + 6}" width="{v["est"] * sx:.1f}" height="32" fill="{color}"/>',
                f'<line x1="{LEFT + v["lo"] * sx:.1f}" y1="{mid}" x2="{LEFT + v["hi"] * sx:.1f}" y2="{mid}" '
                'stroke="#212529" stroke-width="2"/>']
        for e in ("lo", "hi"):
            out.append(f'<line x1="{LEFT + v[e] * sx:.1f}" y1="{mid - 9}" x2="{LEFT + v[e] * sx:.1f}" y2="{mid + 9}" '
                       'stroke="#212529" stroke-width="2"/>')
        out.append(f'<text x="{LEFT + v["hi"] * sx + 8:.1f}" y="{mid + 6}" font-size="{FS}" fill="#212529">'
                   f'{v["est"]:.1f}</text>')
    out.append(f'<text x="{LEFT + (W - LEFT - RIGHT) / 2:.1f}" y="{h - 8}" font-size="{FS_SMALL}" fill="#495057" '
               f'text-anchor="middle">expert-minutes per error found, at {float(m):g} minutes per reviewed item</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    OUT.write_text(build(json.loads(SRC.read_text())))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
