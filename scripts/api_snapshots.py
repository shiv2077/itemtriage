"""Which model snapshots and backend fingerprints served the API panel pass, from the raw call files.

The raw files under data/itemtriage/raw/ are not committed, so CI cannot rerun this. It writes the committed
summary results/itemtriage/api_snapshots.json. Run: python3 scripts/api_snapshots.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "itemtriage" / "raw"
OUT = ROOT / "results" / "itemtriage" / "api_snapshots.json"


def main() -> None:
    files = sorted(RAW.glob("api_*.jsonl"))
    if not files:
        raise SystemExit(f"no raw API files under {RAW}; this step needs the original pass")
    out = {}
    for f in files:
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        snaps = Counter(r["response_model"] for r in rows)
        fps = Counter(r["system_fingerprint"] for r in rows)
        out[f.stem.removeprefix("api_")] = {"calls": len(rows), "requested_model": rows[0]["model"],
                                            "served_snapshots": dict(sorted(snaps.items())),
                                            "distinct_fingerprints": len(fps)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
