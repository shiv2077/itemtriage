"""The README's reviewer example follows its declared rule and regenerates byte for byte."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from itemtriage import evaluate, explore, rank  # noqa: E402


def test_example_is_the_best_ranked_error_outside_virology_and_is_stable():
    before = explore.EXAMPLE_OUT.read_bytes()
    ex = explore.reviewer_example()
    assert explore.EXAMPLE_OUT.read_bytes() == before
    f = evaluate.frame(caller="itemtriage.explore")
    t = f[(f["fold"] == "test") & f["flaw_primary"].notna()]
    s1, s2 = t["conf_w"].to_numpy(float), t["conf"].to_numpy(float)
    incl = rank.inclusion(s1, s2, rank.budget_k(len(t), evaluate.PRIMARY_BUDGET))
    better = t[(t["flaw_primary"] == 1) & (incl == 1.0) & (t["subject"] != "virology") & (t["conf_w"] > ex["conf_w"])]
    assert ex["outside_virology"] and ex["rank"] <= ex["flagged"] and better.empty
    assert json.loads(before)["item_id"] == ex["item_id"]
