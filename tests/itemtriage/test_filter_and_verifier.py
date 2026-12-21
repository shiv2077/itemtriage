"""Difficulty-filter enrichment and the self-hosted strong verifier: math on hand-made tables, and the cached path."""

import json

import numpy as np
import pandas as pd
import pytest

from itemtriage import filter_enrichment as fe
from itemtriage import hle_panel, labels, strong_verifier
from routing.stats import wilson


def test_hle_bins_put_each_solved_count_in_one_bin():
    solved = np.array([0, 1, 3, 4, 6, 7, 9])
    y = np.array([1, 1, 0, 1, 0, 0, 1])
    b = {r["bin"]: r for r in fe.bin_table(solved, y, fe.HLE_BINS)}
    assert [b[k]["n"] for k in ("0", "(0, 1/3]", "(1/3, 2/3]", "(2/3, 1]")] == [1, 2, 2, 2]
    assert sum(r["n"] for r in b.values()) == len(solved)
    assert b["(0, 1/3]"]["errors"] == 1 and b["(0, 1/3]"]["error_rate"] == wilson(1, 2)


def test_wilson_matches_its_closed_form():
    w = wilson(10, 100)
    assert w["est"] == 0.1 and round(w["lo"], 4) == 0.0552 and round(w["hi"], 4) == 0.1744


def test_ratios_on_a_hand_made_table():
    # kept: 10 errors in 40 items. All: 20 errors in 200. Removed: 10 errors in 160.
    r = fe.ratios(10, 40, 20, 200)
    assert r["kept_rate"] == 0.25 and r["overall_rate"] == 0.1
    assert r["enrichment"] == pytest.approx(2.5) and r["odds_ratio"] == pytest.approx((10 / 30) / (10 / 150))


def test_ratios_are_none_where_undefined():
    assert fe.ratios(0, 0, 5, 50)["kept_rate"] is None
    assert fe.ratios(5, 10, 5, 50)["odds_ratio"] is None  # no error among removed items


def test_subsets_hold_the_study4_base_rate():
    y = np.r_[np.zeros(90, int), np.ones(50, int)]
    ke, kn, e, n = fe.subset_counts(np.ones(len(y), bool), y, np.random.RandomState(0), 20)
    assert e / n == pytest.approx(0.1) and (ke, kn) == (e, n)


def test_both_new_modules_may_read_labels():
    assert {"itemtriage.filter_enrichment", "itemtriage.strong_verifier"} <= set(labels.ALLOWED_CALLERS)


def test_strong_verifier_reuses_the_study4_verifier_request():
    m = hle_panel.body("muse-spark", hle_panel.JUDGE_SETTING, "x", 0)
    g = hle_panel.body(strong_verifier.SLUG, hle_panel.JUDGE_SETTING, "x", 0)
    assert g["model"] == "openai/gpt-oss-120b" and g["reasoning_effort"] == "low" and g["seed"] == hle_panel.SEED
    assert {k: g[k] for k in ("messages", "temperature", "max_tokens")} == {k: m[k] for k in ("messages", "temperature", "max_tokens")}
    assert strong_verifier.JOBS["hle"] == ("verify", hle_panel.JUDGE_SETTING)


def test_cached_verdicts_parse_and_missing_ones_stay_missing(monkeypatch):
    its = [{"item_id": f"i{k}", "item_hash": f"h{k}", "question": "q", "key": "k"} for k in range(3)]
    texts = ['work\n{"key_correct": false, "confidence": 80}', "no verdict here", '{"key_correct": true, "confidence": 90}']
    rows = [{"item_id": i["item_id"], "item_hash": i["item_hash"], "model": "openai/gpt-oss-120b", "kind": "verify",
             "setting": hle_panel.JUDGE_SETTING, "prompt_version": hle_panel.VERIFY_VERSION, "text": t, "error": None,
             "output_tokens": 100, "seconds": 1.0, "finish_reason": "stop"} for i, t in zip(its, texts)]
    monkeypatch.setattr(hle_panel, "rows", lambda slug: rows)
    monkeypatch.setattr(strong_verifier, "items", lambda part, ids=None: its)
    v = strong_verifier.cached("hle")
    assert v["risk"].tolist()[0] == pytest.approx(0.8) and v["risk"].isna().tolist() == [False, True, False]
    assert v["risk"].tolist()[2] == pytest.approx(0.1)
    d = strong_verifier.describe(v, 3)
    assert d["no_verdict"] == 1 and d["parse_rate"] == pytest.approx(2 / 3)


def test_regeneration_reads_only_tracked_files(monkeypatch):
    def no_call(*a, **k):
        raise AssertionError("regeneration must not call a model")
    monkeypatch.setattr(hle_panel.panel_openrouter, "post", no_call)
    if not strong_verifier.VERDICTS.exists():
        pytest.skip("no strong verifier verdicts yet")
    out = strong_verifier.run()
    assert json.loads(strong_verifier.OUT.read_text()) == json.loads(json.dumps(out, sort_keys=True, default=float))
    assert isinstance(pd.read_parquet(strong_verifier.VERDICTS)["risk"].dtype, np.dtype)
