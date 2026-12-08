"""The blinded timing session: 50 flagged and 50 random new items, and seconds per item in the labels."""

from __future__ import annotations

import io
import shutil

import pandas as pd
import pytest

from itemtriage import human, paths

needs_data = pytest.mark.skipif(not paths.ITEMS.exists() or not human.LABELS_CSV.exists(), reason="needs committed data")


@needs_data
def test_session_is_new_blind_and_timed(tmp_path, monkeypatch):
    old = tmp_path / "human_labels.csv"
    shutil.copy(human.LABELS_CSV, old)
    monkeypatch.setattr(human, "LABELS_CSV", old)
    monkeypatch.setattr(human, "SESSION_DIR", tmp_path / "session")
    s = human.build_session("shiv")
    seen = set(pd.read_csv(old, dtype=str)["item_id"])
    assert len(s["item_ids"]) == 100 and len(set(s["item_ids"])) == 100
    assert len(s["flagged"]) == len(s["random"]) == 50 and not set(s["item_ids"]) & seen
    assert human.build_session("shiv") == s                       # frozen once built
    out = io.StringIO()
    n = human.run("shiv", stdin=io.StringIO("o\nf a note\n"), stdout=out, session=True)
    assert n == 2
    # render() raises if a score or pool word reaches the display, so reaching here means the display was blind
    rows = pd.read_csv(tmp_path / "session" / "labels.csv")
    assert list(rows.columns) == human.TIMED_COLS and rows["seconds"].ge(0).all() and len(rows) == 2
