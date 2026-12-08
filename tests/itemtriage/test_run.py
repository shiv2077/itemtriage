"""itemtriage run on synthetic items with the deterministic fake provider. No network, no GPU."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from itemtriage import run  # noqa: E402

PANEL = """
confidential: true
models:
  - {name: strong, provider: fake, snapshot: fake-strong-2026-01-01, skill: 0.9}
  - {name: mid, provider: fake, snapshot: fake-mid-2026-01-01, skill: 0.8}
  - {name: weak, provider: fake, snapshot: fake-weak-2026-01-01, skill: 0.7}
"""


def _items(tmp: Path, n: int = 200, planted: int = 10) -> tuple[Path, set]:
    rng = np.random.RandomState(7)
    bad = set(rng.choice(n, planted, replace=False).tolist())
    lines = []
    for i in range(n):
        opts = ["right", "wrong one", "wrong two", "wrong three"]
        rng.shuffle(opts)
        right = opts.index("right")
        key = (right + 1) % 4 if i in bad else right
        lines.append(json.dumps({"schema_version": 1, "id": f"q{i:03d}", "question": f"Synthetic question {i}?",
                                 "options": opts, "key": key, "stratum": f"s{i % 4}"}))
    p = tmp / "items.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return p, {f"q{i:03d}" for i in bad}


def _panel(tmp: Path, text: str = PANEL) -> Path:
    p = tmp / "panel.yaml"
    p.write_text(text)
    return p


def test_planted_wrong_keys_fill_the_flagged_slice(tmp_path):
    items, bad = _items(tmp_path)
    m = run.run(items, _panel(tmp_path), tmp_path / "out", budget=0.05)
    flagged = {r["id"] for r in csv.DictReader(open(tmp_path / "out" / "ranked.csv")) if r["flagged"] == "1"}
    assert m["scorer"] == "conf" and m["flagged"] == len(flagged) == 10
    assert len(flagged & bad) >= 8
    queue = [json.loads(x) for x in (tmp_path / "out" / "review_queue.jsonl").read_text().splitlines()]
    assert {q["id"] for q in queue} == flagged and all(len(q["models"]) == 3 for q in queue)


def test_rerun_makes_zero_calls_and_gives_the_same_ranking(tmp_path):
    items, _ = _items(tmp_path)
    panel = _panel(tmp_path)
    first = run.run(items, panel, tmp_path / "out")
    ranked = (tmp_path / "out" / "ranked.csv").read_text()
    second = run.run(items, panel, tmp_path / "out")
    assert first["calls_made"] == 600 and second["calls_made"] == 0
    assert second["cached_responses_used"] == 600
    assert (tmp_path / "out" / "ranked.csv").read_text() == ranked


def test_manifest_records_every_snapshot_and_the_run(tmp_path):
    items, _ = _items(tmp_path, n=40, planted=2)
    m = run.run(items, _panel(tmp_path), tmp_path / "out", per_stratum=True)
    on_disk = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert on_disk == m
    assert {x["snapshot"] for x in m["panel"]} == {"fake-strong-2026-01-01", "fake-mid-2026-01-01", "fake-weak-2026-01-01"}
    assert m["policy"] == "per_stratum" and m["flagged"] == 4  # ceil(0.1 * 10) in each of 4 strata
    assert len(m["input_sha256"]) == 64 and m["prompt_version"] if "prompt_version" in m else True


def test_disagree_is_used_when_a_model_returns_no_probabilities(tmp_path):
    items, _ = _items(tmp_path, n=40, planted=2)
    text = PANEL.replace("skill: 0.7}", "skill: 0.7, probabilities: false}")
    assert run.run(items, _panel(tmp_path, text), tmp_path / "out")["scorer"] == "disagree"


@pytest.mark.parametrize("bad, msg", [
    ({"schema_version": 2}, "schema_version"),
    ({"key": 7}, "0-based index"),
    ({"options": ["only one"], "key": 0}, "options"),
])
def test_bad_items_are_refused(tmp_path, bad, msg):
    rec = {"schema_version": 1, "id": "a", "question": "q?", "options": ["x", "y"], "key": 0} | bad
    p = tmp_path / "i.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    with pytest.raises(ValueError, match=msg):
        run.load_items(p)


def test_duplicate_ids_are_refused(tmp_path):
    rec = json.dumps({"schema_version": 1, "id": "a", "question": "q?", "options": ["x", "y"], "key": 0})
    p = tmp_path / "i.jsonl"
    p.write_text(rec + "\n" + rec + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        run.load_items(p)


def test_api_provider_needs_an_explicit_non_confidential_panel(tmp_path):
    api = "models:\n  - {name: g, provider: openai, snapshot: gpt-4o-2024-08-06}\n"
    with pytest.raises(SystemExit, match="confidential"):
        run.load_panel(_panel(tmp_path, api))
    assert run.load_panel(_panel(tmp_path, "confidential: false\n" + api))["confidential"] is False


def test_qa_summary_is_written_and_reproducible(tmp_path):
    items, _ = _items(tmp_path, n=40, planted=2)
    panel = _panel(tmp_path)
    run.run(items, panel, tmp_path / "a", per_stratum=True)
    run.run(items, panel, tmp_path / "b", per_stratum=True)
    a = (tmp_path / "a" / "qa_summary.md").read_text()
    assert a == (tmp_path / "b" / "qa_summary.md").read_text()
    assert "Flagged for review: 4" in a and "fake-strong-2026-01-01" in a
    assert sum(line.startswith(("| s0 ", "| s1 ", "| s2 ", "| s3 ")) for line in a.splitlines()) == 4


def test_interrupted_run_resumes_without_repeating_calls(tmp_path, monkeypatch):
    items, _ = _items(tmp_path, n=50, planted=3)
    panel = _panel(tmp_path)
    run.run(items, panel, tmp_path / "full")
    stop_after, real = 70, run.PROVIDER_FN["fake"]  # partway through the second of three models

    def stopping(m, its):
        for r in real(m, its):
            if run.CALLS["n"] - start >= stop_after:
                raise RuntimeError("stopped")
            yield r

    start = run.CALLS["n"]
    monkeypatch.setitem(run.PROVIDER_FN, "fake", stopping)
    with pytest.raises(RuntimeError):
        run.run(items, panel, tmp_path / "cut")
    monkeypatch.setitem(run.PROVIDER_FN, "fake", real)
    cached = len((tmp_path / "cut" / "cache" / "responses.jsonl").read_text().splitlines())
    resumed = run.run(items, panel, tmp_path / "cut")
    assert cached == stop_after - 1
    assert resumed["calls_made"] == 150 - cached and resumed["cached_responses_used"] == cached
    assert (tmp_path / "cut" / "ranked.csv").read_text() == (tmp_path / "full" / "ranked.csv").read_text()


def test_manifest_has_no_machine_identity(tmp_path, monkeypatch):
    import getpass
    import socket

    items, _ = _items(tmp_path, n=20, planted=2)
    monkeypatch.chdir(tmp_path)
    run.run(Path("items.jsonl"), _panel(tmp_path), Path("out"))
    text = (tmp_path / "out" / "manifest.json").read_text()
    for s in (str(Path.home()), socket.gethostname(), getpass.getuser(), str(tmp_path)):
        assert s not in text
    assert json.loads(text)["wall_seconds"] >= 0


def test_no_workflow_regenerates_example_output():
    for wf in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert "examples/output" not in wf.read_text(), wf.name


def test_qa_summary_reports_gpu_seconds_for_local_models():
    man = {"items": 2, "input_sha256": "0" * 64, "flagged": 1, "budget": 0.1, "policy": "global", "scorer": "conf",
           "tie_key": "disagree", "cutoff": 0.5, "confidential": True,
           "panel": [{"name": "loc", "provider": "local", "snapshot": "x/y", "prompt_version": "mc-v1"}]}
    items = [{"stratum": "a"}, {"stratum": "a"}]
    rows = [[{"model": "loc", "latency_ms": 1000}], [{"model": "loc", "latency_ms": 3000}]]
    text = run.qa_summary(man, items, np.array([True, False]), rows)
    assert "a 2-item sample, model load excluded" in text and "| loc | 2.00 |" in text


def test_manifest_separates_model_load_from_inference(tmp_path, monkeypatch):
    items, _ = _items(tmp_path, n=20, planted=2)
    real = run.PROVIDER_FN["fake"]

    def loading(m, its):  # a provider that times a 0.3 s model load, as local_responses does
        import time

        t = time.monotonic()
        time.sleep(0.3)
        run.TIMING["model_load_seconds"] += time.monotonic() - t
        yield from real(m, its)

    monkeypatch.setitem(run.PROVIDER_FN, "fake", loading)
    m = run.run(items, _panel(tmp_path), tmp_path / "out")
    assert 0.9 <= m["model_load_seconds"] < 1.5  # three models
    assert 0 <= m["inference_seconds"] < m["model_load_seconds"]
    again = run.run(items, _panel(tmp_path), tmp_path / "out")
    assert again["model_load_seconds"] == 0 and again["calls_made"] == 0
