"""itemtriage verify with a mocked OpenRouter client. No network."""

from __future__ import annotations

import json

import pytest

from itemtriage import panel_openrouter, run, verify
from tests.itemtriage.test_run import _items, _panel

OPEN = """
confidential: false
models:
  - {name: strong, provider: fake, snapshot: fake-strong-2026-01-01, skill: 0.9}
  - {name: weak, provider: fake, snapshot: fake-weak-2026-01-01, skill: 0.7}
"""


@pytest.fixture
def mocked(monkeypatch):
    calls = []

    def fake_call(body):
        calls.append(body)
        text = body["messages"][0]["content"]
        content = "not json" if "question 7?" in text else json.dumps(
            {"key_correct": False, "correct": "B", "reason": "The key contradicts the question."})
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "provider": "Mock",
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.001}}, 0.01

    monkeypatch.setattr(panel_openrouter, "call", fake_call)
    monkeypatch.setattr(panel_openrouter, "prices", lambda m: (1e-7, 1e-6))
    return calls


def test_verify_writes_verdicts_and_a_rerun_is_free(tmp_path, mocked):
    items, _ = _items(tmp_path, n=40, planted=4)
    run.run(items, _panel(tmp_path, OPEN), tmp_path / "out")
    r = verify.run_queue(tmp_path / "out", "mock/model")
    q = [json.loads(x) for x in (tmp_path / "out" / "review_queue.jsonl").read_text().splitlines()]
    assert r["calls"] == len(q) == len(mocked) and all("verify" in x for x in q)
    assert all(x["verify"]["key_correct"] is False and x["verify"]["correct"] == "B" for x in q if x["verify"]["verdict"])
    assert all("Answer key:" in b["messages"][0]["content"] and b["reasoning"]["max_tokens"] == 1024 for b in mocked)
    again = verify.run_queue(tmp_path / "out", "mock/model")
    assert again["calls"] == 0 and len(mocked) == len(q)


def test_verify_refuses_a_confidential_batch(tmp_path, mocked):
    items, _ = _items(tmp_path, n=20, planted=2)
    run.run(items, _panel(tmp_path), tmp_path / "out")
    with pytest.raises(SystemExit, match="confidential"):
        verify.run_queue(tmp_path / "out", "mock/model")
    assert not mocked


def test_verify_cost_gate_needs_yes(tmp_path, mocked):
    items, _ = _items(tmp_path, n=20, planted=2)
    run.run(items, _panel(tmp_path, OPEN), tmp_path / "out")
    with pytest.raises(SystemExit, match="--yes"):
        verify.run_queue(tmp_path / "out", "mock/model", max_usd=0.0)
    assert not mocked


@pytest.mark.parametrize("text,fr,ok", [
    ('{"key_correct": true, "correct": "A", "reason": "Fine."}', "stop", True),
    ('```json\n{"key_correct": false, "correct": "none", "reason": "No option fits."}\n```', "stop", True),
    ('{"key_correct": true, "correct": "A", "reason": "Fi', "length", False),
    ('{"key_correct": "yes", "correct": "A", "reason": "x"}', "stop", False),
    ('{"key_correct": true, "correct": "E", "reason": "x"}', "stop", False),
    (None, "stop", False)])
def test_parse_verdict(text, fr, ok):
    assert (verify.parse_verdict(text, fr, 4) is not None) == ok
