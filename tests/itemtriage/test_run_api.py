"""The API path of itemtriage run: retries, workers, live spend, failed items, the blind queue. No network."""

from __future__ import annotations

import json
import threading
import time

import httpx
import openai
import pytest

from itemtriage import codegen, costs, run
from tests.itemtriage.test_run import PANEL, _items, _panel

SNAP = "gpt-4o-mini-2024-07-18"
API = f"confidential: false\nmodels:\n  - {{name: g, provider: openai, snapshot: {SNAP}}}\n"


def _reply(content: str = "A", tokens: int = 100) -> httpx.Response:
    top = [{"token": x, "logprob": -0.1 - i, "bytes": None} for i, x in enumerate("ABCD")]
    return httpx.Response(200, json={
        "id": "x", "object": "chat.completion", "created": 0, "model": SNAP, "system_fingerprint": "fp",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content},
                     "logprobs": {"content": [{**top[0], "top_logprobs": top}], "refusal": None}}],
        "usage": {"prompt_tokens": tokens, "completion_tokens": 1, "total_tokens": tokens + 1}})


@pytest.fixture
def api(monkeypatch, tmp_path):
    """Serve the OpenAI client from `state["handler"](prompt, nth call for that prompt)`. Records every sleep."""
    state = {"handler": lambda text, n: _reply(), "seen": {}, "sleeps": [], "live": 0, "peak": 0}
    lock = threading.Lock()

    def serve(request):
        text = json.loads(request.content)["messages"][0]["content"]
        with lock:
            n = state["seen"][text] = state["seen"].get(text, 0) + 1
            state["live"] += 1
            state["peak"] = max(state["peak"], state["live"])
        try:
            return state["handler"](text, n)
        finally:
            with lock:
                state["live"] -= 1

    monkeypatch.setattr(run, "openai_client", lambda: openai.OpenAI(
        api_key="test", max_retries=run.MAX_RETRIES, timeout=run.CALL_TIMEOUT,
        http_client=httpx.Client(transport=httpx.MockTransport(serve))))
    monkeypatch.setattr(openai._base_client.SyncAPIClient, "_sleep_for_retry",
                        lambda self, *, retries_taken, max_retries, options, response: state["sleeps"].append(
                            self._calculate_retry_timeout(max_retries - retries_taken, options, response.headers if response else None)))
    monkeypatch.setattr(costs, "CALLS", tmp_path / "calls.jsonl")
    monkeypatch.setattr(costs.paths, "ROUTING_CALLS", tmp_path / "none.jsonl")
    return state


def test_429_5xx_and_timeouts_are_retried_with_backoff_and_retry_after(tmp_path, api):
    items, _ = _items(tmp_path, n=3, planted=0)

    def handler(text, n):
        if "question 0?" in text and n == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}})
        if "question 1?" in text and n <= 3:
            return httpx.Response(503, json={"error": {"message": "busy"}})
        if "question 2?" in text and n == 1:
            raise httpx.ReadTimeout("slow")
        return _reply()

    api["handler"] = handler
    m = run.run(items, _panel(tmp_path, API), tmp_path / "out", workers=1)
    assert m["failed_items"] == [] and m["calls_made"] == 3
    s = api["sleeps"]
    assert s[0] == 7                                            # Retry-After
    assert 0 < s[1] < s[2] < s[3] and len({x % 0.5 for x in s[1:4]}) > 1     # exponential, with jitter
    assert len(s) == 5


def test_a_failing_item_does_not_stop_the_others_and_is_retried_by_the_next_run(tmp_path, api):
    items, _ = _items(tmp_path, n=10, planted=0)
    api["handler"] = lambda text, n: httpx.Response(400, json={"error": {"message": "bad"}}) if "question 4?" in text else _reply()
    m = run.run(items, _panel(tmp_path, API), tmp_path / "out")
    assert m["failed_items"] == ["q004"] and m["items"] == 9
    cache = (tmp_path / "out" / "cache" / "responses.jsonl").read_text().splitlines()
    assert len(cache) == 9 and not any("error" in json.loads(x) for x in cache)
    api["handler"] = lambda text, n: _reply()
    m = run.run(items, _panel(tmp_path, API), tmp_path / "out")
    assert m["failed_items"] == [] and m["calls_made"] == 1 and m["items"] == 10


def test_a_rejected_key_stops_the_run(tmp_path, api):
    items, _ = _items(tmp_path, n=50, planted=0)
    api["handler"] = lambda text, n: httpx.Response(401, json={"error": {"message": "bad key"}})
    with pytest.raises(SystemExit, match="cannot be called"):
        run.run(items, _panel(tmp_path, API), tmp_path / "out")
    assert len(api["seen"]) < 10


def test_workers_are_bounded_and_the_result_does_not_depend_on_order(tmp_path, api):
    items, _ = _items(tmp_path, n=24, planted=0)

    def handler(text, n):
        time.sleep(0.002 * (hash(text) % 9))
        return _reply()

    api["handler"] = handler
    run.run(items, _panel(tmp_path, API), tmp_path / "a", workers=1)
    assert api["peak"] == 1
    run.run(items, _panel(tmp_path, API), tmp_path / "b")
    assert 1 < api["peak"] <= run.WORKERS == 4
    for f in ("ranked.csv", "review_queue.jsonl", "qa_summary.md"):
        assert (tmp_path / "a" / f).read_text() == (tmp_path / "b" / f).read_text()


def test_items_with_the_same_text_share_one_call(tmp_path, api):
    rec = {"schema_version": 1, "question": "q?", "options": ["x", "y"], "key": 0}
    p = tmp_path / "i.jsonl"
    p.write_text("".join(json.dumps(rec | {"id": i}) + "\n" for i in "ab"))
    assert run.run(p, _panel(tmp_path, API), tmp_path / "out")["calls_made"] == 1


def test_live_spend_over_the_ceiling_stops_the_run_and_keeps_what_was_paid_for(tmp_path, api):
    items, _ = _items(tmp_path, n=60, planted=0)
    api["handler"] = lambda text, n: _reply(tokens=1_000_000)      # $0.15 a call, far over the projection
    with pytest.raises(SystemExit, match="live spend"):
        run.run(items, _panel(tmp_path, API + "max_usd_without_yes: 0.5\n"), tmp_path / "out")
    paid = sum(api["seen"].values())
    assert 4 <= paid <= 4 + run.WORKERS
    assert len((tmp_path / "out" / "cache" / "responses.jsonl").read_text().splitlines()) == paid


def test_yes_still_stops_at_the_repository_cap(tmp_path, api, monkeypatch):
    items, _ = _items(tmp_path, n=60, planted=0)
    monkeypatch.setattr(costs, "CAP_USD", 1.0)
    api["handler"] = lambda text, n: _reply(tokens=1_000_000)
    with pytest.raises(SystemExit, match="live spend"):
        run.run(items, _panel(tmp_path, API), tmp_path / "out", yes=True)
    assert sum(api["seen"].values()) <= 7 + run.WORKERS


def test_long_prompts_are_projected_from_their_own_length(tmp_path, api):
    """Past calls were short. A batch of long prompts must not be projected at the past mean."""
    costs.CALLS.write_text(json.dumps({"model": SNAP, "purpose": "run:mc", "input_tokens": 100, "output_tokens": 1,
                                       "cost_usd": 0.0}) + "\n")
    p = tmp_path / "long.jsonl"
    p.write_text("".join(json.dumps({"schema_version": 1, "id": str(i), "question": f"{i} " + "word " * 80_000,
                                     "options": ["x", "y"], "key": 0}) + "\n" for i in range(10)))
    todo = {"g": run.load_items(p)}
    panel = run.load_panel(_panel(tmp_path, API + "max_usd_without_yes: 0.1\n"))
    line = run.project_cost(panel, todo)["lines"][0]
    assert line["input_tokens_per_call"] > 100_000 and line["basis"] == "estimate"
    with pytest.raises(SystemExit, match="--yes"):
        run.run(p, _panel(tmp_path, API + "max_usd_without_yes: 0.1\n"), tmp_path / "out")
    assert not api["seen"]
    short = [{"model": SNAP, "purpose": "run:mc", "n_calls": 1, "est_input_tokens": 10, "est_output_tokens": 1}]
    assert costs.project(short)["lines"][0]["basis"] == "measured"


def test_a_dated_snapshot_has_its_base_models_price():
    assert costs.cost_usd(SNAP, 1000, 10) == costs.cost_usd("gpt-4o-mini", 1000, 10)
    with pytest.raises(KeyError):
        costs.cost_usd("gpt-unknown-2024-07-18", 1, 1)


def test_a_cache_line_cut_short_is_asked_again(tmp_path):
    items, _ = _items(tmp_path, n=20, planted=2)
    run.run(items, _panel(tmp_path), tmp_path / "out")
    ranked = (tmp_path / "out" / "ranked.csv").read_text()
    c = tmp_path / "out" / "cache" / "responses.jsonl"
    c.write_text(c.read_text()[:-40])
    assert run.run(items, _panel(tmp_path), tmp_path / "out")["calls_made"] == 1
    assert run.run(items, _panel(tmp_path), tmp_path / "out", cache_only=True)["calls_made"] == 0
    assert (tmp_path / "out" / "ranked.csv").read_text() == ranked


def test_cache_only_makes_no_call(tmp_path):
    items, _ = _items(tmp_path, n=20, planted=2)
    with pytest.raises(SystemExit, match="60 responses are not in"):
        run.run(items, _panel(tmp_path), tmp_path / "out", cache_only=True)


def test_blind_queue_has_the_same_items_and_no_model_output(tmp_path):
    items, _ = _items(tmp_path, n=100, planted=8)
    out = tmp_path / "out"
    run.run(items, _panel(tmp_path, PANEL), out, blind=True)
    full = [json.loads(x) for x in (out / "review_queue.jsonl").read_text().splitlines()]
    blind = [json.loads(x) for x in (out / "review_queue_blind.jsonl").read_text().splitlines()]
    assert all(set(b) == {"id", "stratum", "question", "options", "key"} for b in blind)
    assert {b["id"] for b in blind} == {f["id"] for f in full} and [b["id"] for b in blind] != [f["id"] for f in full]
    run.run(items, _panel(tmp_path, PANEL), out)
    assert not (out / "review_queue_blind.jsonl").exists()


def test_codegen_survives_a_failed_call_and_writes_whole_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(codegen.paths, "RAW", tmp_path)

    def call(slug, t, k):
        if k == 7:
            raise RuntimeError("no reply")
        return {"task_id": t["task_id"], "sample": k, "text": "x" * 20_000, "cost_usd": 0.01, "error": None}

    monkeypatch.setattr(codegen, "api_call", call)
    r = codegen.run_api("gpt-4o-mini", work=[({"task_id": "t"}, k) for k in range(60)], workers=16)
    assert r["errors"] == 1 and r["cost_usd"] == 0.59
    assert codegen.done("gpt-4o-mini") == {("t", k) for k in range(60) if k != 7}
