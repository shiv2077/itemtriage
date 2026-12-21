"""Study 4: label mapping, the test-split guard, the panel client, matching and scorers."""

import hashlib
import json
import math

import pandas as pd
import pytest

from itemtriage import hle_data, hle_labels, hle_match, hle_panel, hle_scores, labels

ITEM = {"item_id": "t1", "item_hash": "h1", "question": "What is 2+2?", "key": "4", "answer_type": "exactMatch"}


def test_label_classes():
    c = hle_labels.classify
    assert c("Gold subset", "0", "1")["stratum"] == "gold"          # the subset label decides
    assert c("Uncertain subset", "uncertain", "uncertain")["answer_error"] is None
    both = c("Revision subset", "0", "0")
    assert (both["answer_error"], both["statement_error"], both["stratum"]) == (1, 1, "answer_error")
    assert c("Revision subset", "False", "1")["stratum"] == "statement_error"
    assert c("Revision subset", "1", "True")["stratum"] == "rationale_only"


def test_item_is_the_original_question_and_answer():
    r = {"question": "new", "original_question": "old", "answer": 7}
    assert hle_data.original(r, "question") == "old" and hle_data.original(r, "answer") == "7"


def test_labels_refuse_a_scorer():
    with pytest.raises(PermissionError):
        labels.load_hle(caller="itemtriage.hle_scores")


def test_committed_split_is_disjoint_and_rederivable():
    s = json.loads(hle_data.SPLIT.read_text())
    assert not set(s["item_ids"]["dev"]) & set(s["item_ids"]["test"])
    assert hle_labels.derive_split(labels.load_hle()) == s


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    """A frozen, timestamped and committed prereg, plus a two-item split."""
    (tmp_path / "split.json").write_text(json.dumps({"item_ids": {"dev": ["d1"], "test": ["t1"]}}))
    pre, frz = tmp_path / "PREREG_4.md", tmp_path / "f.json"
    pre.write_text("plan")
    sha = hashlib.sha256(b"plan").hexdigest()
    frz.write_text(json.dumps({"prereg_sha256": sha}))
    (tmp_path / "f.json.ots").write_text("proof")
    for k, v in {"SPLIT": tmp_path / "split.json", "PREREG": pre, "FREEZE": frz, "committed_sha256": lambda rel: sha}.items():
        monkeypatch.setattr(hle_data, k, v)
    return tmp_path


def break_freeze(tmp_path, monkeypatch, how):
    if how == "no freeze":
        (tmp_path / "f.json").unlink()
    elif how == "edited":
        (tmp_path / "PREREG_4.md").write_text("plan 2")
    elif how == "no timestamp":
        (tmp_path / "f.json.ots").unlink()
    else:
        monkeypatch.setattr(hle_data, "committed_sha256", lambda rel: None)


@pytest.mark.parametrize("how", ["no freeze", "edited", "no timestamp", "not committed"])
def test_test_split_sampling_is_refused_before_any_call(guarded, monkeypatch, how):
    assert hle_data.require_prereg()
    break_freeze(guarded, monkeypatch, how)

    def no_call(*a, **k):
        raise AssertionError("an API call was made")

    monkeypatch.setattr(hle_panel.panel_openrouter, "post", no_call)
    for kind in ("sample", "verify"):
        with pytest.raises(SystemExit, match="refusing the test split"):
            hle_panel.run("muse-spark", ["d1", "t1"], kind=kind)


@pytest.fixture
def panel(guarded, monkeypatch):
    monkeypatch.setattr(hle_panel.paths, "RAW", guarded)
    monkeypatch.setattr(hle_panel, "CALLS", guarded / "calls.jsonl")
    monkeypatch.setattr(hle_panel, "key", lambda p: "k")
    monkeypatch.setattr(hle_data, "items", lambda ids: [{**ITEM, "item_id": i, "item_hash": i} for i in ids])
    sent = []

    def post(url, key, body, timeout):
        sent.append(body)
        return {"choices": [{"message": {"content": [{"type": "thinking", "thinking": []},
                                                     {"type": "text", "text": "Final answer: 4"}]}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 2000,
                          "completion_tokens_details": {"reasoning_tokens": 1900}}}, 1.0

    monkeypatch.setattr(hle_panel.panel_openrouter, "post", post)
    return sent


def test_run_caches_and_counts_reasoning_tokens(panel):
    r = hle_panel.run("mistral-large", ["d1"], n=3)
    assert r["calls"] == 3 and r["errors"] == 0
    assert hle_panel.spent("mistral") == pytest.approx(3 * (1000 * 0.70 + 2000 * 2.10) / 1e6)
    assert sorted(b["random_seed"] for b in panel) == [42, 43, 44]  # threads finish in any order
    assert "key" not in json.dumps(panel[0]).lower() or "Recorded key" not in json.dumps(panel[0])
    assert hle_panel.final_answer(hle_panel.rows("mistral-large")[0]["text"]) == "4"
    assert hle_panel.run("mistral-large", ["d1"], n=3)["calls"] == 0 and len(panel) == 3


def test_cost_gate_refuses_before_any_call(panel, monkeypatch):
    monkeypatch.setitem(hle_panel.CAPS, "mistral", 0.001)
    with pytest.raises(SystemExit, match="cost gate"):
        hle_panel.run("mistral-large", ["d1"], n=3)
    assert not panel


def test_final_answer_and_verdict():
    f = hle_panel.final_answer
    assert f("Final answer: 3\nno\n**Final answer:** $x^2$") == "$x^2$"
    assert f("I think 3") is None and f("Final answer:") is None and f(None) is None
    v = hle_panel.verdict
    assert v('x {"key_correct": false, "confidence": 80}') == 0.8
    assert v('{"key_correct": true, "confidence": 80}') == pytest.approx(0.2)
    assert v('{"key_correct": "yes", "confidence": 80}') is None and v("") is None


def test_normalise_and_exact():
    n = hle_match.normalise
    assert n(" 1,000.0 ") == n("1000") and n("$\\text{Paris}$.") == n("paris") and n("\\dfrac{1}{2}") == n("\\frac{1}{2}")
    assert hle_match.exact("D", "(d) Magnesium", True) is True
    assert hle_match.exact("D", "C", True) is False
    assert hle_match.exact("1/2", "0.5", False) is None


def test_cluster_joins_matches_and_keeps_unparsed_apart():
    same = lambda r, a: hle_match.normalise(r) == hle_match.normalise(a)  # noqa: E731
    assert hle_match.cluster(ITEM, ["5", "5.0", "4", None, "7", "5"], same) == [1, 1, 0, -1, 2, 1]


def test_scorers_on_closed_forms():
    s = hle_scores.item_scores
    assert s([0] * 9, "own") == {"disagree": 0, "consensus_against_key": 0, "scatter": 0, "hard_vs_broken": -1}
    assert s([1] * 9, "own") == {"disagree": 1, "consensus_against_key": 1, "scatter": 0, "hard_vs_broken": 1}
    spread = s(list(range(1, 10)), "own")
    assert spread["scatter"] == pytest.approx(1) and spread["consensus_against_key"] == pytest.approx(1 / 9)
    c = [0, 0, 1, -1]
    assert s(c, "own")["hard_vs_broken"] == pytest.approx(0.25 - 0.5)
    assert s(c, "own")["disagree"] == s(c, "singletons")["disagree"] == 0.5
    assert s(c, "exclude")["disagree"] == pytest.approx(1 / 3)
    two = [1, 1, -1, -1]
    assert s(two, "own")["scatter"] == pytest.approx(math.log(2) / math.log(4))
    assert s(two, "singletons")["scatter"] == pytest.approx(1.5 * math.log(2) / math.log(4))
    assert s([-1] * 4, "own")["consensus_against_key"] == 0


def test_tracked_files_hold_no_hle_text():
    for p in (hle_labels.LABELS, hle_match.CLUSTERS):
        if p.exists():
            assert not {"question", "key", "answer", "text"} & set(pd.read_parquet(p).columns)


def test_test_split_evaluation_and_matching_are_refused(guarded, monkeypatch):
    from itemtriage import hle_eval
    break_freeze(guarded, monkeypatch, "not committed")
    for f in (lambda: hle_eval.run("test"), lambda: hle_match.write("test")):
        with pytest.raises(SystemExit, match="refusing the test split"):
            f()


def test_fast_metrics_equal_the_reference():
    import numpy as np

    from itemtriage import hle_eval, rank
    rng = np.random.RandomState(0)
    for _ in range(50):
        n = rng.randint(20, 80)
        a, b, y = rng.randint(0, 5, n) / 5, rng.randint(0, 3, n) / 3, np.r_[1, rng.randint(0, 2, n - 1)]
        p, ap = hle_eval.fast_metrics(hle_eval.dense(a, b), y, rank.budget_k(n, 0.1))
        assert p == pytest.approx(rank.precision_at(y, a, b, 0.1)) and ap == pytest.approx(rank.average_precision(y, a, b))


def test_base_rate_subsets(monkeypatch):
    import numpy as np

    from itemtriage import hle_eval
    assert hle_eval.n_positives(402, 366) == 45
    y = np.r_[np.zeros(90, int), np.ones(60, int)]
    perfect, flat = (y.astype(float), np.zeros(150)), (np.zeros(150), np.zeros(150))
    monkeypatch.setattr(hle_eval, "N_SUBSETS", 20)
    monkeypatch.setattr(hle_eval.evaluate, "N_BOOT", 50)
    r = hle_eval.base_rate_eval(y, {"p": perfect, "f": flat}, [("p", "f")])
    assert r["positives_per_subset"] == 10
    assert r["scorers"]["p"]["precision_0.1"]["est"] == 1 and r["scorers"]["f"]["precision_0.1"]["est"] == pytest.approx(0.1)
    assert hle_eval.decision(r["paired"]["p-f"]["precision_0.1"]) == "holds"


def test_match_run_handles_samples_without_an_answer(panel):
    hle_panel.run("muse-spark", ["d1"], n=2)
    p = hle_panel.raw_path("muse-spark")
    rows = [json.loads(x) for x in p.read_text().splitlines()]  # written in completion order, not sample order
    rows = [{**r, "text": "", "finish_reason": "length"} if r["sample"] == 1 else r for r in rows]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    df = hle_match.run(["d1"])
    assert dict(zip(df["sample"], df["cluster"])) == {0: 0, 1: -1} and "answer" not in df


def test_verifier_runs_once_per_undecided_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(hle_match, "VERDICTS", tmp_path / "v.jsonl")
    calls = []

    def verifier(q, ref, ans):
        calls.append((ref, ans))
        return True, "A"

    assert hle_match.judge(ITEM, "a", "A ", {}, verifier) is True and not calls
    assert hle_match.judge(ITEM, "a", "b", {}, verifier) is True
    assert hle_match.judge(ITEM, "a", "b", hle_match.verdicts(), None) is True and calls == [("a", "b")]
    with pytest.raises(SystemExit):
        hle_match.judge(ITEM, "a", "c", {}, None)


def test_run_stops_at_once_when_the_account_is_restricted(panel, monkeypatch):
    calls = []

    def post(*a, **k):
        calls.append(1)
        return {"error": {"message": "Your access has been restricted due to repeated policy violations."}}, 0.0

    monkeypatch.setattr(hle_panel.panel_openrouter, "post", post)
    monkeypatch.setattr(hle_panel, "WORKERS", 1)
    items = [{**ITEM, "item_id": str(i), "item_hash": str(i)} for i in range(300)]
    with pytest.raises(SystemExit, match="restricted"):
        hle_panel.run_items("mistral-large-3", items, "sample", hle_panel.SETTING, 1)
    assert len(calls) < 50


def test_evaluation_refuses_missing_samples(tmp_path, monkeypatch):
    from itemtriage import hle_eval

    c = pd.read_parquet(hle_match.CLUSTERS)
    dev = hle_data.split_ids("dev")
    c[c["item_id"].isin(dev)].iloc[1:].to_parquet(tmp_path / "c.parquet")
    monkeypatch.setattr(hle_match, "CLUSTERS", tmp_path / "c.parquet")
    with pytest.raises(SystemExit, match="finish hle-sample"):
        hle_eval.frame("dev", "own")


def test_a_refused_question_is_never_sent_again(panel, monkeypatch):
    sent = []

    def post(url, key, body, timeout):
        sent.append(1)
        return {"error": {"message": "The response was filtered due to the prompt triggering our content management policy."}}, 0.0

    monkeypatch.setattr(hle_panel.panel_openrouter, "post", post)
    item = [{**ITEM}]
    hle_panel.run_items("mistral-large-3", item, "sample", hle_panel.SETTING, 1)
    assert len(sent) == 1
    hle_panel.run_items("mistral-large-3", item, "sample", hle_panel.SETTING, 3)
    hle_panel.run_items("mistral-large-3", item, "verify", hle_panel.SETTING, 1)
    r = hle_panel.rows("mistral-large-3")
    assert len(sent) == 1 and len(r) == 4 and all(hle_panel.usable(x) and not x["text"] for x in r)
