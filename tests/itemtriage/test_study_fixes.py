"""Study code: subject-cluster bootstrap, freeze hashes, NaN mutation, the recorded allocation choice, API cost per
panel, cached IRT fits, extras and packaging."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itemtriage import allocate, code_data, code_eval, code_exec, code_scores, codegen, costs, evaluate, paths, stronger

ROOT = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------ B: subject-cluster bootstrap
def test_cluster_indices_resample_whole_subjects():
    g = np.array(["b", "a", "a", "c", "a", "b"])
    idx = evaluate.cluster_indices(g)
    assert len(idx) == 2000
    for ix in idx[:50]:
        n = np.bincount(ix, minlength=6)
        assert n[1] == n[2] == n[4] and n[0] == n[5] and n[1] + n[0] + n[3] == 3     # whole subjects, three draws
    assert all((a == b).all() for a, b in zip(idx, evaluate.cluster_indices(g)))


def test_clustered_errors_give_a_wider_interval_than_item_resampling():
    subj = np.repeat([f"s{i}" for i in range(20)], 30)
    y = (subj == "s0").astype(float)
    s = y + np.random.RandomState(0).normal(0, 0.1, len(y))
    S = {"conf_w": (s, s), "length": (np.arange(len(y), dtype=float), s)}
    c = evaluate.subject_cluster(y, S, subj, [])
    item = evaluate.evaluate_scorers(y, S, evaluate.boot_indices(len(y)), [])
    w = lambda d: d["hi"] - d["lo"]  # noqa: E731
    assert w(c["scorers"]["conf_w"]["precision_0.1"]) > 2 * w(item["scorers"]["conf_w"]["precision_0.1"])
    assert c["subjects"] == 20 and "conf_w-length" in c["paired_precision_diff"]


def test_every_study1_scorer_has_both_intervals():
    o = json.loads(evaluate.EVAL_OUT.read_text())
    c = o["subject_cluster"]
    assert set(c["scorers"]) == set(o["scorers_evaluated"]) == set(o["classes"]["primary"]["scorers"])
    assert c["resamples"] == 2000 and c["seed"] == 42
    for k in o["scorers_evaluated"]:
        assert c["scorers"][k]["precision_0.1"]["est"] == o["classes"]["primary"]["scorers"][k]["precision_0.1"]["est"]
    for f in ("reports/itemtriage_h1.md", "docs/RESULTS.md"):
        text = (ROOT / f).read_text()
        assert "subject-cluster" in text and "`conf_w` minus `length`" in text


# ------------------------------------------------------------------ C: README wording
def test_readme_states_h7_to_h10_and_claims_no_test_against_random():
    from itemtriage import report

    text = (ROOT / "README.md").read_text()
    for h in ("(H7)", "(H8)", "(H9)", "(H10)"):
        assert h in text
    r = json.loads(code_eval.OUT.read_text())["results"]
    for p in ("local", "local_api"):
        v = report.hypothesis(r[p]["planted"]["paired_precision_diff"]["consensus-solve_rate"])
        assert v in next(x for x in text.splitlines() if "(H9)" in x)
    assert "beats random" not in text and text.lower().count("whole subjects resampled") >= 2
    for start in ("panel", "routing"):
        block = text.split(f"<!-- {start}:start -->")[1].split("<!--")[0]
        assert "exploratory" in block.lower().split("|")[0]


# ------------------------------------------------------------------ D6: the freeze covers the data
@pytest.mark.parametrize("mod, name", [(code_eval, "PREREG"), (codegen, "GENERATIONS"), (code_exec, "SAMPLES")])
def test_the_freeze_refuses_changed_inputs(mod, name, tmp_path, monkeypatch):
    assert code_eval.frozen()["prereg_sha256"]
    changed = tmp_path / getattr(mod, name).name
    changed.write_bytes(getattr(mod, name).read_bytes() + b"\n")
    monkeypatch.setattr(mod, name, changed)
    with pytest.raises(SystemExit, match="differs from the frozen"):
        code_eval.frozen()


# ------------------------------------------------------------------ D7: no mutation site
def test_a_task_without_a_mutation_site_is_nan_and_ranks_last():
    df = pd.DataFrame({"mutation": [np.nan, 0.5, 0.0], "mutation_defined": [False, True, True], "consensus": [0.9, 0.1, 0.2],
                       "hash": [0.1, 0.2, 0.3], "solve_rate": [0.0, np.nan, 0.0]})
    s1, s2 = code_scores.keys(df, "mutation")
    assert s1.tolist() == [0.0, 0.5, 0.0] and s2[0] > s2[2]
    with pytest.raises(ValueError, match="undefined"):
        code_scores.keys(df, "solve_rate")


def test_the_study3_frame_stores_nan_where_mutation_is_undefined():
    df = code_scores.build(["coder-1.5b"], code_data.items3()[:120])
    assert (~df["mutation_defined"]).any() and (df["mutation"].isna() == ~df["mutation_defined"]).all()


# ------------------------------------------------------------------ D8: the choice comes from a structured file
@pytest.mark.parametrize("recorded", [None, "mean_conf_w"])
def test_allocation_test_needs_the_recorded_choice(recorded, tmp_path, monkeypatch):
    out = tmp_path / "allocation.json"
    if recorded:
        out.write_text(json.dumps({"chosen": recorded}))
    monkeypatch.setattr(allocate, "OUT", out)
    f = pd.DataFrame({"item_id": ["a", "b"], "flaw_primary": [1.0, 0.0], "fold": ["validation", "test"]})
    monkeypatch.setattr(allocate.evaluate, "frame", lambda caller: f)
    monkeypatch.setattr(allocate, "confident_other", lambda ids: np.zeros(len(ids)))
    prec = {"mean_conf_w": 0.1, "share_above_p90": 0.2, "share_confident_other": 0.1}
    monkeypatch.setattr(allocate, "evaluate_fold", lambda t, est, b, pairs: {
        "policies": {f"alloc:{e}": {"precision": {"est": prec[e]}} for e in est}})
    with pytest.raises(SystemExit, match="validation choice"):
        allocate.run(test=True)
    assert allocate.run()["chosen"] == "share_above_p90"
    assert "test" in allocate.run(test=True)


# ------------------------------------------------------------------ D9: API cost belongs to the panel
def test_a_local_panel_has_no_api_cost(tmp_path, monkeypatch):
    log = tmp_path / "calls.jsonl"
    log.write_text("".join(json.dumps({"model": m, "purpose": "mc:full", "cost_usd": c}) + "\n"
                           for m, c in (("gpt-4o", 0.2), ("gpt-4o", 0.4), ("gpt-4o-mini", 0.1))))
    monkeypatch.setattr(costs, "CALLS", log)
    assert evaluate.api_cost_per_item(["qwen2.5-3b"]) == {"mc": 0.0, "ptrue": 0.0}
    assert evaluate.api_cost_per_item(["gpt-4o"])["mc"] == pytest.approx(0.3)
    o = json.loads(evaluate.EVAL_OUT.read_text())
    assert all(v["api_usd_per_item"] == 0 for v in o["cost"]["per_scorer"].values())


# ------------------------------------------------------------------ D10: cached IRT fits
def test_stronger_reads_the_cached_fit_and_refuses_a_stale_one(tmp_path, monkeypatch):
    monkeypatch.setattr(stronger, "IRT_SCORES", tmp_path / "irt.parquet")
    fits = []
    sc = pd.DataFrame({"conf": [0.1, 0.2], "conf_w": [0.3, 0.4], "disagree": [0.0, 1.0]}, index=pd.Index(["a", "b"], name="item_id"))

    def scores(models, pr, irt):
        fits.append(irt)
        return sc

    monkeypatch.setattr(stronger, "panel_scores", scores)
    first = stronger.irt_scores("p", ["m"], None, False)
    again = stronger.irt_scores("p", ["m"], None, False)
    assert fits == [True, False] and (first["conf_w"] == again["conf_w"]).all()
    stronger.irt_scores("q", ["m"], None, False)
    assert set(pd.read_parquet(stronger.IRT_SCORES)["panel"]) == {"p", "q"}
    sc = sc.assign(conf=[0.1, 0.3])
    with pytest.raises(SystemExit, match="--refit-irt"):
        stronger.irt_scores("p", ["m"], None, False)
    stronger.irt_scores("p", ["m"], None, True)
    assert fits[-1] is True


def test_the_committed_fit_holds_both_panels():
    d = pd.read_parquet(stronger.IRT_SCORES)
    assert {"local6", "openrouter"} == set(d["panel"]) and d["conf_w"].notna().all()


# ------------------------------------------------------------------ D11 and D2: extras and the wheel
def test_h2_extra_has_h5py():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert any(x.startswith("h5py") for x in extras["h2"])


def test_the_wheel_ships_the_pricing_file_and_the_sandbox_harness(tmp_path):
    src = tmp_path / "src"
    for d in ("itemtriage", "routing", "config"):
        shutil.copytree(ROOT / d, src / d, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / f, src / f)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q", "-w", str(tmp_path), str(src)],
                   check=True, capture_output=True, text=True)
    names = set(zipfile.ZipFile(next(tmp_path.glob("*.whl"))).namelist())
    assert {"routing/config/pricing.json", "routing/config/models.json", "itemtriage/sandbox_harness.py"} <= names


# ------------------------------------------------------------------ D12: a claim about code_exec._params that is wrong
def test_params_match_the_reference_on_every_real_task():
    """The claim: _params returns [] on HumanEval prompts, so the first_arg null submission never runs."""
    import ast

    items = code_data.items3()
    human = [t for t in items if t["dataset"] == "humaneval"]
    assert len(human) == 164 and all(code_exec._params(t) for t in items)
    for t in human:
        fn = next(n for n in ast.walk(ast.parse(t["reference"])) if isinstance(n, ast.FunctionDef) and n.name == t["entry_point"])
        assert code_exec._params(t) == [a.arg for a in fn.args.args], t["task_id"]
        assert f"return {fn.args.args[0].arg}" in code_exec.null_solution(t, "first_arg")


def test_the_new_sandbox_reproduces_study_3():
    r = json.loads((paths.RESULTS / "sandbox_recheck.json").read_text())
    assert r["samples"]["samples"] == 17730
    assert r["samples"]["status_changed_by_task"] == {} and r["samples"]["tasks_where_pass_changed"] == []
    assert r["checks"]["tasks_changed"] == r["mutation"]["tasks_changed"] == []
    attacks = r["checks"]["attack_submissions"]
    assert len(attacks) == 6 and all(a == {"run": 591, "passed": []} for a in attacks.values())
    assert len(r["hypotheses"]) == 6 and all(h["same"] for h in r["hypotheses"].values())
