"""Study 4 extras: the prompts carry what they should, and agreement is counted on shared rows."""

import pandas as pd

from itemtriage import hle_panel, paths, study4_extras


def test_mmlu_prompt_shows_the_options_and_the_key():
    i = pd.read_parquet(paths.ITEMS)["item_id"].iloc[0]
    it = study4_extras.mmlu_items([i])[0]
    text = hle_panel.render("verify_mc", hle_panel.SETTING, it)
    assert it["question"] in text and f"Recorded key:\n{it['key']}" in text
    assert it["key"] in it["question"] and it["key"][1:3] == ". "


def test_judge_items_are_the_graded_answers_under_routings_rubric():
    items = study4_extras.judge_items()
    assert len(items) == len({i["item_id"] for i in items}) == 600
    assert hle_panel.render("judge", "judge", items[0]).startswith(study4_extras.judge.RUBRIC)
    assert hle_panel.body("mistral-large-3", "judge", "x", 0)["temperature"] == 0.0


def test_agreement_uses_only_shared_rows():
    a = pd.Series({"q1": "CORRECT", "q2": "INCORRECT", "q3": "CORRECT"})
    b = pd.Series({"q1": "CORRECT", "q2": "CORRECT", "q4": "CORRECT"})
    r = study4_extras.agree(a, b)
    assert r["n"] == 2 and r["agreement"]["est"] == 0.5
