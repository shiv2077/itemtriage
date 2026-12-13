import json

from itemtriage import costs, hle_panel, panel_openrouter, paths


def test_api_spend_splits_providers_and_stages(tmp_path, monkeypatch):
    orr, oai = tmp_path / "or.jsonl", tmp_path / "oai.jsonl"
    orr.write_text("\n".join(json.dumps(r) for r in [{"purpose": "mc:full", "cost_usd": 0.5},
                                                      {"purpose": "study3:codegen", "cost_usd": 0.25},
                                                      {"purpose": "mc:full", "cost_usd": None}]) + "\n")
    oai.write_text(json.dumps({"purpose": "study3:codegen:1", "cost_usd": 0.1}) + "\n"
                   + json.dumps({"purpose": "mc:full", "cost_usd": 2.0}) + "\n")
    monkeypatch.setattr(panel_openrouter, "CALLS", orr)
    monkeypatch.setattr(costs, "CALLS", oai)
    s4 = tmp_path / "s4.jsonl"
    s4.write_text("\n".join(json.dumps({"provider": "meta", "purpose": "dev", "cost_usd": c, "error": c is None,
                                        "output_tokens": 10, "reasoning_tokens": 8}) for c in (0.5, None)) + "\n")
    monkeypatch.setattr(hle_panel, "CALLS", s4)
    monkeypatch.setattr(costs, "spent", lambda: {"total_usd": 9.0})
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    o = costs.api_spend()
    assert o["openrouter"]["by_stage"] == {"stage2": 0.5, "stage4": 0.25}
    assert o["openai"]["by_stage"] == {"stage4": 0.1}
    assert o["openai"]["repo_total_including_before_study3"] == 9.0
    assert json.loads((tmp_path / "results" / "api_spend.json").read_text()) == o
    m = o["study4"]["meta"]
    assert (m["usd"], m["calls"], m["failed_calls"], m["reasoning_tokens"], m["cap_usd"]) == (0.5, 2, 1, 16, 90.0)
