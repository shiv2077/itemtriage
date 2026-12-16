"""Study 4 extras, exploratory. Not part of PREREG_4.

a. Two more judges, from Mistral and Meta, read the routing test answers under routing's own rubric. Their verdicts are
   compared with the two-judge consensus and with the human labels.
b. Study 4's single-verifier prompt runs with the Mistral model on every MMLU-Redux test item with a primary label, and
   is compared with Study 1's local panel at the same review budget.

Calls share hle_panel's client, cache and cost gate. The tracked verdicts hold no question or answer text. Labels join
only in routing_rejudge and mmlu_verifier. Writes results/itemtriage/study4_extras.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from routing import data as rdata
from routing import judge, stats
from routing.agreement import _kappa
from routing.label_tool import human_path

from . import evaluate, hle_eval, hle_panel, hle_scores, ingest, panel_api, paths, scorers, stronger, study2

OUT = paths.RESULTS / "study4_extras.json"
JUDGED = paths.DATA / "study4_routing_verdicts.parquet"
VERIFIED = paths.DATA / "study4_mmlu_verdicts.parquet"
JUDGES = ("mistral-large-3", "muse-spark")
VERIFIER = "mistral-large-3"
LABEL = "Exploratory, post-unblinding: run in December 2026, outside PREREG_4."
PAIRS = (("verifier", "local5:conf_w"), ("verifier", "gpt4o_panel:conf"))


def judge_items() -> list[dict]:
    """The routing test answers, as judge prompts. Reads no label and no routing score."""
    q = rdata.read_questions("test").set_index("qid")
    g = rdata.read_generations("test")
    g = g[g["role"].isin(judge.JUDGED_ROLES)]
    out = []
    for r in g.itertuples():
        text = judge.RUBRIC + "\n\n" + judge.user_message(q.loc[r.qid, "question"], q.loc[r.qid, "reference_answer"], r.answer_text)
        out.append({"item_id": f"{r.qid}|{r.model}", "item_hash": ingest.text_hash(text, []), "question": text})
    return out


def mmlu_items(ids: list[str]) -> list[dict]:
    it = pd.read_parquet(paths.ITEMS).set_index("item_id").loc[ids]
    out = []
    for i, r in it.iterrows():
        opts = [f"{paths.LETTERS[j]}. {o}" for j, o in enumerate(r["options"])]
        q, k = r["question"] + "\n" + "\n".join(opts), opts[int(r["key_index"])]
        out.append({"item_id": i, "item_hash": ingest.text_hash(q, [k]), "question": q, "key": k})
    return out


def test_frame() -> pd.DataFrame:
    f = evaluate.frame(caller="itemtriage.study4_extras")
    return f[(f["fold"] == "test") & f["flaw_primary"].notna()].sort_values("item_id").reset_index(drop=True)


def sample(part: str) -> list[dict]:
    """The API calls of one part, with routing's 300-item pilot rule: the first 300 calls are checked before the rest."""
    if part == "routing":
        items, jobs = judge_items(), [(s, "judge", "judge") for s in JUDGES]
    else:
        items, jobs = mmlu_items(test_frame()["item_id"].tolist()), [(VERIFIER, "verify_mc", hle_panel.SETTING)]
    out = []
    for slug, kind, setting in jobs:
        for batch in (items[:300], items):
            out.append(hle_panel.run_items(slug, batch, kind, setting, 1, f"extra:{kind}"))
            if out[-1]["errors"] > 0.1 * len(batch):
                raise SystemExit(f"{slug} {kind}: {out[-1]['errors']} errors; not going on")
    return out


def cached(slug: str, kind: str, items: list[dict]) -> dict[str, dict]:
    """item_id -> cached response. Items with identical text share one."""
    m = hle_panel.MODELS[slug]["model"]
    by = {r["item_hash"]: r for r in hle_panel.rows(slug) if r["kind"] == kind and r["model"] == m and hle_panel.usable(r)
          and r["prompt_version"] == hle_panel.VERSIONS[kind]}
    missing = [i["item_id"] for i in items if i["item_hash"] not in by]
    if missing:
        raise SystemExit(f"{slug} {kind}: {len(missing)} items have no response; run `hle-extras --sample` again")
    return {i["item_id"]: by[i["item_hash"]] for i in items}


def collect() -> None:
    """Rebuild the two tracked verdict files from the raw cache."""
    items, rows = judge_items(), []
    for s in JUDGES:
        for iid, r in cached(s, "judge", items).items():
            qid, model = iid.split("|")
            rows.append({"qid": qid, "model": model, "judge": s, "verdict": judge.parse(r["text"])[0],
                         "parsed": "VERDICT" in r["text"].upper(), "cost_usd": r["cost_usd"]})
    pd.DataFrame(rows).sort_values(["qid", "model", "judge"]).reset_index(drop=True).to_parquet(JUDGED, index=False)
    items = mmlu_items(test_frame()["item_id"].tolist())
    v = pd.DataFrame([{"item_id": i, "risk": hle_panel.verdict(r["text"]), "cost_usd": r["cost_usd"]}
                      for i, r in cached(VERIFIER, "verify_mc", items).items()])
    v.astype({"risk": float}).sort_values("item_id").reset_index(drop=True).to_parquet(VERIFIED, index=False)


def agree(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.align(b, join="inner")
    x, y = a.to_numpy(), b.to_numpy()
    return {"n": len(x), "agreement": stats.wilson(int((x == y).sum()), len(x)), "kappa": stats.boot(_kappa, x, y)}


def routing_rejudge() -> dict:
    v = pd.read_parquet(JUDGED)
    j = {s: g.set_index(["qid", "model"])["verdict"] for s, g in v.groupby("judge")}
    cons = rdata.consensus(rdata.read_labels("test")).set_index(["qid", "model"])["label"]
    h = pd.read_csv(human_path("test"), dtype=str, keep_default_na=False).drop_duplicates("qid", keep="last")
    h = h.assign(model=rdata.models_config()["cheap"]).set_index(["qid", "model"])["verdict"]
    return {"answers": int(len(cons)), "unparsed": {s: int((~v.loc[v["judge"] == s, "parsed"]).sum()) for s in j},
            "with_consensus": {s: agree(x, cons) for s, x in j.items()},
            "with_human": {**{s: agree(x, h) for s, x in j.items()}, "consensus": agree(cons, h)},
            "between_new_judges": agree(*j.values()),
            "usd": {s: float(v.loc[v["judge"] == s, "cost_usd"].sum()) for s in j}}


def mmlu_verifier() -> dict:
    t = test_frame()
    ids = t["item_id"].to_numpy()
    v = pd.read_parquet(VERIFIED).set_index("item_id").loc[ids]
    api = stronger.panel_scores(list(panel_api.API_MODELS), pd.read_parquet(stronger.collect.PANEL_OUT), irt=False)
    local = pd.read_parquet(scorers.SCORES).set_index("item_id")
    tie = np.array([hle_scores.hashed(i) for i in ids])  # the same tie key as Study 4's single_verifier
    S = {"verifier": evaluate.composite(v["risk"].fillna(hle_eval.NO_VERDICT).to_numpy(float).round(9), tie),
         "local5:conf_w": stronger.keyed(local, "conf_w", ids), "gpt4o_panel:conf": stronger.keyed(api, "conf", ids)}
    c = study2.Ctx(t["flaw_primary"].to_numpy(float), None, t["subject"].to_numpy())
    res, raw = stronger.metric_block(t, S, c)
    nv = "virology_excluded_0.1"
    for k in S:
        res[k][nv] = study2.ci(raw[k][nv][0], raw[k][nv][1:])
    return {"items": len(t), "positives": int(t["flaw_primary"].sum()), "no_verdict": int(v["risk"].isna().sum()),
            "usd_per_10000_items": float(1e4 * v["cost_usd"].mean()), "scorers": res,
            "paired_precision_diff": {f"{a}-{b}": stronger.paired(raw, a, b) for a, b in PAIRS},
            "paired_virology_excluded_diff": {f"{a}-{b}": stronger.paired(raw, a, b, nv) for a, b in PAIRS}}


def run() -> dict:
    out = {"label": LABEL, "judges": {s: hle_panel.MODELS[s]["model"] for s in JUDGES},
           "verifier": hle_panel.MODELS[VERIFIER]["model"], "routing": routing_rejudge(), "mmlu": mmlu_verifier()}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    return out
