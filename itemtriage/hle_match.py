"""Study 4 answer matching: groups each item's sampled answers into clusters. Label-free.

Exact matches after normalisation join directly. Other pairs go to opencompass/CompassVerifier-3B, run locally in
8-bit at batch size 1. It sees the question (first 1,024 tokens), a reference answer and the short extracted
answer, never the model's reasoning. Verdicts are cached under data/itemtriage/raw/. The tracked output,
data/itemtriage/hle/clusters.parquet, holds cluster numbers only and no question or answer text.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter

import pandas as pd

from . import hle_data, hle_panel, paths

VERIFIER = "opencompass/CompassVerifier-3B"
VERIFIER_REVISION = "27d6d660bdf6c2b8a9f45906d4b76c508af65ab0"
VERDICTS = paths.RAW / "hle_verifier.jsonl"
CLUSTERS = hle_data.DIR / "clusters.parquet"
META = hle_data.DIR / "items_meta.parquet"
KEY, UNPARSED = 0, -1
QUESTION_TOKENS, ANSWER_CHARS = 1024, 400
# CV_PROMPT from github.com/open-compass/CompassVerifier (src/prompts.py), unchanged.
PROMPT = (paths.ROOT / "itemtriage" / "hle_verifier_prompt.txt").read_text()

WRAP = re.compile(r"\\(?:text|textbf|mathrm|mathbf|mathit|operatorname|boxed)\s*\{([^{}]*)\}")


def normalise(s: str) -> str:
    """Case, whitespace, LaTeX wrappers, outer punctuation and number format."""
    s = str(s).strip()
    prev = None
    while prev != s:
        prev, s = s, WRAP.sub(r"\1", s)
    s = re.sub(r"\\[,;:! ]|\\left|\\right|\$|\\\(|\\\)|\\\[|\\\]", "", s).replace("\\dfrac", "\\frac").replace("\u2212", "-")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s.lower())
    s = re.sub(r"\s+", "", s).strip(".,;:!\"'`*")
    if re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)", s):
        s = format(float(s), ".12g")
    return s


def letter(s: str) -> str | None:
    """The option letter of a multiple-choice answer: "D", "(D)", "D. Magnesium"."""
    m = re.match(r"^\W*(?:option\s+|answer\s+)?([A-Z])(?:\W|$)", str(s).strip(), re.I)
    return m.group(1).upper() if m else None


def exact(a: str, b: str, multiple_choice: bool) -> bool | None:
    """True or False when the rule decides, None when the pair needs the verifier."""
    if normalise(a) == normalise(b):
        return True
    if multiple_choice and letter(a) and letter(b):
        return letter(a) == letter(b)
    return None


def pair_id(item: dict, ref: str, ans: str) -> str:
    return hashlib.sha256(json.dumps([item["item_hash"], ref, ans, VERIFIER_REVISION]).encode()).hexdigest()[:20]


def verdicts() -> dict[str, bool]:
    if not VERDICTS.exists():
        return {}
    return {r["pair"]: r["match"] for r in map(json.loads, filter(str.strip, VERDICTS.read_text().splitlines()))}


class Verifier:
    """CompassVerifier in 8-bit. Use inside gpu.GpuLock."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tok = AutoTokenizer.from_pretrained(VERIFIER, revision=VERIFIER_REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            VERIFIER, revision=VERIFIER_REVISION, device_map={"": 0}, dtype=torch.float16,
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True)).eval()

    def __call__(self, question: str, ref: str, ans: str) -> tuple[bool, str]:
        import torch

        q = self.tok.decode(self.tok(question, add_special_tokens=False)["input_ids"][:QUESTION_TOKENS])
        text = PROMPT.format(question=q, gold_answer=ref[:ANSWER_CHARS], llm_response=ans[:ANSWER_CHARS])
        x = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True).to(0)
        with torch.inference_mode():
            y = self.model.generate(**x, max_new_tokens=8, do_sample=False)
        out = self.tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return out.upper().startswith(("A", "CORRECT")), out


def judge(item: dict, ref: str, ans: str, cache: dict, verifier) -> bool:
    """Same answer? The exact rule first, then one cached verifier call."""
    e = exact(ref, ans, item["answer_type"] == "multipleChoice")
    if e is not None:
        return e
    pid = pair_id(item, ref, ans)
    if pid not in cache:
        if verifier is None:
            raise SystemExit("a pair has no cached verdict; run hle-match on the GPU")
        cache[pid], out = verifier(item["question"], ref, ans)
        with open(VERDICTS, "a") as fh:
            fh.write(json.dumps({"pair": pid, "item_id": item["item_id"], "ref": ref, "ans": ans, "match": cache[pid],
                                 "output": out}) + "\n")
    return cache[pid]


def cluster(item: dict, answers: list[str | None], same) -> list[int]:
    """Cluster number per answer: 0 matches the key, 1.. are non-key clusters, -1 has no parseable answer.

    Answers are placed most frequent first. Each joins the first cluster whose first member it matches."""
    reps, place = [], {}
    count = Counter(a for a in answers if a is not None)
    for a in sorted(count, key=lambda a: (-count[a], a)):
        if same(item["key"], a):
            place[a] = KEY
            continue
        for j, r in enumerate(reps, 1):
            if same(r, a):
                place[a] = j
                break
        else:
            reps.append(a)
            place[a] = len(reps)
    return [UNPARSED if a is None else place[a] for a in answers]


def samples(ids: set[str], setting: str = hle_panel.SETTING) -> pd.DataFrame:
    """Cached panel samples, one row per item, model and sample number."""
    out = {}
    for slug in hle_panel.PANEL:
        m = hle_panel.MODELS[slug]
        for r in hle_panel.rows(slug):
            if (hle_panel.usable(r) and r["kind"] == "sample" and r["setting"] == setting and r["model"] == m["model"]
                    and r["prompt_version"] == hle_panel.PROMPT_VERSION and r["item_id"] in ids):
                out[(r["item_id"], slug, r["sample"])] = {
                    "item_id": r["item_id"], "model": slug, "sample": r["sample"], "cost_usd": r["cost_usd"] or 0.0,
                    "answer": hle_panel.final_answer(r["text"]), "hit_cap": r["finish_reason"] == "length"}
    return pd.DataFrame(out.values()).sort_values(["item_id", "model", "sample"]).reset_index(drop=True)


def run(ids: list[str], verifier=None) -> pd.DataFrame:
    df, cache = samples(set(ids)), verdicts()
    items = {i["item_id"]: i for i in hle_data.items(ids)}
    parts = []
    for iid, g in df.groupby("item_id", sort=True):
        it = items[iid]
        answers = [None if pd.isna(a) else a for a in g["answer"]]  # pandas stores a missing string as NaN
        g = g.assign(cluster=cluster(it, answers, lambda r, a, it=it: judge(it, r, a, cache, verifier)))
        parts.append(g.drop(columns="answer"))
    return pd.concat(parts, ignore_index=True)


def meta(ids: list[str]) -> pd.DataFrame:
    """Per item: question length, and the single verifier's risk and cost. No text."""
    m = hle_panel.MODELS[hle_panel.JUDGE]["model"]
    v = {r["item_id"]: r for r in hle_panel.rows(hle_panel.JUDGE) if hle_panel.usable(r) and r["kind"] == "verify"
         and r["model"] == m and r["setting"] == hle_panel.JUDGE_SETTING and r["prompt_version"] == hle_panel.VERIFY_VERSION}
    return pd.DataFrame([{"item_id": i["item_id"], "length": len(i["question"]),
                          "verifier_risk": hle_panel.verdict(v[i["item_id"]]["text"]) if i["item_id"] in v else None,
                          "verifier_cost_usd": (v[i["item_id"]]["cost_usd"] or 0.0) if i["item_id"] in v else None}
                         for i in hle_data.items(ids)]).astype({"verifier_risk": float, "verifier_cost_usd": float})


def _merge(path, new: pd.DataFrame, by: list[str]) -> None:
    """Replace the rows of the items in `new` and keep the rest."""
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old["item_id"].isin(new["item_id"])], new])
    new.sort_values(by).reset_index(drop=True).to_parquet(path, index=False)


def write(split: str, verifier=None) -> dict:
    if split == "test":
        hle_data.require_prereg()
    ids = hle_data.split_ids(split)
    c, n0 = run(ids, verifier), len(ids) * len(hle_panel.PANEL) * hle_panel.N_SAMPLES
    _merge(CLUSTERS, c, ["item_id", "model", "sample"])
    _merge(META, meta(ids), ["item_id"])
    return {"samples": len(c), "expected": n0, "unparsed": int((c["cluster"] == UNPARSED).sum()),
            "verifier_pairs": len(verdicts())}
