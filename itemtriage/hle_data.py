"""Study 4 items from HLE-Verified, at a pinned revision. Label-free: the validity fields are dropped on read.

The item under review is the original question with the original answer, text-only. HLE asks that its text stay out
of training corpora, so question and key text live only under data/itemtriage/raw/ (git-ignored). Tracked files
carry item ids, hashes and derived numbers. `require_prereg` is the one guard on the test split: sampling and
evaluation both call it.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

import pandas as pd

from . import paths

REPO = "skylenage/HLE-Verified"
REVISION = "0bc83643672d4f68a5f89998617a639d85e7318b"
SRC = paths.RAW / "hle_verified"
ITEMS = paths.RAW / "hle_items.parquet"
DIR = paths.DATA / "hle"
SPLIT = DIR / "split.json"
PREREG = paths.ROOT / "docs" / "PREREG_4.md"
FREEZE = paths.RESULTS / "prereg4_freeze.json"


def download() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(REPO, repo_type="dataset", revision=REVISION, allow_patterns=["README.md", "data/*.parquet"],
                      local_dir=SRC)


def original(rec: dict, field: str) -> str:
    """The value before HLE-Verified's revision. `original_<field>` exists only when the field was revised."""
    o = rec.get(f"original_{field}")
    return str(rec[field] if o is None or not str(o).strip() else o).strip()


def item_hash(question: str, key: str) -> str:
    return hashlib.sha256(json.dumps([question, key]).encode()).hexdigest()[:16]


def build() -> pd.DataFrame:
    """Text-only items in every subset, sorted by id. No label column is kept."""
    out = []
    for f in sorted((SRC / "data").glob("*.parquet")):
        for rec in map(json.loads, pd.read_parquet(f, columns=["json"])["json"]):
            if rec.get("image"):
                continue
            q, k = original(rec, "question"), original(rec, "answer")
            out.append({"item_id": rec["id"], "category": rec["category"], "answer_type": rec["answer_type"],
                        "question": q, "key": k, "item_hash": item_hash(q, k)})
    df = pd.DataFrame(out).sort_values("item_id").reset_index(drop=True)
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(ITEMS, index=False)
    return df


def split_ids(name: str) -> list[str]:
    return json.loads(SPLIT.read_text())["item_ids"][name]


def items(ids: list[str]) -> list[dict]:
    return pd.read_parquet(ITEMS).set_index("item_id", drop=False).loc[ids].to_dict("records")


def require_prereg() -> dict:
    """Refuse the test split unless PREREG_4.md matches its freeze file, is timestamped, and is in HEAD unchanged."""
    if not FREEZE.exists() or not PREREG.exists():
        raise SystemExit("PREREG_4 is not frozen; refusing the test split")
    f = json.loads(FREEZE.read_text())
    if hashlib.sha256(PREREG.read_bytes()).hexdigest() != f["prereg_sha256"]:
        raise SystemExit("PREREG_4.md differs from its freeze file; refusing the test split")
    if not FREEZE.with_name(FREEZE.name + ".ots").exists():
        raise SystemExit("the PREREG_4 freeze file has no OpenTimestamps proof; refusing the test split")
    if committed_sha256("docs/PREREG_4.md") != f["prereg_sha256"]:
        raise SystemExit("the frozen PREREG_4.md is not committed; refusing the test split")
    return f


def committed_sha256(rel: str) -> str | None:
    r = subprocess.run(["git", "cat-file", "blob", f"HEAD:{rel}"], cwd=paths.ROOT, capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None
