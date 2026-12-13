"""Study 4 scorers. Label-free, higher means the key is more likely wrong.

With n samples per item over the whole panel and cluster 0 holding the answers that match the key:
disagree is the share outside cluster 0, consensus_against_key the share in the largest non-key cluster, scatter
the entropy of the cluster shares over log n. hard_vs_broken is consensus_against_key minus the key's own share: how far
the panel prefers one other answer to the key. A sample with no parseable answer follows UNPARSED_RULE.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter

import numpy as np
import pandas as pd

from .hle_match import KEY, UNPARSED

RULES = ("own", "singletons", "exclude")
SEED = 42
UNPARSED_RULE = "own"  # fixed on dev
BEST = "disagree"  # the best panel scorer on dev
TIES = {"disagree": "random", "consensus_against_key": "disagree", "scatter": "disagree", "hard_vs_broken": "disagree",
        "length": "random", "random": "random", "single_verifier": "random"}


def hashed(item_id: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{item_id}".encode()).hexdigest()[:12], 16) / 16 ** 12


def item_scores(clusters: list[int], rule: str) -> dict[str, float]:
    """rule, for samples with no parseable answer: `own` puts them in one cluster that counts as disagreement but
    never as consensus, `singletons` gives each its own such cluster, `exclude` drops them."""
    n_un = sum(c == UNPARSED for c in clusters)
    c = Counter(x for x in clusters if x != UNPARSED)
    n = sum(c.values()) if rule == "exclude" else len(clusters)
    if n == 0:
        return {"disagree": 0.0, "consensus_against_key": 0.0, "scatter": 0.0, "hard_vs_broken": 0.0}
    top = max((v for k, v in c.items() if k != KEY), default=0) / n
    sizes = list(c.values()) + {"own": [n_un] if n_un else [], "singletons": [1] * n_un, "exclude": []}[rule]
    h = -sum(s / n * math.log(s / n) for s in sizes) / math.log(n) if n > 1 else 0.0
    h = max(h, 0.0)
    key = c.get(KEY, 0) / n
    return {"disagree": 1 - key, "consensus_against_key": top, "scatter": h, "hard_vs_broken": top - key}


def table(clusters: pd.DataFrame, rule: str) -> pd.DataFrame:
    """One row per item with the four panel scorers and the seeded random control."""
    return pd.DataFrame([{"item_id": i, **item_scores(g["cluster"].tolist(), rule), "random": hashed(i)}
                         for i, g in clusters.groupby("item_id", sort=True)])


def keyed(t: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(score, tie key), both rounded so that float error never breaks a tie."""
    return t[name].to_numpy(float).round(9), t[TIES[name]].to_numpy(float).round(9)
