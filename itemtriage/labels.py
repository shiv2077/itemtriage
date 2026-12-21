"""The only reader of data/itemtriage/labels.parquet. Callers must be on the allowlist.

Scorers, prompts and panel runners are not on it. The allowlist is a guard against mistakes, not a security
boundary: `caller` is a plain string. What enforces isolation is the AST test in
tests/itemtriage/test_prompts_and_isolation.py, which fails if a label-free module imports this loader or names
the label file.
"""

from __future__ import annotations

import inspect

import pandas as pd

from . import paths

ALLOWED_CALLERS = ("itemtriage.splits", "itemtriage.evaluate", "itemtriage.calibrate", "itemtriage.supervised",
                   "itemtriage.gates", "itemtriage.audit", "itemtriage.human", "itemtriage.findings",
                   "itemtriage.explore", "itemtriage.study2", "itemtriage.api_point",
                   "itemtriage.subjects", "itemtriage.allocate",
                   "itemtriage.stronger", "itemtriage.stage2", "itemtriage.code_eval", "itemtriage.hle_eval",
                   "itemtriage.study4_extras", "itemtriage.filter_enrichment",
                   "itemtriage.strong_verifier")


def load(caller: str | None = None) -> pd.DataFrame:
    mod = caller or inspect.getmodule(inspect.stack()[1].frame).__name__
    if not (mod in ALLOWED_CALLERS or mod.startswith("tests.") or mod.startswith("test_")):
        raise PermissionError(f"{mod} may not read labels; allowed: {ALLOWED_CALLERS}")
    return pd.read_parquet(paths.LABELS)


def load_gsm8k(caller: str | None = None) -> pd.DataFrame:
    """Platinum GSM8K labels (Study 2 replication). Same allowlist as load()."""
    mod = caller or inspect.getmodule(inspect.stack()[1].frame).__name__
    if not (mod in ALLOWED_CALLERS or mod.startswith("tests.") or mod.startswith("test_")):
        raise PermissionError(f"{mod} may not read labels; allowed: {ALLOWED_CALLERS}")
    from .matrix import GSM_LABELS

    return pd.read_parquet(GSM_LABELS)


def load_code(caller: str | None = None) -> pd.DataFrame:
    """Study 3 code labels from EvalPlus evidence and the planted errors. Same allowlist as load()."""
    mod = caller or inspect.getmodule(inspect.stack()[1].frame).__name__
    if not (mod in ALLOWED_CALLERS or mod.startswith("tests.") or mod.startswith("test_")):
        raise PermissionError(f"{mod} may not read labels; allowed: {ALLOWED_CALLERS}")
    from .code_labels import LABELS

    return pd.read_parquet(LABELS)


def load_hle(caller: str | None = None) -> pd.DataFrame:
    """Study 4 labels from HLE-Verified. Same allowlist as load()."""
    mod = caller or inspect.getmodule(inspect.stack()[1].frame).__name__
    if not (mod in ALLOWED_CALLERS or mod.startswith("tests.") or mod.startswith("test_")):
        raise PermissionError(f"{mod} may not read labels; allowed: {ALLOWED_CALLERS}")
    from .hle_labels import LABELS

    return pd.read_parquet(LABELS)
