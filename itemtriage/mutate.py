"""A small seeded AST mutator for reference solutions. Pure: it rewrites source text and never runs it.

Mutation sites, in source order: arithmetic operator swaps, comparison swaps, `and`/`or` swaps, integer constants
plus one, and removal of `not`. `mutants(src, seed, n)` returns up to n distinct mutants, sampled from all sites
with a seeded random order, so the same seed always gives the same mutants.
"""

from __future__ import annotations

import ast
import hashlib
import random

ARITH = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.FloorDiv, ast.FloorDiv: ast.Mult, ast.Div: ast.Mult,
         ast.Mod: ast.FloorDiv, ast.Pow: ast.Mult, ast.BitAnd: ast.BitOr, ast.BitOr: ast.BitAnd, ast.BitXor: ast.BitOr}
COMPARE = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
           ast.In: ast.NotIn, ast.NotIn: ast.In}
BOOL = {ast.And: ast.Or, ast.Or: ast.And}


def sites(tree: ast.AST) -> list[tuple[int, str]]:
    """(node index in ast.walk order, kind) for every mutable node."""
    out = []
    for i, n in enumerate(ast.walk(tree)):
        if isinstance(n, ast.BinOp) and type(n.op) in ARITH:
            out.append((i, "arith"))
        elif isinstance(n, ast.Compare) and type(n.ops[0]) in COMPARE:
            out.append((i, "compare"))
        elif isinstance(n, ast.BoolOp) and type(n.op) in BOOL:
            out.append((i, "bool"))
        elif isinstance(n, ast.Constant) and type(n.value) is int:
            out.append((i, "const"))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
            out.append((i, "not"))
    return out


def apply(src: str, index: int) -> str:
    """Mutate the node at position `index` of ast.walk, the order sites() uses."""
    tree = ast.parse(src)
    nodes = list(ast.walk(tree))
    target = nodes[index]
    if isinstance(target, ast.BinOp):
        target.op = ARITH[type(target.op)]()
    elif isinstance(target, ast.Compare):
        target.ops[0] = COMPARE[type(target.ops[0])]()
    elif isinstance(target, ast.BoolOp):
        target.op = BOOL[type(target.op)]()
    elif isinstance(target, ast.Constant):
        target.value = target.value + 1
    elif isinstance(target, ast.UnaryOp):
        for parent in nodes:
            for field, value in ast.iter_fields(parent):
                if value is target:
                    setattr(parent, field, target.operand)
                elif isinstance(value, list) and any(v is target for v in value):
                    setattr(parent, field, [target.operand if v is target else v for v in value])
    return ast.unparse(tree)


def mutants(src: str, seed: int, n: int, key: str = "") -> list[dict]:
    """Up to n distinct mutants of src: {index, kind, source}. Order is seeded by (seed, key)."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    base = ast.unparse(tree)
    cand = sites(tree)
    rng = random.Random(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:12], 16))
    rng.shuffle(cand)
    out, seen = [], {base}
    for i, kind in cand:
        m = apply(src, i)
        if m not in seen:
            seen.add(m)
            out.append({"index": i, "kind": kind, "source": m})
        if len(out) == n:
            break
    return out
