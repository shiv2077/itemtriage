"""The seeded AST mutator."""

from itemtriage import mutate

SRC = "def f(a, b):\n    if not a < b and b > 0:\n        return a + 1\n    return b * 2\n"


def test_every_site_kind_is_found_and_applied():
    kinds = {k for _, k in mutate.sites(__import__("ast").parse(SRC))}
    assert kinds == {"arith", "compare", "bool", "const", "not"}
    ms = mutate.mutants(SRC, 42, 100, "t")
    srcs = {m["source"] for m in ms}
    assert any("a - 1" in s for s in srcs) and any("a <= b" in s for s in srcs) and any(" or " in s for s in srcs)
    assert any("return a + 2" in s for s in srcs) and any("if a < b and" in s for s in srcs)
    assert all(m["source"] != mutate.ast.unparse(mutate.ast.parse(SRC)) for m in ms)


def test_mutants_are_seeded_and_capped():
    a, b = mutate.mutants(SRC, 42, 3, "t"), mutate.mutants(SRC, 42, 3, "t")
    assert a == b and len(a) == 3
    assert mutate.mutants(SRC, 43, 3, "t") != a or len(mutate.sites(mutate.ast.parse(SRC))) <= 3
    assert mutate.mutants("def f(:", 42, 3) == []
