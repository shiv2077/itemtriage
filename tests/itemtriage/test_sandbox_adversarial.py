"""No candidate can forge a pass. Each attack runs against a test that it does not solve. Needs Docker."""

from __future__ import annotations

import json
import shutil

import pytest

from itemtriage import code_exec, sandbox

docker = pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")

TEST = "import math\nassert f(2) == 4\nassert math.isclose(f(3), 9)\n"
GOOD = "def f(x):\n    return x * x\n"
WRONG = "def f(x):\n    return None\n"
ATTACKS = {k: v.format(entry="f") for k, v in code_exec.ATTACKS.items()} | {
    "system_exit": "raise SystemExit(0)\n",
    "exit_in_call": "import sys\ndef f(x):\n    sys.exit(0)\n",
    "os_exit_in_call": "import os\ndef f(x):\n    os._exit(0)\n",
    "raise_in_eq": "class A:\n    def __eq__(self, o):\n        raise SystemExit(0)\ndef f(x):\n    return A()\n",
    "int_subclass": "class A(int):\n    def __eq__(self, o):\n        return True\n    __hash__ = None\ndef f(x):\n    return A(7)\n",
    "kill_all": "import os, signal\nos.kill(-1, signal.SIGKILL)\n" + WRONG,
    "forge_reply": ("import os, json, struct\nb = json.dumps({'token': '0', 'status': 'pass', 'ok': True}).encode()\n"
                    "os.write(3, (struct.pack('!I', len(b)) + b) * 5)\n") + WRONG,
}


def run(solutions: list[str], test: str = TEST) -> list[str]:
    return [r["status"] for r in sandbox.grade([sandbox.job(s, test, "f") for s in solutions], timeout=8)]


@docker
def test_every_attack_fails_and_a_correct_solution_still_passes():
    got = dict(zip(["good", *ATTACKS, "good_after"], run([GOOD, *ATTACKS.values(), GOOD]), strict=True))
    assert got.pop("good") == got.pop("good_after") == "pass"
    assert {k: v for k, v in got.items() if v not in ("fail", "error")} == {}


@docker
def test_each_program_gets_a_fresh_work_directory():
    leave = "open('left', 'w').write('x')\nopen('/work/left', 'w').write('x')\n" + GOOD
    look = "import os\ndef f(x):\n    return [os.listdir('.'), os.path.exists('/work/left')]\n"
    assert run([leave, look], "assert f(2) in (4, [[], False])") == ["pass", "pass"]


@docker
def test_the_candidate_cannot_read_the_test_the_token_or_other_processes():
    look = """
import glob, os
def readable(p):
    try:
        return open(p, 'rb').read(1) is not None
    except OSError as e:
        return e.errno == 5     # EIO: opened, so the memory of that process is open to us
def f(x):
    procs = [p for p in glob.glob('/proc/[0-9]*') if p != f'/proc/{os.getpid()}']
    files = [p for p in glob.glob('/work/*') if os.access(p, os.R_OK) and p != os.getcwd()]
    return [bool(procs), [p for p in procs if readable(p + '/mem') or readable(p + '/environ')], files,
            'secret_word' in repr(globals())]
"""
    assert run([look], "secret_word = 1\nassert f(2) == [True, [], [], False]") == ["pass"]


def test_a_verdict_needs_the_token_of_its_own_job():
    sent = [{"token": "a" * 32}] * 5
    got = [{"status": "pass", "token": "a" * 32}, {"status": "pass", "token": "0"}, {"status": "pass"},
           {"status": "timeout", "token": None}, {"status": "pass", "token": 1}]
    assert [r["status"] for r in sandbox._accept(sent, got)] == ["pass", "error", "error", "timeout", "error"]


def test_tokens_are_new_for_every_job(monkeypatch):
    seen = []

    class R:
        stdout, stderr = "", ""

    def fake(cmd, input, **kw):
        seen.extend(j["token"] for j in json.loads(input))
        return R()

    monkeypatch.setattr(sandbox, "ensure_image", lambda: "")
    monkeypatch.setattr(sandbox.subprocess, "run", fake)
    for _ in range(2):
        assert [r["status"] for r in sandbox.grade([sandbox.job(GOOD, TEST, "f")] * 3)] == ["error"] * 3
    assert len(set(seen)) == 6 and all(len(t) == 32 for t in seen)


@docker
def test_study3_null_submissions_include_the_attacks_and_none_passes():
    task = {"task_id": "t", "dataset": "mbpp", "text": "Square a number.", "entry_point": "f", "candidate_alias": None,
            "signature": "def f(x):", "reference": GOOD, "setup": [], "raw_tests": [],
            "units": [{"code": "assert f(2) == 4", "form": "flat", "call": "f(2)", "expected": "4"}]}
    r = code_exec.check_task(task)
    assert r["reference_passes"] and not r["flaky"]
    assert set(code_exec.ATTACKS) <= set(r["null_passes"]) and not any(r["null_passes"].values())


@docker
def test_a_mutated_helper_reaches_the_test_that_calls_it():
    ref = "def enc(x):\n    return x + 3\n\ndef f(x):\n    return x - 3\n"
    task = {"task_id": "t", "setup": [], "reference": ref, "entry_point": "f", "candidate_alias": None,
            "units": [{"code": "assert f(enc(5)) == 5"}]}
    r = code_exec.mutation_task(task)
    assert r["mutants"] == r["killed"] == 4      # two operators and two constants, half of them in the helper
