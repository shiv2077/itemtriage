"""The sandbox blocks the network, kills an infinite loop at its timeout and limits memory. Needs Docker."""

from __future__ import annotations

import shutil
import time

import pytest

from itemtriage import sandbox

pytestmark = pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")


def test_pass_fail_error_and_output():
    r = sandbox.run_batch(["assert 1 + 1 == 2", "assert 1 + 1 == 3", "raise ValueError('x')",
                           f"print({sandbox.OUTPUT_MARK!r} + '42')"])
    assert [x["status"] for x in r] == ["pass", "fail", "error", "pass"]
    assert r[3]["output"] == "42"


def test_network_is_blocked():
    code = "import socket\ns = socket.create_connection(('1.1.1.1', 53), timeout=3)\nprint('connected')"
    r = sandbox.run_batch([code])
    assert r[0]["status"] == "error"


def test_infinite_loop_is_killed_at_the_timeout():
    t0 = time.time()
    r = sandbox.run_batch(["while True:\n    pass", "assert True"], timeout=2.0)
    assert [x["status"] for x in r] == ["timeout", "pass"]
    assert time.time() - t0 < 30


def test_memory_is_limited():
    r = sandbox.run_batch(["x = bytearray(2 * 1024 ** 3)\nprint(len(x))"], timeout=20.0)
    assert r[0]["status"] == "error"


def test_root_filesystem_is_read_only():
    r = sandbox.run_batch(["open('/etc/evil', 'w').write('x')", "open('/work/ok', 'w').write('x')"])
    assert [x["status"] for x in r] == ["error", "pass"]
