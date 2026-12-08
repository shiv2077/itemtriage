"""Run untrusted Python (model solutions, reference solutions, mutants, tests) in a locked-down Docker container.

One container per batch: no network, a memory and CPU limit, a pids limit, a read-only root, a tmpfs work
directory, an unprivileged user and a wall-clock timeout. Inside, a small harness runs each program as its own
`python -I` subprocess with its own timeout, so one hung program cannot stall the batch. Nothing here ever imports
or evaluates candidate code on the host.

A program's result is one of: pass (exit 0), fail (AssertionError), error (any other exception or exit),
timeout. Its last stdout line starting with OUTPUT_MARK is returned as `output`, for output agreement.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from functools import cache
from pathlib import Path

IMAGE = "itemtriage-sandbox:1"   # docker/sandbox.Dockerfile: a pinned python:3.11-slim digest plus numpy 2.3.5
DOCKERFILE = Path(__file__).resolve().parent.parent / "docker" / "sandbox.Dockerfile"
MEMORY = "512m"
CPUS = "1"
PIDS = 64
TMPFS = "/work:rw,exec,size=64m"
PER_PROGRAM_SECONDS = 10.0
OUTPUT_MARK = "@@OUT@@"  # must match MARK in HARNESS
STDOUT_CAP = 20000

# Runs inside the container. Reads a JSON list of {"code", "timeout"} on stdin, writes one JSON list on stdout.
HARNESS = r'''
import json, subprocess, sys
MARK = "@@OUT@@"
WRAP = """
import sys
src = open(sys.argv[1]).read()
try:
    exec(compile(src, "program", "exec"), {"__name__": "__main__"})
except AssertionError:
    sys.exit(3)
except SystemExit as e:
    sys.exit(0 if e.code in (None, 0) else 4)
except BaseException:
    sys.exit(4)
"""
open("/work/wrap.py", "w").write(WRAP)
jobs = json.load(sys.stdin)
out = []
for i, j in enumerate(jobs):
    p = f"/work/p{i}.py"
    open(p, "w").write(j["code"])
    try:
        r = subprocess.run([sys.executable, "-I", "/work/wrap.py", p], capture_output=True, text=True, timeout=j["timeout"], cwd="/work")
        status = {0: "pass", 3: "fail"}.get(r.returncode, "error")
        lines = [x for x in r.stdout.splitlines() if x.startswith(MARK)]
        out.append({"status": status, "output": lines[-1][len(MARK):] if lines else None, "returncode": r.returncode})
    except subprocess.TimeoutExpired:
        out.append({"status": "timeout", "output": None, "returncode": None})
print(json.dumps(out))
'''


def docker_cmd(name: str) -> list[str]:
    return ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--memory", MEMORY, "--memory-swap", MEMORY,
            "--cpus", CPUS, "--pids-limit", str(PIDS), "--read-only", "--tmpfs", TMPFS, "--user", "65534:65534",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "-e", "PYTHONDONTWRITEBYTECODE=1",
            IMAGE, "python", "-I", "-c", HARNESS]


@cache
def ensure_image() -> str:
    """Build the sandbox image from its Dockerfile if it is missing. Returns the local image id."""
    r = subprocess.run(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], capture_output=True, text=True)
    if r.returncode:
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-f", str(DOCKERFILE), str(DOCKERFILE.parent)], check=True,
                       capture_output=True)
        r = subprocess.run(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], capture_output=True, text=True)
    return r.stdout.strip()


def run_batch(programs: list[str], timeout: float = PER_PROGRAM_SECONDS) -> list[dict]:
    """Run each program in the sandbox. Returns one {status, output, returncode} per program, in order."""
    if not programs:
        return []
    ensure_image()
    name = f"itemtriage-sbx-{uuid.uuid4().hex[:12]}"
    wall = timeout * len(programs) + 30
    jobs = json.dumps([{"code": p, "timeout": timeout} for p in programs])
    try:
        r = subprocess.run(docker_cmd(name), input=jobs, capture_output=True, text=True, timeout=wall)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return [{"status": "timeout", "output": None, "returncode": None} for _ in programs]
    try:
        res = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        # The container itself died, for example the memory limit killed the harness.
        return [{"status": "error", "output": None, "returncode": r.returncode, "sandbox_error": r.stderr[-500:]}
                for _ in programs]
    for x in res:
        if x["output"] is not None:
            x["output"] = x["output"][:STDOUT_CAP]
    return res


def available() -> bool:
    ensure_image()
    r = subprocess.run(["docker", "run", "--rm", "--network", "none", IMAGE, "python", "-c", "print(1)"],
                       capture_output=True, text=True, timeout=120)
    return r.returncode == 0 and r.stdout.strip() == "1"
