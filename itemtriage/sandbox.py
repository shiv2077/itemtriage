"""Run untrusted Python (model solutions, mutants) and dataset code in a locked-down Docker container.

One container per batch: no network, a memory, CPU and pids limit, a read-only root, a tmpfs work area, no shared
memory and a wall-clock timeout. Nothing here imports or evaluates candidate code on the host.

`grade` is for untrusted solutions. The test runs in a grader process and the solution in another process with another
user id and a fresh work directory (itemtriage.sandbox_harness). They exchange plain data only. The grader reports a
random token, new for every job, after the last test statement has finished. This module accepts a verdict only with
that token. So an early exit, a fake marker, a patched builtin or an object with its own __eq__ cannot give a pass.

`run_batch` runs whole programs as they are, in the grader process. Use it only for dataset code, for example a
reference solution with its own tests. A program there could lie about its own result.

Status is one of: pass, fail (AssertionError), error (any other exception or any exit), timeout. The last stdout line
of the test or program that starts with OUTPUT_MARK is returned as `output`.
"""

from __future__ import annotations

import ast
import builtins
import json
import secrets
import subprocess
import uuid
from functools import cache
from pathlib import Path

IMAGE = "itemtriage-sandbox:1"   # docker/sandbox.Dockerfile: a pinned python:3.11-slim digest plus numpy 2.3.5
DOCKERFILE = Path(__file__).resolve().parent.parent / "docker" / "sandbox.Dockerfile"
HARNESS = Path(__file__).with_name("sandbox_harness.py")
MEMORY = "512m"
CPUS = "1"
PIDS = 96
TMPFS = "/work:rw,exec,size=64m,mode=1777"
PER_PROGRAM_SECONDS = 10.0
OUTPUT_MARK = "@@OUT@@"  # must match MARK in sandbox_harness
STDOUT_CAP = 20000


def docker_cmd(name: str) -> list[str]:
    # Root inside the container keeps two capabilities, to move each process to its own uid. All others are dropped.
    return ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--ipc", "none", "--memory", MEMORY,
            "--memory-swap", MEMORY, "--cpus", CPUS, "--pids-limit", str(PIDS), "--read-only", "--tmpfs", TMPFS,
            "--user", "0:0", "--cap-drop", "ALL", "--cap-add", "SETUID", "--cap-add", "SETGID",
            "--security-opt", "no-new-privileges", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OPENBLAS_NUM_THREADS=1",
            IMAGE, "python", "-I", "-c", HARNESS.read_text()]


@cache
def ensure_image() -> str:
    """Build the sandbox image from its Dockerfile if it is missing. Returns the local image id."""
    r = subprocess.run(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], capture_output=True, text=True)
    if r.returncode:
        subprocess.run(["docker", "build", "-q", "-t", IMAGE, "-f", str(DOCKERFILE), str(DOCKERFILE.parent)], check=True,
                       capture_output=True)
        r = subprocess.run(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"], capture_output=True, text=True)
    return r.stdout.strip()


# ------------------------------------------------------------------ jobs
def imports_of(code: str) -> str:
    """The import statements of a test setup. They are all of the test that the candidate process receives."""
    return "\n".join(ast.unparse(s) for s in ast.parse(code).body if isinstance(s, (ast.Import, ast.ImportFrom)))


def needs_of(code: str, own: set[str]) -> list[str]:
    """Names that the test reads but neither it, Python nor `own` defines."""
    nodes = list(ast.walk(ast.parse(code)))
    read = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    made = {n.id for n in nodes if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load)}
    made |= {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {n.arg for n in nodes if isinstance(n, ast.arg)}
    made |= {(a.asname or a.name).split(".")[0] for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    return sorted(read - made - own - set(dir(builtins)))


def job(solution: str, test: str, entry: str | None, reference: str = "", alias: str | None = None) -> dict:
    """One untrusted solution and the test to run against it. `reference` gives the helpers that the test uses."""
    return {"solution": solution, "test": test, "entry": entry, "alias": alias, "reference": reference,
            "imports": imports_of(test), "needs": needs_of(test, {x for x in (entry, alias) if x})}


# ------------------------------------------------------------------ execution
def _accept(sent: list[dict], got: list[dict]) -> list[dict]:
    """Keep a verdict only if it carries its job's token. A timeout has no grader to send one."""
    out = []
    for s, g in zip(sent, got, strict=True):
        token, status = g.get("token"), g.get("status")
        if status == "timeout" and token is None:
            out.append({"status": "timeout", "output": None})
        elif status in ("pass", "fail", "error") and isinstance(token, str) and secrets.compare_digest(token, s["token"]):
            o = g.get("output")
            out.append({"status": status, "output": o[:STDOUT_CAP] if isinstance(o, str) else None,
                        **({"detail": g["detail"]} if g.get("detail") else {})})
        else:
            out.append({"status": "error", "output": None, "detail": g.get("detail") or "no valid token"})
    return out


def _run(jobs: list[dict], timeout: float) -> list[dict]:
    if not jobs:
        return []
    ensure_image()
    name = f"itemtriage-sbx-{uuid.uuid4().hex[:12]}"
    sent = [{**j, "token": secrets.token_hex(16), "timeout": timeout} for j in jobs]
    try:
        r = subprocess.run(docker_cmd(name), input=json.dumps(sent), capture_output=True, text=True,
                           timeout=(timeout + 1) * len(jobs) + 30)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        return [{"status": "timeout", "output": None} for _ in jobs]
    try:
        return _accept(sent, json.loads(r.stdout.strip().splitlines()[-1]))
    except (IndexError, ValueError, AttributeError):
        # The container itself died, for example the memory limit killed the harness.
        return [{"status": "error", "output": None, "sandbox_error": r.stderr[-500:]} for _ in jobs]


def grade(jobs: list[dict], timeout: float = PER_PROGRAM_SECONDS) -> list[dict]:
    """Run each job (see `job`) in the sandbox. Returns one {status, output} per job, in order."""
    return _run(jobs, timeout)


def run_batch(programs: list[str], timeout: float = PER_PROGRAM_SECONDS) -> list[dict]:
    """Run whole trusted programs in the sandbox. Returns one {status, output} per program, in order."""
    return _run([{"program": p} for p in programs], timeout)


def available() -> bool:
    ensure_image()
    r = subprocess.run(["docker", "run", "--rm", "--network", "none", IMAGE, "python", "-c", "print(1)"],
                       capture_output=True, text=True, timeout=120)
    return r.returncode == 0 and r.stdout.strip() == "1"
