"""The code that runs inside the sandbox container. itemtriage.sandbox sends this file's text to `python -c`.

It is never imported on the host and never written to a path inside the container. It needs the standard library only.

Three kinds of process, each with its own user id:
- main (root, with only SETUID and SETGID left): reads the jobs and starts the two processes below per job.
- grader (a random uid): holds the test and the job's token. It runs the test and, only after the last statement has
  finished, reports the token.
- candidate (another random uid, new for every job): runs the solution in a fresh interpreter and answers calls.

The candidate and the grader exchange JSON only. A returned value is rebuilt from plain data in the grader, so the
grader compares plain Python values and never an object whose methods the candidate wrote. The candidate cannot read
the test, the token or the memory of the grader, and cannot signal it, because the uids differ.
"""

import builtins
import contextlib
import io
import json
import os
import resource
import secrets
import select
import shutil
import signal
import socket
import struct
import sys
import time

MARK = "@@OUT@@"
FRAME_CAP = 32 * 1024 * 1024
NPROC = 40

# Shared by both sides. Plain data only: [tag, ...] for containers, the value itself for small atoms.
CODEC = r'''
import json, math, struct, sys

def encode(v, hold, depth=0):
    if depth > 200:
        raise RecursionError("value is nested too deeply")
    t = type(v)
    if v is None or t is bool or t is str:
        return v
    e = lambda x: encode(x, hold, depth + 1)
    if t is float:
        return ["f", v.hex()]
    if t is int:
        return ["i", hex(v)]
    if t.__module__ == "numpy" and hasattr(v, "dtype"):
        if getattr(v, "shape", None) == ():
            return ["np", v.dtype.str, e(v.item())]
        return ["nd", v.dtype.str, e(v.tolist())]
    for base, tag in ((list, "l"), (tuple, "t"), (set, "s"), (frozenset, "z")):
        if isinstance(v, base):
            return [tag, [e(x) for x in base.__iter__(v)]]
    if isinstance(v, dict):
        return ["d", [[e(k), e(x)] for k, x in dict.items(v)]]
    if isinstance(v, bool):
        return bool(v)
    if isinstance(v, int):
        return ["i", hex(int.__add__(v, 0))]
    if isinstance(v, float):
        return ["f", float.__add__(v, 0.0).hex()]
    if isinstance(v, str):
        return str.__add__(v, "")
    if t is complex:
        return ["c", v.real.hex(), v.imag.hex()]
    if t in (bytes, bytearray):
        return ["b", v.hex()]
    if t is range:
        return ["r", v.start, v.stop, v.step]
    return hold(v)
'''

# The candidate's interpreter. Assume that the candidate can rewrite all of it: it only ever sends data.
RUNNER = CODEC + r'''
import os, socket
CH = socket.socket(fileno=int(sys.argv[1]))
HELD = []

def _recv(n):
    b = b""
    while len(b) < n:
        c = CH.recv(n - len(b))
        if not c:
            os._exit(1)
        b += c
    return b

def _read():
    return json.loads(_recv(struct.unpack("!I", _recv(4))[0]))

def _send(o):
    b = json.dumps(o).encode()
    CH.sendall(struct.pack("!I", len(b)) + b)

def _hold(v):
    HELD.append(v)
    return ["o", len(HELD) - 1, repr(v), type(v).__name__]

def _main():
    from builtins import BaseException as BE
    job = _read()
    ns = {"__name__": "__main__"}
    try:
        exec(compile(job["solution"] + "\n" + job["imports"], "program", "exec"), ns)
        _send({"ok": None})
    except BE as e:
        _send({"exc": type(e).__name__, "msg": str(e)[:500]})
    while True:
        q = _read()
        try:
            if q["op"] == "has":
                r = q["name"] in ns
            elif q["op"] == "iter":
                r = list(HELD[q["h"]])
            else:
                args = [_dec(a) for a in q["args"]]
                r = ns[q["name"]](*args, **{k: _dec(a) for k, a in q["kwargs"].items()}) if q["name"] in ns else _missing(q["name"])
            _send({"ok": encode(r, _hold)})
        except BE as e:
            _send({"exc": type(e).__name__, "msg": str(e)[:500]})

def _missing(name):
    raise NameError(f"name {name!r} is not defined")

def _dec(x):
    if not isinstance(x, list):
        return x
    t = x[0]
    if t == "i": return int(x[1], 16)
    if t == "f": return float.fromhex(x[1])
    if t == "l": return [_dec(y) for y in x[1]]
    if t == "t": return tuple(_dec(y) for y in x[1])
    if t == "s": return {_dec(y) for y in x[1]}
    if t == "z": return frozenset(_dec(y) for y in x[1])
    if t == "d": return {_dec(k): _dec(v) for k, v in x[1]}
    if t == "c": return complex(float.fromhex(x[1]), float.fromhex(x[2]))
    if t == "b": return bytes.fromhex(x[1])
    if t == "r": return range(x[1], x[2], x[3])
    if t == "o": return HELD[x[1]]
    import numpy
    return numpy.array(_dec(x[2]), dtype=x[1])[()]

_main()
'''
exec(CODEC, globals())  # `encode`, for the arguments that the grader sends


class Remote:
    """A candidate object with no plain form. It equals nothing but itself."""

    def __init__(self, channel, handle, text, kind):
        self._c, self._h, self._text, self._kind = channel, handle, text, kind

    def __repr__(self):
        return self._text

    def __iter__(self):
        return iter(self._c.ask({"op": "iter", "h": self._h}))


class Channel:
    def __init__(self, sock):
        self.sock = sock

    def _recv(self, n):
        b = bytearray()
        while len(b) < n:
            c = self.sock.recv(min(65536, n - len(b)))
            if not c:
                raise RuntimeError("the candidate process ended")
            b += c
        return bytes(b)

    def send(self, o):
        b = json.dumps(o).encode()
        self.sock.sendall(struct.pack("!I", len(b)) + b)

    def reply(self):
        n = struct.unpack("!I", self._recv(4))[0]
        if n > FRAME_CAP:
            raise RuntimeError("the candidate sent too much data")
        r = json.loads(self._recv(n))
        if "exc" in r:
            cls = getattr(builtins, str(r["exc"]), RuntimeError)
            if not (isinstance(cls, type) and issubclass(cls, Exception)):
                cls = RuntimeError  # SystemExit and KeyboardInterrupt are errors here, never an exit code
            try:
                err = cls(str(r.get("msg")))
            except TypeError:
                err = RuntimeError(str(r["exc"]))
            raise err
        return self.decode(r["ok"])

    def ask(self, o):
        self.send(o)
        return self.reply()

    def decode(self, x):
        if not isinstance(x, list):
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                raise RuntimeError("bad number in a reply")
            return x
        t, d = x[0], self.decode
        if t == "i":
            return int(x[1], 16)
        if t == "f":
            return float.fromhex(x[1])
        if t == "l":
            return [d(y) for y in x[1]]
        if t == "t":
            return tuple(d(y) for y in x[1])
        if t == "s":
            return {d(y) for y in x[1]}
        if t == "z":
            return frozenset(d(y) for y in x[1])
        if t == "d":
            return {d(k): d(v) for k, v in x[1]}
        if t == "c":
            return complex(float.fromhex(x[1]), float.fromhex(x[2]))
        if t == "b":
            return bytes.fromhex(x[1])
        if t == "r":
            return range(int(x[1]), int(x[2]), int(x[3]))
        if t == "o":
            return Remote(self, int(x[1]), str(x[2]), str(x[3]))
        if t in ("np", "nd"):
            if str(x[1])[1:2] not in "biufcUS":
                raise RuntimeError("bad array type in a reply")
            import numpy
            return numpy.array(d(x[2]), dtype=str(x[1]))[()]
        raise RuntimeError("bad tag in a reply")

    def proxy(self, name):
        def held(v):
            if isinstance(v, Remote):
                return ["o", v._h]
            raise TypeError(f"the test passes a {type(v).__name__}, which the sandbox cannot send")

        def call(*args, **kwargs):
            return self.ask({"op": "call", "name": name, "args": [encode(a, held) for a in args],  # noqa: F821
                             "kwargs": {k: encode(a, held) for k, a in kwargs.items()}})  # noqa: F821
        return call


def grade(job, sock):
    """Run the test against the candidate behind `sock`. Returns its stdout, or raises what the test raises."""
    ns = {"__name__": "__main__"}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        if sock is None:            # a trusted program: dataset code only
            exec(compile(job["program"], "program", "exec"), ns)
            return out.getvalue()
        # Helpers that the test uses come from the task's own reference, never from the candidate.
        ref = {"__name__": "__main__"}
        if job["needs"]:
            with contextlib.suppress(BaseException):
                exec(compile(job["reference"], "reference", "exec"), ref)
        ch = Channel(sock)
        ch.send({"solution": job["solution"], "imports": job["imports"]})
        ch.reply()
        for name in job["needs"]:
            if not ch.ask({"op": "has", "name": name}):
                continue            # the test then raises NameError, as it would in one namespace
            if name in ref:
                ns[name] = ref[name]
            elif name in sys.stdlib_module_names:
                ns[name] = __import__(name)
        for name in (job["entry"], job["alias"]):
            if name:
                ns[name] = ch.proxy(job["entry"])
        exec(compile(job["test"], "test", "exec"), ns)
    return out.getvalue()


def become(uid):
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)


def fresh_dir(path):
    os.mkdir(path, 0o700)
    os.chdir(path)


def oom(score):
    """When memory runs out, the candidate dies first, then the grader, and never the main process."""
    with open("/proc/self/oom_score_adj", "w") as fh:
        fh.write(str(score))


def start_candidate(uid, sock, path):
    pid = os.fork()
    if pid:
        return pid
    try:
        oom(1000)
        os.setsid()
        resource.setrlimit(resource.RLIMIT_NPROC, (NPROC, NPROC))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        become(uid)
        fresh_dir(path)
        null = os.open("/dev/null", os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        os.dup2(sock.fileno(), 3)
        os.set_inheritable(3, True)
        os.closerange(4, 1024)
        env = {"PATH": os.environ.get("PATH", ""), "OPENBLAS_NUM_THREADS": "1", "LANG": "C.UTF-8"}
        os.execve(sys.executable, [sys.executable, "-I", "-c", RUNNER, "3"], env)
    finally:
        os._exit(1)


def start_grader(uid, job, sock, pipe, path):
    pid = os.fork()
    if pid:
        return pid
    try:
        oom(500)
        os.setsid()
        become(uid)                 # also clears the dumpable flag, so other uids cannot read this memory
        fresh_dir(path)
        null = os.open("/dev/null", os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        res = {}
        try:
            text = grade(job, sock)
            marked = [x for x in text.splitlines() if x.startswith(MARK)]
            res = {"token": job["token"], "status": "pass", "output": marked[-1][len(MARK):] if marked else None}
        except AssertionError:
            res = {"token": job["token"], "status": "fail", "output": None}
        except BaseException as e:
            res = {"token": job["token"], "status": "error", "output": None, "detail": f"{type(e).__name__}: {e}"[:300]}
        with os.fdopen(pipe, "w") as fh:
            fh.write(json.dumps(res))
    finally:
        os._exit(0)


def sweep(uid):
    """As that uid, kill every process of one uid and remove every file it left in /work."""
    pid = os.fork()
    if pid == 0:
        try:
            become(uid)
            with contextlib.suppress(OSError):
                os.kill(-1, signal.SIGKILL)
            for name in os.listdir("/work"):
                path = os.path.join("/work", name)
                if os.lstat(path).st_uid != uid:
                    continue
                shutil.rmtree(path, ignore_errors=True)
                with contextlib.suppress(OSError):
                    os.unlink(path)
        finally:
            os._exit(0)
    os.waitpid(pid, 0)


def read_until(fd, deadline):
    b = b""
    while True:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            return None
        c = os.read(fd, 65536)
        if not c:
            return b
        b += c


def run_job(job):
    grader_uid, cand_uid = 100000 + secrets.randbelow(10**9), 2 * 10**9 + secrets.randbelow(10**8)
    gdir, cdir = f"/work/{secrets.token_hex(8)}", f"/work/{secrets.token_hex(8)}"
    r, w = os.pipe()
    deadline = time.monotonic() + job["timeout"]
    here = None
    if "solution" in job:
        here, there = socket.socketpair()
        start_candidate(cand_uid, there, cdir)
        there.close()
    start_grader(grader_uid, job, here, w, gdir)
    os.close(w)
    if here is not None:
        here.close()
    raw = read_until(r, deadline)
    os.close(r)
    sweep(grader_uid)
    if "solution" in job:
        sweep(cand_uid)
    with contextlib.suppress(ChildProcessError):
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    if raw is None:
        return {"token": None, "status": "timeout", "output": None}
    try:
        return json.loads(raw)
    except ValueError:
        return {"token": None, "status": "error", "output": None, "detail": "the grader process ended"}


def main():
    os.umask(0o077)
    jobs = json.load(sys.stdin)
    print(json.dumps([run_job(j) for j in jobs]))


main()
