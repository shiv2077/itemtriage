"""Local GPU inference helpers: a single-GPU lock file and a model loader. Imported only by the GPU passes.

The lock is a PID file at the repo root. One CUDA process runs at a time on the 6 GB card. A lock held by a
dead PID is cleared. A lock held by a live PID is waited on, never broken. On CPU the lock is a no-op.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import paths

LOCK_PATH = paths.ROOT / "gpu.lock"
POLL_SECONDS = 5.0


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_lock() -> int | None:
    try:
        return int(LOCK_PATH.read_text().split()[0])
    except (FileNotFoundError, ValueError, IndexError):
        return None


class GpuLock:
    """``with GpuLock(): ...`` around all CUDA work. wait=False raises if a live PID holds the lock."""

    def __init__(self, wait: bool = True):
        self.wait = wait
        self.active = cuda_available()
        self._held = False

    def __enter__(self) -> "GpuLock":
        if not self.active:
            return self
        while True:
            holder = _read_lock()
            if holder is None or not _pid_alive(holder):
                LOCK_PATH.write_text(f"{os.getpid()} {int(time.time())}\n")
                if _read_lock() == os.getpid():
                    self._held = True
                    return self
            if not self.wait:
                raise RuntimeError(f"gpu.lock held by live PID {holder}")
            time.sleep(POLL_SECONDS)

    def __exit__(self, *exc) -> None:
        if self._held and _read_lock() == os.getpid():
            LOCK_PATH.unlink(missing_ok=True)
        self._held = False


MODEL_DIR = Path.home() / ".cache" / "itemtriage_models"   # sha256-verified downloads at a pinned revision


def local_snapshot(name: str) -> tuple[str, str] | None:
    """(folder, revision) of a verified download of `name` in MODEL_DIR, if one is complete."""
    for f in sorted((MODEL_DIR / name.replace("/", "--")).glob("*/REVISION.json")):
        return str(f.parent), json.loads(f.read_text())["revision"]
    return None


GGUF_CTX = 2048   # the longest multiple-choice prompt is 1,272 tokens


class GGUFModel:
    """A llama.cpp model behind the one call panel_local makes: model(input_ids=x, logits_to_keep=1).logits."""

    device = "cpu"

    def __init__(self, path: str):
        import ctypes
        import sys

        # The cu124 wheel links CUDA 12 libraries that torch (CUDA 13) does not ship; they come from pip's nvidia-*-cu12.
        for lib in ("cuda_runtime/lib/libcudart.so.12", "cublas/lib/libcublasLt.so.12", "cublas/lib/libcublas.so.12"):
            for root in map(Path, sys.path):
                if (root / "nvidia" / lib).exists():
                    ctypes.CDLL(str(root / "nvidia" / lib), mode=ctypes.RTLD_GLOBAL)
                    break
        from llama_cpp import Llama

        self.llm = Llama(model_path=path, n_gpu_layers=-1, n_ctx=GGUF_CTX, verbose=False)

    def __call__(self, input_ids, logits_to_keep: int = 1):
        import types

        import llama_cpp
        import numpy as np
        import torch

        self.llm.reset()
        self.llm.eval(input_ids[0].tolist())
        # Without logits_all, Llama.scores is never filled; the last token's logits live in the context.
        ptr = llama_cpp.llama_get_logits_ith(self.llm.ctx, -1)
        last = np.ctypeslib.as_array(ptr, shape=(self.llm.n_vocab(),)).copy()
        return types.SimpleNamespace(logits=torch.from_numpy(last)[None, None])

    def eval(self):
        return self


def load_model(name: str, quantization: str):
    """Load a causal LM and its tokenizer in eval mode. quantization: "fp16", "nf4", or "gguf" (a llama.cpp
    checkpoint, every layer on the GPU; the tokenizer comes from the repo without the -GGUF suffix). NF4 needs CUDA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = cuda_available()
    if quantization == "nf4" and not cuda:
        raise RuntimeError(f"{quantization} needs CUDA; refusing a CPU run")
    if quantization == "gguf":
        folder = local_snapshot(name)[0]
        return GGUFModel(str(sorted(Path(folder).glob("*.gguf"))[0])), AutoTokenizer.from_pretrained(name.removesuffix("-GGUF"))
    name = (local_snapshot(name) or (name,))[0]
    tok = AutoTokenizer.from_pretrained(name)
    if quantization == "nf4":
        from transformers import BitsAndBytesConfig

        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map={"": 0})
    else:
        dtype = torch.float16 if cuda else torch.float32
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to("cuda" if cuda else "cpu")
    model.eval()
    return model, tok
