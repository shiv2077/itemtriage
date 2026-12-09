import json

import pytest

from itemtriage import gpu, panel_local


def test_local_snapshot_reads_verified_download(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")   # the fast CI job installs neither the hub nor torch
    monkeypatch.setattr(gpu, "MODEL_DIR", tmp_path)
    assert gpu.local_snapshot("Org/M") is None
    d = tmp_path / "Org--M" / "abc123"
    d.mkdir(parents=True)
    assert gpu.local_snapshot("Org/M") is None          # no REVISION.json yet: download not finished
    (d / "REVISION.json").write_text(json.dumps({"repo": "Org/M", "revision": "abc123"}))
    assert gpu.local_snapshot("Org/M") == (str(d), "abc123")
    assert panel_local.snapshot("Org/M", "nf4") == "Org/M@abc123|bnb-nf4,double-quant,compute-fp16"


def test_gguf_model_returns_last_position_logits(monkeypatch):
    import ctypes
    import sys
    import types

    torch = pytest.importorskip("torch")

    class FakeLlama:
        """Like llama-cpp-python 0.3.19 without logits_all: scores stay empty, the context holds the last logits."""

        def __init__(self, **kw):
            self.kw, self.ctx, self.n_tokens, self.scores = kw, None, 0, None

        def reset(self):
            self.n_tokens = 0

        def eval(self, ids):
            self.n_tokens = len(ids)
            self.ctx = (ctypes.c_float * 2)(float(ids[-1]), 0.0)

        def n_vocab(self):
            return 2

    def ith(ctx, i):
        assert i == -1
        return ctypes.cast(ctx, ctypes.POINTER(ctypes.c_float))

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama, llama_get_logits_ith=ith))
    m = gpu.GGUFModel("x.gguf")
    assert m.llm.kw["n_gpu_layers"] == -1
    out = m(input_ids=torch.tensor([[5, 7, 9]]), logits_to_keep=1).logits
    assert out.shape == (1, 1, 2) and out[0, -1].tolist() == [9.0, 0.0]
    m(input_ids=torch.tensor([[3]]))                     # reset between prompts
    assert m.llm.n_tokens == 1
