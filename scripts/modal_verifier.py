"""Self-hosted gpt-oss-120b on one Modal GPU, served by vLLM with an OpenAI-compatible API. Exploratory.

Based on Modal's official example `06_gpu_and_ml/llm-serving/gpt_oss_inference.py` (modal-labs/modal-examples, commit
087de7eb). Changes from the example: the 120b model on one H100, no speculative decoding (its speculator is for the 20b
model), no fp8 KV cache, no Blackwell-only kernel flag, an API key, and a CPU function that fills the weight cache so
the download does not bill GPU time.

The API key lives in the git-ignored data/itemtriage/raw/modal_verifier_token. It reaches the container only through
the Modal secret `itemtriage-verifier-key`, created once from that file. It is never printed.

    .venv/bin/modal run scripts/modal_verifier.py::download   # once, CPU only
    .venv/bin/modal deploy scripts/modal_verifier.py
    .venv/bin/modal app stop itemtriage-verifier                # always, when done
"""

from __future__ import annotations

import modal

MODEL_NAME = "openai/gpt-oss-120b"
MODEL_REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
VLLM_VERSION = "0.18.1"
GPU = "H100!"  # the ! pins H100 so the hourly rate is known
APP = "itemtriage-verifier"
MAX_INPUTS = 64
MINUTES = 60
VLLM_PORT = 8000
SECRET = "itemtriage-verifier-key"  # holds VLLM_API_KEY

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]==0.36.0")
    # Without expandable segments the MXFP4 weight repacking runs out of memory on an 80 GB H100 (fragmentation).
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTORCH_ALLOC_CONF": "expandable_segments:True"})
)
download_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "huggingface_hub[hf_transfer]==0.36.0").env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

VLLM_CONFIG = {"stream-interval": 20, "max-cudagraph-capture-size": MAX_INPUTS, "max-num-batched-tokens": 16384,
               "max-model-len": 32768, "max-num-seqs": MAX_INPUTS}

app = modal.App(APP)


@app.function(image=download_image, volumes={"/root/.cache/huggingface": hf_cache_vol}, timeout=90 * MINUTES)
def download() -> str:
    """Fill the weight cache on CPU. A second run finds the files and returns at once."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(MODEL_NAME, revision=MODEL_REVISION, ignore_patterns=["original/*", "metal/*"])
    hf_cache_vol.commit()
    return path


@app.function(
    image=vllm_image,
    gpu=GPU,
    scaledown_window=5 * MINUTES,
    timeout=60 * MINUTES,
    max_containers=1,
    secrets=[modal.Secret.from_name(SECRET)],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=MAX_INPUTS)
@modal.web_server(port=VLLM_PORT, startup_timeout=30 * MINUTES)
def serve() -> None:
    import subprocess

    cmd = ["vllm", "serve", MODEL_NAME, "--revision", MODEL_REVISION, "--served-model-name", MODEL_NAME,
           "--host", "0.0.0.0", "--port", str(VLLM_PORT), "--async-scheduling", "--tensor-parallel-size", "1"]
    cmd += [x for k, v in VLLM_CONFIG.items() for x in (f"--{k}", str(v))]
    print(*cmd)  # holds no key: vLLM reads VLLM_API_KEY from the environment
    subprocess.Popen(cmd)
