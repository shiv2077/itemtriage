"""Study 3 code generation: one greedy and five sampled solutions per task and model. Label-free.

The prompt gives the task text and the function signature only. HumanEval's prompt is its signature and
docstring, whose examples are part of the task. `check_code_prompt` refuses any prompt with a line equal to an
assertion from the task's tests. Samples are generated one at a time and seeded. Every response is appended to
data/itemtriage/raw/codegen_<slug>.jsonl as it arrives, keyed by (task_id, sample), with the model snapshot and the
prompt version, so a stopped run resumes. `collect` writes the committed data/itemtriage/code/generations.parquet.
Generated code is never run here; itemtriage.code_exec runs it in the sandbox.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time

import pandas as pd

from . import code_data, paths

PROMPT_VERSION = "code-v1"
SAMPLES = 5                     # at temperature 0.8, plus one greedy sample (index 0)
TEMPERATURE = 0.8
MAX_NEW_TOKENS = 512
SEED = 42
GENERATIONS = code_data.CODE / "generations.parquet"
LOCAL = {"coder-1.5b": ("Qwen/Qwen2.5-Coder-1.5B-Instruct", "fp16"),
         "coder-3b": ("Qwen/Qwen2.5-Coder-3B-Instruct", "nf4"),   # fp16 needs 6.2 GB of weights, over the card
         "coder-7b": ("Qwen/Qwen2.5-Coder-7B-Instruct", "nf4")}   # AWQ needs gptqmodel>=5, which would upgrade torch
API = {"qwen3-coder": ("openrouter", "qwen/qwen3-coder"), "gpt-4o-mini": ("openai", "gpt-4o-mini")}
_lock = threading.Lock()         # run_api calls from several threads
BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|$)", re.S)


def prompt(task: dict) -> str:
    if task["dataset"] == "humaneval":
        return ("Complete the following Python function. Reply with the complete function, including its signature, "
                f"in one Python code block.\n\n```python\n{task['text']}```")
    return (f"{task['text']}\n\nWrite a Python function with this signature:\n{task['signature']}\n\n"
            "Reply with the complete function in one Python code block.")


def assertion_lines(task: dict) -> set[str]:
    lines = {u["code"].strip() for u in task["units"] if u["code"].lstrip().startswith("assert")}
    for raw in task["raw_tests"]:
        lines |= {ln.strip() for ln in raw.splitlines() if ln.strip().startswith("assert")}
    return lines


def check_code_prompt(text: str, task: dict) -> None:
    """Raise if any line of the prompt equals an assertion from the task's tests."""
    bad = assertion_lines(task)
    for ln in text.splitlines():
        if ln.strip() and ln.strip() in bad:
            raise AssertionError(f"{task['task_id']}: prompt contains a test assertion: {ln.strip()[:80]}")


def extract(text: str) -> str:
    m = BLOCK.search(text or "")
    return (m.group(1) if m else (text or "")).strip() + "\n"


def raw_path(slug: str):
    return paths.RAW / f"codegen_{slug}.jsonl"


def done(slug: str) -> set:
    p = raw_path(slug)
    if not p.exists():
        return set()
    return {(r["task_id"], r["sample"]) for r in map(json.loads, filter(str.strip, p.read_text().splitlines()))
            if r.get("error") is None}


def _write(slug: str, row: dict) -> None:
    paths.RAW.mkdir(parents=True, exist_ok=True)
    with _lock, open(raw_path(slug), "a") as fh:
        fh.write(json.dumps(row) + "\n")


def todo(slug: str, samples: int = SAMPLES) -> list[tuple[dict, int]]:
    d = done(slug)
    out = []
    for t in code_data.tasks():
        text = prompt(t)
        check_code_prompt(text, t)
        out += [(t, k) for k in range(samples + 1) if (t["task_id"], k) not in d]
    return out


# ------------------------------------------------------------------ local, GPU
def run_local(slug: str) -> dict:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    from . import panel_local, thermal
    from .gpu import GpuLock, load_model

    name, quant = LOCAL[slug]
    work = todo(slug)
    if not work:
        return {"slug": slug, "new": 0}
    snap = panel_local.snapshot(name, quant) if quant in panel_local.QUANT_DESC else name

    class CodeClosed(StoppingCriteria):
        def __init__(self, tok, start):
            self.tok, self.start = tok, start

        def __call__(self, ids, scores, **kw):
            s = self.tok.decode(ids[0, self.start:], skip_special_tokens=True)
            return s.count("```") >= 2

    with GpuLock(wait=True):
        torch.cuda.reset_peak_memory_stats()
        t_load = time.time()
        model, tok = load_model(name, quant)
        load_s = time.time() - t_load
        t0 = time.time()
        with torch.inference_mode():
            for k, (t, sample) in enumerate(work, 1):
                text = prompt(t)
                ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True)
                x = ids["input_ids"].to(model.device)
                torch.manual_seed(SEED + sample)
                # Plain greedy or plain temperature sampling: override the checkpoint's top_k, top_p and repetition
                # penalty defaults.
                kw = {"repetition_penalty": 1.0, "top_p": 1.0, "top_k": 0}
                kw |= {"do_sample": False, "temperature": None} if sample == 0 else {"do_sample": True, "temperature": TEMPERATURE}
                ts = time.time()
                for attempt in range(2):
                    try:
                        y = model.generate(x, attention_mask=ids["attention_mask"].to(model.device),
                                           max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id,
                                           stopping_criteria=StoppingCriteriaList([CodeClosed(tok, x.shape[1])]), **kw)
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if attempt:
                            raise
                out = tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)
                _write(slug, {"task_id": t["task_id"], "sample": sample, "model": slug, "snapshot": snap,
                              "prompt_version": PROMPT_VERSION, "temperature": 0.0 if sample == 0 else TEMPERATURE,
                              "seed": SEED + sample, "text": out, "output_tokens": int(y.shape[1] - x.shape[1]),
                              "seconds": round(time.time() - ts, 2), "error": None})
                thermal.pace(k, slug)
                if k % 100 == 0:
                    print(f"{slug}: {k}/{len(work)} ({(time.time() - t0) / k:.1f} s per sample)", file=sys.stderr, flush=True)
        peak = torch.cuda.max_memory_allocated() / 2**30
        del model
        torch.cuda.empty_cache()
    return {"slug": slug, "new": len(work), "load_seconds": round(load_s, 1),
            "seconds_per_sample": round((time.time() - t0) / len(work), 2), "peak_allocated_gib": round(peak, 2)}


# ------------------------------------------------------------------ API
def api_call(slug: str, t: dict, sample: int) -> dict:
    provider, model = API[slug]
    text = prompt(t)
    temp = 0.0 if sample == 0 else TEMPERATURE
    t0 = time.time()
    if provider == "openai":
        import openai

        from . import costs

        client = openai.OpenAI()
        with costs.log_call(model, f"study3:codegen:{sample}") as rec:
            r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": text}], temperature=temp,
                                               max_tokens=MAX_NEW_TOKENS, seed=SEED + sample)
            rec["input_tokens"], rec["output_tokens"] = r.usage.prompt_tokens, r.usage.completion_tokens
        return {"task_id": t["task_id"], "sample": sample, "model": slug, "snapshot": r.model, "provider": "OpenAI",
                "system_fingerprint": r.system_fingerprint, "prompt_version": PROMPT_VERSION, "temperature": temp,
                "seed": SEED + sample, "text": r.choices[0].message.content, "input_tokens": r.usage.prompt_tokens,
                "output_tokens": r.usage.completion_tokens, "cost_usd": costs.cost_usd(model, r.usage.prompt_tokens,
                r.usage.completion_tokens), "seconds": round(time.time() - t0, 2), "error": None}
    from . import panel_openrouter

    body = {"model": model, "messages": [{"role": "user", "content": text}], "temperature": temp,
            "max_tokens": MAX_NEW_TOKENS, "seed": SEED + sample, "provider": {"require_parameters": True}}
    resp, sec = panel_openrouter.call(body)
    usage = resp.get("usage") or {}
    ch = (resp.get("choices") or [{}])[0]
    row = {"task_id": t["task_id"], "sample": sample, "model": slug, "snapshot": resp.get("model"),
           "provider": resp.get("provider"), "system_fingerprint": resp.get("system_fingerprint"),
           "prompt_version": PROMPT_VERSION, "temperature": temp, "seed": SEED + sample,
           "text": (ch.get("message") or {}).get("content"), "input_tokens": usage.get("prompt_tokens"),
           "output_tokens": usage.get("completion_tokens"), "cost_usd": usage.get("cost"), "seconds": round(sec, 2),
           "error": (resp.get("error") or {}).get("message")}
    with _lock, open(panel_openrouter.CALLS, "a") as fh:
        fh.write(json.dumps({"model": model, "purpose": "study3:codegen", "provider": row["provider"],
                             "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
                             "cost_usd": row["cost_usd"]}) + "\n")
    return row


def run_api(slug: str, samples: int = SAMPLES, work: list | None = None, workers: int = 8) -> dict:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    work = todo(slug, samples) if work is None else work
    cost, err = 0.0, 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(api_call, slug, t, k) for t, k in work]
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:      # one failed call must not stop the others; it is not written, so a rerun retries it
                err += 1
                print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            _write(slug, r)
            cost += r.get("cost_usd") or 0.0
            err += r["error"] is not None
    return {"slug": slug, "calls": len(work), "cost_usd": round(cost, 6), "errors": err}


def collect(slugs: list[str]) -> pd.DataFrame:
    rows = []
    for s in slugs:
        p = raw_path(s)
        if not p.exists():
            continue
        seen = set()
        for r in map(json.loads, filter(str.strip, p.read_text().splitlines())):
            k = (r["task_id"], r["sample"])
            if r.get("error") is None and k not in seen:
                seen.add(k)
                rows.append({**{c: r.get(c) for c in ("task_id", "sample", "model", "snapshot", "provider", "system_fingerprint",
                                                       "prompt_version", "temperature", "seed", "output_tokens", "text")},
                             "code": extract(r.get("text"))})
    df = pd.DataFrame(rows).sort_values(["model", "task_id", "sample"]).reset_index(drop=True)
    df.to_parquet(GENERATIONS, index=False)
    return df
