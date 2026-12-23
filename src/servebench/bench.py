"""Benchmark driver.

Load model: C closed-loop clients. Each client sends a request, waits for the
full response, then sends the next one, until N requests have been served.
Latencies are measured from the moment a client sends.

Two experiments, everything else fixed (model, device, dtype, prompt set,
prompt length, output length):

  batching   unique prompts, prefix cache off,
             concurrency C in {1, 2, 4, 8, 16} with max_batch = C.
             C = 1 is serial serving.
  prefix     concurrency 8, prefix cache {off, on} x prompts {unique, shared_prefix}

Each configuration gets one unmeasured warm-up run, then `repeats` measured
runs. Per-request rows go to results/raw/*.jsonl, one summary row per run to
results/runs.csv.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .engine import BLOCK, Engine, Request, allocated_bytes, sync
from .model import Model
from .workload import make_prompts

MiB = 1 << 20


def closed_loop(engine: Engine, prompts: list[list[int]], concurrency: int,
                max_new: int) -> tuple[list[Request], float]:
    pending = list(enumerate(prompts))[::-1]
    in_flight = 0
    done: list[Request] = []
    sync(engine.model.device)
    t0 = time.perf_counter()
    while pending or engine.busy():
        while in_flight < concurrency and pending:
            rid, p = pending.pop()
            engine.submit(Request(rid, p, max_new, arrival=time.perf_counter()))
            in_flight += 1
        finished = engine.step()
        in_flight -= len(finished)
        done += finished
    wall = time.perf_counter() - t0
    return sorted(done, key=lambda r: r.rid), wall


def summarize(reqs: list[Request], wall: float, engine: Engine) -> dict:
    ok = [r for r in reqs if r.error is None]
    ttft = np.array([(r.first_token_time - r.arrival) * 1e3 for r in ok])
    tpot = np.array([(r.finish_time - r.first_token_time) * 1e3 / (len(r.output) - 1)
                     for r in ok if len(r.output) > 1])
    e2e = np.array([(r.finish_time - r.arrival) * 1e3 for r in ok])
    out_tokens = sum(len(r.output) for r in ok)
    prompt_tokens = sum(len(r.prompt) for r in ok)
    return {
        "requests": len(reqs),
        "failures": len(reqs) - len(ok),
        "wall_s": wall,
        "output_tok_per_s": out_tokens / wall,
        "requests_per_s": len(ok) / wall,
        "ttft_p50_ms": float(np.percentile(ttft, 50)),
        "ttft_p95_ms": float(np.percentile(ttft, 95)),
        "tpot_p50_ms": float(np.percentile(tpot, 50)),
        "e2e_p50_ms": float(np.percentile(e2e, 50)),
        "e2e_p95_ms": float(np.percentile(e2e, 95)),
        "prefix_hit_tokens_frac": sum(r.cached_tokens for r in ok) / prompt_tokens,
        "peak_alloc_mib": engine.peak_bytes / MiB,
        "kv_cache_mib": engine.cache.nbytes / MiB,
        "prefix_cache_mib": (engine.prefix.nbytes / MiB) if engine.prefix else 0.0,
        "decode_steps": engine.decode_steps,
    }


def run_config(model, prompts, *, concurrency, prefix_blocks, max_new):
    gc.collect()
    if model.device.type == "mps":
        torch.mps.empty_cache()
    elif model.device.type == "cuda":
        torch.cuda.empty_cache()
    engine = Engine(model, max_batch=concurrency, prefix_cache_blocks=prefix_blocks)
    reqs, wall = closed_loop(engine, prompts, concurrency, max_new)
    stats = summarize(reqs, wall, engine)
    del engine
    return reqs, stats


def configs(args) -> list[dict]:
    out = []
    for c in args.concurrency:
        out.append({"experiment": "batching", "workload": "unique", "concurrency": c,
                    "prefix_cache": False})
    for wl in ("unique", "shared_prefix"):
        for pc in (False, True):
            out.append({"experiment": "prefix", "workload": wl,
                        "concurrency": args.prefix_concurrency, "prefix_cache": pc})
    return out


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="servebench")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--prompt-len", type=int, default=544)
    ap.add_argument("--prefix-len", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--prefix-concurrency", type=int, default=8)
    ap.add_argument("--prefix-cache-blocks", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", choices=["batching", "prefix"], default=None)
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    max_len = args.prompt_len + args.max_new_tokens
    max_len = (max_len + BLOCK - 1) // BLOCK * BLOCK
    model = Model.from_pretrained(args.model, max_len=max_len, dtype=getattr(torch, args.dtype),
                                  device=args.device, revision=args.revision)
    from huggingface_hub import snapshot_download
    tok = Tokenizer.from_file(str(Path(snapshot_download(
        args.model, revision=args.revision, allow_patterns=["tokenizer.json"])) / "tokenizer.json"))
    workloads = {wl: make_prompts(tok, wl, args.requests, args.prompt_len, args.prefix_len,
                                  args.seed) for wl in ("unique", "shared_prefix")}

    env = {
        "commit": git_commit(), "model": args.model, "device": args.device,
        "dtype": args.dtype, "torch": torch.__version__,
        "python": platform.python_version(), "machine": platform.machine(),
        "chip": chip(args.device), "weights_mib": model.nbytes / MiB,
        "baseline_alloc_mib": allocated_bytes(model.device) / MiB,
        "args": vars(args), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (out / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    print(json.dumps({k: env[k] for k in ("model", "device", "dtype", "torch", "chip",
                                          "weights_mib")}))

    rows = []
    for cfg in configs(args):
        if args.only and cfg["experiment"] != args.only:
            continue
        prompts = workloads[cfg["workload"]]
        pb = args.prefix_cache_blocks if cfg["prefix_cache"] else 0
        name = (f"{cfg['experiment']}_{cfg['workload']}_c{cfg['concurrency']}"
                f"_pc{int(cfg['prefix_cache'])}")
        run_config(model, prompts[: max(2 * cfg["concurrency"], 4)],  # warm-up
                   concurrency=cfg["concurrency"], prefix_blocks=pb,
                   max_new=args.max_new_tokens)
        for rep in range(args.repeats):
            reqs, stats = run_config(model, prompts, concurrency=cfg["concurrency"],
                                     prefix_blocks=pb, max_new=args.max_new_tokens)
            row = {**cfg, "repeat": rep, **stats}
            rows.append(row)
            with open(out / "raw" / f"{name}_r{rep}.jsonl", "w") as f:
                for r in reqs:
                    f.write(json.dumps({
                        "rid": r.rid, "prompt_tokens": len(r.prompt),
                        "output_tokens": len(r.output), "cached_tokens": r.cached_tokens,
                        "arrival": r.arrival, "first_token": r.first_token_time,
                        "finish": r.finish_time, "error": r.error}) + "\n")
            print(f"{name:40s} rep {rep}: {stats['output_tok_per_s']:7.1f} tok/s  "
                  f"TTFT p50 {stats['ttft_p50_ms']:7.1f} p95 {stats['ttft_p95_ms']:7.1f} ms  "
                  f"peak {stats['peak_alloc_mib']:6.0f} MiB  fail {stats['failures']}",
                  flush=True)

    fields = list(rows[0].keys())
    path = out / ("runs.csv" if not args.only else f"runs_{args.only}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")
    return 0


def chip(device: str = "") -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name()
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return platform.processor()


if __name__ == "__main__":
    raise SystemExit(main())
