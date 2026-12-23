"""Paced arrivals: what happens when requests don't wait for each other?

In the closed-loop benchmark (bench.py) a slow server slows its own clients
down, so it can never be overloaded. Here requests arrive at random times
(Poisson) at a fixed average rate whether or not the server keeps up. At most
`max_queue` requests wait; the rest are turned away.

Every configuration at one rate and repeat sees the same arrival times and the
same prompts. Latency counts from the time a request was due to arrive, even
if the engine was in the middle of a step then.

Two sweeps, both with whole-prompt and chunked prefill:
  load     arrival rates from light load to overload, unique and shared prompts
  chunks   chunk sizes at one rate below saturation
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from .bench import MiB, chip, default_device, git_commit
from .engine import BLOCK, Engine, Request, sync
from .model import Model
from .workload import make_prompts


def arrival_times(rate: float, window: float, seed: int) -> list[float]:
    """Poisson arrivals in [0, window). A seed gives the same pattern at every
    rate, only stretched, so rates differ in speed and not in luck."""
    rng, t, out = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(1.0) / rate
        if t >= window:
            return out
        out.append(t)


def open_loop(engine: Engine, prompts: list[list[int]], due: list[float],
              max_new: int) -> tuple[list[Request], float]:
    """Sends prompts[i] at due[i] seconds and runs until all are answered."""
    done: list[Request] = []
    sync(engine.model.device)
    t0 = time.perf_counter()
    i = 0
    while i < len(due) or engine.busy():
        now = time.perf_counter() - t0
        while i < len(due) and due[i] <= now:
            req = Request(i, prompts[i], max_new, arrival=t0 + due[i])
            if not engine.submit(req):
                done.append(req)
            i += 1
        if engine.busy():
            done += engine.step()
        elif i < len(due):
            time.sleep(max(0.0, t0 + due[i] - time.perf_counter()))
    return sorted(done, key=lambda r: r.rid), t0


def summarize(reqs: list[Request], t0: float, window: float) -> dict:
    ok = [r for r in reqs if r.error is None]
    rejected = sum(r.rejected for r in reqs)

    def pct(values, p):
        return float(np.percentile(values, p)) if len(values) else float("nan")

    ttft = [(r.first_token_time - r.arrival) * 1e3 for r in ok]
    queue = [(r.start_time - r.arrival) * 1e3 for r in ok]
    gaps = [d * 1e3 for r in ok for d in np.diff(r.token_times)]
    return {
        "offered": len(reqs), "completed": len(ok), "rejected": rejected,
        "failures": len(reqs) - len(ok) - rejected,
        "rejected_frac": rejected / len(reqs),
        # Only tokens produced while requests were still arriving: afterwards
        # the queue drains and the rate says nothing about this load.
        "output_tok_per_s": sum(t - t0 <= window for r in ok for t in r.token_times) / window,
        "ttft_p50_ms": pct(ttft, 50), "ttft_p95_ms": pct(ttft, 95),
        "queue_p50_ms": pct(queue, 50), "queue_p95_ms": pct(queue, 95),
        "gap_p50_ms": pct(gaps, 50), "gap_p99_ms": pct(gaps, 99),
        "e2e_p95_ms": pct([(r.finish_time - r.arrival) * 1e3 for r in ok], 95),
        "prefix_hit_tokens_frac": (sum(r.cached_tokens for r in ok)
                                   / max(1, sum(len(r.prompt) for r in ok))),
    }


def plan(args) -> list[dict]:
    """One dict per run. Whole and chunked prefill run back to back, and swap
    order every repeat, so slow drift doesn't favor one of them."""
    runs = []
    for rep in range(args.repeats):
        for workload, rates in (("unique", args.rates), ("shared_prefix", args.shared_rates)):
            for rate in rates:
                chunks = [None, args.chunk]
                if rate == args.chunk_rate and workload == "unique":
                    chunks += args.extra_chunks
                for chunk in chunks[::-1] if rep % 2 else chunks:
                    runs.append({"workload": workload, "rate": rate, "chunk": chunk,
                                 "repeat": rep})
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="servebench-openloop")
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--rates", type=float, nargs="+", default=[1, 2, 2.5, 3, 4],
                    help="requests/s, unique prompts")
    ap.add_argument("--shared-rates", type=float, nargs="+", default=[1, 2, 3, 4, 6],
                    help="requests/s, shared-prefix prompts with the prefix cache on")
    ap.add_argument("--chunk", type=int, default=128, help="prompt tokens per step")
    ap.add_argument("--extra-chunks", type=int, nargs="*", default=[64, 256])
    ap.add_argument("--chunk-rate", type=float, default=2, help="rate for the chunk-size sweep")
    ap.add_argument("--window", type=float, default=30.0, help="seconds of arrivals per run")
    ap.add_argument("--max-batch", type=int, default=16)
    ap.add_argument("--max-queue", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=544)
    ap.add_argument("--prefix-len", type=int, default=512)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--prefix-cache-blocks", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/openloop")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    max_len = (args.prompt_len + args.max_new_tokens + BLOCK - 1) // BLOCK * BLOCK
    model = Model.from_pretrained(args.model, max_len=max_len, dtype=getattr(torch, args.dtype),
                                  device=args.device)
    tok = Tokenizer.from_file(str(Path(snapshot_download(
        args.model, allow_patterns=["tokenizer.json"])) / "tokenizer.json"))
    most = max(len(arrival_times(r, args.window, s)) for s in range(args.repeats)
               for r in (*args.rates, *args.shared_rates))
    prompts = {w: make_prompts(tok, w, most, args.prompt_len, args.prefix_len)
               for w in ("unique", "shared_prefix")}
    (out / "env.json").write_text(json.dumps({
        "commit": git_commit(), "model": args.model, "device": args.device,
        "dtype": args.dtype, "torch": torch.__version__, "python": platform.python_version(),
        "chip": chip(args.device), "weights_mib": model.nbytes / MiB, "args": vars(args),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=2) + "\n")

    def engine(run):
        gc.collect()
        cached = run["workload"] == "shared_prefix"
        return Engine(model, args.max_batch, args.prefix_cache_blocks if cached else 0,
                      prefill_chunk=run["chunk"], max_queue=args.max_queue)

    for chunk in (None, args.chunk):  # warm-up, not recorded
        run = {"workload": "unique", "chunk": chunk}
        open_loop(engine(run), prompts["unique"], [0.0] * args.max_batch, 16)

    rows = []
    for run in plan(args):
        due = arrival_times(run["rate"], args.window, run["repeat"])
        reqs, t0 = open_loop(engine(run), prompts[run["workload"]], due, args.max_new_tokens)
        row = {**run, "chunk": run["chunk"] or "whole", **summarize(reqs, t0, args.window)}
        rows.append(row)
        name = f"{run['workload']}_rate{run['rate']:g}_chunk{row['chunk']}_r{run['repeat']}"
        with open(out / "raw" / f"{name}.jsonl", "w") as f:
            for r in reqs:
                def ms(t):
                    return None if t is None else round((t - t0) * 1e3, 2)
                f.write(json.dumps({"rid": r.rid, "arrival_ms": ms(r.arrival),
                                    "start_ms": ms(r.start_time), "rejected": r.rejected,
                                    "error": r.error, "cached_tokens": r.cached_tokens,
                                    "token_ms": [ms(t) for t in r.token_times]}) + "\n")
        print(f"{name:42s} {row['output_tok_per_s']:6.1f} tok/s  TTFT p95 {row['ttft_p95_ms']:7.0f}"
              f"  queue p95 {row['queue_p95_ms']:7.0f}  gap p99 {row['gap_p99_ms']:6.0f} ms"
              f"  rejected {row['rejected']}/{row['offered']}", flush=True)
        with open(out / "runs.csv", "w", newline="") as f:  # rewritten each time: safe to stop
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {out / 'runs.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
