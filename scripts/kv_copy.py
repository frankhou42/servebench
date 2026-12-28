"""Before and after the two KV-copy fixes described in the README.

The first version of the engine copied cached K/V twice on every decode step:

  gather   cache[slots, :, :len]        a copy of every running sequence's K/V
  repeat   repeat_interleave(K/V, G)    one copy per query head

This script puts either or both copies back (rebuilt from the README's
description, since the slow version was never committed), then measures one
decode step at several batch sizes. It also generates text with all four
versions and compares the tokens, and saves a profiler trace of one step before
and after.

    uv run python scripts/kv_copy.py --out results/kv_copy

It runs on MPS or CUDA. Keep results from different devices in different
folders: they are not comparable.
"""
import argparse
import csv
import gzip
import json
import shutil
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from torch.profiler import ProfilerActivity, profile

from servebench.bench import chip, default_device, git_commit
from servebench.engine import Engine, Request, sync
from servebench.model import Model
from servebench.workload import make_prompts


class CopyOnGather(Model):
    @staticmethod
    def _gather(ck, cv, slots, contiguous, kv_len):
        return ck[slots, :, :kv_len], cv[slots, :, :kv_len]


class CopyPerHead(Model):
    def _expand_mask(self, mask, T):
        return mask

    @staticmethod
    def _attend(q, keys, vals, mask):
        G = q.shape[1] // keys.shape[1]
        return F.scaled_dot_product_attention(q, keys.repeat_interleave(G, 1),
                                              vals.repeat_interleave(G, 1), attn_mask=mask)


class CopyBoth(CopyOnGather, CopyPerHead):
    pass


VERSIONS = {"before (both copies)": CopyBoth, "gather copy only": CopyOnGather,
            "per-head copy only": CopyPerHead, "after (no copies)": Model}


def decode_ms(model, batch, context, steps):
    cache = model.new_cache(batch)
    slots, tokens, lengths = list(range(batch)), [1] * batch, [context] * batch
    times = []
    for i in range(steps + 5):
        sync(model.device)
        t0 = time.perf_counter()
        model.decode(cache, slots, tokens, lengths).argmax(-1).tolist()
        if i >= 5:  # the first few steps compile kernels
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def generate(model, prompts, max_new):
    engine = Engine(model, max_batch=len(prompts))
    for i, p in enumerate(prompts):
        engine.submit(Request(i, p, max_new))
    done = []
    while engine.busy():
        done += engine.step()
    return [r.output for r in sorted(done, key=lambda r: r.rid)]


def trace(model, batch, context, path):
    activities = [ProfilerActivity.CPU]
    if model.device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    cache = model.new_cache(batch)
    step = (cache, list(range(batch)), [1] * batch, [context] * batch)
    for _ in range(3):
        model.decode(*step).argmax(-1).tolist()
    with profile(activities=activities) as prof:
        model.decode(*step).argmax(-1).tolist()
    raw = path.with_suffix("")
    prof.export_chrome_trace(str(raw))
    with open(raw, "rb") as src, gzip.open(path, "wb") as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8, 16])
    ap.add_argument("--context", type=int, default=576, help="tokens already in the cache")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("results/kv_copy"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = Model.from_pretrained(args.model, max_len=608, dtype=getattr(torch, args.dtype),
                                  device=args.device)
    tok = Tokenizer.from_file(str(Path(snapshot_download(
        args.model, allow_patterns=["tokenizer.json"])) / "tokenizer.json"))
    rows, ms = [], {}
    for rep in range(args.repeats):
        for batch in args.batches:
            for name, cls in VERSIONS.items():
                model.__class__ = cls  # same weights, different attention code
                t = decode_ms(model, batch, args.context, args.steps)
                rows.append([name, batch, rep, f"{t:.3f}"])
                ms.setdefault((name, batch), []).append(t)
    with open(args.out / "decode_ms.csv", "w", newline="") as f:
        csv.writer(f).writerows([["version", "batch", "repeat", "median_step_ms"], *rows])

    prompts = make_prompts(tok, "unique", 16, 128, 0)
    outputs = {}
    for name, cls in VERSIONS.items():
        model.__class__ = cls
        outputs[name] = generate(model, prompts, 64)
    ref = outputs["after (no copies)"]

    def agreement(got):
        same = sum(a == b for x, y in zip(got, ref) for a, b in zip(x, y))
        return same, sum(map(len, ref)), sum(x == y for x, y in zip(got, ref))

    for name, file in (("before (both copies)", "before"), ("after (no copies)", "after")):
        model.__class__ = VERSIONS[name]
        trace(model, max(args.batches), args.context, args.out / f"trace_{file}.json.gz")

    env = {"commit": git_commit(), "device": args.device, "chip": chip(args.device),
           "torch": torch.__version__, "model": args.model, "dtype": args.dtype,
           "context": args.context, "steps": args.steps, "repeats": args.repeats}
    (args.out / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    lines = [f"# One decode step, before and after ({env['chip']}, {args.device})", "",
             f"Milliseconds, median of {args.repeats} repeats of {args.steps} steps, "
             f"{args.context} tokens of context, {args.dtype}. Raw: `decode_ms.csv`.", "",
             "| Version | " + " | ".join(f"batch {b}" for b in args.batches)
             + " | Same tokens as after | Same sequences |",
             "|---|" + "---:|" * (len(args.batches) + 2)]
    for name in VERSIONS:
        same, total, seqs = agreement(outputs[name])
        lines.append(f"| {name} | " + " | ".join(
            f"{statistics.median(ms[name, b]):.1f}" for b in args.batches)
            + f" | {same}/{total} | {seqs}/{len(ref)} |")
    text = "\n".join(lines) + "\n"
    (args.out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
