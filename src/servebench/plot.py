"""Render results/runs.csv into results/servebench.png and results/summary.md.

One figure, two rows (one per experiment), three columns (throughput,
latency, memory). Points and bars are the median of the repeats; whiskers
span min..max across repeats.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(path: Path) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                r[k] = v == "True" if v in ("True", "False") else v
    return rows


def agg(rows, key_fields, metric):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in key_fields)].append(r[metric])
    return {k: (float(np.median(v)), min(v), max(v)) for k, v in groups.items()}


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=8)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_ylim(bottom=0)


def _line(ax, xs, stats, color, label, dashed=False):
    med = [stats[(x,)][0] for x in xs]
    lo = [stats[(x,)][0] - stats[(x,)][1] for x in xs]
    hi = [stats[(x,)][2] - stats[(x,)][0] for x in xs]
    ax.errorbar(xs, med, yerr=[lo, hi], color=color, lw=2, ls="--" if dashed else "-",
                marker="o", ms=5, mec="white", mew=1.2, capsize=0, elinewidth=1.2,
                label=label)
    return med


def _bars(ax, stats, fmt):
    workloads = ["unique", "shared_prefix"]
    x = np.arange(len(workloads))
    w = 0.36
    for i, (pc, color, label) in enumerate([(False, BLUE, "prefix cache off"),
                                            (True, ORANGE, "prefix cache on")]):
        med = [stats[(wl, pc)][0] for wl in workloads]
        lo = [stats[(wl, pc)][0] - stats[(wl, pc)][1] for wl in workloads]
        hi = [stats[(wl, pc)][2] - stats[(wl, pc)][0] for wl in workloads]
        pos = x + (i - 0.5) * (w + 0.02)
        ax.bar(pos, med, w, color=color, label=label, yerr=[lo, hi],
               error_kw={"elinewidth": 1, "ecolor": TEXT2, "capsize": 0})
        tops = [stats[(wl, pc)][2] for wl in workloads]  # label above the whisker
        for p, m, top in zip(pos, med, tops):
            ax.annotate(fmt.format(m), (p, top), ha="center", va="bottom", fontsize=8,
                        color=TEXT, xytext=(0, 3), textcoords="offset points")
    ax.set_xticks(x, ["unique prompts", "shared 512-token prefix"])
    ax.margins(y=0.15)


def plot(rows: list[dict], env: dict, out: Path) -> None:
    bat = [r for r in rows if r["experiment"] == "batching"]
    pre = [r for r in rows if r["experiment"] == "prefix"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    fig.patch.set_facecolor("white")

    xs = sorted({r["concurrency"] for r in bat})
    a = axes[0]
    _line(a[0], xs, agg(bat, ["concurrency"], "output_tok_per_s"), BLUE, "output tokens/s")
    _style(a[0], "Throughput", "output tokens / s")
    _line(a[1], xs, agg(bat, ["concurrency"], "ttft_p50_ms"), BLUE, "p50")
    _line(a[1], xs, agg(bat, ["concurrency"], "ttft_p95_ms"), ORANGE, "p95", dashed=True)
    _style(a[1], "Time to first token", "ms")
    a[1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT)
    _line(a[2], xs, agg(bat, ["concurrency"], "peak_alloc_mib"), BLUE, "peak")
    _style(a[2], "Peak GPU memory allocated", "MiB")
    for ax in a:
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs, [str(int(x)) for x in xs])
        ax.set_xlabel("concurrent requests (= max batch size)", color=TEXT2, fontsize=9)

    b = axes[1]
    key = ["workload", "prefix_cache"]
    _bars(b[0], agg(pre, key, "output_tok_per_s"), "{:.0f}")
    _style(b[0], "Throughput", "output tokens / s")
    _bars(b[1], agg(pre, key, "ttft_p50_ms"), "{:.0f}")
    _style(b[1], "Time to first token (p50)", "ms")
    _bars(b[2], agg(pre, key, "peak_alloc_mib"), "{:.0f}")
    _style(b[2], "Peak GPU memory allocated", "MiB")
    b[0].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")

    c = int(pre[0]["concurrency"]) if pre else 0
    fig.text(0.01, 0.975, "Batching: serial vs concurrent requests (unique prompts, "
             "prefix cache off)", fontsize=12, color=TEXT, weight="bold")
    fig.text(0.01, 0.485, f"Prefix caching at fixed concurrency {c}", fontsize=12,
             color=TEXT, weight="bold")
    a_ = env.get("args", {})
    fig.text(0.01, 0.005,
             f"{env.get('model')} · {env.get('dtype')} · {env.get('chip')} ({env.get('device')}) "
             f"· torch {env.get('torch')} · {a_.get('requests')} requests/run · "
             f"prompt {a_.get('prompt_len')} tok · output {a_.get('max_new_tokens')} tok "
             f"· median of {a_.get('repeats')} runs, whiskers = min-max · commit "
             f"{env.get('commit')}", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.965), h_pad=4.5)
    fig.savefig(out, dpi=150)


def table(rows: list[dict]) -> str:
    keys = ["experiment", "workload", "concurrency", "prefix_cache"]
    metrics = ["output_tok_per_s", "ttft_p50_ms", "ttft_p95_ms", "tpot_p50_ms",
               "peak_alloc_mib", "kv_cache_mib", "prefix_cache_mib",
               "prefix_hit_tokens_frac", "failures"]
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    head = ("| Experiment | Prompts | Concurrency | Prefix cache | Output tok/s | "
            "TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | Peak MiB | KV pool MiB | "
            "Prefix cache MiB | Prompt tokens from cache | Failures |")
    lines = [head, "|" + "---|" * 4 + "---:|" * 9]
    for k, rs in groups.items():
        med = {m: float(np.median([r[m] for r in rs])) for m in metrics}
        fails = int(sum(r["failures"] for r in rs))
        total = int(sum(r["requests"] for r in rs))
        lines.append(
            f"| {k[0]} | {k[1]} | {int(k[2])} | {'on' if k[3] else 'off'} | "
            f"{med['output_tok_per_s']:.1f} | {med['ttft_p50_ms']:.0f} | "
            f"{med['ttft_p95_ms']:.0f} | {med['tpot_p50_ms']:.1f} | "
            f"{med['peak_alloc_mib']:.0f} | {med['kv_cache_mib']:.0f} | "
            f"{med['prefix_cache_mib']:.0f} | {med['prefix_hit_tokens_frac']:.0%} | "
            f"{fails}/{total} |")
    return "\n".join(lines) + "\n"


PANELS = [("ttft_p95_ms", "Time to first token, p95", "s", 1e-3),
          ("queue_p95_ms", "Time in the queue, p95", "s", 1e-3),
          ("gap_p99_ms", "Pause between tokens, p99", "ms", 1),
          ("output_tok_per_s", "Output", "tokens / s", 1),
          ("rejected_frac", "Turned away", "% of requests", 100)]
PROMPTS = {"unique": "Unique prompts, prefix cache off",
           "shared_prefix": "Shared 512-token prefix, prefix cache on"}


def plot_openloop(rows: list[dict], env: dict, out: Path) -> None:
    a_ = env["args"]
    fig, axes = plt.subplots(2, len(PANELS), figsize=(16, 7.4))
    fig.patch.set_facecolor("white")
    for row, workload, top in zip(axes, PROMPTS, (0.975, 0.485)):
        fig.text(0.01, top, PROMPTS[workload], fontsize=12, color=TEXT, weight="bold")
        for ax, (metric, title, unit, scale) in zip(row, PANELS):
            for chunk, color, label in (("whole", BLUE, "whole-prompt prefill"),
                                        (a_["chunk"], ORANGE, f"{a_['chunk']}-token chunks")):
                mine = [{**r, metric: r[metric] * scale} for r in rows
                        if r["workload"] == workload and r["chunk"] == chunk]
                _line(ax, sorted({r["rate"] for r in mine}), agg(mine, ["rate"], metric),
                      color, label)
            _style(ax, title, unit)
            ax.set_xlabel("requests offered / s", color=TEXT2, fontsize=9)
            ax.set_xlim(left=0)
    axes[0][-1].legend(frameon=False, fontsize=8.5, labelcolor=TEXT, loc="upper left")
    fig.text(0.01, 0.005,
             f"{env['model']} · {env['dtype']} · {env['chip']} ({env['device']}) · Poisson "
             f"arrivals for {a_['window']:g} s · {a_['prompt_len']}-token prompts, "
             f"{a_['max_new_tokens']} output tokens · batch {a_['max_batch']}, queue "
             f"{a_['max_queue']} · median of {a_['repeats']} runs, whiskers = min-max · commit "
             f"{env['commit']}", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.965), h_pad=4.5)
    fig.savefig(out, dpi=150)


def openloop_table(rows: list[dict], env: dict) -> str:
    groups = defaultdict(list)
    for r in rows:
        chunk = r["chunk"] if r["chunk"] == "whole" else int(r["chunk"])
        groups[r["workload"], r["rate"], chunk].append(r)

    def cells(rs):
        med = {m: float(np.median([r[m] for r in rs])) for m in
               ("ttft_p50_ms", "ttft_p95_ms", "queue_p95_ms", "gap_p50_ms", "gap_p99_ms",
                "output_tok_per_s")}
        rejected, offered = (int(sum(r[k] for r in rs)) for k in ("rejected", "offered"))
        return (f"{med['ttft_p50_ms']:,.0f} | {med['ttft_p95_ms']:,.0f} | "
                f"{med['queue_p95_ms']:,.0f} | {med['gap_p50_ms']:.0f} | {med['gap_p99_ms']:.0f} | "
                f"{med['output_tok_per_s']:.0f} | {rejected}/{offered} |")

    metrics = ("TTFT p50 | TTFT p95 | Queue p95 | Pause p50 | Pause p99 | Output tok/s | "
               "Turned away |")
    a_ = env["args"]
    main_sweep = ("whole", a_["chunk"])
    L = ["# Paced arrivals", "",
         "Times in ms, median across repeats; turned-away requests are summed. *Pause* is the "
         "time between two tokens of one request. Raw: `runs.csv`, `raw/`.", "",
         "| Prompts | Requests/s | Prefill | " + metrics, "|---|---:|---|" + "---:|" * 7]
    for (w, rate, chunk), rs in sorted(groups.items(), key=lambda g: (g[0][0] != "unique",
                                                                      g[0][1], str(g[0][2]) != "whole")):
        if chunk in main_sweep:
            L.append(f"| {w} | {rate:g} | {chunk} | " + cells(rs))
    L += ["", f"## Chunk size, unique prompts at {a_['chunk_rate']:g} requests/s", "",
          "| Prompt tokens per step | " + metrics, "|---|" + "---:|" * 7]
    at = [(c, rs) for (w, rate, c), rs in groups.items()
          if w == "unique" and rate == a_["chunk_rate"]]
    for chunk, rs in sorted(at, key=lambda g: -1e9 if g[0] == "whole" else -g[0]):
        L.append(f"| {chunk} | " + cells(rs))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="servebench-plot")
    ap.add_argument("--results", default="results")
    ap.add_argument("--openloop", type=Path, help="folder written by servebench-openloop")
    args = ap.parse_args(argv)
    if args.openloop:
        rows = load(args.openloop / "runs.csv")
        env = json.loads((args.openloop / "env.json").read_text())
        plot_openloop(rows, env, args.openloop / "openloop.png")
        (args.openloop / "report.md").write_text(openloop_table(rows, env))
        print(f"wrote {args.openloop / 'openloop.png'} and {args.openloop / 'report.md'}")
        return 0
    res = Path(args.results)
    rows = load(res / "runs.csv")
    env = json.loads((res / "env.json").read_text())
    plot(rows, env, res / "servebench.png")
    (res / "summary.md").write_text(
        "Median across repeats. Raw per-run rows: runs.csv; per-request rows: raw/.\n\n"
        + table(rows))
    print(f"wrote {res / 'servebench.png'} and {res / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
