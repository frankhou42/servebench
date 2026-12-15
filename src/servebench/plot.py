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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="servebench-plot")
    ap.add_argument("--results", default="results")
    args = ap.parse_args(argv)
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
