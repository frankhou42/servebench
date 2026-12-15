# ServeBench

A small LLM serving engine written from scratch in PyTorch: a Llama-architecture model with its own KV cache, **continuous batching**, and a **block-level prefix cache**. It serves one small model (SmolLM2-360M) and measures what batching and prefix caching do to latency, throughput and memory.

![ServeBench results](results/servebench.png)

**In two sentences:** batching shares each decode step's fixed cost across requests, so 16 concurrent requests get **6.6× the throughput** of serial serving (26.7 → 175.5 output tok/s) for 1.5× the memory. Prefills still run one at a time, though, so time to first token grows almost linearly with concurrency (p50 234 → 1,839 ms). A prefix cache turns a shared 512-token prompt into a memory copy instead of a prefill, cutting **TTFT p50 5× (1,119 → 225 ms)** and raising throughput 59% for **+104 MiB**. On prompts with nothing in common it only costs memory (+203 MiB, no speedup).

## Setup (fixed across every run)

| | |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-360M`, float16 |
| Hardware | Apple M1 Pro (16 GB unified memory), PyTorch 2.9.1 MPS backend |
| Requests | 48 per run, closed-loop clients, greedy decoding |
| Prompt | 544 tokens; *shared-prefix* set = one common 512-token prefix + 32 unique tokens |
| Output | exactly 64 tokens (EOS ignored) |
| Repeats | 1 unmeasured warm-up + 3 measured runs per configuration; tables show the median |
| Code | commit `a8c62c4` produced the measurements (recorded in [`results/env.json`](results/env.json)) |

Each experiment changes one variable. **Batching** sweeps concurrency over 1, 2, 4, 8, 16, with max batch size = concurrency, unique prompts, and the prefix cache off. Concurrency 1 is serial serving. **Prefix caching** holds concurrency at 8 and crosses cache off/on with unique/shared-prefix prompts.

## Results

| Experiment | Prompts | Concurrency | Prefix cache | Output tok/s | TTFT p50 ms | TTFT p95 ms | TPOT p50 ms | Peak MiB | KV pool MiB | Prefix cache MiB | Prompt tokens from cache | Failures |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| batching | unique | 1 | off | 26.7 | 234 | 249 | 33.4 | 714 | 24 | 0 | 0% | 0/144 |
| batching | unique | 2 | off | 44.4 | 373 | 582 | 40.0 | 738 | 48 | 0 | 0% | 0/144 |
| batching | unique | 4 | off | 75.6 | 648 | 1088 | 43.0 | 786 | 95 | 0 | 0% | 0/144 |
| batching | unique | 8 | off | 126.1 | 979 | 1739 | 49.4 | 881 | 190 | 0 | 0% | 0/144 |
| batching | unique | 16 | off | 175.5 | 1839 | 3334 | 63.7 | 1072 | 380 | 0 | 0% | 0/144 |
| prefix | unique | 8 | off | 127.8 | 966 | 1704 | 48.4 | 881 | 190 | 0 | 0% | 0/144 |
| prefix | unique | 8 | on | 125.1 | 997 | 1772 | 49.5 | 1084 | 190 | 160 | 0% | 0/144 |
| prefix | shared_prefix | 8 | off | 116.5 | 1119 | 1929 | 52.1 | 881 | 190 | 0 | 0% | 0/144 |
| prefix | shared_prefix | 8 | on | 184.9 | 225 | 493 | 40.2 | 985 | 190 | 80 | 92% | 0/144 |

*TTFT* is time to first token, measured from when the client sends the request. *TPOT* is time per output token after the first. *Peak MiB* is the most memory allocated on the GPU at any sampled point (see Limits). The *KV pool* is the preallocated cache, `max_batch` slots × 608 positions. 432 requests in total, 0 failures.

Raw data: per-run rows in [`results/runs.csv`](results/runs.csv), and one JSON line per request (arrival, first token, finish, cached tokens) in [`results/raw/`](results/raw/).

### Reading the trade-offs

- **Why batching helps.** On this setup one decode step costs 33.5 ms with 1 sequence and 38.1 ms with 16 (measured in isolation). The step is bound by kernel-launch and weight-read overhead, not by per-sequence math, so 16 sequences get about 14× the tokens per unit of decode time. End-to-end throughput "only" rises 6.6×, because of prefill (next point).
- **Why TTFT grows.** Prefill runs one request at a time, about 230 ms for 544 tokens. In a closed loop with fixed output lengths, clients tend to finish together, so a new request waits behind up to C − 1 other prefills. TTFT p95 at C = 16 is 3.3 s. The time between tokens also rises, from 33 to 64 ms, because the running batch stalls while newcomers prefill. Batched or chunked prefill is the fix (see Limits).
- **Why memory grows.** The KV pool scales with batch size: 24 MiB per slot here, 380 MiB at 16 slots. The weights stay fixed at 690 MiB.
- **Prefix cache on shared prompts.** 92% of prompt tokens come from the cache. Only the first request misses, and every request still prefills its 32 unique tokens. Prefill drops from about 230 ms to about 37 ms per request, which accounts for both the TTFT drop and the throughput gain.
- **Prefix cache on unique prompts.** Nothing is ever reused, but the cache still fills to its 256-block capacity (160 MiB) and pays a clone per block. The result is higher memory and a slightly lower median, with one noisy repeat at 105.6 tok/s. Here the cache is pure cost.

### A confound I checked

With the cache off, the shared-prefix and unique prompt sets should perform the same: same lengths, same compute. In the main run, however, shared-prefix came out at 116.5 tok/s against 127.8 for unique. Those runs happened about 10 minutes apart, late in a 25-minute run. To test whether the gap came from timing rather than the prompts, [`scripts/order_check.py`](scripts/order_check.py) alternates the two sets back to back. Both land at about 122 tok/s ([output](results/order_check.txt)), so the gap is drift over the run. The off/on comparisons ran adjacent to each other, with cache-on second. If anything, drift therefore *understates* the cache's gain. Measured against the drift-free 122 tok/s, the throughput gain is +51% rather than +59%. The TTFT reduction is large enough that drift doesn't change the conclusion.

## Correctness

`uv run pytest` runs on CPU in float32 against SmolLM2-135M:

| Test | Checks |
|---|---|
| `test_logits_match_transformers` | the hand-written forward pass matches Hugging Face `transformers` logits (tolerance 1e-3), including when the prompt is prefilled in two chunks, as on a prefix-cache hit |
| `test_greedy_matches_transformers_generate` | the engine's greedy output equals `transformers.generate()`, token for token |
| `test_batching_and_prefix_cache_do_not_change_outputs` | 10 requests served serially, batched, and batched with the prefix cache produce identical tokens |
| `test_prefix_hits_are_block_aligned_and_leave_last_token` | hits cover whole 16-token blocks, and the last prompt token is always prefilled, since its logits are needed |
| `test_prefix_cache_respects_capacity`, `test_oversized_request_fails_cleanly` | LRU capacity and memory accounting; a request that doesn't fit fails without leaking its slot |

A mutation check: if the engine skips copying cached keys into the slot, the output-equality test fails.

## How it works

ServeBench does not wrap an existing server. It implements a small serving engine around one model, so every effect in the chart traces back to code in this repo.

- **Model** (`model.py`). A Llama-architecture decoder (RMSNorm, RoPE, grouped-query attention, SwiGLU) of about 220 lines with comments, which loads the Hugging Face safetensors weights directly. Tests check its logits against `transformers` and its greedy output against `generate()`.
- **KV cache.** One preallocated tensor per layer, `[slots, kv_heads, max_len, head_dim]`. Each running request owns one slot. Memory grows with the batch size because the pool has `max_batch` slots.
- **Continuous batching** (`engine.py`). On every step, the engine admits waiting requests into free slots and prefills them, which produces each one's first token. It then runs **one batched decode step** for all running requests and frees the slots of finished ones. A new request joins the batch as soon as a slot frees up, without waiting for the batch to drain. With `max_batch = 1` this reduces to serving one request at a time.
- **Prefix cache.** Prompts are split into 16-token blocks. After a prefill, the KV of each full block is stored under the exact token prefix that ends at that block. A later request copies the longest cached run of leading blocks into its slot and prefills only the remainder. Entries are evicted LRU at a fixed capacity (256 blocks).
- **Load generator** (`bench.py`). C closed-loop clients each send a request, wait for the full response, and then send the next one, until 48 requests have completed. TTFT is measured from the moment the client sends. Generation always runs to the output limit, ignoring EOS, so every configuration produces the same number of tokens.

### Two optimizations found by profiling

The first version gained only 2.2× from batching at 8 concurrent requests. Profiling one decode step showed that its cost grew almost linearly with batch size (35 → 106 → 193 ms for B = 1, 8, 16). Weight reads are shared across the batch, so this pointed at the per-sequence KV traffic:

1. **Gathering cached K/V with advanced indexing** (`cache[slots, :, :len]`) copied every active sequence's K and V on every layer and every step. Slots are now handed out lowest-first, so the active requests usually occupy a contiguous range, and attention reads a zero-copy slice. Scattered slots fall back to `index_select`.
2. **Grouped-query attention via `repeat_interleave`** copied K and V once per query head (3× here). Instead, the 3 query heads that share a KV head are folded into the row dimension: `q.reshape(B, kv_heads, 3*T, D)`. SDPA then attends against the un-repeated K/V.

After both changes a decode step costs 33.5 / 35.2 / 38.1 ms at B = 1 / 8 / 16. The step is now bound by kernel-launch overhead, which is expected for a 360M model on MPS. `tests/` passed before and after, token for token.

## Limits

- **One machine, one small model.** SmolLM2-360M in float16 on an M1 Pro through PyTorch MPS. On a CUDA GPU with a larger model, decode is memory-bandwidth-bound rather than launch-bound, so the batching curve will look different. The method and code carry over: `--device cuda` works, though only MPS was measured here.
- **"GPU memory" is unified memory.** On Apple silicon, CPU and GPU share RAM. The figure is `torch.mps.current_allocated_memory()` sampled after every engine step: weights + KV pool + prefix cache + live tensors. Transient activations inside a step are not captured, so the real high-water mark is somewhat higher.
- **Prefill runs one request at a time.** A request that arrives while 7 others are also being admitted waits behind their prefills. That is most of TTFT at high concurrency. Batched or chunked prefill (as in vLLM and SGLang) is the obvious next step.
- **The prefix cache copies blocks instead of sharing them.** A hit saves prefill compute, but the cached blocks are copied into the request's slot, so cache memory adds to the KV pool rather than replacing part of it. Paged attention (vLLM) shares the physical blocks.
- **Closed-loop load only.** C clients, each waiting for its previous response. An open-loop (Poisson-arrival) test would show queueing behaviour under overload, which this one cannot.
- Greedy decoding only, with no sampling.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), and an Apple-silicon Mac (MPS) or a CUDA GPU (`--device cuda`) for the benchmark. CPU works for the tests.

```sh
uv sync
uv run pytest -q                       # correctness (~30 s, downloads SmolLM2-135M)
uv run servebench --out results        # ~25 min on an M1 Pro, downloads SmolLM2-360M
uv run servebench-plot --results results
# or all of the above:
scripts/reproduce.sh
```

`uv run servebench --help` lists every knob: model, dtype, request count, prompt/prefix/output lengths, the concurrency sweep, cache capacity, and repeats.

## Layout

```
src/servebench/model.py      Llama decoder + slot KV cache (prefill / batched decode)
src/servebench/engine.py     continuous-batching scheduler, prefix cache
src/servebench/workload.py   deterministic prompt sets
src/servebench/bench.py      closed-loop load generator, experiments, raw output
src/servebench/plot.py       chart + summary table
tests/test_engine.py         correctness tests
scripts/order_check.py       run-order drift check
results/                     everything the README cites
```
