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
| Code | commit `564f21e` produced the measurements (recorded in [`results/env.json`](results/env.json)) |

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
- **Why TTFT grows.** Prefill runs one request at a time, about 230 ms for 544 tokens. In a closed loop with fixed output lengths, clients tend to finish together, so a new request waits behind up to C − 1 other prefills. TTFT p95 at C = 16 is 3.3 s. The time between tokens also rises, from 33 to 64 ms, because the running batch stalls while newcomers prefill. Chunked prefill shortens those stalls, at a price (see [below](#paced-arrivals-past-the-point-of-overload)).
- **Why memory grows.** The KV pool scales with batch size: 24 MiB per slot here, 380 MiB at 16 slots. The weights stay fixed at 690 MiB.
- **Prefix cache on shared prompts.** 92% of prompt tokens come from the cache. Only the first request misses, and every request still prefills its 32 unique tokens. Prefill drops from about 230 ms to about 37 ms per request, which accounts for both the TTFT drop and the throughput gain.
- **Prefix cache on unique prompts.** Nothing is ever reused, but the cache still fills to its 256-block capacity (160 MiB) and pays a clone per block. The result is higher memory and a slightly lower median, with one noisy repeat at 105.6 tok/s. Here the cache is pure cost.

### A confound I checked

With the cache off, the shared-prefix and unique prompt sets should perform the same: same lengths, same compute. In the main run, however, shared-prefix came out at 116.5 tok/s against 127.8 for unique. Those runs happened about 10 minutes apart, late in a 25-minute run. To test whether the gap came from timing rather than the prompts, [`scripts/order_check.py`](scripts/order_check.py) alternates the two sets back to back. Both land at about 122 tok/s ([output](results/order_check.txt)), so the gap is drift over the run. The off/on comparisons ran adjacent to each other, with cache-on second. If anything, drift therefore *understates* the cache's gain. Measured against the drift-free 122 tok/s, the throughput gain is +51% rather than +59%. The TTFT reduction is large enough that drift doesn't change the conclusion.

## Paced arrivals: past the point of overload

In the test above, each client waits for its answer before sending again, so a slow server slows its own load down. Here requests arrive at random times (Poisson) at a fixed average rate, whether or not the server keeps up. Up to 16 run, up to 32 wait, and the rest are turned away. Latency counts from the moment a request was due.

![Latency, queue time, output and rejections against offered load](results/openloop/openloop.png)

| Prompts | Requests/s | Prefill | TTFT p95 | Queue p95 | Pause between tokens p99 | Output tok/s | Turned away |
|---|---:|---|---:|---:|---:|---:|---:|
| unique | 2 | whole | 1.5 s | 1.2 s | 533 ms | 96 | 0/160 |
| unique | 2 | 128-token chunks | 5.6 s | 5.0 s | 190 ms | 82 | 0/160 |
| unique | 5 | whole | 13.0 s | 12.8 s | 1,168 ms | 138 | 99/433 |
| unique | 5 | 128-token chunks | 20.2 s | 19.6 s | 179 ms | 93 | 191/433 |
| shared prefix, cached | 4 | whole | 1.4 s | 1.3 s | 150 ms | 200 | 0/323 |
| shared prefix, cached | 8 | whole | 7.1 s | 7.0 s | 175 ms | 272 | 217/712 |

54 runs, 5,588 requests, no failures. All rates and chunk sizes are in [the report](results/openloop/report.md), with every token's time in [`raw/`](results/openloop/raw).

- **Saturation.** Output stops growing at about 138 tok/s for unique prompts (about 2.2 requests/s) and 272 tok/s for shared ones (about 4.2 requests/s). Beyond that, nearly all of the time to first token is spent in the queue.
- **The prefix cache roughly doubles the load the server can take**, because a hit leaves 32 tokens to prefill instead of 544.
- **Chunked prefill is a bad trade here for unique prompts.** Spreading a prompt over several steps does what it should: running requests pause for at most about 0.2 s (p99) instead of 0.35 to 1.2 s. But peak output falls by a third, so the queue grows and time to first token gets worse at every rate. Smaller chunks cost more: at 2 requests/s, 64-token chunks bring p95 time to first token to 16.9 s.
- **Why it costs so much** ([`scripts/chunk_cost.py`](scripts/chunk_cost.py), [output](results/chunk_cost.txt)). Every pass has a fixed cost, so a 544-token prompt takes 226 ms whole and 312 ms in chunks of 128. The half-filled slot also leaves a hole in the batch, which brings back the copy described [below](#two-optimizations-found-by-profiling): one decode step takes 79 ms instead of 42. The second part is a flaw of this engine, not of chunking. Paged KV storage would avoid it.
- **With a shared prefix, chunking changes little,** since there are only 32 tokens left to split. Which mode comes out ahead changes from run to run.

## Correctness

`uv run pytest` runs on CPU in float32 against SmolLM2-135M:

| Test | Checks |
|---|---|
| `test_logits_match_transformers` | the hand-written forward pass matches Hugging Face `transformers` logits (tolerance 1e-3), including when the prompt is prefilled in two chunks, as on a prefix-cache hit |
| `test_greedy_matches_transformers_generate` | the engine's greedy output equals `transformers.generate()`, token for token |
| `test_batching_and_prefix_cache_do_not_change_outputs` | 10 requests served serially, batched, and batched with the prefix cache produce identical tokens |
| `test_prefix_hits_are_block_aligned_and_leave_last_token` | hits cover whole 16-token blocks, and the last prompt token is always prefilled, since its logits are needed |
| `test_chunked_prefill_does_not_change_outputs` | chunks of 1, 7, 16 and 100 tokens, with and without the prefix cache, give the same tokens as serving whole prompts one at a time |
| `test_chunked_prefill_respects_budget_and_keeps_decoding` | no step exceeds the chunk size, and a running request gets a token in every step |
| `test_full_queue_turns_requests_away`, `test_open_loop_counts_latency_from_the_due_time` | admission control and the paced load generator |
| `test_kv_copy_versions_agree` | the slow attention versions used for the before/after comparison compute the same tokens |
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

The slow version was never committed, so [`scripts/kv_copy.py`](scripts/kv_copy.py) rebuilds it from this description and measures each copy separately. One decode step with 576 tokens of context, in ms ([raw data](results/kv_copy/decode_ms.csv), M1 Pro, MPS):

| Version | Batch 1 | Batch 8 | Batch 16 | Same tokens as after |
|---|---:|---:|---:|---:|
| before (both copies) | 37.9 | 111.9 | 208.3 | 1024/1024 |
| gather copy only | 37.8 | 54.0 | 86.2 | 1024/1024 |
| per-head copy only | 38.2 | 85.5 | 150.6 | 1024/1024 |
| after (no copies) | 37.3 | 38.9 | **42.5** | 1024/1024 |

The step is now bound by kernel-launch overhead, which is expected for a 360M model on MPS. Profiler traces of one step before and after are in [`results/kv_copy/`](results/kv_copy) (open them at [ui.perfetto.dev](https://ui.perfetto.dev)). On MPS they show the operations the CPU issues, not how long the GPU takes to run them.

## Limits

- **One machine, one small model.** SmolLM2-360M in float16 on an M1 Pro through PyTorch MPS. On a CUDA GPU with a larger model, decode is memory-bandwidth-bound rather than launch-bound, so the batching curve will look different. [`scripts/cuda.sh`](scripts/cuda.sh) is written to run everything there and keep the results in a separate folder, but it hasn't been run yet. (On Linux the lockfile installs the CPU build of PyTorch, for CI. The script swaps in the CUDA build.)
- **"GPU memory" is unified memory.** On Apple silicon, CPU and GPU share RAM. The figure is `torch.mps.current_allocated_memory()` sampled after every engine step: weights + KV pool + prefix cache + live tensors. Transient activations inside a step are not captured, so the real high-water mark is somewhat higher.
- **Prefill runs one request at a time.** A request that arrives while 7 others are also being admitted waits behind their prefills. That is most of TTFT at high concurrency. Chunked prefill is available (`prefill_chunk`) but costs more than it gains on this machine. Batching several prefills is not implemented.
- **The prefix cache copies blocks instead of sharing them.** A hit saves prefill compute, but the cached blocks are copied into the request's slot, so cache memory adds to the KV pool rather than replacing part of it. Paged attention (vLLM) shares the physical blocks.
- **Short load tests.** Each paced run offers 30 s of arrivals, 3 times. That shows where the server saturates. The p95 values near saturation vary a lot between runs, as the whiskers show.
- Greedy decoding only, with no sampling.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), and an Apple-silicon Mac (MPS) or a CUDA GPU (`scripts/cuda.sh`) for the benchmark. CPU works for the tests.

```sh
uv sync
uv run pytest -q                       # correctness (~30 s, downloads SmolLM2-135M)
uv run servebench --out results        # ~25 min on an M1 Pro, downloads SmolLM2-360M
uv run servebench-plot --results results
uv run servebench-openloop             # ~40 min: paced arrivals
uv run servebench-plot --openloop results/openloop
uv run python scripts/kv_copy.py       # ~2 min: before/after the KV-copy fixes
uv run python scripts/chunk_cost.py    # ~1 min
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
src/servebench/openloop.py   paced (Poisson) load generator, queue limit, chunk sweep
src/servebench/plot.py       charts + summary tables
tests/test_engine.py         correctness tests
scripts/order_check.py       run-order drift check
scripts/kv_copy.py           decode step before and after the KV-copy fixes
scripts/chunk_cost.py        what a prefill pass and a scattered batch cost
scripts/cuda.sh              everything on an NVIDIA GPU (not run yet)
results/                     everything the README cites
```
