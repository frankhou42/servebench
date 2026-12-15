"""Serving engine: iteration-level (continuous) batching plus an optional
block-level prefix cache.

Each call to step():
  1. admits waiting requests into free cache slots. Each admitted request is
     prefilled on its own, which produces its first token (TTFT is measured
     here);
  2. runs one batched decode step that produces the next token for every
     running request;
  3. retires requests that reached max_new_tokens and frees their slots.

With max_batch=1 this degenerates to serving requests one at a time.

Prefix cache: prompts are split into 16-token blocks. After a prefill, the
KV of every full prompt block is copied into a cache keyed by the exact token
prefix ending at that block. A new request reuses the longest cached run of
leading blocks (copying them into its slot) and prefills only the rest.
Entries are evicted LRU once the cache holds `prefix_cache_blocks` blocks.
Unlike vLLM's paged attention this copies KV instead of sharing pages, so a
hit saves prefill compute but not memory.
"""
from __future__ import annotations

import heapq
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import torch

from .model import KVCache, Model

BLOCK = 16


@dataclass
class Request:
    rid: int
    prompt: list[int]
    max_new_tokens: int
    arrival: float = 0.0
    # filled in by the engine
    output: list[int] = field(default_factory=list)
    first_token_time: float | None = None
    finish_time: float | None = None
    cached_tokens: int = 0
    error: str | None = None
    slot: int = -1

    @property
    def length(self) -> int:  # tokens currently in the KV cache
        return len(self.prompt) + len(self.output) - 1


class PrefixCache:
    def __init__(self, model: Model, capacity_blocks: int):
        self.capacity = capacity_blocks
        self.entries: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self.hits = self.lookups = 0
        self.nbytes = 0

    def match(self, prompt: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """KV blocks for the longest cached block-aligned prefix of prompt.
        Never covers the whole prompt: the last token must be prefilled to get
        logits for the first output token."""
        blocks = []
        n_full = (len(prompt) - 1) // BLOCK
        for b in range(n_full):
            key = tuple(prompt[: (b + 1) * BLOCK])
            kv = self.entries.get(key)
            self.lookups += 1
            if kv is None:
                break
            self.hits += 1
            self.entries.move_to_end(key)
            blocks.append(kv)
        return blocks

    def insert(self, cache: KVCache, slot: int, prompt: list[int]) -> None:
        for b in range(len(prompt) // BLOCK):
            key = tuple(prompt[: (b + 1) * BLOCK])
            if key in self.entries:
                self.entries.move_to_end(key)
                continue
            lo, hi = b * BLOCK, (b + 1) * BLOCK
            kv = (cache.k[:, slot, :, lo:hi].clone(), cache.v[:, slot, :, lo:hi].clone())
            self.entries[key] = kv
            self.nbytes += 2 * kv[0].numel() * kv[0].element_size()
            while len(self.entries) > self.capacity:
                _, (k, _v) = self.entries.popitem(last=False)
                self.nbytes -= 2 * k.numel() * k.element_size()


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def allocated_bytes(device: torch.device) -> int:
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_allocated()
    return 0


class Engine:
    def __init__(self, model: Model, max_batch: int, prefix_cache_blocks: int = 0):
        self.model = model
        self.max_batch = max_batch
        self.cache = model.new_cache(max_batch)
        self.prefix = PrefixCache(model, prefix_cache_blocks) if prefix_cache_blocks else None
        self.free_slots = list(range(max_batch))  # min-heap: keeps slots compact
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.peak_bytes = allocated_bytes(model.device)
        self.decode_steps = 0

    def submit(self, req: Request) -> None:
        if len(req.prompt) + req.max_new_tokens > self.model.max_len:
            req.error = "prompt + max_new_tokens exceeds max_len"
        self.waiting.append(req)

    def busy(self) -> bool:
        return bool(self.waiting or self.running)

    def _sample(self, logits: torch.Tensor) -> list[int]:
        return logits.argmax(dim=-1).view(-1).tolist()  # greedy; .tolist() syncs

    def _admit(self, req: Request) -> None:
        req.slot = heapq.heappop(self.free_slots)
        start = 0
        if self.prefix is not None:
            for b, (k, v) in enumerate(self.prefix.match(req.prompt)):
                self.cache.k[:, req.slot, :, b * BLOCK:(b + 1) * BLOCK] = k
                self.cache.v[:, req.slot, :, b * BLOCK:(b + 1) * BLOCK] = v
                start = (b + 1) * BLOCK
        req.cached_tokens = start
        logits = self.model.prefill(self.cache, req.slot, req.prompt[start:], start)
        req.output.append(self._sample(logits)[0])
        req.first_token_time = time.perf_counter()
        if self.prefix is not None:
            self.prefix.insert(self.cache, req.slot, req.prompt)
        self.running.append(req)

    def step(self) -> list[Request]:
        finished: list[Request] = []
        while self.waiting and self.free_slots:
            req = self.waiting.popleft()
            if req.error:
                req.finish_time = time.perf_counter()
                finished.append(req)
                continue
            try:
                self._admit(req)
            except RuntimeError as e:  # e.g. out of memory
                req.error = f"{type(e).__name__}: {e}"[:200]
                req.finish_time = time.perf_counter()
                if req.slot >= 0:
                    heapq.heappush(self.free_slots, req.slot)
                finished.append(req)

        # Sorted by slot so a full batch is one contiguous slot range.
        active = sorted((r for r in self.running if len(r.output) < r.max_new_tokens),
                        key=lambda r: r.slot)
        if active:
            logits = self.model.decode(self.cache, [r.slot for r in active],
                                       [r.output[-1] for r in active],
                                       [r.length for r in active])
            for r, t in zip(active, self._sample(logits)):
                r.output.append(t)
            self.decode_steps += 1

        now = time.perf_counter()
        still = []
        for r in self.running:
            if len(r.output) >= r.max_new_tokens:
                r.finish_time = now
                heapq.heappush(self.free_slots, r.slot)
                finished.append(r)
            else:
                still.append(r)
        self.running = still
        self.peak_bytes = max(self.peak_bytes, allocated_bytes(self.model.device))
        return finished
