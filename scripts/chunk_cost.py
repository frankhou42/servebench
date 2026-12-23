"""Why does chunked prefill lose throughput? Times the two parts of a step.

  prefill   one pass over N prompt tokens, and what a 544-token prompt costs
            in total when it is split into passes of N
  decode    15 sequences whose slots are contiguous, or with a hole in the
            middle, as when the request in that slot is still being prefilled

    uv run python scripts/chunk_cost.py > results/chunk_cost.txt
"""
import statistics
import time

import torch

from servebench.bench import chip, default_device
from servebench.model import Model

PROMPT, REPEATS = 544, 15


def median_ms(fn):
    times = []
    for i in range(REPEATS + 3):
        t0 = time.perf_counter()
        fn().argmax(-1).tolist()  # waits for the device
        if i >= 3:
            times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


device = default_device()
model = Model.from_pretrained("HuggingFaceTB/SmolLM2-360M", max_len=608,
                              dtype=torch.float16, device=device)
cache = model.new_cache(16)
print(f"{chip(device)} ({device}), median of {REPEATS}, ms\n")
print("tokens per pass   one pass (mid-prompt)   whole 544-token prompt")
for n in (64, 128, 256, PROMPT):
    starts = range(0, PROMPT, n)
    passes = [median_ms(lambda s=s: model.prefill(cache, 0, [5] * min(n, PROMPT - s), s))
              for s in starts]
    print(f"{n:>15}   {passes[len(passes) // 2]:>21.0f}   {sum(passes):>22.0f}")
print()
for name, slots in (("contiguous slots", list(range(15))),
                    ("hole in the middle", [s for s in range(16) if s != 7])):
    ms = median_ms(lambda: model.decode(cache, slots, [5] * 15, [576] * 15))
    print(f"decode 15 sequences, {name:<19} {ms:.0f}")
