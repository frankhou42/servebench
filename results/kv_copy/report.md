# One decode step, before and after (Apple M1 Pro, mps)

Milliseconds, median of 3 repeats of 30 steps, 576 tokens of context, float16. Raw: `decode_ms.csv`.

| Version | batch 1 | batch 8 | batch 16 | Same tokens as after | Same sequences |
|---|---:|---:|---:|---:|---:|
| before (both copies) | 37.9 | 111.9 | 208.3 | 1024/1024 | 16/16 |
| gather copy only | 37.8 | 54.0 | 86.2 | 1024/1024 | 16/16 |
| per-head copy only | 38.2 | 85.5 | 150.6 | 1024/1024 | 16/16 |
| after (no copies) | 37.3 | 38.9 | 42.5 | 1024/1024 | 16/16 |
