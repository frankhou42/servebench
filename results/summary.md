Median across repeats. Raw per-run rows: runs.csv; per-request rows: raw/.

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
