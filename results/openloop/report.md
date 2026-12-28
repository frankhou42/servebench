# Paced arrivals

Times in ms, median across repeats; turned-away requests are summed. *Pause* is the time between two tokens of one request. Raw: `runs.csv`, `raw/`.

| Prompts | Requests/s | Prefill | TTFT p50 | TTFT p95 | Queue p95 | Pause p50 | Pause p99 | Output tok/s | Turned away |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| unique | 1 | whole | 272 | 528 | 310 | 61 | 353 | 48 | 0/87 |
| unique | 1 | 128 | 652 | 1,836 | 1,340 | 69 | 179 | 46 | 0/87 |
| unique | 2 | whole | 331 | 1,466 | 1,232 | 64 | 533 | 96 | 0/160 |
| unique | 2 | 128 | 2,370 | 5,628 | 4,989 | 141 | 190 | 82 | 0/160 |
| unique | 3 | whole | 1,455 | 3,751 | 3,534 | 44 | 540 | 136 | 0/240 |
| unique | 3 | 128 | 9,145 | 18,273 | 17,810 | 141 | 177 | 90 | 6/240 |
| unique | 5 | whole | 9,009 | 13,026 | 12,806 | 44 | 1168 | 138 | 99/433 |
| unique | 5 | 128 | 16,733 | 20,209 | 19,627 | 142 | 179 | 93 | 191/433 |
| shared_prefix | 2 | whole | 76 | 190 | 130 | 60 | 149 | 102 | 0/160 |
| shared_prefix | 2 | 128 | 81 | 277 | 158 | 61 | 127 | 102 | 0/160 |
| shared_prefix | 4 | whole | 214 | 1,355 | 1,285 | 46 | 150 | 200 | 0/323 |
| shared_prefix | 4 | 128 | 120 | 676 | 630 | 54 | 146 | 197 | 0/323 |
| shared_prefix | 6 | whole | 2,645 | 7,585 | 7,527 | 47 | 192 | 241 | 76/519 |
| shared_prefix | 6 | 128 | 2,529 | 7,108 | 7,061 | 46 | 149 | 257 | 46/519 |
| shared_prefix | 8 | whole | 6,059 | 7,063 | 7,019 | 44 | 175 | 272 | 217/712 |
| shared_prefix | 8 | 128 | 5,877 | 7,328 | 7,283 | 45 | 182 | 271 | 234/712 |

## Chunk size, unique prompts at 2 requests/s

| Prompt tokens per step | TTFT p50 | TTFT p95 | Queue p95 | Pause p50 | Pause p99 | Output tok/s | Turned away |
|---|---:|---:|---:|---:|---:|---:|---:|
| whole | 331 | 1,466 | 1,232 | 64 | 533 | 96 | 0/160 |
| 256 | 797 | 2,359 | 1,974 | 72 | 245 | 92 | 0/160 |
| 128 | 2,370 | 5,628 | 4,989 | 141 | 190 | 82 | 0/160 |
| 64 | 10,821 | 16,928 | 15,986 | 106 | 152 | 64 | 0/160 |
