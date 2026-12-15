"""Order-effect check: alternate the two prompt sets (prefix cache off, concurrency 8)
back to back. If their throughput matches when interleaved, a gap between them in
the main run (where they ran ~10 minutes apart) is drift, not the workload.
Output from the run cited in the README: results/order_check.txt"""
import torch
from pathlib import Path
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from servebench.model import Model
from servebench.bench import run_config
from servebench.workload import make_prompts
m = Model.from_pretrained("HuggingFaceTB/SmolLM2-360M", max_len=608, dtype=torch.float16, device="mps")
tok = Tokenizer.from_file(str(Path(snapshot_download("HuggingFaceTB/SmolLM2-360M", allow_patterns=["tokenizer.json"])) / "tokenizer.json"))
w = {k: make_prompts(tok, k, 48, 544, 512, 0) for k in ("unique", "shared_prefix")}
run_config(m, w["unique"][:16], concurrency=8, prefix_blocks=0, max_new=64)
for i in range(3):
    for k in ("shared_prefix", "unique"):
        _, s = run_config(m, w[k], concurrency=8, prefix_blocks=0, max_new=64)
        print(f"{k:14s} {s['output_tok_per_s']:6.1f} tok/s  ttft p50 {s['ttft_p50_ms']:6.0f}  tpot {s['tpot_p50_ms']:.1f}", flush=True)
