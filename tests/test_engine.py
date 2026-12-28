"""Correctness tests. Run on CPU in float32 so results are exact enough to
compare token-for-token.

1. The hand-written forward pass matches Hugging Face transformers.
2. Greedy generation through the engine matches transformers' generate().
3. Batching and prefix caching change nothing: every request gets the same
   tokens as when served alone with no cache.
4. Prefix cache bookkeeping: hits are block-aligned, never cover the last
   prompt token, and the cache respects its capacity.
5. Chunked prefill changes nothing about the tokens, keeps running requests
   moving, and respects its budget. Full queues turn requests away.
"""
from pathlib import Path

import pytest
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from servebench.engine import BLOCK, Engine, Request
from servebench.model import Model
from servebench.workload import make_prompts

MODEL = "HuggingFaceTB/SmolLM2-135M"


@pytest.fixture(scope="module")
def model():
    return Model.from_pretrained(MODEL, max_len=256, dtype=torch.float32, device="cpu")


@pytest.fixture(scope="module")
def tok():
    path = Path(snapshot_download(MODEL, allow_patterns=["tokenizer.json"]))
    return Tokenizer.from_file(str(path / "tokenizer.json"))


def serve(model, prompts, max_new, max_batch=1, prefix_blocks=0, concurrency=None,
          chunk=None):
    engine = Engine(model, max_batch=max_batch, prefix_cache_blocks=prefix_blocks,
                    prefill_chunk=chunk)
    concurrency = concurrency or max_batch
    pending = list(enumerate(prompts))[::-1]
    done, in_flight = [], 0
    while pending or engine.busy():
        while in_flight < concurrency and pending:
            rid, p = pending.pop()
            engine.submit(Request(rid, p, max_new))
            in_flight += 1
        fin = engine.step()
        in_flight -= len(fin)
        done += fin
    return sorted(done, key=lambda r: r.rid), engine


def test_logits_match_transformers(model, tok):
    transformers = pytest.importorskip("transformers")
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    hf.eval()
    ids = tok.encode("The quick brown fox jumps over the lazy dog because").ids
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0, -1]
    cache = model.new_cache(1)
    ours = model.prefill(cache, 0, ids, 0)
    assert torch.allclose(ours, ref, atol=1e-3, rtol=1e-3), (ours - ref).abs().max()
    # Prefill in two chunks (what a prefix-cache hit does) gives the same logits.
    cache2 = model.new_cache(1)
    model.prefill(cache2, 0, ids[:5], 0)
    chunked = model.prefill(cache2, 0, ids[5:], 5)
    assert torch.allclose(chunked, ref, atol=1e-3, rtol=1e-3)


def test_greedy_matches_transformers_generate(model, tok):
    transformers = pytest.importorskip("transformers")
    hf = transformers.AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    ids = tok.encode("In a distributed system, the hardest problem is").ids
    with torch.no_grad():
        out = hf.generate(torch.tensor([ids]), max_new_tokens=24, do_sample=False,
                          min_new_tokens=24, pad_token_id=0)
    expected = out[0, len(ids):].tolist()
    (req,), _ = serve(model, [ids], 24)
    assert req.output == expected


def test_batching_and_prefix_cache_do_not_change_outputs(model, tok):
    prompts = (make_prompts(tok, "shared_prefix", 6, prompt_len=70, prefix_len=48, seed=1)
               + make_prompts(tok, "unique", 4, prompt_len=37, prefix_len=0, seed=2))
    serial, _ = serve(model, prompts, 16, max_batch=1)
    batched, _ = serve(model, prompts, 16, max_batch=4)
    cached, eng = serve(model, prompts, 16, max_batch=4, prefix_blocks=64)
    for s, b, c in zip(serial, batched, cached):
        assert b.output == s.output, f"batching changed request {s.rid}"
        assert c.output == s.output, f"prefix cache changed request {s.rid}"
    assert eng.prefix.hits > 0
    assert all(r.error is None for r in serial + batched + cached)


def test_prefix_hits_are_block_aligned_and_leave_last_token(model, tok):
    prefix = make_prompts(tok, "unique", 1, prompt_len=3 * BLOCK, prefix_len=0, seed=3)[0]
    a = prefix + [11, 12, 13]
    b = prefix + [21, 22]
    exact = list(prefix)  # whole prompt is cached blocks: last token must still be prefilled
    reqs, _ = serve(model, [a, b, exact], 2, max_batch=1, prefix_blocks=64)
    assert [r.cached_tokens for r in reqs] == [0, 3 * BLOCK, 2 * BLOCK]


def test_prefix_cache_respects_capacity(model, tok):
    prompts = make_prompts(tok, "unique", 5, prompt_len=4 * BLOCK, prefix_len=0, seed=4)
    _, eng = serve(model, prompts, 2, max_batch=2, prefix_blocks=6)
    assert len(eng.prefix.entries) == 6
    per_block = 2 * eng.cache.k[:, 0, :, :BLOCK].numel() * eng.cache.k.element_size()
    assert eng.prefix.nbytes == 6 * per_block


def test_oversized_request_fails_cleanly(model):
    reqs, eng = serve(model, [[1] * 250, [1, 2, 3]], 10, max_batch=2)
    assert reqs[0].error is not None
    assert reqs[1].error is None and len(reqs[1].output) == 10
    assert sorted(eng.free_slots) == [0, 1]


@pytest.mark.parametrize("chunk", [1, 7, 16, 100])
def test_chunked_prefill_does_not_change_outputs(model, tok, chunk):
    prompts = (make_prompts(tok, "shared_prefix", 4, prompt_len=70, prefix_len=48, seed=1)
               + make_prompts(tok, "unique", 3, prompt_len=37, prefix_len=0, seed=2))
    whole, _ = serve(model, prompts, 8, max_batch=1)
    for blocks in (0, 64):
        got, eng = serve(model, prompts, 8, max_batch=3, prefix_blocks=blocks, chunk=chunk)
        assert [r.output for r in got] == [r.output for r in whole]
        assert (eng.prefix is not None and eng.prefix.hits > 0) == bool(blocks)
        assert sorted(eng.free_slots) == [0, 1, 2]


def test_chunked_prefill_respects_budget_and_keeps_decoding(model, monkeypatch):
    engine = Engine(model, max_batch=2, prefill_chunk=10)
    per_step = []
    real = model.prefill

    def counting(cache, slot, tokens, start):
        per_step[-1] += len(tokens)
        return real(cache, slot, tokens, start)

    monkeypatch.setattr(model, "prefill", counting)

    def step():
        per_step.append(0)
        engine.step()

    first, long = Request(0, [5] * 4, 40), Request(1, [6] * 95, 4)
    engine.submit(first)
    step()
    engine.submit(long)
    before = len(first.output)
    while not long.output:
        step()
    assert max(per_step) <= 10 and sum(per_step) == 99
    assert len(first.output) - before == 10  # one token in each of the ten steps


def test_full_queue_turns_requests_away(model):
    engine = Engine(model, max_batch=1, max_queue=2)
    reqs = [Request(i, [1, 2, 3], 4) for i in range(5)]
    engine.submit(reqs[0])
    engine.step()  # takes the only slot
    assert [engine.submit(r) for r in reqs[1:]] == [True, True, False, False]
    while engine.busy():
        engine.step()
    assert [r.rejected for r in reqs] == [False, False, False, True, True]
    assert all(len(r.output) == (0 if r.rejected else 4) for r in reqs)


def test_open_loop_counts_latency_from_the_due_time(model):
    from servebench.openloop import arrival_times, open_loop, summarize
    due = arrival_times(50, 0.4, seed=3)
    assert due == sorted(due) and [2 * t for t in due] == pytest.approx(
        arrival_times(25, 0.8, seed=3))
    engine = Engine(model, max_batch=2, prefill_chunk=8, max_queue=3)
    reqs, t0 = open_loop(engine, [[1, 2, 3, 4]] * len(due), due, 4)
    assert [r.rid for r in reqs] == list(range(len(due)))
    assert [r.arrival - t0 for r in reqs] == pytest.approx(due)
    ok = [r for r in reqs if not r.rejected]
    assert all(r.arrival <= r.start_time <= r.first_token_time <= r.finish_time for r in ok)
    s = summarize(reqs, t0, 0.4)
    assert s["completed"] + s["rejected"] == s["offered"] and s["failures"] == 0


def test_kv_copy_versions_agree(model, tok):
    """The slow attention versions in scripts/kv_copy.py are the same function."""
    import importlib.util
    path = Path(__file__).parents[1] / "scripts" / "kv_copy.py"
    spec = importlib.util.spec_from_file_location("kv_copy", path)
    kv_copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kv_copy)
    prompts = make_prompts(tok, "unique", 3, prompt_len=30, prefix_len=0, seed=5)
    try:
        outputs = []
        for cls in kv_copy.VERSIONS.values():
            model.__class__ = cls
            outputs.append(kv_copy.generate(model, prompts, 8))
    finally:
        model.__class__ = Model
    assert all(o == outputs[0] for o in outputs)
