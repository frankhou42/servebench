"""Deterministic prompt sets.

Prompts are seeded pseudo-English text, tokenized and cut to an exact token
count, so every configuration sees identical token sequences. Generation
always runs to max_new_tokens (EOS is ignored), so output length is fixed
too.

  unique         every prompt is different
  shared_prefix  every prompt = one common prefix (think: a long system
                 prompt) + a short unique suffix
"""
from __future__ import annotations

import random

from tokenizers import Tokenizer

WORDS = ("the of and to in is was for on that with as by at from this be are or "
         "an it which not have has but were their they its one all been more "
         "system request model memory cache token batch latency server user "
         "answer question data time first second value result process network "
         "storage query small large fast slow before after during between under "
         "over within report table figure number list order state change "
         "people city water light music history science market energy policy").split()


def _text_tokens(tok: Tokenizer, seed: int, n: int) -> list[int]:
    rng = random.Random(seed)
    ids: list[int] = []
    while len(ids) < n:
        sentence = " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 16)))
        ids += tok.encode(sentence.capitalize() + ". ").ids
    return ids[:n]


def make_prompts(tok: Tokenizer, kind: str, n: int, prompt_len: int,
                 prefix_len: int, seed: int = 0) -> list[list[int]]:
    if kind == "unique":
        return [_text_tokens(tok, seed * 100_003 + i, prompt_len) for i in range(n)]
    if kind == "shared_prefix":
        prefix = _text_tokens(tok, seed * 100_003 + 99_999, prefix_len)
        return [prefix + _text_tokens(tok, seed * 100_003 + i, prompt_len - prefix_len)
                for i in range(n)]
    raise ValueError(kind)
