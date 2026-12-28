"""A minimal Llama-architecture decoder with an explicit, slot-based KV cache.

Loads Hugging Face safetensors weights directly (SmolLM2 and other Llama-style
checkpoints), so the serving engine controls exactly where keys and values
live. That control is what batching and prefix caching need.

KV cache layout, per layer:  k, v : [slots, kv_heads, max_len, head_dim]
A sequence owns one slot; position p of that sequence lives at [slot, :, p].
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


@dataclass(frozen=True)
class Config:
    vocab_size: int
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    intermediate_size: int
    rope_theta: float
    rms_eps: float
    tie_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.n_heads

    @classmethod
    def from_hf(cls, path: Path) -> "Config":
        c = json.loads((path / "config.json").read_text())
        assert c.get("model_type") == "llama", c.get("model_type")
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            n_layers=c["num_hidden_layers"],
            n_heads=c["num_attention_heads"],
            n_kv_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
            intermediate_size=c["intermediate_size"],
            rope_theta=float(c.get("rope_theta", 10000.0)),
            rms_eps=float(c["rms_norm_eps"]),
            tie_embeddings=bool(c.get("tie_word_embeddings", False)),
        )


class KVCache:
    """Preallocated per-slot key/value storage for every layer."""

    def __init__(self, cfg: Config, slots: int, max_len: int, dtype, device):
        shape = (cfg.n_layers, slots, cfg.n_kv_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.slots = slots
        self.max_len = max_len

    @property
    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


def _rms_norm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Model:
    def __init__(self, cfg: Config, weights: dict[str, torch.Tensor], max_len: int,
                 dtype, device):
        self.cfg, self.dtype, self.device = cfg, dtype, torch.device(device)
        w = {k: v.to(device=device, dtype=dtype) for k, v in weights.items()}
        self.embed = w["model.embed_tokens.weight"]
        self.lm_head = self.embed if cfg.tie_embeddings else w["lm_head.weight"]
        self.norm = w["model.norm.weight"]
        self.layers = []
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            self.layers.append({
                # q, k, v fused into one matmul
                "qkv": torch.cat([w[p + "self_attn.q_proj.weight"],
                                  w[p + "self_attn.k_proj.weight"],
                                  w[p + "self_attn.v_proj.weight"]], 0),
                "o": w[p + "self_attn.o_proj.weight"],
                "gate_up": torch.cat([w[p + "mlp.gate_proj.weight"],
                                      w[p + "mlp.up_proj.weight"]], 0),
                "down": w[p + "mlp.down_proj.weight"],
                "ln1": w[p + "input_layernorm.weight"],
                "ln2": w[p + "post_attention_layernorm.weight"],
            })
        inv = 1.0 / (cfg.rope_theta ** (
            torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos = emb.cos().to(device=device, dtype=dtype)
        self.sin = emb.sin().to(device=device, dtype=dtype)
        self.max_len = max_len

    @property
    def nbytes(self) -> int:
        seen, total = set(), 0
        tensors = [self.embed, self.lm_head, self.norm] + [
            t for layer in self.layers for t in layer.values()]
        for t in tensors:
            if t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
        return total

    @classmethod
    def from_pretrained(cls, repo: str, max_len: int = 2048, dtype=torch.float16,
                        device: str = "cpu", revision: str | None = None) -> "Model":
        path = Path(snapshot_download(
            repo, revision=revision,
            allow_patterns=["config.json", "*.safetensors", "tokenizer.json"]))
        cfg = Config.from_hf(path)
        weights = {}
        for f in sorted(path.glob("*.safetensors")):
            weights.update(load_file(str(f)))
        return cls(cfg, weights, max_len, dtype, device)

    def new_cache(self, slots: int) -> KVCache:
        return KVCache(self.cfg, slots, self.max_len, self.dtype, self.device)

    # ------------------------------------------------------------------ forward

    @torch.inference_mode()
    def forward(self, cache: KVCache, slots_list: list[int], tokens: torch.Tensor,
                positions: torch.Tensor, kv_len: int, mask: torch.Tensor) -> torch.Tensor:
        """One forward pass over a [B, T] block of new tokens.

        slots_list        cache slot of each of the B sequences
        tokens    [B, T]  new token ids
        positions [B, T]  absolute position of each new token
        kv_len            attend over cache positions [0, kv_len)
        mask      [B, 1, T, kv_len] bool, True = may attend
        Writes the new keys/values into the cache and returns the logits of
        the last new token of each sequence, [B, vocab].
        """
        cfg = self.cfg
        B, T = tokens.shape
        H, KV, D = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        slots = torch.tensor(slots_list, device=self.device)
        cos = self.cos[positions].unsqueeze(1)  # [B, 1, T, D]
        sin = self.sin[positions].unsqueeze(1)
        x = self.embed[tokens]  # [B, T, hidden]
        slot_idx = slots.view(B, 1).expand(B, T)
        mask = self._expand_mask(mask, T)
        first = int(slots_list[0]) if slots_list else 0
        contiguous = first if slots_list == list(range(first, first + B)) else None
        for li, L in enumerate(self.layers):
            h = _rms_norm(x, L["ln1"], cfg.rms_eps)
            qkv = h @ L["qkv"].T
            q, k, v = qkv.split([H * D, KV * D, KV * D], dim=-1)
            q = q.view(B, T, H, D).transpose(1, 2)
            k = k.view(B, T, KV, D).transpose(1, 2)
            v = v.view(B, T, KV, D).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            # Scatter new K/V into the cache: [slot, head, pos].
            ck, cv = cache.k[li], cache.v[li]
            ck[slot_idx, :, positions] = k.transpose(1, 2)
            cv[slot_idx, :, positions] = v.transpose(1, 2)
            keys, vals = self._gather(ck, cv, slots, contiguous, kv_len)
            a = self._attend(q, keys, vals, mask)
            x = x + a.transpose(1, 2).reshape(B, T, H * D) @ L["o"].T
            h = _rms_norm(x, L["ln2"], cfg.rms_eps)
            g, u = (h @ L["gate_up"].T).chunk(2, dim=-1)
            x = x + (F.silu(g) * u) @ L["down"].T
        x = _rms_norm(x[:, -1], self.norm, cfg.rms_eps)
        return x @ self.lm_head.T

    # These three are methods so that scripts/kv_copy.py can swap them.

    @staticmethod
    def _gather(ck, cv, slots, contiguous, kv_len):
        """Cached K/V of the running sequences, [B, kv_heads, kv_len, head_dim]."""
        if contiguous is not None:  # zero-copy view of the slot range
            rows = slice(contiguous, contiguous + len(slots))
            return ck[rows, :, :kv_len], cv[rows, :, :kv_len]
        return (ck[:, :, :kv_len].index_select(0, slots),
                cv[:, :, :kv_len].index_select(0, slots))

    def _expand_mask(self, mask, T):
        G = self.cfg.n_heads // self.cfg.n_kv_heads
        return mask.repeat(1, 1, G, 1) if G > 1 and T > 1 else mask  # rows: (group, t)

    @staticmethod
    def _attend(q, keys, vals, mask):
        """Grouped-query attention without copying K/V per query head: the G
        query heads that share a KV head are folded into the row axis."""
        B, H, T, D = q.shape
        KV = keys.shape[1]
        a = F.scaled_dot_product_attention(q.reshape(B, KV, H // KV * T, D), keys, vals,
                                           attn_mask=mask)
        return a.view(B, H, T, D)

    def prefill(self, cache: KVCache, slot: int, tokens: list[int], start: int) -> torch.Tensor:
        """Process tokens at positions [start, start + n) for one sequence whose
        cache already holds positions [0, start). Returns last-token logits."""
        n = len(tokens)
        end = start + n
        dev = self.device
        pos = torch.arange(start, end, device=dev).view(1, n)
        # Query i sits at position start + i and sees keys 0 .. start + i.
        mask = (torch.arange(end, device=dev).view(1, end)
                <= pos.view(n, 1)).view(1, 1, n, end)
        return self.forward(cache, [slot], torch.tensor([tokens], device=dev), pos, end,
                            mask)[0]

    def decode(self, cache: KVCache, slots: list[int], tokens: list[int],
               lengths: list[int]) -> torch.Tensor:
        """One token for each of B sequences. lengths[i] = tokens already in
        the cache for sequence i (= the position of the new token)."""
        dev = self.device
        B = len(slots)
        kv_len = max(lengths) + 1
        pos = torch.tensor(lengths, device=dev).view(B, 1)
        mask = (torch.arange(kv_len, device=dev).view(1, kv_len) <= pos).view(B, 1, 1, kv_len)
        return self.forward(cache, slots, torch.tensor(tokens, device=dev).view(B, 1), pos,
                            kv_len, mask)
