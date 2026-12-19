"""KV-cache accelerated greedy bit-only autoregressive decoding."""

from __future__ import annotations

import torch


class _KVCache:
    """KV cache for whole-row generation and attention capture."""

    def __init__(self, batch_size: int, num_heads: int, seq_len: int,
                 head_dim: int, num_layers: int, device: torch.device,
                 dtype: torch.dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        # (layer, batch, time, kv_head, head_dim), matching flash_attention.py
        self.k_cache = torch.zeros(
            num_layers, batch_size, seq_len, num_heads, head_dim,
            device=device, dtype=dtype,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.prev_embedding: torch.Tensor | None = None

    def get_pos(self) -> int:
        return int(self.cache_seqlens[0].item())

    def get_layer_cache(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens: int) -> None:
        self.cache_seqlens += int(num_tokens)


def _compute_dtype(model: torch.nn.Module) -> torch.dtype:
    try:
        from nanochat.common import COMPUTE_DTYPE
        return COMPUTE_DTYPE
    except Exception:  # pragma: no cover - only for standalone model variants
        return next(model.parameters()).dtype


def _new_cache(model: torch.nn.Module, batch_size: int, seq_len: int,
               device: torch.device) -> _KVCache:
    config = model.config
    return _KVCache(
        batch_size=batch_size,
        num_heads=config.n_kv_head,
        seq_len=seq_len,
        head_dim=config.n_embd // config.n_head,
        num_layers=config.n_layer,
        device=device,
        dtype=_compute_dtype(model),
    )
