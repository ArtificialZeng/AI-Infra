"""Paged Dual-Smoothed INT8/BF16 KV Cache with Incremental Dual-Envelope Landmarks.

Designed for zero-recompilation, buffer-donated autoregressive LLM serving on Cloud TPUs:
- Full historical blocks [0 .. n_full-1] live in static-shape 2x-compressed INT8 (or BF16)
  HBM pages with exact dual-channel smoothing (k_mean, sk_blk, v_mean, sv) and dual-envelope
  landmarks (c_j, r_j) for O(1) sub-0.2ms Top-K sparse decode routing.
- The active partial tail block [0 .. tail_len-1] (< bk=128 tokens) stays in BF16 and is
  merged with historical Pallas sparse decode via exact log-sum-exp online softmax in the
  shared k_mean-shifted logit space (Theorem 1), flushing automatically into INT8 pages
  whenever tail_len reaches bk!
"""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp

from dynasplash.kernels.sparse_decode import (
    dynasplash_sparse_decode,
    route_decode_blocks,
)

NEG_INF = -1e30
LOG2E = 1.4426950408889634
EPS = 1e-6


@jax.tree_util.register_pytree_node_class
class PagedDualSmoothKVCache:
    """Static-shape multi-layer KV cache registered as a JAX PyTree for donated JIT decode."""

    def __init__(
        self,
        k_pages: jax.Array,      # [L, BH, max_seq, D] int8 or bf16
        v_pages: jax.Array,      # [L, BH, max_seq, D] int8 or bf16
        sk_blk: jax.Array,       # [L, BH, max_blocks] float32
        sv: jax.Array,           # [L, BH, D] float32
        v_mean: jax.Array,       # [L, BH, D] float32
        k_mean: jax.Array,       # [L, BH, D] float32
        k_landmarks: jax.Array,  # [L, BH, max_blocks, 2*D] bf16
        k_tail: jax.Array,       # [L, BH, bk, D] bf16
        v_tail: jax.Array,       # [L, BH, bk, D] bf16
        pos: jax.Array,          # scalar int32 (total tokens stored)
        *,
        batch_size: int,
        num_kv_heads: int,
        bk: int = 128,
        kv_quant: str = "int8",  # "int8" or "bf16"
    ):
        self.k_pages = k_pages
        self.v_pages = v_pages
        self.sk_blk = sk_blk
        self.sv = sv
        self.v_mean = v_mean
        self.k_mean = k_mean
        self.k_landmarks = k_landmarks
        self.k_tail = k_tail
        self.v_tail = v_tail
        self.pos = pos
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.bk = bk
        self.kv_quant = kv_quant

    def tree_flatten(self):
        children = (
            self.k_pages, self.v_pages, self.sk_blk, self.sv, self.v_mean,
            self.k_mean, self.k_landmarks, self.k_tail, self.v_tail, self.pos,
        )
        aux = (self.batch_size, self.num_kv_heads, self.bk, self.kv_quant)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        batch_size, num_kv_heads, bk, kv_quant = aux
        return cls(
            *children,
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            bk=bk,
            kv_quant=kv_quant,
        )

    @property
    def max_seq_len(self) -> int:
        return int(self.k_pages.shape[2])

    @property
    def memory_bytes(self) -> int:
        arrs = (
            self.k_pages, self.v_pages, self.sk_blk, self.sv, self.v_mean,
            self.k_mean, self.k_landmarks, self.k_tail, self.v_tail,
        )
        return sum(int(a.size) * int(a.dtype.itemsize) for a in arrs)

    @property
    def bf16_dense_equiv_bytes(self) -> int:
        L, BH, max_seq, D = self.k_pages.shape
        return L * BH * max_seq * D * 2 * 2  # K + V in BF16 (2 bytes each)

    @property
    def compression_ratio(self) -> float:
        return self.bf16_dense_equiv_bytes / max(1, self.memory_bytes)


def allocate_kv_cache(
    num_layers: int,
    batch_size: int,
    num_kv_heads: int,
    max_seq_len: int,
    head_dim: int,
    *,
    bk: int = 128,
    kv_quant: str = "int8",
) -> PagedDualSmoothKVCache:
    """Allocate static-shape TPU HBM buffers for multi-layer paged KV cache."""
    assert max_seq_len % bk == 0, f"max_seq_len ({max_seq_len}) must be divisible by bk ({bk})"
    BH = batch_size * num_kv_heads
    max_blocks = max_seq_len // bk
    kv_dtype = jnp.int8 if kv_quant == "int8" else jnp.bfloat16
    return PagedDualSmoothKVCache(
        k_pages=jnp.zeros((num_layers, BH, max_seq_len, head_dim), dtype=kv_dtype),
        v_pages=jnp.zeros((num_layers, BH, max_seq_len, head_dim), dtype=kv_dtype),
        sk_blk=jnp.ones((num_layers, BH, max_blocks), dtype=jnp.float32),
        sv=jnp.ones((num_layers, BH, head_dim), dtype=jnp.float32),
        v_mean=jnp.zeros((num_layers, BH, head_dim), dtype=jnp.float32),
        k_mean=jnp.zeros((num_layers, BH, head_dim), dtype=jnp.float32),
        k_landmarks=jnp.zeros((num_layers, BH, max_blocks, 2 * head_dim), dtype=jnp.bfloat16),
        k_tail=jnp.zeros((num_layers, BH, bk, head_dim), dtype=jnp.bfloat16),
        v_tail=jnp.zeros((num_layers, BH, bk, head_dim), dtype=jnp.bfloat16),
        pos=jnp.int32(0),
        batch_size=batch_size,
        num_kv_heads=num_kv_heads,
        bk=bk,
        kv_quant=kv_quant,
    )


def populate_layer_kv(
    k_prompt: jax.Array,  # [B, H_kv, S_p, D] bf16
    v_prompt: jax.Array,  # [B, H_kv, S_p, D] bf16
    *,
    max_seq_len: int,
    bk: int = 128,
    kv_quant: str = "int8",
):
    """Quantize & stage one layer's prompt KV into static page buffers + active tail buffer."""
    B, H_kv, S_p, D = k_prompt.shape
    BH = B * H_kv
    max_blocks = max_seq_len // bk
    n_full = S_p // bk
    tail_len = S_p % bk
    use_int8 = kv_quant == "int8"
    kv_dtype = jnp.int8 if use_int8 else jnp.bfloat16

    k_flat = k_prompt.reshape(BH, S_p, D)
    v_flat = v_prompt.reshape(BH, S_p, D)

    k_pages = jnp.zeros((BH, max_seq_len, D), dtype=kv_dtype)
    v_pages = jnp.zeros((BH, max_seq_len, D), dtype=kv_dtype)
    sk_blk = jnp.ones((BH, max_blocks), dtype=jnp.float32)
    k_landmarks = jnp.zeros((BH, max_blocks, 2 * D), dtype=jnp.bfloat16)

    if use_int8:
        k_f32 = k_flat.astype(jnp.float32)
        v_f32 = v_flat.astype(jnp.float32)
        k_mean = jnp.mean(k_f32, axis=1)  # [BH, D]
        v_mean = jnp.mean(v_f32, axis=1)  # [BH, D]
        v_c = v_f32 - v_mean[:, None, :]
        # Slightly inflate sv margin (1.15x) so future decoded tokens rarely clip
        sv = jnp.maximum(jnp.max(jnp.abs(v_c), axis=1) * 1.15 / 127.0, EPS)
    else:
        k_mean = jnp.zeros((BH, D), dtype=jnp.float32)
        v_mean = jnp.zeros((BH, D), dtype=jnp.float32)
        sv = jnp.ones((BH, D), dtype=jnp.float32)

    if n_full > 0:
        n_tok_full = n_full * bk
        k_full_raw = k_flat[:, :n_tok_full, :].reshape(BH, n_full, bk, D)
        k_max = jnp.max(k_full_raw, axis=2)
        k_min = jnp.min(k_full_raw, axis=2)
        lm = jnp.concatenate(
            [(0.5 * (k_max + k_min)).astype(jnp.bfloat16),
             (0.5 * (k_max - k_min)).astype(jnp.bfloat16)],
            axis=-1,
        )  # [BH, n_full, 2*D]
        k_landmarks = jax.lax.dynamic_update_slice(k_landmarks, lm, (0, 0, 0))

        if use_int8:
            kf_c = k_full_raw.astype(jnp.float32) - k_mean[:, None, None, :]
            sk = jnp.maximum(jnp.max(jnp.abs(kf_c), axis=(2, 3)) / 127.0, EPS)  # [BH, n_full]
            ki = jnp.clip(jnp.round(kf_c / sk[:, :, None, None]), -127.0, 127.0).astype(jnp.int8)
            vf_c = v_flat[:, :n_tok_full, :].astype(jnp.float32) - v_mean[:, None, :]
            vi = jnp.clip(jnp.round(vf_c / sv[:, None, :]), -127.0, 127.0).astype(jnp.int8)
            k_pages = jax.lax.dynamic_update_slice(k_pages, ki.reshape(BH, n_tok_full, D), (0, 0, 0))
            v_pages = jax.lax.dynamic_update_slice(v_pages, vi, (0, 0, 0))
            sk_blk = jax.lax.dynamic_update_slice(sk_blk, sk, (0, 0))
        else:
            k_pages = jax.lax.dynamic_update_slice(k_pages, k_flat[:, :n_tok_full, :], (0, 0, 0))
            v_pages = jax.lax.dynamic_update_slice(v_pages, v_flat[:, :n_tok_full, :], (0, 0, 0))

    k_tail = jnp.zeros((BH, bk, D), dtype=jnp.bfloat16)
    v_tail = jnp.zeros((BH, bk, D), dtype=jnp.bfloat16)
    if tail_len > 0:
        n_tok_full = n_full * bk
        k_tail = jax.lax.dynamic_update_slice(k_tail, k_flat[:, n_tok_full:, :], (0, 0, 0))
        v_tail = jax.lax.dynamic_update_slice(v_tail, v_flat[:, n_tok_full:, :], (0, 0, 0))

    return k_pages, v_pages, sk_blk, sv, v_mean, k_mean, k_landmarks, k_tail, v_tail


def decode_layer_step(
    q: jax.Array,           # [B, H_q, 1, D] bf16
    k_new: jax.Array,       # [B, H_kv, 1, D] bf16
    v_new: jax.Array,       # [B, H_kv, 1, D] bf16
    k_pages: jax.Array,     # [BH, max_seq, D]
    v_pages: jax.Array,     # [BH, max_seq, D]
    sk_blk: jax.Array,      # [BH, max_blocks]
    sv: jax.Array,          # [BH, D]
    v_mean: jax.Array,      # [BH, D]
    k_mean: jax.Array,      # [BH, D]
    k_landmarks: jax.Array, # [BH, max_blocks, 2*D]
    k_tail: jax.Array,      # [BH, bk, D]
    v_tail: jax.Array,      # [BH, bk, D]
    pos: jax.Array,         # scalar int32 (index where k_new/v_new is inserted)
    *,
    bk: int = 128,
    k_sel: int = 16,
    coalesce: int = 4,
    kv_quant: str = "int8",
    dense_fallback: bool = False,
):
    """Single-layer dynamic sparse (or dense) decode step with exact LSE history+tail merge."""
    B, H_q, _, D = q.shape
    H_kv = k_new.shape[1]
    BH = B * H_kv
    G = H_q // H_kv
    use_int8 = kv_quant == "int8"
    precision = "asym_int8" if use_int8 else "bf16"
    scale = jnp.float32(1.0 / (D ** 0.5))

    n_full = pos // bk
    tail_idx = pos % bk
    new_tail_len = tail_idx + 1

    # 1. Append new token into active tail slot [tail_idx]
    k_new_flat = k_new.reshape(BH, 1, D)
    v_new_flat = v_new.reshape(BH, 1, D)
    k_tail = jax.lax.dynamic_update_slice(k_tail, k_new_flat, (0, tail_idx, 0))
    v_tail = jax.lax.dynamic_update_slice(v_tail, v_new_flat, (0, tail_idx, 0))

    # 2. Exact BF16 attention over active partial tail [0 .. new_tail_len-1]
    # Shift k_tail by -k_mean when use_int8 so tail & history share exact Theorem 1 logit space!
    k_tail_f32 = k_tail.astype(jnp.float32) - (k_mean[:, None, :] if use_int8 else 0.0)
    v_tail_f32 = v_tail.astype(jnp.float32)
    q_f32 = q.reshape(BH, G, D).astype(jnp.float32)

    tail_logits = jnp.einsum("bgd,btd->bgt", q_f32, k_tail_f32) * (scale * LOG2E)
    tail_valid = jnp.arange(bk, dtype=jnp.int32)[None, None, :] < new_tail_len
    tail_logits = jnp.where(tail_valid, tail_logits, NEG_INF)
    m_tail = jnp.max(tail_logits, axis=-1, keepdims=True)
    p_tail = jnp.where(tail_valid, jnp.exp2(tail_logits - m_tail), 0.0)
    l_tail = jnp.sum(p_tail, axis=-1, keepdims=True)
    o_tail = jnp.einsum("bgt,btd->bgd", p_tail / jnp.maximum(l_tail, 1e-12), v_tail_f32)  # [BH, G, D]
    lse_tail = (m_tail[..., 0] + jnp.log2(jnp.maximum(l_tail[..., 0], 1e-12))).reshape(B, H_q, 1)
    o_tail = o_tail.reshape(B, H_q, 1, D)

    # 3. Historical blocks [0 .. n_full-1]: either Pallas Dynamic Sparse Decode or Dense BF16
    def attend_history(_):
        if dense_fallback:
            # Exact dense historical attention for baseline comparison
            max_seq = k_pages.shape[1]
            hist_tok = n_full * bk
            k_h = k_pages.astype(jnp.float32)
            v_h = v_pages.astype(jnp.float32)
            if use_int8:
                nk_all = max_seq // bk
                k_h = (k_h.reshape(BH, nk_all, bk, D) * sk_blk[:, :, None, None]).reshape(BH, max_seq, D)
                v_h = v_h * sv[:, None, :] + v_mean[:, None, :]
            hl = jnp.einsum("bgd,btd->bgt", q_f32, k_h) * (scale * LOG2E)
            hv = jnp.arange(max_seq, dtype=jnp.int32)[None, None, :] < hist_tok
            hl = jnp.where(hv, hl, NEG_INF)
            mh = jnp.max(hl, axis=-1, keepdims=True)
            ph = jnp.where(hv, jnp.exp2(hl - mh), 0.0)
            lh = jnp.sum(ph, axis=-1, keepdims=True)
            oh = jnp.einsum("bgt,btd->bgd", ph / jnp.maximum(lh, 1e-12), v_h).reshape(B, H_q, 1, D)
            lse_h = (mh[..., 0] + jnp.log2(jnp.maximum(lh[..., 0], 1e-12))).reshape(B, H_q, 1)
            return oh.astype(jnp.float32), lse_h
        else:
            blk_idx = route_decode_blocks(
                q, k_landmarks, n_valid_blocks=n_full,
                k_sel=k_sel, n_sink=2, n_local=2, alpha_env=0.5,
            )
            oh, lse_h = dynasplash_sparse_decode(
                q, k_pages, v_pages, blk_idx, sk_blk, sv, v_mean,
                bk=bk, coalesce=coalesce, precision=precision,
                return_lse=True, n_valid_blocks=n_full,
            )
            return oh.astype(jnp.float32), lse_h

    def no_history(_):
        return jnp.zeros((B, H_q, 1, D), dtype=jnp.float32), jnp.full((B, H_q, 1), NEG_INF, dtype=jnp.float32)

    o_hist, lse_hist = jax.lax.cond(n_full > 0, attend_history, no_history, operand=None)

    # 4. Exact Log-Sum-Exp Merge of History + Tail
    lse_max = jnp.maximum(lse_hist, lse_tail)
    w_hist = jnp.where(n_full > 0, jnp.exp2(lse_hist - lse_max), 0.0)[..., None]
    w_tail = jnp.exp2(lse_tail - lse_max)[..., None]
    out = ((w_hist * o_hist + w_tail * o_tail) / jnp.maximum(w_hist + w_tail, 1e-12)).astype(jnp.bfloat16)

    # 5. Flush full tail block into paged cache when new_tail_len == bk
    def flush_block(args):
        kp, vp, skb, klm = args
        k_max = jnp.max(k_tail, axis=1, keepdims=True)
        k_min = jnp.min(k_tail, axis=1, keepdims=True)
        lm_new = jnp.concatenate(
            [(0.5 * (k_max + k_min)).astype(jnp.bfloat16),
             (0.5 * (k_max - k_min)).astype(jnp.bfloat16)],
            axis=-1,
        )  # [BH, 1, 2*D]
        klm = jax.lax.dynamic_update_slice(klm, lm_new, (0, n_full, 0))

        if use_int8:
            kf_c = k_tail.astype(jnp.float32) - k_mean[:, None, :]
            sk_new = jnp.maximum(jnp.max(jnp.abs(kf_c), axis=(1, 2)) / 127.0, EPS)  # [BH]
            ki = jnp.clip(jnp.round(kf_c / sk_new[:, None, None]), -127.0, 127.0).astype(jnp.int8)
            vf_c = v_tail.astype(jnp.float32) - v_mean[:, None, :]
            vi = jnp.clip(jnp.round(vf_c / sv[:, None, :]), -127.0, 127.0).astype(jnp.int8)
            kp = jax.lax.dynamic_update_slice(kp, ki, (0, n_full * bk, 0))
            vp = jax.lax.dynamic_update_slice(vp, vi, (0, n_full * bk, 0))
            skb = jax.lax.dynamic_update_slice(skb, sk_new[:, None], (0, n_full))
        else:
            kp = jax.lax.dynamic_update_slice(kp, k_tail, (0, n_full * bk, 0))
            vp = jax.lax.dynamic_update_slice(vp, v_tail, (0, n_full * bk, 0))
        return kp, vp, skb, klm

    k_pages, v_pages, sk_blk, k_landmarks = jax.lax.cond(
        new_tail_len == bk,
        flush_block,
        lambda args: args,
        operand=(k_pages, v_pages, sk_blk, k_landmarks),
    )

    return out, (k_pages, v_pages, sk_blk, k_landmarks, k_tail, v_tail)
