"""Exact Dual-Channel Smoothing and Block/Row-Wise INT8 Quantization for TPU v5e MXU.

Mathematical Identities (Exact, Zero Inner-Loop Compensation):
1. K-Smoothing (Softmax Shift-Invariance):
   Let k_bar = mean_t(K[t, :]) per KV head.
   For any query q:
     softmax_t(q @ (K[t] - k_bar)^T) = softmax_t(q @ K[t]^T - q @ k_bar^T) = softmax_t(q @ K[t]^T)
   because (q @ k_bar^T) is constant across all key positions t!

2. V-Smoothing (Softmax Partition-of-Unity):
   Let v_bar = mean_t(V[t, :]) per KV head.
   Since sum_t P[i, t] = 1 for every query row i:
     sum_t P[i, t] * V[t] = sum_t P[i, t] * (V[t] - v_bar) + v_bar
   Adding v_bar ONCE at the end of attention restores exact outputs with ZERO
   inner-loop compensation while eliminating V channel outliers before INT8 quantization!
"""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp

EPS = 1e-6


@functools.partial(jax.jit, static_argnames=("block_q", "scale_factor"))
def quantize_q_blocks(
    q: jax.Array,
    block_q: int = 128,
    scale_factor: float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Per-block-row symmetric INT8 quantization of Q for INT8xINT8 MXU QK^T.

    Args:
        q: [B, H_q, S_q, D] in bf16/fp32.
        block_q: tile height (unused for per-token scale; kept for API symmetry).
        scale_factor: optional pre-scale (e.g. 1 / (sqrt(D) * ln 2)) folded into s_q!

    Returns:
        q_int8: [B, H_q, S_q, D] int8
        s_q:    [B, H_q, S_q, 1] float32  (already includes scale_factor if given)
    """
    q_f32 = q.astype(jnp.float32)
    absmax = jnp.max(jnp.abs(q_f32), axis=-1, keepdims=True)
    s_q = jnp.maximum(absmax / 127.0, EPS)
    q_int8 = jnp.clip(jnp.round(q_f32 / s_q), -127.0, 127.0).astype(jnp.int8)
    if scale_factor is not None:
        s_q = s_q * jnp.float32(scale_factor)
    return q_int8, s_q


@functools.partial(jax.jit, static_argnames=("block_kv", "smooth_k", "smooth_v"))
def smooth_and_quantize_kv(
    k: jax.Array,
    v: jax.Array,
    block_kv: int = 128,
    smooth_k: bool = True,
    smooth_v: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Dual-channel-smoothed per-block-or-token INT8 quantization for K and V.

    For K: per-token (or per-block) symmetric INT8 quantization after exact channel mean subtraction.
           Using per-token scale s_k [B, H_kv, S_kv] gives maximum dynamic range and fuses cleanly
           into a single vector multiply after INT8xINT8->INT32 QK^T!
    For V: per-channel symmetric INT8 quantization after exact channel mean subtraction!
           WAIT — why per-channel s_v [B, H_kv, 1, D] for V?!
           BECAUSE in O = sum_j P_j @ (V_int8_j * diag(s_v)):
             sum_j (P_j @ V_int8_j) * diag(s_v) = (sum_j P_j @ V_int8_j) * s_v !!
           A per-channel scale s_v COMMUTES OUT OF THE ENTIRE ONLINE SOFTMAX LOOP!!
           You perform ZERO V-dequantization inside the inner KV loop and multiply by s_v
           ONLY ONCE at kernel epilogue (alongside + v_bar)!!

    Args:
        k: [B, H_kv, S_kv, D] in bf16/fp32.
        v: [B, H_kv, S_kv, D] in bf16/fp32.
        block_kv: KV block size (for API symmetry).
        smooth_k: apply exact per-channel K mean subtraction.
        smooth_v: apply exact per-channel V mean subtraction.

    Returns:
        k_int8: [B, H_kv, S_kv, D] int8
        s_k:    [B, H_kv, S_kv] float32  (per-token scale for K)
        v_int8: [B, H_kv, S_kv, D] int8
        s_v:    [B, H_kv, D] float32     (per-channel scale for V, commutes out of loop!)
        v_mean: [B, H_kv, D] float32     (per-channel mean of V, added once at epilogue!)
    """
    k_f32 = k.astype(jnp.float32)
    v_f32 = v.astype(jnp.float32)

    if smooth_k:
        k_mean = jnp.mean(k_f32, axis=-2, keepdims=True)
        k_centered = k_f32 - k_mean
    else:
        k_centered = k_f32

    k_absmax = jnp.max(jnp.abs(k_centered), axis=-1, keepdims=True)
    s_k = jnp.maximum(k_absmax / 127.0, EPS)
    k_int8 = jnp.clip(jnp.round(k_centered / s_k), -127.0, 127.0).astype(jnp.int8)

    if smooth_v:
        v_mean = jnp.mean(v_f32, axis=-2, keepdims=True)  # [B, H_kv, 1, D]
        v_centered = v_f32 - v_mean
    else:
        v_mean = jnp.zeros((v.shape[0], v.shape[1], 1, v.shape[3]), dtype=jnp.float32)
        v_centered = v_f32

    # Per-channel scale over S_kv dimension: commutes cleanly out of online softmax!
    v_absmax = jnp.max(jnp.abs(v_centered), axis=-2, keepdims=True)  # [B, H_kv, 1, D]
    s_v = jnp.maximum(v_absmax / 127.0, EPS)
    v_int8 = jnp.clip(jnp.round(v_centered / s_v), -127.0, 127.0).astype(jnp.int8)

    return (
        k_int8,
        jnp.squeeze(s_k, axis=-1),
        v_int8,
        jnp.squeeze(s_v, axis=-2),
        jnp.squeeze(v_mean, axis=-2),
    )


@functools.partial(jax.jit, static_argnames=("block_q", "block_kv", "smooth_k", "smooth_v", "use_exp2"))
def quantize_qkv_asymmetric(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_q: int = 128,
    block_kv: int = 128,
    smooth_k: bool = True,
    smooth_v: bool = True,
    use_exp2: bool = True,
):
    """Fused Q/K/V preparation for TPU Asymmetric Mixed-Precision Attention."""
    d = q.shape[-1]
    scale = (1.0 / (d ** 0.5)) * (1.4426950408889634 if use_exp2 else 1.0)
    q_int8, s_q = quantize_q_blocks(q, block_q=block_q, scale_factor=scale)
    k_int8, s_k, v_int8, s_v, v_mean = smooth_and_quantize_kv(
        k, v, block_kv=block_kv, smooth_k=smooth_k, smooth_v=smooth_v
    )
    return q_int8, jnp.squeeze(s_q, axis=-1), k_int8, s_k, v_int8, s_v, v_mean
