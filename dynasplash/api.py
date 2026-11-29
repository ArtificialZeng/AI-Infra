"""High-level Drop-In Attention API and Analytical TPU v5e Roofline Auto-Planner.

Provides a vLLM / FlashAttention-style single-call interface:

    import dynasplash
    out = dynasplash.attention(q, k, v, causal=True, mode="auto", k_sel=16)

Features:
- Automatic roofline selection between Dense V2 (0% sparsity), DynaSplash VMEM-Resident
  (<=32K BF16 / <=64K INT8), and DynaSplash Async-DMA (128K-1M+ infinite context).
- Automatic empirical density crossover (>=23% causal density -> Asym-INT8/BF16).
- Automatic padding/slicing for arbitrary unaligned sequence lengths S_q, S_kv.
- Seamless CPU/GPU pure-JAX fallback using identical Dual-Envelope routing & smoothing
  so local development and CI tests run anywhere and deploy zero-change on Cloud TPUs.
"""
from __future__ import annotations

from dataclasses import dataclass
import jax
import jax.numpy as jnp

from dynasplash.quantization import smooth_and_quantize_kv
from dynasplash.router import route_dynamic_blocks
from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_e2e
from dynasplash.kernels.sparse_backward import make_trainable_dynasplash

NEG_INF = -1e30


@dataclass(frozen=True)
class AttentionPlan:
    """Analytical TPU v5e-1 execution plan (mirrors Rust `plan_dynasplash_tile`)."""
    backend: str          # "tpu_dense", "tpu_sparse_vmem", "tpu_sparse_dma", "tpu_trainable", "jax_ref"
    precision: str        # "bf16" or "asym_int8"
    staging: str          # "vmem" or "async_dma"
    bq: int
    bk: int
    g_pack: int
    coalesce: int
    k_sel: int
    density: float
    estimated_vmem_mb: float
    estimated_smem_kb: float


def plan_attention_config(
    B: int,
    H_q: int,
    H_kv: int,
    S_q: int,
    S_kv: int,
    D: int,
    *,
    mode: str = "auto",          # "auto", "dense", "sparse"
    precision: str = "auto",     # "auto", "bf16", "asym_int8"
    staging: str = "auto",       # "auto", "vmem", "async_dma"
    k_sel: int = 16,
    bq: int = 128,
    bk: int = 128,
    trainable: bool = False,
    is_tpu: bool | None = None,
) -> AttentionPlan:
    """Select hardware-aligned TPU v5e-1 tile, staging tier, and precision via empirical roofline."""
    if is_tpu is None:
        is_tpu = jax.default_backend() == "tpu"
    assert H_q % H_kv == 0, f"H_q ({H_q}) must be divisible by H_kv ({H_kv})"
    G = H_q // H_kv
    BH = B * H_kv

    nq = max(1, (S_q + bq - 1) // bq)
    nk = max(1, (S_kv + bk - 1) // bk)
    eff_k = min(k_sel, nk)

    # Effective causal density
    avg_causal_blocks = 0.5 * (nk + 1.0)
    density = min(1.0, eff_k / avg_causal_blocks)

    # GQA row packing targeting M_tile = 512
    g_pack = min(G, max(1, 512 // bq))
    while G % g_pack != 0:
        g_pack -= 1

    # Super-tile coalescing C in {4, 8}
    coalesce = 8 if (eff_k >= 8 and (8 * bk) % 128 == 0 and nk >= 8) else (4 if nk >= 4 else 1)

    # Empirical TPU v5e-1 VMEM budget (128 MiB total, double-buffered per head):
    # <=32K BF16 (16 MiB/head) fits VMEM; <=64K INT8 (16 MiB/head) fits VMEM!
    kv_bytes_bf16 = 2 * (nk * bk) * D * 2
    kv_bytes_int8 = 2 * (nk * bk) * D * 1
    bf16_fits_vmem = kv_bytes_bf16 <= 16 * 1024 * 1024
    int8_fits_vmem = kv_bytes_int8 <= 48 * 1024 * 1024

    # Precision selection (honors empirical 23% density crossover + VMEM capacity fit)
    if precision == "auto":
        if trainable:
            chosen_prec = "bf16"
        elif (not bf16_fits_vmem) and int8_fits_vmem:
            chosen_prec = "asym_int8"
        elif not int8_fits_vmem:
            chosen_prec = "asym_int8"
        elif density >= 0.23:
            chosen_prec = "asym_int8"
        else:
            chosen_prec = "bf16"
    else:
        chosen_prec = precision

    # Staging selection
    if staging == "auto":
        if chosen_prec == "bf16":
            chosen_staging = "vmem" if bf16_fits_vmem else "async_dma"
        else:
            chosen_staging = "vmem" if int8_fits_vmem else "async_dma"
    else:
        chosen_staging = staging

    # Mode selection: use Dense V2 when full density or short sequence (< 2048)
    if mode == "auto":
        use_dense = (not trainable) and ((S_kv <= 1024) or (eff_k >= nk) or (density >= 0.85))
    elif mode == "dense":
        use_dense = True
    elif mode == "sparse":
        use_dense = False
    else:
        raise ValueError(f"Unsupported mode={mode!r}; expected 'auto', 'dense', or 'sparse'")

    # 16-bit packed 1D SMEM descriptor size
    k_pad = ((eff_k + max(coalesce, 2) - 1) // max(coalesce, 2)) * max(coalesce, 2)
    k_pad_even = k_pad + (k_pad & 1)
    smem_bytes = BH * nq * (k_pad_even // 2) * 4 + BH * nq * 12
    if chosen_prec == "asym_int8":
        smem_bytes += BH * nk * 4

    vmem_bytes = (
        (kv_bytes_int8 if chosen_prec == "asym_int8" else kv_bytes_bf16)
        if chosen_staging == "vmem"
        else 2 * 2 * coalesce * bk * D * (1 if chosen_prec == "asym_int8" else 2)
    )

    if not is_tpu:
        backend = "jax_ref"
    elif trainable:
        backend = "tpu_trainable"
    elif use_dense:
        backend = "tpu_dense"
    elif chosen_staging == "vmem":
        backend = "tpu_sparse_vmem"
    else:
        backend = "tpu_sparse_dma"

    return AttentionPlan(
        backend=backend,
        precision=chosen_prec,
        staging=chosen_staging,
        bq=bq,
        bk=bk,
        g_pack=g_pack,
        coalesce=coalesce,
        k_sel=eff_k,
        density=density,
        estimated_vmem_mb=vmem_bytes / (1024.0 * 1024.0),
        estimated_smem_kb=smem_bytes / 1024.0,
    )


def _reference_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    causal: bool,
    mode: str,
    precision: str,
    k_sel: int,
    bq: int,
    bk: int,
    n_sink: int,
    n_local: int,
    alpha_env: float,
    adaptive_tau: float | None,
    smooth_k: bool,
    smooth_v: bool,
    valid_kv_len: int | None = None,
) -> jax.Array:
    """Exact pure-JAX reference for CPU/GPU hosts matching TPU DynaSplash semantics."""
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    scale = jnp.float32(1.0 / (D ** 0.5))

    if precision == "asym_int8":
        k_i8, s_k, v_i8, sv, v_mean = smooth_and_quantize_kv(
            k, v, block_kv=bk, smooth_k=smooth_k, smooth_v=smooth_v
        )
        k_eff = k_i8.astype(jnp.float32) * s_k[..., None]
        v_eff = v_i8.astype(jnp.float32) * sv[:, :, None, :] + v_mean[:, :, None, :]
    else:
        k_eff = k.astype(jnp.float32)
        v_eff = v.astype(jnp.float32)

    q_f = q.astype(jnp.float32)
    k_rep = jnp.repeat(k_eff, G, axis=1)
    v_rep = jnp.repeat(v_eff, G, axis=1)
    logits = jnp.einsum("bhqd,bhkd->bhqk", q_f, k_rep) * scale

    k_pos = jnp.arange(S_kv)[None, :]
    if causal:
        q_pos = jnp.arange(S_q)[:, None]
        logits = jnp.where(k_pos <= q_pos, logits, NEG_INF)
    if valid_kv_len is not None and valid_kv_len < S_kv:
        logits = jnp.where(k_pos < valid_kv_len, logits, NEG_INF)

    if mode == "sparse" and S_q % bq == 0 and S_kv % bk == 0 and k_sel < (S_kv // bk):
        idx, num_act = route_dynamic_blocks(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local,
            causal=causal, alpha_env=alpha_env, adaptive_tau=adaptive_tau,
            use_fused_pallas=False,
        )
        BH = B * H_kv
        nq, nk = S_q // bq, S_kv // bk
        slot = jnp.arange(idx.shape[-1])[None, None, :]
        active = slot < num_act[:, :, None]
        # Build [BH, nq, nk] boolean block mask from routed indices
        oh = jax.nn.one_hot(idx, nk, dtype=jnp.bool_) & active[:, :, :, None]
        blk_mask = jnp.any(oh, axis=2).reshape(B, H_kv, nq, nk)
        blk_mask = jnp.repeat(blk_mask, G, axis=1)
        tok_mask = jnp.repeat(jnp.repeat(blk_mask, bq, axis=2), bk, axis=3)
        logits = jnp.where(tok_mask, logits, NEG_INF)

    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", probs, v_rep).astype(q.dtype)


def attention(
    q: jax.Array,  # [B, H_q, S_q, D] bf16
    k: jax.Array,  # [B, H_kv, S_kv, D] bf16
    v: jax.Array,  # [B, H_kv, S_kv, D] bf16
    *,
    causal: bool = True,
    mode: str = "auto",           # "auto", "dense", "sparse"
    precision: str = "auto",      # "auto", "bf16", "asym_int8"
    staging: str = "auto",        # "auto", "vmem", "async_dma"
    k_sel: int = 16,
    n_sink: int = 2,
    n_local: int = 4,
    num_probes: int = 4,
    sub_k: int = 4,
    alpha_env: float = 1.0,
    adaptive_tau: float | None = None,
    k_min: int = 8,
    bq: int = 128,
    bk: int = 128,
    smooth_k: bool = True,
    smooth_v: bool = True,
    trainable: bool = False,
) -> jax.Array:
    """Drop-in hardware-aligned DynaSplash attention for JAX/Flax/TPU LLMs.

    Automatically pads unaligned sequence lengths, invokes the analytical TPU v5e-1
    roofline planner, dispatches to the optimal Pallas/Mosaic kernel on TPU, and falls
    back cleanly to an exact pure-JAX reference on CPU/GPU hosts.
    """
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]

    plan = plan_attention_config(
        B, H_q, H_kv, S_q, S_kv, D,
        mode=mode, precision=precision, staging=staging,
        k_sel=k_sel, bq=bq, bk=bk, trainable=trainable,
    )

    if plan.backend == "jax_ref":
        # Pad only if sparse and unaligned so routing matches exact block boundaries
        pad_q = (bq - (S_q % bq)) % bq if mode == "sparse" else 0
        pad_k = (bk - (S_kv % bk)) % bk if (mode == "sparse" or plan.precision == "asym_int8") else 0
        q_in = jnp.pad(q, ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q else q
        k_in = jnp.pad(k, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else k
        v_in = jnp.pad(v, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else v
        eff_mode = "dense" if (mode == "dense" or (mode == "auto" and plan.density >= 0.85)) else "sparse"
        out = _reference_attention(
            q_in, k_in, v_in,
            causal=causal, mode=eff_mode, precision=plan.precision,
            k_sel=plan.k_sel, bq=bq, bk=bk, n_sink=n_sink, n_local=n_local,
            alpha_env=alpha_env, adaptive_tau=adaptive_tau,
            smooth_k=smooth_k, smooth_v=smooth_v, valid_kv_len=S_kv,
        )
        return out[:, :, :S_q, :]

    if plan.backend == "tpu_dense":
        dense_bq = 512 if S_q >= 512 else bq
        dense_bk = 1024 if S_kv >= 1024 else (512 if S_kv >= 512 else bk)
        pad_q = (dense_bq - (S_q % dense_bq)) % dense_bq
        pad_k = (dense_bk - (S_kv % dense_bk)) % dense_bk
        q_in = jnp.pad(q, ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q else q
        k_in = jnp.pad(k, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else k
        v_in = jnp.pad(v, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else v
        dense_mode = "asym_int8_blk" if plan.precision == "asym_int8" else "bf16"
        out = dense_v2_attention(
            q_in, k_in, v_in,
            mode=dense_mode, causal=causal, bq=dense_bq, bk=dense_bk,
            smooth_k=smooth_k, smooth_v=smooth_v,
        )
        return out[:, :, :S_q, :]

    # Pad to block multiples for sparse prefill / trainable
    pad_q = (bq - (S_q % bq)) % bq
    pad_k = (bk - (S_kv % bk)) % bk
    q_in = jnp.pad(q, ((0, 0), (0, 0), (0, pad_q), (0, 0))) if pad_q else q
    k_in = jnp.pad(k, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else k
    v_in = jnp.pad(v, ((0, 0), (0, 0), (0, pad_k), (0, 0))) if pad_k else v

    if plan.backend == "tpu_trainable":
        idx, num_act = route_dynamic_blocks(
            q_in, k_in, bq=bq, bk=bk, k_sel=plan.k_sel,
            n_sink=n_sink, n_local=n_local, num_probes=num_probes, sub_k=sub_k,
            causal=causal, alpha_env=alpha_env, adaptive_tau=adaptive_tau, k_min=k_min,
        )
        fn = make_trainable_dynasplash(bq=bq, bk=bk, coalesce=min(plan.coalesce, 4), causal=causal)
        out = fn(q_in, k_in, v_in, idx, num_act)
        return out[:, :, :S_q, :]

    out, _, _ = dynasplash_e2e(
        q_in, k_in, v_in,
        bq=bq, bk=bk, k_sel=plan.k_sel,
        n_sink=n_sink, n_local=n_local, num_probes=num_probes,
        causal=causal, alpha_env=alpha_env,
        adaptive_tau=adaptive_tau, k_min=k_min,
        coalesce=plan.coalesce, staging=plan.staging,
        precision=plan.precision, smooth_k=smooth_k, smooth_v=smooth_v,
    )
    return out[:, :, :S_q, :]
