"""Fair Apples-to-Apples Competing Block Routers & Exact Oracle Attention Recall Evaluator.

All routers emit identical `(block_indices [BH, Nq, K], num_active [BH, Nq])` schedules
that feed into the EXACT SAME DynaSplash TPU Pallas kernel, cleanly isolating routing
quality across:
  1. Oracle Exact Top-K      — exact full causal attention probability mass per 128-token block
  2. MoBA (Lu et al., 2025)  — 128-token block mean pooling, raw max over GQA heads
  3. Quest (Tang et al., '24)— channel min/max bounding box (q*c + |q|*r), raw head max
  4. XAttention (Xu et al.,'25)— stride-S antidiagonal token-pair scoring + softmax importance
  5. DynaSplash Hybrid (Ours)— sub-block (M=4) centroid+envelope + post-softmax GQA voting
"""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp

from dynasplash.router import route_dynamic_blocks

NEG_INF = -1e30


def _finalize_topk(
    scores: jax.Array,  # [BH, nq, nk]
    *,
    bq: int,
    bk: int,
    k_sel: int,
    n_sink: int,
    n_local: int,
    causal: bool,
) -> tuple[jax.Array, jax.Array]:
    BH, nq, nk = scores.shape
    k_sel = min(k_sel, nk)
    q_ids = jnp.arange(nq, dtype=jnp.int32)[:, None]
    k_ids = jnp.arange(nk, dtype=jnp.int32)[None, :]
    if causal:
        max_k_valid = ((q_ids + 1) * bq - 1) // bk
        valid_mask = k_ids <= max_k_valid
        avail_count = jnp.minimum(max_k_valid[:, 0] + 1, nk)
        is_local = (k_ids <= max_k_valid) & (k_ids > max_k_valid - n_local)
    else:
        valid_mask = jnp.ones((nq, nk), dtype=jnp.bool_)
        avail_count = jnp.full((nq,), nk, dtype=jnp.int32)
        center = (q_ids * bq) // bk
        is_local = jnp.abs(k_ids - center) < n_local
    pinned = ((k_ids < n_sink) | is_local) & valid_mask

    sc_v = jnp.where(valid_mask[None, :, :], scores, NEG_INF)
    sc_top = jnp.where(pinned[None, :, :], 1e9 - k_ids[None, :, :].astype(jnp.float32), sc_v)
    _, top_idx = jax.lax.top_k(sc_top, k_sel)
    num_active = jnp.broadcast_to(jnp.minimum(avail_count, k_sel)[None, :], (BH, nq)).astype(jnp.int32)
    slot_pos = jnp.arange(k_sel, dtype=jnp.int32)[None, None, :]
    active_slot = slot_pos < num_active[:, :, None]
    sorted_idx = jnp.sort(jnp.where(active_slot, top_idx, jnp.int32(nk + 1)), axis=-1)
    sorted_idx = jnp.where(active_slot, sorted_idx, jnp.int32(0))
    return sorted_idx, num_active


@functools.partial(jax.jit, static_argnames=("bq", "bk", "k_sel", "n_sink", "n_local", "stride", "causal"))
def route_xattention_antidiagonal(
    q: jax.Array,  # [B, H_q, S_q, D] bf16
    k: jax.Array,  # [B, H_kv, S_kv, D] bf16
    *,
    bq: int = 128,
    bk: int = 128,
    k_sel: int = 16,
    n_sink: int = 2,
    n_local: int = 4,
    stride: int = 8,
    causal: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """XAttention-style Antidiagonal Strided Scoring router (Xu et al., ICML 2025).

    Samples `bq // stride` (16 for stride=8) antidiagonal positions per bq x bk block by
    reshaping Q blocks and reversed K blocks into `stride`-strided slices and computing
    exact inner products along the antidiagonal lines, then softmax-summing block mass.
    """
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq, nk = S_q // bq, S_kv // bk
    n_diag = bq // stride  # 16 points per block for bq=128, stride=8

    # Sample stride-spaced Q positions [0, 8, 16, ..., 120] and reversed K positions [127, 119, ..., 7]
    # (antidiagonal pairing r + c = const inside each 128x128 tile!)
    q_ad = q.reshape(BH, G, nq, n_diag, stride, D)[:, :, :, :, stride - 1, :]  # [BH, G, nq, n_diag, D]
    k_ad = k.reshape(BH, nk, n_diag, stride, D)[:, :, ::-1, 0, :]              # [BH, nk, n_diag, D]

    # Batched GEMM over antidiagonal sample vectors: [BH, G, nq, n_diag, D] x [BH, nk, n_diag, D]
    # Flatten (nq, n_diag) and (nk, n_diag) to compute cross-antidiagonal block scores
    q_m = q_ad.reshape(BH, G * nq * n_diag, D)
    k_m = k_ad.reshape(BH, nk * n_diag, D)
    inv_sqrt_d = jnp.float32(1.0 / (D ** 0.5))
    raw = jax.lax.dot_general(
        q_m, k_m, (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32
    ) * inv_sqrt_d  # [BH, G*nq*n_diag, nk*n_diag]
    raw = raw.reshape(BH, G, nq, n_diag, nk, n_diag)

    # Apply causal mask on sampled token indices
    q_ids = jnp.arange(nq, dtype=jnp.int32)[:, None]
    k_ids = jnp.arange(nk, dtype=jnp.int32)[None, :]
    if causal:
        valid_blk = k_ids <= (((q_ids + 1) * bq - 1) // bk)
        raw = jnp.where(valid_blk[None, None, :, None, :, None], raw, NEG_INF)

    # Softmax over all sampled key positions per sampled query row -> sum probability mass per KV block
    probs = jax.nn.softmax(raw.reshape(BH, G, nq, n_diag, nk * n_diag), axis=-1)
    blk_mass = jnp.sum(probs.reshape(BH, G, nq, n_diag, nk, n_diag), axis=-1)  # [BH, G, nq, n_diag, nk]
    # Sum across GQA heads and average/max across antidiagonal probes
    scores = jnp.sum(jnp.max(blk_mass, axis=3), axis=1)  # [BH, nq, nk]
    return _finalize_topk(scores, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local, causal=causal)


@functools.partial(jax.jit, static_argnames=("bq", "bk", "causal"))
def compute_oracle_block_mass(
    q: jax.Array,  # [B, H_q, S_q, D] bf16
    k: jax.Array,  # [B, H_kv, S_kv, D] bf16
    *,
    bq: int = 128,
    bk: int = 128,
    causal: bool = True,
) -> jax.Array:
    """Compute exact ground-truth causal attention probability mass per (BH, nq, nk) block.

    Chunked over Q-blocks via `jax.lax.scan` so it runs cleanly without HBM OOM even at S=16K-32K!
    Returns `block_mass [BH, nq, nk]` FP32 (sum over GQA heads of mean per-token mass in each KV block).
    """
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq, nk = S_q // bq, S_kv // bk
    scale = jnp.float32(1.0 / (D ** 0.5))

    q_blks = q.reshape(BH, G, nq, bq, D).transpose(2, 0, 1, 3, 4)  # [nq, BH, G, bq, D]
    k_flat = k.reshape(BH, S_kv, D)
    k_pos = jnp.arange(S_kv, dtype=jnp.int32)[None, :]  # [1, S_kv]

    def scan_qblk(_, pair):
        qi, qb = pair  # qb: [BH, G, bq, D]
        logits = jax.lax.dot_general(
            qb.reshape(BH, G * bq, D), k_flat,
            (((2,), (2,)), ((0,), (0,))), preferred_element_type=jnp.float32
        ).reshape(BH, G, bq, S_kv) * scale
        if causal:
            q_pos = (qi * bq + jnp.arange(bq, dtype=jnp.int32))[:, None]  # [bq, 1]
            logits = jnp.where(k_pos <= q_pos, logits, NEG_INF)
        probs = jax.nn.softmax(logits, axis=-1)  # [BH, G, bq, S_kv]
        # Sum over bk tokens per KV block, average over bq tokens and G heads -> [BH, nk]
        mass = jnp.mean(jnp.sum(probs.reshape(BH, G, bq, nk, bk), axis=-1), axis=(1, 2))
        return None, mass

    _, masses = jax.lax.scan(scan_qblk, None, (jnp.arange(nq, dtype=jnp.int32), q_blks))
    return jnp.swapaxes(masses, 0, 1)  # [BH, nq, nk]


@functools.partial(jax.jit, static_argnames=("bq", "bk", "k_sel", "n_sink", "n_local", "causal"))
def route_oracle_exact(
    q: jax.Array,
    k: jax.Array,
    *,
    bq: int = 128,
    bk: int = 128,
    k_sel: int = 16,
    n_sink: int = 2,
    n_local: int = 4,
    causal: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return (oracle_indices, num_active, oracle_block_mass)."""
    mass = compute_oracle_block_mass(q, k, bq=bq, bk=bk, causal=causal)
    idx, na = _finalize_topk(mass, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local, causal=causal)
    return idx, na, mass


def attention_mass_recall(
    oracle_mass: jax.Array,  # [BH, nq, nk]
    selected_idx: jax.Array, # [BH, nq, k_sel]
    num_active: jax.Array,   # [BH, nq]
    oracle_idx: jax.Array,   # [BH, nq, k_sel]
) -> tuple[float, float]:
    """Compute (1) Captured Attention Mass (%) and (2) Mass Recall vs Oracle Top-K (%)."""
    slot = jnp.arange(selected_idx.shape[-1])[None, None, :]
    act = slot < num_active[:, :, None]
    sel_m = jnp.sum(jnp.where(act, jnp.take_along_axis(oracle_mass, selected_idx, axis=-1), 0.0), axis=-1)
    ora_m = jnp.sum(jnp.where(act, jnp.take_along_axis(oracle_mass, oracle_idx, axis=-1), 0.0), axis=-1)
    # Exclude first k_sel trivial causal blocks where every router selects 100% of causal blocks!
    k_sel = selected_idx.shape[-1]
    if oracle_mass.shape[1] > k_sel:
        sel_m = sel_m[:, k_sel:]
        ora_m = ora_m[:, k_sel:]
    captured_pct = float(jnp.mean(sel_m) * 100.0)
    recall_vs_oracle_pct = float(jnp.mean(sel_m / jnp.maximum(ora_m, 1e-9)) * 100.0)
    return captured_pct, recall_vs_oracle_pct


def route_by_name(
    router_name: str,
    q: jax.Array,
    k: jax.Array,
    *,
    bq: int = 128,
    bk: int = 128,
    k_sel: int = 16,
    n_sink: int = 2,
    n_local: int = 4,
    causal: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Unified dispatcher for 5-way apples-to-apples routing evaluation."""
    if router_name == "oracle":
        idx, na, _ = route_oracle_exact(q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local, causal=causal)
        return idx, na
    if router_name == "moba":
        return route_dynamic_blocks(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local,
            sub_k=1, alpha_env=0.0, post_softmax=False, causal=causal,
        )
    if router_name == "quest":
        # Quest (ICML'24): bounding-box q*c + |q|*r (alpha=1.0) with raw head max (no post-softmax voting)
        return route_dynamic_blocks(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local,
            sub_k=4, alpha_env=1.0, landmark_mode="midpoint", post_softmax=False, causal=causal,
        )
    if router_name == "xattention":
        return route_xattention_antidiagonal(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local, stride=8, causal=causal,
        )
    if router_name == "dynasplash_mid":
        return route_dynamic_blocks(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local,
            sub_k=4, alpha_env=0.5, landmark_mode="midpoint", post_softmax=True, causal=causal,
        )
    if router_name == "dynasplash_hybrid_025":
        return route_dynamic_blocks(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local,
            sub_k=4, alpha_env=0.25, landmark_mode="hybrid_mean", post_softmax=True, causal=causal,
        )
    if router_name == "dynasplash_hybrid_050":
        return route_dynamic_blocks(
            q, k, bq=bq, bk=bk, k_sel=k_sel, n_sink=n_sink, n_local=n_local,
            sub_k=4, alpha_env=0.50, landmark_mode="hybrid_mean", post_softmax=True, causal=causal,
        )
    raise ValueError(f"Unknown router_name={router_name!r}")
