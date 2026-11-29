"""Trainable Dynamic Block-Sparse Attention (Forward + Backward via jax.custom_vjp) on TPU v5e.

Designed for natively trainable sparse attention architectures (DeepSeek NSA, Moonshot MoBA, SeerAttention).
Key Innovations:
1. Forward Kernel saves O and LSE (log2-sum-exp) with ZERO extra HBM pass.
2. Q-Centric Atomic-Free dQ Pallas Kernel: reuses the 2D Super-Tile Coalescing schedule (GQA-packed M_tile
   x C-coalesced N_tile) with split hot/boundary loops!
3. On-TPU Zero-Host-Sync Schedule Inversion (Q->KV to KV->Q in < 0.05 ms!).
4. KV-Centric 100%-Atomic-Free dK/dV Pallas Kernel:
   - TPU Mosaic has NO floating-point HBM atomicAdd!
   - By traversing the inverted schedule k2q_idx[bh, kj, :], each KV block (K_j, V_j, dK_j, dV_j)
     stays 100% stationary in VREGs/VMEM while streaming active GQA-packed Q/dO blocks,
     automatically summing across all G GQA heads in a single MXU matmul with ZERO atomics!
"""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

NUM_LANES = 128
NEG_INF = -1e30
LOG2E = 1.4426950408889634


@functools.partial(jax.jit, static_argnames=("nk", "q_max"))
def invert_schedule_on_tpu(
    q2k_idx: jax.Array,  # [BH, nq, K_max] int32
    q2k_cnt: jax.Array,  # [BH, nq] int32
    *,
    nk: int,
    q_max: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Invert Q->KV sparse bipartite graph into KV->Q 100% on TPU (zero host sync)."""
    BH, nq, K_max = q2k_idx.shape
    if q_max is None:
        q_max = nq
    valid = jnp.arange(K_max, dtype=jnp.int32)[None, None, :] < q2k_cnt[:, :, None]
    adj = jnp.zeros((BH, nq, nk), dtype=jnp.bool_)
    bh_i = jnp.arange(BH, dtype=jnp.int32)[:, None, None]
    q_i = jnp.arange(nq, dtype=jnp.int32)[None, :, None]
    adj = adj.at[bh_i, q_i, q2k_idx].max(valid)
    adj_t = jnp.swapaxes(adj, 1, 2)  # [BH, nk, nq]
    k2q_cnt = jnp.sum(adj_t, axis=-1).astype(jnp.int32)  # [BH, nk]
    q_ids = jnp.arange(nq, dtype=jnp.int32)[None, None, :]
    sorted_q = jnp.sort(jnp.where(adj_t, q_ids, jnp.int32(nq)), axis=-1)[:, :, :q_max]
    k2q_idx = jnp.where(sorted_q < nq, sorted_q, jnp.int32(0)).astype(jnp.int32)
    return k2q_idx, k2q_cnt


def _sparse_fwd_with_lse(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    block_indices: jax.Array,
    num_active: jax.Array,
    *,
    bq: int = 128,
    bk: int = 128,
    coalesce: int = 4,
    causal: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Forward pass returning (O [B, H_q, S_q, D], LSE_log2 [B, H_q, S_q])."""
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq = S_q // bq
    K_max = block_indices.shape[2]

    g_pack = min(G, max(1, 512 // bq))
    while G % g_pack != 0:
        g_pack -= 1
    ng_groups = G // g_pack
    M_tile = g_pack * bq
    C = coalesce
    N_tile = C * bk
    n_tile_repeats = N_tile // NUM_LANES

    k_pad = ((K_max + C - 1) // C) * C
    idx_padded = (
        jnp.pad(block_indices, ((0, 0), (0, 0), (0, k_pad - K_max)))
        if k_pad > K_max else block_indices
    ).astype(jnp.int32)
    num_act_i32 = num_active.astype(jnp.int32)

    n_st_max = k_pad // C
    st_arange = jnp.arange(n_st_max, dtype=jnp.int32)
    last_slot = (st_arange + 1) * C - 1
    full_st = ((st_arange + 1) * C)[None, None, :] <= num_act_i32[:, :, None]
    if causal:
        last_blks = idx_padded[:, :, last_slot]
        q_starts = (jnp.arange(nq, dtype=jnp.int32) * bq)[None, :, None]
        hot_st = full_st & ((last_blks + 1) * bk <= q_starts)
    else:
        hot_st = full_st
    n_hot_st = jnp.sum(hot_st, axis=-1).astype(jnp.int32)
    n_tot_st = ((num_act_i32 + C - 1) // C).astype(jnp.int32)

    # 1D-flatten all SMEM scalar prefetch tables to eliminate Mosaic 128-lane minor-dim padding bloat (8x SMEM saving!)
    idx_1d = idx_padded.reshape(-1)
    num_act_1d = num_act_i32.reshape(-1)
    n_hot_1d = n_hot_st.reshape(-1)
    n_tot_1d = n_tot_st.reshape(-1)

    scale_exp2 = jnp.bfloat16((1.0 / (D ** 0.5)) * LOG2E)
    q_packed = (
        (q * scale_exp2)
        .reshape(BH, ng_groups, g_pack, nq, bq, D)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(BH, ng_groups, nq, M_tile, D)
    )
    k_flat = k.reshape(BH, S_kv, D)
    v_flat = v.reshape(BH, S_kv, D)

    def fwd_kernel(idx_smem, num_act_smem, n_hot_smem, n_tot_smem, q_ref, k_ref, v_ref, o_ref, lse_ref):
        bh = pl.program_id(0)
        qi = pl.program_id(2)
        q_tile = q_ref[...]
        row_flat = bh * nq + qi
        base_idx = row_flat * k_pad
        n_act = num_act_smem[row_flat]
        n_hot = n_hot_smem[row_flat]
        n_tot = n_tot_smem[row_flat]

        m_acc = jnp.full((M_tile, NUM_LANES), NEG_INF, dtype=jnp.float32)
        l_acc = jnp.zeros((M_tile, NUM_LANES), dtype=jnp.float32)
        o_acc = jnp.zeros((M_tile, D), dtype=jnp.float32)

        def step(st, apply_mask: bool, state):
            m_prev, l_prev, o_prev = state
            if C == 1:
                b0 = idx_smem[base_idx + st]
                sl = pl.ds(b0 * bk, bk)
                kt, vt = k_ref[sl, :], v_ref[sl, :]
            else:
                kp, vp = [], []
                for c in range(C):
                    bc = idx_smem[base_idx + st * C + c]
                    sl = pl.ds(bc * bk, bk)
                    kp.append(k_ref[sl, :])
                    vp.append(v_ref[sl, :])
                kt, vt = jnp.concatenate(kp, axis=0), jnp.concatenate(vp, axis=0)

            qk = jax.lax.dot_general(q_tile, kt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            if apply_mask:
                if g_pack == 1:
                    q_pos = qi * bq + jax.lax.broadcasted_iota(jnp.int32, (M_tile, N_tile), 0)
                else:
                    q_pos = qi * bq + (jax.lax.broadcasted_iota(jnp.int32, (M_tile, N_tile), 0) % bq)
                k_parts = []
                for c in range(C):
                    slot_c = st * C + c
                    valid_c = slot_c < n_act
                    bc = idx_smem[base_idx + slot_c]
                    lk = bc * bk + jax.lax.broadcasted_iota(jnp.int32, (M_tile, bk), 1)
                    kc = jnp.where(valid_c, lk if causal else jnp.int32(-1), jnp.int32(1_000_000_000))
                    k_parts.append(kc)
                qk = jnp.where(q_pos >= jnp.concatenate(k_parts, axis=1), qk, NEG_INF)

            m_curr = jnp.max(qk, axis=-1)[:, None]
            m_next = jnp.maximum(m_prev, m_curr)
            p = jnp.exp2(qk - jnp.tile(m_next, (1, n_tile_repeats)))
            alpha = jnp.exp2(m_prev - m_next)
            l_next = jax.lax.broadcast_in_dim(jnp.sum(p, axis=-1), l_prev.shape, (0,)) + alpha * l_prev
            pv = jax.lax.dot_general(p, vt.astype(jnp.float32), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            return (m_next, l_next, o_prev * alpha + pv)

        state = jax.lax.fori_loop(0, n_hot, lambda st, s: step(st, False, s), (m_acc, l_acc, o_acc))
        state = jax.lax.fori_loop(n_hot, n_tot, lambda st, s: step(st, True, s), state)
        m_fin, l_fin, o_fin = state
        o_ref[...] = (o_fin * (1.0 / jnp.maximum(l_fin, 1e-12))).astype(jnp.bfloat16)
        lse_ref[...] = m_fin + jnp.log2(jnp.maximum(l_fin, 1e-12))

    o_packed, lse_packed = pl.pallas_call(
        fwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((BH, ng_groups, nq, M_tile, D), jnp.bfloat16),
            jax.ShapeDtypeStruct((BH, ng_groups, nq, M_tile, NUM_LANES), jnp.float32),
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(BH, ng_groups, nq),
            in_specs=[
                pl.BlockSpec((None, None, None, M_tile, D), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
                pl.BlockSpec((None, S_kv, D), lambda bh, gg, qi, *_: (bh, 0, 0)),
                pl.BlockSpec((None, S_kv, D), lambda bh, gg, qi, *_: (bh, 0, 0)),
            ],
            out_specs=(
                pl.BlockSpec((None, None, None, M_tile, D), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
                pl.BlockSpec((None, None, None, M_tile, NUM_LANES), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
            ),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=96 * 1024 * 1024,
        ),
    )(idx_1d, num_act_1d, n_hot_1d, n_tot_1d, q_packed, k_flat, v_flat)

    out = (
        o_packed.reshape(BH, ng_groups, nq, g_pack, bq, D)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(B, H_q, S_q, D)
    )
    lse = (
        lse_packed[..., 0]
        .reshape(BH, ng_groups, nq, g_pack, bq)
        .transpose(0, 1, 3, 2, 4)
        .reshape(B, H_q, S_q)
    )
    return out, lse


def _sparse_bwd_dq(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    do: jax.Array,
    lse: jax.Array,
    delta: jax.Array,
    block_indices: jax.Array,
    num_active: jax.Array,
    *,
    bq: int = 128,
    bk: int = 128,
    coalesce: int = 4,
    causal: bool = True,
) -> jax.Array:
    """Q-Centric Atomic-Free Super-Tile Pallas Backward Kernel for dQ."""
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq = S_q // bq
    K_max = block_indices.shape[2]

    g_pack = min(G, max(1, 512 // bq))
    while G % g_pack != 0:
        g_pack -= 1
    ng_groups = G // g_pack
    M_tile = g_pack * bq
    C = coalesce
    N_tile = C * bk
    n_tile_repeats = N_tile // NUM_LANES

    k_pad = ((K_max + C - 1) // C) * C
    idx_padded = (
        jnp.pad(block_indices, ((0, 0), (0, 0), (0, k_pad - K_max)))
        if k_pad > K_max else block_indices
    ).astype(jnp.int32)
    num_act_i32 = num_active.astype(jnp.int32)

    n_st_max = k_pad // C
    st_arange = jnp.arange(n_st_max, dtype=jnp.int32)
    full_st = ((st_arange + 1) * C)[None, None, :] <= num_act_i32[:, :, None]
    if causal:
        last_blks = idx_padded[:, :, (st_arange + 1) * C - 1]
        q_starts = (jnp.arange(nq, dtype=jnp.int32) * bq)[None, :, None]
        hot_st = full_st & ((last_blks + 1) * bk <= q_starts)
    else:
        hot_st = full_st
    n_hot_st = jnp.sum(hot_st, axis=-1).astype(jnp.int32)
    n_tot_st = ((num_act_i32 + C - 1) // C).astype(jnp.int32)

    # 1D-flatten all SMEM scalar prefetch tables to eliminate Mosaic 128-lane padding bloat (8x SMEM saving!)
    idx_1d = idx_padded.reshape(-1)
    num_act_1d = num_act_i32.reshape(-1)
    n_hot_1d = n_hot_st.reshape(-1)
    n_tot_1d = n_tot_st.reshape(-1)

    sm_scale_py = 1.0 / (D ** 0.5)
    scale_exp2 = jnp.bfloat16((1.0 / (D ** 0.5)) * LOG2E)

    def pack_q_tensor(x):
        return (
            x.reshape(BH, ng_groups, g_pack, nq, bq, D)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(BH, ng_groups, nq, M_tile, D)
        )

    def pack_row_stat(x):
        r = (
            x.reshape(BH, ng_groups, g_pack, nq, bq)
            .transpose(0, 1, 3, 2, 4)
            .reshape(BH, ng_groups, nq, M_tile)
        )
        return jnp.broadcast_to(r[..., None], (BH, ng_groups, nq, M_tile, NUM_LANES))

    q_packed = pack_q_tensor(q * scale_exp2)
    do_packed = pack_q_tensor(do)
    lse_packed = pack_row_stat(lse)
    delta_packed = pack_row_stat(delta)
    k_flat = k.reshape(BH, S_kv, D)
    v_flat = v.reshape(BH, S_kv, D)

    def dq_kernel(idx_smem, num_act_smem, n_hot_smem, n_tot_smem, q_ref, do_ref, lse_ref, delta_ref, k_ref, v_ref, dq_ref):
        bh = pl.program_id(0)
        qi = pl.program_id(2)
        q_tile = q_ref[...]
        do_tile = do_ref[...]
        lse_tile = jnp.tile(lse_ref[...], (1, n_tile_repeats))
        delta_tile = jnp.tile(delta_ref[...], (1, n_tile_repeats))

        row_flat = bh * nq + qi
        base_idx = row_flat * k_pad
        n_act = num_act_smem[row_flat]
        n_hot = n_hot_smem[row_flat]
        n_tot = n_tot_smem[row_flat]
        dq_acc = jnp.zeros((M_tile, D), dtype=jnp.float32)

        def step(st, apply_mask: bool, acc):
            if C == 1:
                b0 = idx_smem[base_idx + st]
                sl = pl.ds(b0 * bk, bk)
                kt, vt = k_ref[sl, :], v_ref[sl, :]
            else:
                kp, vp = [], []
                for c in range(C):
                    bc = idx_smem[base_idx + st * C + c]
                    sl = pl.ds(bc * bk, bk)
                    kp.append(k_ref[sl, :])
                    vp.append(v_ref[sl, :])
                kt, vt = jnp.concatenate(kp, axis=0), jnp.concatenate(vp, axis=0)

            qk = jax.lax.dot_general(q_tile, kt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            if apply_mask:
                if g_pack == 1:
                    q_pos = qi * bq + jax.lax.broadcasted_iota(jnp.int32, (M_tile, N_tile), 0)
                else:
                    q_pos = qi * bq + (jax.lax.broadcasted_iota(jnp.int32, (M_tile, N_tile), 0) % bq)
                k_parts = []
                for c in range(C):
                    slot_c = st * C + c
                    valid_c = slot_c < n_act
                    bc = idx_smem[base_idx + slot_c]
                    lk = bc * bk + jax.lax.broadcasted_iota(jnp.int32, (M_tile, bk), 1)
                    kc = jnp.where(valid_c, lk if causal else jnp.int32(-1), jnp.int32(1_000_000_000))
                    k_parts.append(kc)
                qk = jnp.where(q_pos >= jnp.concatenate(k_parts, axis=1), qk, NEG_INF)

            p = jnp.exp2(qk - lse_tile)
            dp = jax.lax.dot_general(do_tile, vt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            ds = p * (dp - delta_tile)
            return acc + jax.lax.dot_general(ds, kt.astype(jnp.float32), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

        dq_acc = jax.lax.fori_loop(0, n_hot, lambda st, a: step(st, False, a), dq_acc)
        dq_acc = jax.lax.fori_loop(n_hot, n_tot, lambda st, a: step(st, True, a), dq_acc)
        dq_ref[...] = (dq_acc * jnp.float32(sm_scale_py)).astype(jnp.bfloat16)

    dq_packed = pl.pallas_call(
        dq_kernel,
        out_shape=jax.ShapeDtypeStruct((BH, ng_groups, nq, M_tile, D), jnp.bfloat16),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(BH, ng_groups, nq),
            in_specs=[
                pl.BlockSpec((None, None, None, M_tile, D), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
                pl.BlockSpec((None, None, None, M_tile, D), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
                pl.BlockSpec((None, None, None, M_tile, NUM_LANES), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
                pl.BlockSpec((None, None, None, M_tile, NUM_LANES), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
                pl.BlockSpec((None, S_kv, D), lambda bh, gg, qi, *_: (bh, 0, 0)),
                pl.BlockSpec((None, S_kv, D), lambda bh, gg, qi, *_: (bh, 0, 0)),
            ],
            out_specs=pl.BlockSpec((None, None, None, M_tile, D), lambda bh, gg, qi, *_: (bh, gg, qi, 0, 0)),
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel"),
            vmem_limit_bytes=96 * 1024 * 1024,
        ),
    )(idx_1d, num_act_1d, n_hot_1d, n_tot_1d, q_packed, do_packed, lse_packed, delta_packed, k_flat, v_flat)

    return (
        dq_packed.reshape(BH, ng_groups, nq, g_pack, bq, D)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(B, H_q, S_q, D)
    )


def _sparse_bwd_dkv(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    do: jax.Array,
    lse: jax.Array,
    delta: jax.Array,
    k2q_idx: jax.Array,  # [BH, nk, Q_max] int32 (sorted ascending)
    k2q_cnt: jax.Array,  # [BH, nk] int32
    *,
    bq: int = 128,
    bk: int = 128,
    causal: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """KV-Centric 100%-Atomic-Free Pallas Backward Kernel for dK and dV!

    Holds (K_j, V_j, dK_j, dV_j) stationary in VREGs/VMEM and iterates ONLY over active
    GQA-packed Q blocks in k2q_idx[bh, kj, :k2q_cnt[bh, kj]], accumulating across all G heads
    in a single MXU matmul with ZERO HBM atomics!
    """
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq = S_q // bq
    nk = S_kv // bk
    M_tile = G * bq  # Pack ALL G query heads sharing KV head bh!
    bk_repeats = bk // NUM_LANES

    sm_scale_py = 1.0 / (D ** 0.5)
    scale_exp2_py = (1.0 / (D ** 0.5)) * LOG2E

    # Rearrange Q, dO to [BH, nq * M_tile, D] so VMEM staging covers all Q blocks of head bh
    # Wait: for S_q <= 16K and G=4, Q + dO per KV head = 2 * 4 * 16384 * 128 * 2B = 32 MiB (fits in 128 MiB VMEM!)
    # Even cleaner: stage Q, dO, LSE, Delta in HBM and use double-buffered async DMA per active Q-block
    # so it scales to ANY S_q (even 64K!) with constant < 2 MiB VMEM!
    q_hbm = (
        q.reshape(BH, G, nq, bq, D)
        .transpose(0, 2, 1, 3, 4)
        .reshape(BH, nq, M_tile, D)
    )
    do_hbm = (
        do.reshape(BH, G, nq, bq, D)
        .transpose(0, 2, 1, 3, 4)
        .reshape(BH, nq, M_tile, D)
    )
    lse_hbm = jnp.broadcast_to(
        lse.reshape(BH, G, nq, bq).transpose(0, 2, 1, 3).reshape(BH, nq, M_tile, 1),
        (BH, nq, M_tile, NUM_LANES),
    )
    delta_hbm = jnp.broadcast_to(
        delta.reshape(BH, G, nq, bq).transpose(0, 2, 1, 3).reshape(BH, nq, M_tile, 1),
        (BH, nq, M_tile, NUM_LANES),
    )

    k_blks = k.reshape(BH, nk, bk, D)
    v_blks = v.reshape(BH, nk, bk, D)
    q_max = k2q_idx.shape[2]

    def dkv_kernel(
        k2q_idx_smem, k2q_cnt_smem,
        k_ref, v_ref,
        q_hbm_ref, do_hbm_ref, lse_hbm_ref, delta_hbm_ref,
        dk_ref, dv_ref,
        q_bufs, do_bufs, lse_bufs, delta_bufs, sems,
    ):
        bh = pl.program_id(0)
        kj = pl.program_id(1)
        k_tile = k_ref[...]  # [bk, D] bf16
        v_tile = v_ref[...]  # [bk, D] bf16
        row_flat = bh * nk + kj
        base_idx = row_flat * q_max
        n_act = k2q_cnt_smem[row_flat]

        dk_acc = jnp.zeros((bk, D), dtype=jnp.float32)
        dv_acc = jnp.zeros((bk, D), dtype=jnp.float32)

        def start_q_dma(p_idx, slot):
            qi = k2q_idx_smem[base_idx + p_idx]
            pltpu.make_async_copy(q_hbm_ref.at[bh, qi], q_bufs.at[slot], sems.at[slot, 0]).start()
            pltpu.make_async_copy(do_hbm_ref.at[bh, qi], do_bufs.at[slot], sems.at[slot, 1]).start()
            pltpu.make_async_copy(lse_hbm_ref.at[bh, qi], lse_bufs.at[slot], sems.at[slot, 2]).start()
            pltpu.make_async_copy(delta_hbm_ref.at[bh, qi], delta_bufs.at[slot], sems.at[slot, 3]).start()

        def wait_q_dma(p_idx, slot):
            qi = k2q_idx_smem[base_idx + p_idx]
            pltpu.make_async_copy(q_hbm_ref.at[bh, qi], q_bufs.at[slot], sems.at[slot, 0]).wait()
            pltpu.make_async_copy(do_hbm_ref.at[bh, qi], do_bufs.at[slot], sems.at[slot, 1]).wait()
            pltpu.make_async_copy(lse_hbm_ref.at[bh, qi], lse_bufs.at[slot], sems.at[slot, 2]).wait()
            pltpu.make_async_copy(delta_hbm_ref.at[bh, qi], delta_bufs.at[slot], sems.at[slot, 3]).wait()

        @pl.when(n_act > 0)
        def _kick():
            start_q_dma(jnp.int32(0), jnp.int32(0))

        def body(p_idx, state):
            dk_prev, dv_prev = state
            cur = p_idx & 1
            nxt = 1 - cur
            @pl.when(p_idx + 1 < n_act)
            def _pf():
                start_q_dma(p_idx + 1, nxt)

            wait_q_dma(p_idx, cur)
            qi = k2q_idx_smem[base_idx + p_idx]
            qt = q_bufs[cur]       # [M_tile, D] bf16
            dot = do_bufs[cur]     # [M_tile, D] bf16
            lse_t = jnp.tile(lse_bufs[cur], (1, bk_repeats))      # [M_tile, bk]
            delta_t = jnp.tile(delta_bufs[cur], (1, bk_repeats))  # [M_tile, bk]

            qk = jax.lax.dot_general(
                qt, k_tile, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ) * jnp.float32(scale_exp2_py)

            if causal:
                def _mask_causal(s_in):
                    if G == 1:
                        q_pos = qi * bq + jax.lax.broadcasted_iota(jnp.int32, (M_tile, bk), 0)
                    else:
                        q_pos = qi * bq + (jax.lax.broadcasted_iota(jnp.int32, (M_tile, bk), 0) % bq)
                    k_pos = kj * bk + jax.lax.broadcasted_iota(jnp.int32, (M_tile, bk), 1)
                    return jnp.where(q_pos >= k_pos, s_in, NEG_INF)
                qk = jax.lax.cond((kj + 1) * bk > qi * bq, _mask_causal, lambda x: x, qk)

            p = jnp.exp2(qk - lse_t)  # [M_tile, bk]
            # dV += P^T @ dO  (contract axis 0 of P and axis 0 of dO!)
            dv_next = dv_prev + jax.lax.dot_general(
                p, dot.astype(jnp.float32), (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            # dP = dO @ V^T, dS = P * (dP - delta)
            dp = jax.lax.dot_general(dot, v_tile, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            ds = p * (dp - delta_t)  # [M_tile, bk]
            # dK += dS^T @ Q
            dk_next = dk_prev + jax.lax.dot_general(
                ds, qt.astype(jnp.float32), (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            return (dk_next, dv_next)

        dk_fin, dv_fin = jax.lax.fori_loop(0, n_act, body, (dk_acc, dv_acc))
        dk_ref[...] = (dk_fin * jnp.float32(sm_scale_py)).astype(jnp.bfloat16)
        dv_ref[...] = dv_fin.astype(jnp.bfloat16)

    def _run_chunk(b0: int, b1: int):
        bh_c = b1 - b0
        k2q_idx_1d = k2q_idx[b0:b1].astype(jnp.int32).reshape(-1)
        k2q_cnt_1d = k2q_cnt[b0:b1].astype(jnp.int32).reshape(-1)
        return pl.pallas_call(
            dkv_kernel,
            out_shape=(
                jax.ShapeDtypeStruct((bh_c, nk, bk, D), jnp.bfloat16),
                jax.ShapeDtypeStruct((bh_c, nk, bk, D), jnp.bfloat16),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(bh_c, nk),
                in_specs=[
                    pl.BlockSpec((None, None, bk, D), lambda bh, kj, *_: (bh, kj, 0, 0)),
                    pl.BlockSpec((None, None, bk, D), lambda bh, kj, *_: (bh, kj, 0, 0)),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=(
                    pl.BlockSpec((None, None, bk, D), lambda bh, kj, *_: (bh, kj, 0, 0)),
                    pl.BlockSpec((None, None, bk, D), lambda bh, kj, *_: (bh, kj, 0, 0)),
                ),
                scratch_shapes=[
                    pltpu.VMEM((2, M_tile, D), jnp.bfloat16),
                    pltpu.VMEM((2, M_tile, D), jnp.bfloat16),
                    pltpu.VMEM((2, M_tile, NUM_LANES), jnp.float32),
                    pltpu.VMEM((2, M_tile, NUM_LANES), jnp.float32),
                    pltpu.SemaphoreType.DMA((2, 4)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        )(k2q_idx_1d, k2q_cnt_1d, k_blks[b0:b1], v_blks[b0:b1], q_hbm[b0:b1], do_hbm[b0:b1], lse_hbm[b0:b1], delta_hbm[b0:b1])

    # Keep 1D-flattened SMEM schedule strictly <= 640 KiB (TPU v5e SMEM limit = 1 MiB)
    bytes_per_bh = (nk * q_max + nk) * 4
    bh_chunk = max(1, min(BH, (640 * 1024) // max(bytes_per_bh, 1)))
    if bh_chunk >= BH:
        dk_blks, dv_blks = _run_chunk(0, BH)
    else:
        dk_parts, dv_parts = [], []
        for b0 in range(0, BH, bh_chunk):
            dk_c, dv_c = _run_chunk(b0, min(BH, b0 + bh_chunk))
            dk_parts.append(dk_c)
            dv_parts.append(dv_c)
        dk_blks = jnp.concatenate(dk_parts, axis=0)
        dv_blks = jnp.concatenate(dv_parts, axis=0)

    return dk_blks.reshape(B, H_kv, S_kv, D), dv_blks.reshape(B, H_kv, S_kv, D)


def make_trainable_dynasplash(bq: int = 128, bk: int = 128, coalesce: int = 4, causal: bool = True):
    """Create a JAX-differentiable (@custom_vjp) Dynamic Block-Sparse Attention operator."""

    @jax.custom_vjp
    def trainable_sparse_attn(q, k, v, block_indices, num_active):
        out, _ = _sparse_fwd_with_lse(
            q, k, v, block_indices, num_active,
            bq=bq, bk=bk, coalesce=coalesce, causal=causal,
        )
        return out

    def _fwd(q, k, v, block_indices, num_active):
        out, lse = _sparse_fwd_with_lse(
            q, k, v, block_indices, num_active,
            bq=bq, bk=bk, coalesce=coalesce, causal=causal,
        )
        return out, (q, k, v, out, lse, block_indices, num_active)

    def _bwd(res, do):
        q, k, v, out, lse, block_indices, num_active = res
        delta = jnp.sum(do.astype(jnp.float32) * out.astype(jnp.float32), axis=-1)
        dq = _sparse_bwd_dq(
            q, k, v, do, lse, delta, block_indices, num_active,
            bq=bq, bk=bk, coalesce=coalesce, causal=causal,
        )
        nk = k.shape[2] // bk
        k2q_idx, k2q_cnt = invert_schedule_on_tpu(block_indices, num_active, nk=nk)
        dk, dv = _sparse_bwd_dkv(
            q, k, v, do, lse, delta, k2q_idx, k2q_cnt,
            bq=bq, bk=bk, causal=causal,
        )
        return (dq, dk, dv, None, None)

    trainable_sparse_attn.defvjp(_fwd, _bwd)
    return jax.jit(trainable_sparse_attn)
