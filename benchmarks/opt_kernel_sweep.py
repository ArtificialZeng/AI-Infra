"""Test SMEM-scalar INT8xINT8 QK^T + BF16/INT8 PV vs BF16 vs Google SplashAttention at S=16384."""
import time
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
)

def bench(fn, *args, warmup=3, iters=12):
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.block_until_ready(out)
    return (time.perf_counter() - t0) / iters, out

NUM_LANES = 128
NEG_INF = -1e30
LOG2E = 1.4426950408889634

def make_smem_dense_kernel(
    mode: str,       # "bf16", "int8_qk_bf16_v", "int8_qk_int8_v", "int8_blk_qk_bf16_v", "int8_blk_qk_int8_v"
    bq: int = 512,
    bk: int = 512,
    use_gqa_pack: bool = False,
):
    @functools.partial(jax.jit)
    def run(sk_smem, sq_smem, q, sq_row, k, v, sv, vmean):
        # q: [BH, nq, bq, D], k: [BH, S, D], v: [BH, S, D]
        BH, nq, _, D = q.shape
        S = k.shape[1]
        bk_repeats = bk // NUM_LANES
        per_block_sq = "blk" in mode
        use_int8_qk = mode != "bf16"
        use_int8_v = "int8_v" in mode

        def kernel(sk_smem_ref, sq_smem_ref, q_ref, sq_row_ref, k_ref, v_ref, sv_ref, vmean_ref, o_ref):
            bh = pl.program_id(0)
            qi = pl.program_id(1)
            q_tile = q_ref[...]
            if use_int8_qk and not per_block_sq:
                sq_tiled = jnp.tile(sq_row_ref[...], (1, bk_repeats))
            if use_int8_qk and per_block_sq:
                sq_s = sq_smem_ref[bh, qi]

            m_acc = jnp.full((bq, NUM_LANES), NEG_INF, dtype=jnp.float32)
            l_acc = jnp.zeros((bq, NUM_LANES), dtype=jnp.float32)
            o_acc = jnp.zeros((bq, D), dtype=jnp.float32)

            num_full = (qi * bq) // bk
            diag_cnt = bq // bk

            def step(j, apply_causal: bool, state):
                m_prev, l_prev, o_prev = state
                off = j * bk
                sl = pl.ds(off, bk)
                k_sub = k_ref[sl, :]
                if not use_int8_qk:
                    qk = jax.lax.dot_general(
                        q_tile, k_sub, (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    qk_i32 = jax.lax.dot_general(
                        q_tile, k_sub, (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.int32,
                    )
                    sk_s = sk_smem_ref[bh, j]
                    if per_block_sq:
                        qk = qk_i32.astype(jnp.float32) * (sq_s * sk_s)
                    else:
                        qk = qk_i32.astype(jnp.float32) * (sq_tiled * sk_s)

                if apply_causal:
                    q_pos = qi * bq + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
                    k_pos = off + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
                    qk = jnp.where(q_pos >= k_pos, qk, NEG_INF)

                m_curr = jnp.max(qk, axis=-1)[:, None]
                m_next = jnp.maximum(m_prev, m_curr)
                m_next_tile = jnp.tile(m_next, (1, bk_repeats))
                p = jnp.exp2(qk - m_next_tile)
                alpha = jnp.exp2(m_prev - m_next)
                l_curr = jax.lax.broadcast_in_dim(jnp.sum(p, axis=-1), l_prev.shape, (0,))
                l_next = l_curr + alpha * l_prev

                v_sub = v_ref[sl, :]
                if use_int8_v:
                    # Wait: test fp32 x int8 vs bf16 x int8! Mosaic requires bf16 for bf16xint8.
                    pv = jax.lax.dot_general(
                        p.astype(jnp.bfloat16), v_sub,
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                else:
                    pv = jax.lax.dot_general(
                        p, v_sub.astype(jnp.float32),
                        (((1,), (0,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    )
                o_prev = o_prev * alpha + pv
                return (m_next, l_next, o_prev)

            state = jax.lax.fori_loop(0, num_full, lambda j, st: step(j, False, st), (m_acc, l_acc, o_acc))
            for d_i in range(diag_cnt):
                state = step(num_full + d_i, True, state)

            _, l_fin, o_fin = state
            out = o_fin * (1.0 / jnp.maximum(l_fin, 1e-12))
            if use_int8_v:
                out = out * sv_ref[0, :][None, :] + vmean_ref[0, :][None, :]
            o_ref[...] = out.astype(jnp.bfloat16)

        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((BH, nq, bq, D), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=2,
                grid=(BH, nq),
                in_specs=[
                    pl.BlockSpec((None, None, bq, D), lambda bh, qi, *_: (bh, qi, 0, 0)),
                    pl.BlockSpec((None, None, bq, NUM_LANES), lambda bh, qi, *_: (bh, qi, 0, 0)),
                    pl.BlockSpec((None, S, D), lambda bh, qi, *_: (bh, 0, 0)),
                    pl.BlockSpec((None, S, D), lambda bh, qi, *_: (bh, 0, 0)),
                    pl.BlockSpec((None, 8, D), lambda bh, qi, *_: (bh, 0, 0)),
                    pl.BlockSpec((None, 8, D), lambda bh, qi, *_: (bh, 0, 0)),
                ],
                out_specs=pl.BlockSpec((None, None, bq, D), lambda bh, qi, *_: (bh, qi, 0, 0)),
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel"),
                vmem_limit_bytes=96 * 1024 * 1024,
            ),
        )(sk_smem, sq_smem, q, sq_row, k, v, sv, vmean)

    return run

H, S, D = 32, 16384, 128
key = jax.random.PRNGKey(0)
q_bf16 = jax.random.normal(key, (H, S, D), dtype=jnp.bfloat16) * (1.0 / (D ** 0.5) * LOG2E)
k_bf16 = jax.random.normal(key, (H, S, D), dtype=jnp.bfloat16)
v_bf16 = jax.random.normal(key, (H, S, D), dtype=jnp.bfloat16)
q_i8 = jax.random.randint(key, (H, S, D), -127, 127, dtype=jnp.int8)
k_i8 = jax.random.randint(key, (H, S, D), -127, 127, dtype=jnp.int8)
v_i8 = jax.random.randint(key, (H, S, D), -127, 127, dtype=jnp.int8)
flops = 2 * H * S * S * D

mask = splash_attention_mask.CausalMask(shape=(S, S))
multi_mask = splash_attention_mask.MultiHeadMask([mask for _ in range(H)])
bs_sp = splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256)
sp_fn = jax.jit(splash_attention_kernel.make_splash_mha(multi_mask, block_sizes=bs_sp, head_shards=1, q_seq_shards=1))
dt_sp, _ = bench(sp_fn, q_bf16, k_bf16, v_bf16)
print(f"Google Splash(1024x512x256) S=16384: {dt_sp*1e3:6.2f} ms ({flops/dt_sp/1e12:5.1f} TFLOPS)", flush=True)

for bq, bk in [(512, 512), (512, 1024)]:
    nq, nk = S // bq, S // bk
    sk_smem = jnp.ones((H, nk), dtype=jnp.float32) * 0.01
    sq_smem = jnp.ones((H, nq), dtype=jnp.float32) * 0.01
    sq_row = jnp.ones((H, nq, bq, 128), dtype=jnp.float32) * 0.01
    sv = jnp.ones((H, 8, D), dtype=jnp.float32) * 0.01
    vm = jnp.zeros((H, 8, D), dtype=jnp.float32)
    for mode in ["bf16", "int8_qk_bf16_v", "int8_blk_qk_bf16_v", "int8_blk_qk_int8_v"]:
        fn = make_smem_dense_kernel(mode, bq=bq, bk=bk)
        q_in = (q_bf16 if mode == "bf16" else q_i8).reshape(H, nq, bq, D)
        k_in = k_bf16 if mode == "bf16" else k_i8
        v_in = v_i8 if "int8_v" in mode else v_bf16
        try:
            dt, _ = bench(fn, sk_smem, sq_smem, q_in, sq_row, k_in, v_in, sv, vm)
            print(
                f"  bq={bq:4d} bk={bk:4d} | {mode:20s}: "
                f"{dt*1e3:6.2f} ms ({flops/dt/1e12:5.1f} TFLOPS, {dt_sp/dt:.2f}x vs Splash)",
                flush=True,
            )
        except Exception as e:
            print(f"  bq={bq:4d} bk={bk:4d} | {mode:20s}: FAILED ({str(e)[:150]})", flush=True)
