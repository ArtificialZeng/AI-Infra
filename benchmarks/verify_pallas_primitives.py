"""Verify Pallas TPU 0.11.2 primitives: indirect async_copy, BF16xINT8 PV, VMEM-resident gather, and Splash specs."""
import time
import inspect
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

def bench(fn, *args, warmup=3, iters=15):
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

print("=== 1. Verify BF16xINT8 PV vs BF16xBF16 PV in Pallas VMEM (512x512 @ 512x128) ===", flush=True)
BQ, BK, D, NREP = 512, 512, 128, 256
for name, dt_p, dt_v in [("BF16xBF16_PV", jnp.bfloat16, jnp.bfloat16), ("BF16xINT8_PV", jnp.bfloat16, jnp.int8)]:
    def make_pv(dt_p=dt_p, dt_v=dt_v):
        def kernel(p_ref, v_ref, o_ref):
            p = p_ref[...]
            v = v_ref[...]
            acc = jnp.zeros((BQ, D), dtype=jnp.float32)
            def body(_, a):
                return a + jax.lax.dot_general(
                    p, v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            acc = jax.lax.fori_loop(0, NREP, body, acc)
            o_ref[...] = acc
        p = jnp.ones((BQ, BK), dtype=dt_p)
        v = jnp.ones((BK, D), dtype=dt_v)
        fn = jax.jit(lambda p, v: pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((BQ, D), jnp.float32),
            in_specs=[pl.BlockSpec((BQ, BK), lambda: (0, 0)), pl.BlockSpec((BK, D), lambda: (0, 0))],
            out_specs=pl.BlockSpec((BQ, D), lambda: (0, 0)),
            grid=(),
        )(p, v))
        dt_s, _ = bench(fn, p, v)
        tops = (2 * BQ * BK * D * NREP) / dt_s / 1e12
        print(f"  {name:16s}: {dt_s*1e6/NREP:5.2f} us/tile ({tops:5.1f} TOPS)", flush=True)
    make_pv()

print("\n=== 2. Verify Indirect Async DMA Gather into Contiguous Super-Tile (PrefetchScalarGridSpec) ===", flush=True)
# Test gathering C=4 scattered 128x128 blocks from HBM into a [512, 128] VMEM buffer via async_copy!
H, S, D = 8, 16384, 128
BK_UNIT = 128
C = 4  # super-tile of 4 * 128 = 512 tokens
K_SEL = 16  # 16 blocks = 4 super-tiles
NQ = 32

def test_indirect_async_gather():
    def kernel(idx_smem_ref, k_hbm_ref, out_ref, k_buf_ref, sem_ref):
        h = pl.program_id(0)
        q = pl.program_id(1)
        acc = jnp.zeros((C * BK_UNIT, D), dtype=jnp.float32)

        def body(st, acc):
            # Issue C parallel async DMAs into k_buf_ref slots!
            copies = []
            for c in range(C):
                blk_id = idx_smem_ref[h, q, st * C + c]
                cp = pltpu.make_async_copy(
                    k_hbm_ref.at[h, pl.ds(blk_id * BK_UNIT, BK_UNIT), :],
                    k_buf_ref.at[pl.ds(c * BK_UNIT, BK_UNIT), :],
                    sem_ref.at[c],
                )
                cp.start()
                copies.append(cp)
            for cp in copies:
                cp.wait()
            return acc + k_buf_ref[...].astype(jnp.float32)

        acc = jax.lax.fori_loop(0, K_SEL // C, body, acc)
        out_ref[...] = acc[:128, :]

    k_hbm = jax.random.normal(jax.random.PRNGKey(0), (H, S, D), dtype=jnp.bfloat16)
    idx = jax.random.randint(jax.random.PRNGKey(1), (H, NQ, K_SEL), 0, S // BK_UNIT, dtype=jnp.int32)

    fn = jax.jit(
        lambda idx, k_hbm: pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((H, NQ, 128, D), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(H, NQ),
                in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
                out_specs=pl.BlockSpec((None, None, 128, D), lambda h, q, _: (h, q, 0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((C * BK_UNIT, D), jnp.bfloat16),
                    pltpu.SemaphoreType.DMA((C,)),
                ],
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            ),
        )(idx, k_hbm)
    )
    dt_s, out = bench(fn, idx, k_hbm, iters=10)
    # Verify exact numerical correctness against JAX gather!
    ref = jnp.take(k_hbm.reshape(H, S // BK_UNIT, BK_UNIT, D), idx[:, :, :K_SEL], axis=1)
    # idx[:, :, st*C + 0] contributes to rows [:128]
    ref_0 = jnp.sum(
        jnp.take_along_axis(
            k_hbm.reshape(H, S // BK_UNIT, BK_UNIT, D)[:, :, None, :, :],
            idx[:, :, 0::C, None, None],
            axis=1,
        ).astype(jnp.float32),
        axis=2,
    )
    # Direct simple ref for h=0, q=0
    k_blk = k_hbm.reshape(H, S // BK_UNIT, BK_UNIT, D)
    ref00 = sum(k_blk[0, idx[0, 0, st * C]].astype(jnp.float32) for st in range(K_SEL // C))
    err = float(jnp.max(jnp.abs(out[0, 0] - ref00)))
    bytes_moved = H * NQ * K_SEL * BK_UNIT * D * 2
    print(f"  Indirect Async Super-Tile Gather: {dt_s*1e3:.3f} ms, eff BW = {bytes_moved/dt_s/1e9:.1f} GB/s, max_err = {err:.2e}", flush=True)

try:
    test_indirect_async_gather()
except Exception as e:
    print(f"  Indirect Async Gather FAILED: {e}", flush=True)

print("\n=== 3. Verify VMEM-Resident Full-Head KV Staging (S=32768, INT8 K&V = 8 MiB!) ===", flush=True)
def test_vmem_resident_kv():
    H_t, S_t, D_t = 8, 32768, 128
    NB = S_t // 128
    def kernel(idx_smem_ref, k_vmem_ref, out_ref):
        h = pl.program_id(0)
        acc = jnp.zeros((128, D_t), dtype=jnp.int32)
        def body(j, a):
            blk = idx_smem_ref[h, j]
            return a + k_vmem_ref[pl.ds(blk * 128, 128), :].astype(jnp.int32)
        acc = jax.lax.fori_loop(0, 16, body, acc)
        out_ref[...] = acc.astype(jnp.float32)

    k_int8 = jax.random.randint(jax.random.PRNGKey(0), (H_t, S_t, D_t), -127, 127, dtype=jnp.int8)
    idx = jax.random.randint(jax.random.PRNGKey(1), (H_t, 16), 0, NB, dtype=jnp.int32)
    fn = jax.jit(
        lambda idx, k_int8: pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((H_t, 128, D_t), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(H_t,),
                in_specs=[pl.BlockSpec((None, S_t, D_t), lambda h, _: (h, 0, 0))],
                out_specs=pl.BlockSpec((None, 128, D_t), lambda h, _: (h, 0, 0)),
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel",),
                vmem_limit_bytes=96 * 1024 * 1024,
            ),
        )(idx, k_int8)
    )
    dt_s, out = bench(fn, idx, k_int8, iters=15)
    k_blk = k_int8.reshape(H_t, NB, 128, D_t)
    ref0 = sum(k_blk[0, idx[0, j]].astype(jnp.float32) for j in range(16))
    err = float(jnp.max(jnp.abs(out[0] - ref0)))
    print(f"  VMEM-Resident 32K INT8 K Gather (8 heads): {dt_s*1e3:.3f} ms, HBM BW = {k_int8.nbytes/dt_s/1e9:.1f} GB/s, max_err = {err:.2e}", flush=True)

try:
    test_vmem_resident_kv()
except Exception as e:
    print(f"  VMEM-Resident 32K FAILED: {e}", flush=True)
