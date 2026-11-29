"""Deep Pallas TPU v5e-1 Microbenchmark: BF16 / INT8 / INT4 MXU + Tuned Flash/Splash Baselines."""
import time
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu import flash_attention
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
)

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
    dt = (time.perf_counter() - t0) / iters
    return dt, out

print("=== 0.5. HBM Peak Bandwidth (BF16/INT8/FP32 pure copy) ===", flush=True)
for dt_name, dt in [("FP32", jnp.float32), ("BF16", jnp.bfloat16), ("INT8", jnp.int8)]:
    arr = jnp.ones((4096, 4096, 16), dtype=dt)
    cp = jax.jit(lambda a: jnp.copy(a))
    dt_cp, _ = bench(cp, arr, iters=15)
    print(f"HBM copy {dt_name:4s} ({arr.nbytes/1e6:5.0f} MB): {dt_cp*1e3:6.2f} ms -> {2*arr.nbytes/dt_cp/1e9:6.1f} GB/s", flush=True)

print("\n=== 1. XLA Large GEMM Peak (8192x8192x8192) ===", flush=True)
M = N = K = 8192
for name, dt_in, dt_acc in [
    ("BF16->FP32", jnp.bfloat16, jnp.float32),
    ("INT8->INT32", jnp.int8, jnp.int32),
    ("INT4->INT32", jnp.int4, jnp.int32),
    ("INT8xINT4->INT32", (jnp.int8, jnp.int4), jnp.int32),
]:
    try:
        if isinstance(dt_in, tuple):
            a = jnp.ones((M, K), dtype=dt_in[0])
            b = jnp.ones((K, N), dtype=dt_in[1])
        else:
            a = jnp.ones((M, K), dtype=dt_in)
            b = jnp.ones((K, N), dtype=dt_in)
        mm = jax.jit(
            lambda x, y: jax.lax.dot_general(
                x, y, (((1,), (0,)), ((), ())), preferred_element_type=dt_acc
            )
        )
        dt, _ = bench(mm, a, b, iters=10)
        tops = (2 * M * N * K) / dt / 1e12
        print(f"XLA 8192^3 {name:18s}: {dt*1e3:6.2f} ms -> {tops:6.1f} TOPS", flush=True)
    except Exception as e:
        print(f"XLA 8192^3 {name:18s}: FAILED ({e})", flush=True)

print("\n=== 2. Pallas Pipelined GEMM Peak (4096^3, BM=BN=BK=512) ===", flush=True)
M = N = K = 4096
BM = BN = BK = 512

def test_pallas_gemm(name, dt_a, dt_b, dt_acc):
    def kernel(x_ref, y_ref, o_ref, acc_ref):
        k_idx = pl.program_id(2)
        @pl.when(k_idx == 0)
        def _init():
            acc_ref[...] = jnp.zeros((BM, BN), dtype=dt_acc)
        acc_ref[...] += jax.lax.dot_general(
            x_ref[...],
            y_ref[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=dt_acc,
        )
        @pl.when(k_idx == (K // BK) - 1)
        def _store():
            o_ref[...] = acc_ref[...]

    a = jnp.ones((M, K), dtype=dt_a)
    b = jnp.ones((K, N), dtype=dt_b)
    fn = jax.jit(
        lambda x, y: pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((M, N), dt_acc),
            in_specs=[
                pl.BlockSpec((BM, BK), lambda i, j, k: (i, k)),
                pl.BlockSpec((BK, BN), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((BM, BN), lambda i, j, k: (i, j)),
            scratch_shapes=[pltpu.VMEM((BM, BN), dt_acc)],
            grid=(M // BM, N // BN, K // BK),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary")
            ),
        )(x, y)
    )
    dt, _ = bench(fn, a, b, iters=15)
    tops = (2 * M * N * K) / dt / 1e12
    print(f"Pallas 4096^3 {name:18s}: {dt*1e3:6.2f} ms -> {tops:6.1f} TOPS", flush=True)

for name, da, db, dacc in [
    ("BF16->FP32", jnp.bfloat16, jnp.bfloat16, jnp.float32),
    ("INT8->INT32", jnp.int8, jnp.int8, jnp.int32),
    ("INT4->INT32", jnp.int4, jnp.int4, jnp.int32),
    ("INT8xINT4->INT32", jnp.int8, jnp.int4, jnp.int32),
    ("BF16xINT8->FP32", jnp.bfloat16, jnp.int8, jnp.float32),
]:
    try:
        test_pallas_gemm(name, da, db, dacc)
    except Exception as e:
        print(f"Pallas 4096^3 {name:18s}: FAILED ({str(e)[:200]})", flush=True)

print("\n=== 3. Tuned SplashAttention & FlashAttention (Causal, H=32, D=128) ===", flush=True)
B, H, D = 1, 32, 128
key = jax.random.PRNGKey(0)
for S in [4096, 8192, 16384, 32768]:
    q = jax.random.normal(key, (B, H, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(key, (B, H, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(key, (B, H, S, D), dtype=jnp.bfloat16)
    flops_causal = 2 * B * H * S * S * D

    # Tuned FlashAttention
    bs_fa = flash_attention.BlockSizes(
        block_q=512, block_k_major=512, block_k=512, block_b=1
    )
    fa = jax.jit(
        lambda q, k, v: flash_attention.flash_attention(q, k, v, causal=True, block_sizes=bs_fa)
    )
    dt_fa, _ = bench(fa, q, k, v, iters=10)
    tflops_fa = flops_causal / dt_fa / 1e12

    # Tuned SplashAttention
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    multi_mask = splash_attention_mask.MultiHeadMask([mask for _ in range(H)])
    bs_sp = splash_attention_kernel.BlockSizes(
        block_q=512, block_kv=512, block_kv_compute=512
    )
    splash_fn = jax.jit(
        jax.vmap(
            splash_attention_kernel.make_splash_mha(
                multi_mask, block_sizes=bs_sp, head_shards=1, q_seq_shards=1
            )
        )
    )
    dt_sp, _ = bench(splash_fn, q, k, v, iters=10)
    tflops_sp = flops_causal / dt_sp / 1e12

    # Also test block_q=512, block_kv=1024 and block_q=1024, block_kv=512 for SplashAttention
    bs_sp2 = splash_attention_kernel.BlockSizes(
        block_q=1024, block_kv=512, block_kv_compute=256
    )
    splash_fn2 = jax.jit(
        jax.vmap(
            splash_attention_kernel.make_splash_mha(
                multi_mask, block_sizes=bs_sp2, head_shards=1, q_seq_shards=1
            )
        )
    )
    dt_sp2, _ = bench(splash_fn2, q, k, v, iters=10)
    tflops_sp2 = flops_causal / dt_sp2 / 1e12

    print(
        f"S={S:5d} | Flash(512): {dt_fa*1e3:7.2f} ms ({tflops_fa:5.1f} TF, {tflops_fa/197*100:4.1f}%) "
        f"| Splash(512): {dt_sp*1e3:7.2f} ms ({tflops_sp:5.1f} TF, {tflops_sp/197*100:4.1f}%) "
        f"| Splash(1024x512): {dt_sp2*1e3:7.2f} ms ({tflops_sp2:5.1f} TF, {tflops_sp2/197*100:4.1f}%)",
        flush=True,
    )
