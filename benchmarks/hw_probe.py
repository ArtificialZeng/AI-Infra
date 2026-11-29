"""TPU v5e-1 Empirical Hardware Roofline & Baseline Probe."""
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

def bench(fn, *args, warmup=3, iters=10):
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

print("=== 0. TPU Info ===", flush=True)
info = pltpu.get_tpu_info()
print(info, flush=True)

print("\n=== 1. Empirical HBM Bandwidth ===", flush=True)
x = jnp.ones((1024, 1024, 64), dtype=jnp.bfloat16)  # 128 MiB
copy_fn = jax.jit(lambda a: a + jnp.bfloat16(1.0))
dt, _ = bench(copy_fn, x, iters=20)
bw = (2 * x.nbytes) / dt / 1e9
print(f"HBM stream copy (256 MiB): {dt*1e3:.3f} ms -> {bw:.1f} GB/s (spec: 820 GB/s)", flush=True)

print("\n=== 2. Empirical MXU Compute Peak (BF16, INT8, INT4) ===", flush=True)
M = N = K = 4096
for name, dt_in, dt_acc in [
    ("BF16->FP32", jnp.bfloat16, jnp.float32),
    ("INT8->INT32", jnp.int8, jnp.int32),
    ("INT4->INT32", jnp.int4, jnp.int32),
    ("W4A8 (INT8xINT4->INT32)", (jnp.int8, jnp.int4), jnp.int32),
    ("W8A16 (BF16xINT8->FP32)", (jnp.bfloat16, jnp.int8), jnp.float32),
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
        dt, _ = bench(mm, a, b, iters=15)
        tops = (2 * M * N * K) / dt / 1e12
        print(f"{name:26s}: {dt*1e3:.3f} ms -> {tops:.1f} TOPS/TFLOPS", flush=True)
    except Exception as e:
        print(f"{name:26s}: FAILED ({e})", flush=True)

print("\n=== 3. Pallas INT8 & INT4 MXU Matmul Feasibility Test ===", flush=True)
def pallas_mm_test(dtype, acc_dtype):
    BM, BN, BK = 512, 512, 512
    def kernel(x_ref, y_ref, o_ref):
        acc = jnp.zeros((BM, BN), dtype=acc_dtype)
        def body(k, acc):
            xv = x_ref[:, k*BK:(k+1)*BK]
            yv = y_ref[k*BK:(k+1)*BK, :]
            return acc + jax.lax.dot_general(
                xv, yv, (((1,), (0,)), ((), ())), preferred_element_type=acc_dtype
            )
        acc = jax.lax.fori_loop(0, K // BK, body, acc)
        o_ref[...] = acc

    a = jnp.ones((M, K), dtype=dtype)
    b = jnp.ones((K, N), dtype=dtype)
    fn = jax.jit(
        lambda a, b: pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((M, N), acc_dtype),
            in_specs=[
                pl.BlockSpec((BM, K), lambda i, j: (i, 0)),
                pl.BlockSpec((K, BN), lambda i, j: (0, j)),
            ],
            out_specs=pl.BlockSpec((BM, BN), lambda i, j: (i, j)),
            grid=(M // BM, N // BN),
        )(a, b)
    )
    dt, _ = bench(fn, a, b, iters=10)
    tops = (2 * M * N * K) / dt / 1e12
    print(f"Pallas {str(dtype):10s}->{str(acc_dtype):10s}: {dt*1e3:.3f} ms -> {tops:.1f} TOPS", flush=True)

for dt_i, dt_a in [(jnp.bfloat16, jnp.float32), (jnp.int8, jnp.int32), (jnp.int4, jnp.int32)]:
    try:
        pallas_mm_test(dt_i, dt_a)
    except Exception as e:
        print(f"Pallas {dt_i}->{dt_a}: FAILED ({e})", flush=True)

print("\n=== 4. Official Pallas FlashAttention & SplashAttention Baselines ===", flush=True)
B, H, D = 1, 32, 128
key = jax.random.PRNGKey(0)
for S in [4096, 8192, 16384]:
    q = jax.random.normal(key, (B, H, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(key, (B, H, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(key, (B, H, S, D), dtype=jnp.bfloat16)

    fa = jax.jit(lambda q, k, v: flash_attention.flash_attention(q, k, v, causal=True))
    dt_fa, _ = bench(fa, q, k, v, iters=10)
    flops_causal = 2 * B * H * S * S * D
    tflops_fa = flops_causal / dt_fa / 1e12

    mask = splash_attention_mask.CausalMask(shape=(S, S))
    multi_mask = splash_attention_mask.MultiHeadMask([mask for _ in range(H)])
    splash_fn = jax.jit(
        jax.vmap(
            splash_attention_kernel.make_splash_mha(
                multi_mask, head_shards=1, q_seq_shards=1
            )
        )
    )
    dt_sp, _ = bench(splash_fn, q, k, v, iters=10)
    tflops_sp = flops_causal / dt_sp / 1e12
    print(
        f"S={S:5d} | FlashAttn(causal): {dt_fa*1e3:7.2f} ms ({tflops_fa:5.1f} TFLOPS, {tflops_fa/197*100:4.1f}% MFU) "
        f"| SplashAttn(causal): {dt_sp*1e3:7.2f} ms ({tflops_sp:5.1f} TFLOPS, {tflops_sp/197*100:4.1f}% MFU)",
        flush=True,
    )
