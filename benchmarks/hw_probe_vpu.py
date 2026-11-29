"""Microbenchmark TPU v5e VPU vs MXU cycles, INT8/UINT8 casts, and SplashAttention CPU mask cost."""
import time
import inspect
import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
    splash_attention_mask_info as splash_mask_info,
)

def bench(fn, *args, warmup=3, iters=20):
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
        jax.block_until_ready(out)
    return (time.perf_counter() - t0) / iters

print("=== 1. Pallas Micro-Op Cycle Cost per [512, 512] Tile (D=128, 256 repeats in VMEM) ===", flush=True)
NREP = 256
BQ, BK, D = 512, 512, 128

def make_vmem_bench(op_name):
    def kernel(q_ref, k_ref, v_ref, o_ref):
        q = q_ref[...]
        k = k_ref[...]
        v = v_ref[...]
        acc = jnp.zeros((BQ, BK), dtype=jnp.float32)
        if op_name == "bf16_qk":
            def body(_, a):
                return a + jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            acc = jax.lax.fori_loop(0, NREP, body, acc)
        elif op_name == "int8_qk":
            qi = q.astype(jnp.int8)
            ki = k.astype(jnp.int8)
            acci = jnp.zeros((BQ, BK), dtype=jnp.int32)
            def body(_, a):
                return a + jax.lax.dot_general(qi, ki, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
            acc = jax.lax.fori_loop(0, NREP, body, acci).astype(jnp.float32)
        elif op_name == "int4_qk":
            qi = q.astype(jnp.int4)
            ki = k.astype(jnp.int4)
            acci = jnp.zeros((BQ, BK), dtype=jnp.int32)
            def body(_, a):
                return a + jax.lax.dot_general(qi, ki, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
            acc = jax.lax.fori_loop(0, NREP, body, acci).astype(jnp.float32)
        elif op_name == "int8_qk_dequant":
            qi = q.astype(jnp.int8)
            ki = k.astype(jnp.int8)
            sq = jnp.ones((BQ, 1), dtype=jnp.float32)
            sk = jnp.ones((1, BK), dtype=jnp.float32)
            def body(_, a):
                s = jax.lax.dot_general(qi, ki, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
                return a + s.astype(jnp.float32) * sq * sk
            acc = jax.lax.fori_loop(0, NREP, body, acc)
        elif op_name == "exp2_only":
            x = jnp.zeros((BQ, BK), dtype=jnp.float32)
            def body(_, a):
                return jnp.exp2(a * 0.001 + x)
            acc = jax.lax.fori_loop(0, NREP, body, acc)
        elif op_name == "exp_only":
            x = jnp.zeros((BQ, BK), dtype=jnp.float32)
            def body(_, a):
                return jnp.exp(a * 0.001 + x)
            acc = jax.lax.fori_loop(0, NREP, body, acc)
        elif op_name == "softmax_bf16":
            s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            def body(_, a):
                m = jnp.max(s + a * 1e-6, axis=1, keepdims=True)
                p = jnp.exp2(s - m)
                return p.astype(jnp.bfloat16).astype(jnp.float32)
            acc = jax.lax.fori_loop(0, NREP, body, acc)
        elif op_name == "softmax_to_int8":
            s = jax.lax.dot_general(q, k, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
            def body(_, a):
                m = jnp.max(s + a * 1e-6, axis=1, keepdims=True)
                p = jnp.exp2(s - (m - 6.988685))
                return p.astype(jnp.int8).astype(jnp.float32)
            acc = jax.lax.fori_loop(0, NREP, body, acc)
        elif op_name == "bf16_pv":
            p = jnp.ones((BQ, BK), dtype=jnp.bfloat16)
            acco = jnp.zeros((BQ, D), dtype=jnp.float32)
            def body(_, a):
                return a + jax.lax.dot_general(p, v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            acco = jax.lax.fori_loop(0, NREP, body, acco)
            o_ref[...] = acco[:, :128]
            return
        elif op_name == "int8_pv":
            pi = jnp.ones((BQ, BK), dtype=jnp.int8)
            vi = v.astype(jnp.int8)
            acco = jnp.zeros((BQ, D), dtype=jnp.int32)
            def body(_, a):
                return a + jax.lax.dot_general(pi, vi, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
            acco = jax.lax.fori_loop(0, NREP, body, acco)
            o_ref[...] = acco.astype(jnp.float32)
            return
        elif op_name == "uint8_x_int8_pv":
            pi = jnp.ones((BQ, BK), dtype=jnp.uint8)
            vi = v.astype(jnp.int8)
            acco = jnp.zeros((BQ, D), dtype=jnp.int32)
            def body(_, a):
                return a + jax.lax.dot_general(pi, vi, (((1,), (0,)), ((), ())), preferred_element_type=jnp.int32)
            acco = jax.lax.fori_loop(0, NREP, body, acco)
            o_ref[...] = acco.astype(jnp.float32)
            return
        o_ref[...] = acc[:, :128]

    q = jnp.ones((BQ, D), dtype=jnp.bfloat16)
    k = jnp.ones((BK, D), dtype=jnp.bfloat16)
    v = jnp.ones((BK, D), dtype=jnp.bfloat16)
    fn = jax.jit(
        lambda q, k, v: pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((BQ, D), jnp.float32),
            in_specs=[pl.BlockSpec((BQ, D), lambda: (0, 0)), pl.BlockSpec((BK, D), lambda: (0, 0)), pl.BlockSpec((BK, D), lambda: (0, 0))],
            out_specs=pl.BlockSpec((BQ, D), lambda: (0, 0)),
            grid=(),
        )(q, k, v)
    )
    dt = bench(fn, q, k, v, iters=15)
    us_per_tile = dt * 1e6 / NREP
    tops = (2 * BQ * BK * D) / (dt / NREP) / 1e12
    print(f"  {op_name:20s}: {us_per_tile:7.2f} us/tile  (equiv {tops:6.1f} TOPS for 512x512x128)", flush=True)

for op in [
    "bf16_qk", "int8_qk", "int4_qk", "int8_qk_dequant",
    "bf16_pv", "int8_pv", "uint8_x_int8_pv",
    "exp2_only", "exp_only", "softmax_bf16", "softmax_to_int8",
]:
    try:
        make_vmem_bench(op)
    except Exception as e:
        print(f"  {op:20s}: FAILED ({str(e)[:180]})", flush=True)

print("\n=== 2. Official SplashAttention CPU process_mask Latency (Dynamic Block-Sparse Mask) ===", flush=True)
rng = np.random.default_rng(0)
for S in [4096, 8192, 16384]:
    nb = S // 128
    # Simulate a dynamic 20%-density causal block-sparse mask for H=8 KV heads
    block_mask = (rng.random((nb, nb)) < 0.2) & np.tril(np.ones((nb, nb), dtype=bool))
    # Expand to token mask for NumpyMask (what SplashAttention expects!)
    t0 = time.perf_counter()
    token_mask = np.repeat(np.repeat(block_mask, 128, axis=0), 128, axis=1)
    masks = [splash_attention_mask.NumpyMask(token_mask) for _ in range(8)]
    multi_mask = splash_attention_mask.MultiHeadMask(masks)
    mi, _ = splash_mask_info.process_mask(multi_mask, (128, 128))
    dt_cpu = (time.perf_counter() - t0) * 1e3
    print(f"  Splash process_mask (S={S:5d}, H=8, 128x128): {dt_cpu:8.1f} ms on CPU!", flush=True)

print("\n=== 3. Check SplashAttention Kernel Implementation Details ===", flush=True)
src = inspect.getsource(splash_attention_kernel._flash_attention_kernel)
print("\n".join(src.splitlines()[:80]), flush=True)
