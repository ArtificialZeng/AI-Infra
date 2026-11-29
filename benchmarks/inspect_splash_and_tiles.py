"""Inspect Google SplashAttention/FlashAttention kernels and test sub-tile VREG MXU throughput."""
import time
import inspect
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.experimental.pallas.ops.tpu import flash_attention
from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel

print("=== 1. SplashAttention module symbols ===", flush=True)
print([x for x in dir(splash_attention_kernel) if not x.startswith("__")], flush=True)

# Print key kernel function from splash_attention_kernel
for name in ["flash_attention_kernel", "_flash_attention_fwd", "splash_attention_kernel"]:
    if hasattr(splash_attention_kernel, name):
        print(f"\n--- Source of splash_attention_kernel.{name} (first 90 lines) ---", flush=True)
        src = inspect.getsource(getattr(splash_attention_kernel, name))
        print("\n".join(src.splitlines()[:90]), flush=True)
        break
else:
    # Find functions with 'kernel' in name
    for name in dir(splash_attention_kernel):
        if "kernel" in name.lower() or "flash" in name.lower():
            obj = getattr(splash_attention_kernel, name)
            if callable(obj):
                print(f"Found callable: {name}", flush=True)
    # Read file directly
    fpath = inspect.getfile(splash_attention_kernel)
    print(f"Splash kernel file: {fpath}", flush=True)
    with open(fpath) as f:
        lines = f.readlines()
    print(f"Total lines: {len(lines)}", flush=True)
    for i, line in enumerate(lines):
        if line.startswith("def "):
            print(f"  L{i+1}: {line.strip()}", flush=True)

print("\n=== 2. Sub-tile MXU Throughput Sweep (BQ x BK x D=128 in VMEM, BF16 vs INT8) ===", flush=True)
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
    return (time.perf_counter() - t0) / iters

NREP = 512
D = 128
for BQ, BK in [(128, 128), (128, 256), (256, 256), (256, 512), (512, 256), (512, 512)]:
    res = []
    for dt_name, dt, acc_dt in [("BF16", jnp.bfloat16, jnp.float32), ("INT8", jnp.int8, jnp.int32)]:
        def make_k(BQ=BQ, BK=BK, dt=dt, acc_dt=acc_dt):
            def kernel(q_ref, k_ref, o_ref):
                q = q_ref[...]
                k = k_ref[...]
                acc = jnp.zeros((BQ, BK), dtype=acc_dt)
                def body(_, a):
                    return a + jax.lax.dot_general(
                        q, k, (((1,), (1,)), ((), ())), preferred_element_type=acc_dt
                    )
                acc = jax.lax.fori_loop(0, NREP, body, acc)
                o_ref[...] = acc[:, :128].astype(jnp.float32)
            q = jnp.ones((BQ, D), dtype=dt)
            k = jnp.ones((BK, D), dtype=dt)
            fn = jax.jit(lambda q, k: pl.pallas_call(
                kernel,
                out_shape=jax.ShapeDtypeStruct((BQ, 128), jnp.float32),
                in_specs=[pl.BlockSpec((BQ, D), lambda: (0, 0)), pl.BlockSpec((BK, D), lambda: (0, 0))],
                out_specs=pl.BlockSpec((BQ, 128), lambda: (0, 0)),
                grid=(),
            )(q, k))
            dt_s = bench(fn, q, k)
            tops = (2 * BQ * BK * D * NREP) / dt_s / 1e12
            res.append(f"{dt_name}: {dt_s*1e6/NREP:5.2f}us ({tops:5.1f} TOPS)")
        make_k()
    print(f"  Tile {BQ:3d}x{BK:3d}x128 | " + " | ".join(res), flush=True)
