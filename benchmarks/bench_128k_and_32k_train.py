"""Extreme-Context 128K Prefill + 32K Trainable Fwd+Bwd Benchmark on Cloud TPU v5e-1."""
import sys, time, json
sys.path.insert(0, "/content")

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import flash_attention
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
)
from dynasplash.router import route_dynamic_blocks
from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_e2e
from dynasplash.kernels.sparse_backward import make_trainable_dynasplash


def bench(fn, *args, warmup=2, iters=5):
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


key = jax.random.PRNGKey(11)
k1, k2, k3 = jax.random.split(key, 3)
B, H_q, H_kv, D = 1, 32, 8, 128
G = H_q // H_kv
out_data = {}

# === PART 1: S = 131,072 (128K Context) Prefill ===
S = 131072
print(f"=== 128K Prefill Scaling (S={S}, GQA 32/8, D=128, K=16, C=8) ===", flush=True)
flops = 2 * B * H_q * S * S * D
q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)

# 1a. Flash & Splash baselines (carefully freeing k_rep/v_rep right after!)
k_rep = jnp.repeat(k, G, axis=1)
v_rep = jnp.repeat(v, G, axis=1)
dt_fa = None
try:
    bs_fa = flash_attention.BlockSizes(block_q=512, block_k_major=512, block_k=512, block_b=1)
    fa_fn = jax.jit(lambda q, k, v: flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa))
    dt_fa = bench(fa_fn, q, k_rep, v_rep, warmup=1, iters=3)
    print(f"  FlashAttn 128K : {dt_fa*1e3:7.2f} ms ({flops/dt_fa/1e12:5.1f} TF)", flush=True)
    del fa_fn
except Exception as e:
    print(f"  FlashAttn 128K : FAILED ({type(e).__name__}: {e})", flush=True)
jax.clear_caches()

dt_sp = None
try:
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    mm = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
    bs_sp = splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256)
    sp_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(mm, block_sizes=bs_sp, head_shards=1, q_seq_shards=1)))
    dt_sp = bench(sp_fn, q, k_rep, v_rep, warmup=1, iters=3)
    print(f"  SplashAttn 128K: {dt_sp*1e3:7.2f} ms ({flops/dt_sp/1e12:5.1f} TF)", flush=True)
    del sp_fn
except Exception as e:
    print(f"  SplashAttn 128K: FAILED ({type(e).__name__}: {e})", flush=True)
del k_rep, v_rep
jax.clear_caches()

# 1b. VMEM-Fused Pallas Router (128K)
dt_rt = bench(lambda q, k: route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True, use_fused_pallas=True), q, k, warmup=2, iters=5)
print(f"  Fused Router 128K: {dt_rt*1e3:6.2f} ms", flush=True)
jax.clear_caches()

# 1c. DynaSplash VMEM-I8 (try 32 MiB VMEM!) & Async-DMA-I8 (infinite-context <1 MiB VMEM!)
dt_vmem_i8 = None
try:
    dt_vmem_i8 = bench(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="asym_int8")[0], q, k, v, warmup=2, iters=5)
    print(f"  Dyna-VMEM-I8 128K: {dt_vmem_i8*1e3:6.2f} ms ({flops/dt_vmem_i8/1e12:7.1f} EqTF)", flush=True)
except Exception as e:
    print(f"  Dyna-VMEM-I8 128K: VMEM limit ({type(e).__name__})", flush=True)
jax.clear_caches()

dt_dma_i8 = bench(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="async_dma", precision="asym_int8")[0], q, k, v, warmup=2, iters=5)
print(f"  Dyna-DMA-I8  128K: {dt_dma_i8*1e3:6.2f} ms ({flops/dt_dma_i8/1e12:7.1f} EqTF)", flush=True)

best_dyna = dt_vmem_i8 if dt_vmem_i8 is not None else dt_dma_i8
out_data["prefill_128k"] = {
    "S": S,
    "flops_dense": flops,
    "flash_ms": dt_fa * 1e3 if dt_fa else None,
    "splash_ms": dt_sp * 1e3 if dt_sp else None,
    "router_ms": dt_rt * 1e3,
    "dyna_vmem_i8_ms": dt_vmem_i8 * 1e3 if dt_vmem_i8 else None,
    "dyna_dma_i8_ms": dt_dma_i8 * 1e3,
    "best_dyna_equiv_tflops": flops / best_dyna / 1e12,
    "speedup_vs_splash": (dt_sp / best_dyna) if dt_sp else None,
    "speedup_vs_flash": (dt_fa / best_dyna) if dt_fa else None,
}
del q, k, v
jax.clear_caches()

# === PART 2: S = 32,768 Trainable Fwd+Bwd ===
S_tr = 32768
print(f"\n=== 32K Trainable Fwd+Bwd (S={S_tr}, GQA 32/8, D=128, K=16) ===", flush=True)
q = jax.random.normal(k1, (B, H_q, S_tr, D), dtype=jnp.bfloat16)
k = jax.random.normal(k2, (B, H_kv, S_tr, D), dtype=jnp.bfloat16)
v = jax.random.normal(k3, (B, H_kv, S_tr, D), dtype=jnp.bfloat16)
k_rep = jnp.repeat(k, G, axis=1)
v_rep = jnp.repeat(v, G, axis=1)

import dataclasses
fa_fields = {f.name: 512 for f in dataclasses.fields(flash_attention.BlockSizes) if "block_" in f.name and f.name != "block_b"}
bs_fa_bwd = flash_attention.BlockSizes(block_b=1, **fa_fields)
fa_grad = jax.jit(jax.grad(lambda q, k, v: jnp.sum(flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa_bwd)), argnums=(0, 1, 2)))
dt_fa_tr = bench(fa_grad, q, k_rep, v_rep, warmup=2, iters=5)

mask = splash_attention_mask.CausalMask(shape=(S_tr, S_tr))
mm = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
sp_fields = {f.name: 512 for f in dataclasses.fields(splash_attention_kernel.BlockSizes) if "block_" in f.name and "compute" not in f.name}
sp_comp = {f.name: 256 for f in dataclasses.fields(splash_attention_kernel.BlockSizes) if "compute" in f.name}
bs_sp_bwd = splash_attention_kernel.BlockSizes(**sp_fields, **sp_comp)
sp_mha = splash_attention_kernel.make_splash_mha(mm, block_sizes=bs_sp_bwd, head_shards=1, q_seq_shards=1)
sp_grad = jax.jit(jax.grad(lambda q, k, v: jnp.sum(jax.vmap(sp_mha)(q, k, v)), argnums=(0, 1, 2)))
dt_sp_tr = bench(sp_grad, q, k_rep, v_rep, warmup=2, iters=5)
del k_rep, v_rep, fa_grad, sp_grad
jax.clear_caches()

idx, num_act = route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True)
trainable_fn = make_trainable_dynasplash(bq=128, bk=128, coalesce=4, causal=True)
dyna_grad = jax.jit(jax.grad(lambda q, k, v: jnp.sum(trainable_fn(q, k, v, idx, num_act)), argnums=(0, 1, 2)))
dt_dyna_tr = bench(dyna_grad, q, k, v, warmup=2, iters=5)

print(
    f"  32K Fwd+Bwd | Flash={dt_fa_tr*1e3:6.2f}ms | Splash={dt_sp_tr*1e3:6.2f}ms "
    f"| DynaSplash={dt_dyna_tr*1e3:6.2f}ms ({dt_sp_tr/dt_dyna_tr:.2f}x Sp / {dt_fa_tr/dt_dyna_tr:.2f}x FA)",
    flush=True,
)
out_data["training_32k"] = {
    "S": S_tr,
    "flash_fwdbwd_ms": dt_fa_tr * 1e3,
    "splash_fwdbwd_ms": dt_sp_tr * 1e3,
    "dynasplash_fwdbwd_ms": dt_dyna_tr * 1e3,
    "speedup_vs_flash": dt_fa_tr / dt_dyna_tr,
    "speedup_vs_splash": dt_sp_tr / dt_dyna_tr,
}

with open("/content/results_128k_and_32k_train.json", "w") as f:
    json.dump(out_data, f, indent=2)
print("Saved /content/results_128k_and_32k_train.json", flush=True)
