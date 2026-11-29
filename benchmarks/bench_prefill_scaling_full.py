"""Full Prefill Scaling Benchmark (S=4K..64K) saving clean JSON for publication plots."""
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
    return (time.perf_counter() - t0) / iters

key = jax.random.PRNGKey(7)
k1, k2, k3 = jax.random.split(key, 3)
B, H_q, H_kv, D = 1, 32, 8, 128
G = H_q // H_kv
rows = []

for S in [4096, 8192, 16384, 32768, 65536]:
    q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)
    iters = 5 if S == 65536 else 10
    flops = 2 * B * H_q * S * S * D

    # Tuned FlashAttention (512x512)
    bs_fa = flash_attention.BlockSizes(block_q=512, block_k_major=512, block_k=512, block_b=1)
    fa_fn = jax.jit(lambda q, k, v: flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa))
    dt_fa = bench(fa_fn, q, k_rep, v_rep, iters=iters)

    # Tuned SplashAttention (1024x512x256, static causal ONLY!)
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    mm = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
    bs_sp = splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256)
    sp_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(mm, block_sizes=bs_sp, head_shards=1, q_seq_shards=1)))
    dt_sp = bench(sp_fn, q, k_rep, v_rep, iters=iters)
    del k_rep, v_rep, fa_fn, sp_fn
    jax.clear_caches()

    # Dense V2 (0% sparsity, E2E)
    dt_d_bf = bench(lambda q, k, v: dense_v2_attention(q, k, v, mode="bf16", bq=512, bk=1024), q, k, v, iters=iters) if S <= 32768 else None
    dt_d_i8 = bench(lambda q, k, v: dense_v2_attention(q, k, v, mode="asym_int8_blk", bq=512, bk=1024), q, k, v, iters=iters)
    jax.clear_caches()

    # DynaSplash V3 E2E (K=16 -> 2048 active tokens, C=8)
    dt_rt_xla = bench(lambda q, k: route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True, use_fused_pallas=False), q, k, iters=min(iters, 5))
    jax.clear_caches()
    dt_rt = bench(lambda q, k: route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True, use_fused_pallas=True), q, k, iters=iters)
    dt_vmem_bf = bench(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="bf16")[0], q, k, v, iters=iters) if S <= 32768 else None
    dt_vmem_i8 = bench(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="asym_int8")[0], q, k, v, iters=iters)
    dt_dma_i8 = bench(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="async_dma", precision="asym_int8")[0], q, k, v, iters=iters)

    row = {
        "S": S, "flops_dense": flops,
        "flash_ms": dt_fa * 1e3, "splash_ms": dt_sp * 1e3,
        "dense_v2_bf16_ms": dt_d_bf * 1e3 if dt_d_bf else None,
        "dense_v2_i8_ms": dt_d_i8 * 1e3,
        "router_xla_ms": dt_rt_xla * 1e3,
        "router_ms": dt_rt * 1e3,
        "router_fusion_speedup": dt_rt_xla / dt_rt,
        "dyna_vmem_bf16_ms": dt_vmem_bf * 1e3 if dt_vmem_bf else None,
        "dyna_vmem_i8_ms": dt_vmem_i8 * 1e3,
        "dyna_dma_i8_ms": dt_dma_i8 * 1e3,
        "flash_tflops": flops / dt_fa / 1e12,
        "splash_tflops": flops / dt_sp / 1e12,
        "dense_v2_i8_tflops": flops / dt_d_i8 / 1e12,
        "dyna_vmem_i8_equiv_tflops": flops / dt_vmem_i8 / 1e12,
        "speedup_dense_i8_vs_splash": dt_sp / dt_d_i8,
        "speedup_dyna_i8_vs_splash": dt_sp / dt_vmem_i8,
        "speedup_dyna_i8_vs_flash": dt_fa / dt_vmem_i8,
    }
    rows.append(row)
    print(
        f"S={S:5d} | Flash={dt_fa*1e3:6.2f}ms ({row['flash_tflops']:5.1f}TF) | Splash={dt_sp*1e3:6.2f}ms ({row['splash_tflops']:5.1f}TF) "
        f"| DenseV2-I8={dt_d_i8*1e3:6.2f}ms ({row['dense_v2_i8_tflops']:5.1f}TF, {row['speedup_dense_i8_vs_splash']:.2f}x) "
        f"| Rtr={dt_rt*1e3:4.2f}ms ({row['router_fusion_speedup']:.1f}x vs XLA) "
        f"| Dyna-I8={dt_vmem_i8*1e3:5.2f}ms ({row['dyna_vmem_i8_equiv_tflops']:6.1f} EqTF, {row['speedup_dyna_i8_vs_splash']:5.2f}x vs Splash)",
        flush=True,
    )
    del q, k, v
    jax.clear_caches()

with open("/content/results_prefill_scaling.json", "w") as f:
    json.dump(rows, f, indent=2)
print("Saved /content/results_prefill_scaling.json", flush=True)
