"""Benchmark & Verify Dense Asymmetric INT8/BF16 Attention vs Google Flash/Splash on TPU v5e-1."""
import sys, time
sys.path.insert(0, "/content")

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import flash_attention
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
)
from dynasplash.kernels.dense_asym import dense_asym_attention, dense_asym_attention_prequant
from dynasplash.quantization import quantize_qkv_asymmetric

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

def cosine_sim(a, b):
    a = a.astype(jnp.float32).reshape(-1)
    b = b.astype(jnp.float32).reshape(-1)
    return float(jnp.dot(a, b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12))

print("=== 1. Accuracy Validation (Gaussian + Heavy-Tailed Outlier LLM Distribution, S=4096) ===", flush=True)
key = jax.random.PRNGKey(42)
B, H_q, H_kv, S_acc, D = 1, 32, 8, 4096, 128
G = H_q // H_kv
k1, k2, k3, k4 = jax.random.split(key, 4)

for dist_name, outlier_scale in [("Standard Gaussian", 0.0), ("LLM Channel Outliers (10x)", 10.0)]:
    q = jax.random.normal(k1, (B, H_q, S_acc, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S_acc, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S_acc, D), dtype=jnp.bfloat16)
    if outlier_scale > 0:
        # Inject realistic Llama/Qwen persistent channel bias + outliers in K and V!
        k_bias = jax.random.normal(k4, (1, H_kv, 1, D), dtype=jnp.bfloat16) * outlier_scale
        v_bias = jax.random.normal(k1, (1, H_kv, 1, D), dtype=jnp.bfloat16) * (outlier_scale * 0.5)
        k = k + k_bias
        v = v + v_bias

    # Exact FP32 reference via FlashAttention (repeat KV for MHA flash_attention)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)
    ref = flash_attention.flash_attention(
        q, k_rep, v_rep, causal=True, sm_scale=1.0 / (D ** 0.5),
        block_sizes=flash_attention.BlockSizes(block_q=512, block_k_major=512, block_k=512, block_b=1),
    )

    for sm_flag, tag in [(False, "No-Smooth"), (True, "Dual-Smooth (Ours)")]:
        out_v = dense_asym_attention(q, k, v, causal=True, bq=512, bk=512, use_vmem_kv=True, smooth_k=sm_flag, smooth_v=sm_flag)
        out_s = dense_asym_attention(q, k, v, causal=True, bq=512, bk=512, use_vmem_kv=False, smooth_k=sm_flag, smooth_v=sm_flag)
        cos_v = cosine_sim(ref, out_v)
        rmse_v = float(jnp.sqrt(jnp.mean((ref.astype(jnp.float32) - out_v.astype(jnp.float32)) ** 2)))
        diff_vs = float(jnp.max(jnp.abs(out_v.astype(jnp.float32) - out_s.astype(jnp.float32))))
        print(f"  [{dist_name:26s}] {tag:18s} | CosSim={cos_v:.6f} | RMSE={rmse_v:.5f} | VMEM-vs-Stream diff={diff_vs:.2e}", flush=True)

print("\n=== 2. Dense Causal Performance vs Google Official Tuned FlashAttention & SplashAttention ===", flush=True)
print(f"Config: B=1, H_q=32, H_kv=8 (GQA G=4), D=128, Causal (0% sparsity)", flush=True)
for S in [4096, 8192, 16384, 32768]:
    q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)
    flops = 2 * B * H_q * S * S * D

    # Baseline 1: Tuned Google FlashAttention
    bs_fa = flash_attention.BlockSizes(block_q=512, block_k_major=512, block_k=512, block_b=1)
    fa_fn = jax.jit(lambda q, k, v: flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa))
    dt_fa, _ = bench(fa_fn, q, k_rep, v_rep)

    # Baseline 2: Tuned Google SplashAttention (GQA-native via MQA over each KV group!)
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    multi_mask = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
    bs_sp = splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256)
    sp_single = splash_attention_kernel.make_splash_mha(multi_mask, block_sizes=bs_sp, head_shards=1, q_seq_shards=1)
    sp_fn = jax.jit(jax.vmap(sp_single))
    dt_sp, _ = bench(sp_fn, q, k_rep, v_rep)

    # Ours (VMEM-Resident Asymmetric INT8/BF16, E2E including quant!)
    dt_vmem, _ = bench(lambda q, k, v: dense_asym_attention(q, k, v, causal=True, bq=512, bk=512, use_vmem_kv=True), q, k, v)
    # Ours (Streaming Async-DMA Asymmetric INT8/BF16, E2E including quant!)
    dt_strm, _ = bench(lambda q, k, v: dense_asym_attention(q, k, v, causal=True, bq=512, bk=512, use_vmem_kv=False), q, k, v)

    # Also test bq=1024, bk=512 VMEM-Resident!
    dt_vmem_1k, _ = bench(lambda q, k, v: dense_asym_attention(q, k, v, causal=True, bq=1024, bk=512, use_vmem_kv=True), q, k, v)

    print(
        f"S={S:5d} | Flash(512): {dt_fa*1e3:6.2f}ms ({flops/dt_fa/1e12:5.1f}TF) "
        f"| Splash(1k): {dt_sp*1e3:6.2f}ms ({flops/dt_sp/1e12:5.1f}TF) "
        f"| Ours-Stream(512): {dt_strm*1e3:6.2f}ms ({flops/dt_strm/1e12:5.1f}TF) "
        f"| Ours-VMEM(512): {dt_vmem*1e3:6.2f}ms ({flops/dt_vmem/1e12:5.1f}TF) "
        f"| Ours-VMEM(1k): {dt_vmem_1k*1e3:6.2f}ms ({flops/dt_vmem_1k/1e12:5.1f}TF, {dt_sp/dt_vmem_1k:.2f}x vs Splash)",
        flush=True,
    )
