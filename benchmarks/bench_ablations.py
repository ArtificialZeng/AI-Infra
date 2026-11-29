"""Systematic 6-Stage Ablation Study, Sparsity Sweep, & GQA Ratio Sweep for DynaSplash on TPU v5e-1."""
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
from dynasplash.kernels.sparse_prefill import dynasplash_sparse_prefill, dynasplash_e2e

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

@jax.jit
def xla_gather_dynamic_sparse(q, k, v, block_indices):
    """Naive JAX/XLA dynamic block-sparse baseline using jnp.take/gather in HBM (explodes HBM BW!)."""
    B, H_q, S_q, D = q.shape
    H_kv, S_kv = k.shape[1], k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq, K_sel = block_indices.shape[1], block_indices.shape[2]
    bq = S_q // nq
    bk = 128
    nk = S_kv // bk

    k_blks = k.reshape(BH, nk, bk, D)
    v_blks = v.reshape(BH, nk, bk, D)
    bh_i = jnp.arange(BH)[:, None, None]
    # Materialize [BH, nq, K_sel*bk, D] in HBM!
    k_g = k_blks[bh_i, block_indices].reshape(BH, nq, K_sel * bk, D)
    v_g = v_blks[bh_i, block_indices].reshape(BH, nq, K_sel * bk, D)
    q_g = q.reshape(BH, G, nq, bq, D)
    logits = jnp.einsum("bgnqd,bnkd->bgnqk", q_g, k_g, preferred_element_type=jnp.float32) * (1.0 / (D ** 0.5))
    probs = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    out = jnp.einsum("bgnqk,bnkd->bgnqd", probs, v_g, preferred_element_type=jnp.float32)
    return out.reshape(B, H_q, S_q, D).astype(jnp.bfloat16)

key = jax.random.PRNGKey(2026)
k1, k2, k3 = jax.random.split(key, 3)
all_results = {"ablation": [], "sparsity_sweep": [], "gqa_sweep": [], "adaptive_ragged": []}

print("=== 1. Systematic 6-Stage Ablation Study (S=16384 & S=32768, H_q=32, H_kv=8, G=4, D=128, K=16) ===", flush=True)
for S in [16384, 32768]:
    B, H_q, H_kv, D = 1, 32, 8, 128
    G = H_q // H_kv
    q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)

    idx, cnt = route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True)
    # Effective active FLOPs (exact active blocks * 4 * bq * bk * D * G)
    avg_act_blks = float(jnp.mean(cnt))
    active_flops = 4 * B * H_q * (S // 128) * avg_act_blks * 128 * 128 * D
    dense_causal_flops = 2 * B * H_q * S * S * D

    # Reference Dense Google Splash
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    mm = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
    bs_sp = splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256)
    sp_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(mm, block_sizes=bs_sp, head_shards=1, q_seq_shards=1)))
    dt_sp, _ = bench(sp_fn, q, k_rep, v_rep)

    print(f"\n--- Ablation at S={S} (avg active={avg_act_blks:.2f}/{S//128} blks, Splash={dt_sp*1e3:.2f}ms) ---", flush=True)

    stages = []
    # Stage 0: XLA Gather Dynamic Sparse (OOMs >16GB HBM at S>=32768!)
    if S <= 16384:
        try:
            dt_xla, _ = bench(xla_gather_dynamic_sparse, q, k, v, idx, iters=6)
            stages.append(("S0: XLA HBM Gather Sparse", dt_xla))
        except Exception as e:
            stages.append(("S0: XLA HBM Gather Sparse (OOM)", None))
    else:
        stages.append(("S0: XLA HBM Gather Sparse (OOM >16GB)", None))

    # Stage 1: Naive Pallas 128x128 (g_pack=1, C=1, async_dma, bf16)
    dt_s1, _ = bench(lambda: dynasplash_sparse_prefill(q, k, v, idx, cnt, bq=128, bk=128, coalesce=1, g_pack_override=1, staging="async_dma", precision="bf16"))
    stages.append(("S1: Naive Pallas 128x128 (g=1,C=1,DMA)", dt_s1))

    # Stage 2: +GQA Row Packing (g_pack=4 -> M=512, C=1, async_dma, bf16)
    dt_s2, _ = bench(lambda: dynasplash_sparse_prefill(q, k, v, idx, cnt, bq=128, bk=128, coalesce=1, g_pack_override=4, staging="async_dma", precision="bf16"))
    stages.append(("S2: +GQA Row Packing (M=512,C=1,DMA)", dt_s2))

    # Stage 3a: +KV Super-Tile Coalescing C=4 (512x512, async_dma, bf16)
    dt_s3a, _ = bench(lambda: dynasplash_sparse_prefill(q, k, v, idx, cnt, bq=128, bk=128, coalesce=4, g_pack_override=4, staging="async_dma", precision="bf16"))
    stages.append(("S3a: +KV Coalesce C=4 (512x512,DMA)", dt_s3a))

    # Stage 3b: +KV Super-Tile Coalescing C=8 (512x1024, async_dma, bf16)
    dt_s3b, _ = bench(lambda: dynasplash_sparse_prefill(q, k, v, idx, cnt, bq=128, bk=128, coalesce=8, g_pack_override=4, staging="async_dma", precision="bf16"))
    stages.append(("S3b: +KV Coalesce C=8 (512x1024,DMA)", dt_s3b))

    # Stage 4: +VMEM-Resident Macro-KV Staging (C=8, vmem, bf16)
    dt_s4, _ = bench(lambda: dynasplash_sparse_prefill(q, k, v, idx, cnt, bq=128, bk=128, coalesce=8, g_pack_override=4, staging="vmem", precision="bf16"))
    stages.append(("S4: +VMEM-Resident KV (C=8,VMEM,BF16)", dt_s4))

    # Stage 5: +Asymmetric INT8/BF16 + Fused Q Quant (C=8, vmem, asym_int8)
    dt_s5, _ = bench(lambda: dynasplash_sparse_prefill(q, k, v, idx, cnt, bq=128, bk=128, coalesce=8, g_pack_override=4, staging="vmem", precision="asym_int8"))
    stages.append(("S5: +Asym INT8/BF16 (C=8,VMEM,I8)", dt_s5))

    # Stage 6: Full E2E incl. On-TPU Router!
    dt_s6, _ = bench(lambda: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="asym_int8")[0])
    stages.append(("S6: Full E2E (On-TPU Router+Kernel)", dt_s6))

    for name, dt in stages:
        if dt is None:
            print(f"  {name:40s} | OOM", flush=True)
            all_results["ablation"].append({"S": S, "stage": name, "ms": None})
        else:
            act_tf = active_flops / dt / 1e12
            eq_tf = dense_causal_flops / dt / 1e12
            sp_vs_s1 = dt_s1 / dt
            sp_vs_splash = dt_sp / dt
            print(
                f"  {name:40s} | {dt*1e3:7.2f} ms | ActiveTF: {act_tf:5.1f} | EquivTF: {eq_tf:6.1f} "
                f"| {sp_vs_s1:5.2f}x vs Naive | {sp_vs_splash:5.2f}x vs Splash",
                flush=True,
            )
            all_results["ablation"].append({
                "S": S, "stage": name, "ms": dt * 1e3, "active_tflops": act_tf,
                "equiv_tflops": eq_tf, "speedup_vs_naive": sp_vs_s1, "speedup_vs_splash": sp_vs_splash,
            })

print("\n=== 2. Sparsity Level Sweep at S=32768 (H_q=32, H_kv=8, D=128) ===", flush=True)
S = 32768
q = jax.random.normal(k1, (1, 32, S, 128), dtype=jnp.bfloat16)
k = jax.random.normal(k2, (1, 8, S, 128), dtype=jnp.bfloat16)
v = jax.random.normal(k3, (1, 8, S, 128), dtype=jnp.bfloat16)
k_rep = jnp.repeat(k, 4, axis=1)
v_rep = jnp.repeat(v, 4, axis=1)
mask = splash_attention_mask.CausalMask(shape=(S, S))
mm = splash_attention_mask.MultiHeadMask([mask for _ in range(32)])
sp_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(
    mm, block_sizes=splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256),
    head_shards=1, q_seq_shards=1,
)))
dt_sp32, _ = bench(sp_fn, q, k_rep, v_rep)

for k_sel in [8, 16, 32, 64, 128]:
    c_opt = 8 if k_sel >= 8 else 4
    dt_bf, _ = bench(lambda k_sel=k_sel, c_opt=c_opt: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=c_opt, staging="vmem", precision="bf16")[0])
    dt_i8, _ = bench(lambda k_sel=k_sel, c_opt=c_opt: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=c_opt, staging="vmem", precision="asym_int8")[0])
    _, _, cnt_k = dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=c_opt, staging="vmem", precision="asym_int8")
    causal_density = float(jnp.mean(cnt_k)) / 128.5
    sparsity_pct = (1.0 - causal_density) * 100.0
    print(
        f"  K_sel={k_sel:3d} (causal sparsity={sparsity_pct:5.1f}%) | Splash: {dt_sp32*1e3:6.2f}ms "
        f"| Dyna-BF16: {dt_bf*1e3:6.2f}ms ({dt_sp32/dt_bf:5.2f}x) | Dyna-I8: {dt_i8*1e3:6.2f}ms ({dt_sp32/dt_i8:5.2f}x)",
        flush=True,
    )
    all_results["sparsity_sweep"].append({
        "S": S, "k_sel": k_sel, "sparsity_pct": sparsity_pct,
        "splash_ms": dt_sp32 * 1e3, "dyna_bf16_ms": dt_bf * 1e3, "dyna_i8_ms": dt_i8 * 1e3,
        "speedup_bf16": dt_sp32 / dt_bf, "speedup_i8": dt_sp32 / dt_i8,
    })

print("\n=== 3. GQA Ratio Sweep at S=16384 (H_q=32, K_sel=16, bq=128, bk=128, C=8) ===", flush=True)
S = 16384
for G in [1, 4, 8, 16]:
    H_kv = 32 // G
    qg = jax.random.normal(k1, (1, 32, S, 128), dtype=jnp.bfloat16)
    kg = jax.random.normal(k2, (1, H_kv, S, 128), dtype=jnp.bfloat16)
    vg = jax.random.normal(k3, (1, H_kv, S, 128), dtype=jnp.bfloat16)
    bq_use = 128 if G <= 4 else 64  # Fine-grained 64-token blocks for G=8,16 -> M_tile=512!
    dt_g, _ = bench(lambda bq_use=bq_use: dynasplash_e2e(qg, kg, vg, bq=bq_use, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="asym_int8")[0])
    dt_g_nopack, _ = bench(lambda bq_use=bq_use: dynasplash_sparse_prefill(
        qg, kg, vg, *route_dynamic_blocks(qg, kg, bq=bq_use, bk=128, k_sel=16, causal=True),
        bq=bq_use, bk=128, coalesce=8, g_pack_override=1, staging="vmem", precision="asym_int8",
    ))
    print(f"  GQA G={G:2d} (H_kv={H_kv:2d}, bq={bq_use:3d}) | Unpacked (g=1): {dt_g_nopack*1e3:6.2f}ms | GQA-Packed (M=512): {dt_g*1e3:6.2f}ms ({dt_g_nopack/dt_g:.2f}x pack gain)", flush=True)
    all_results["gqa_sweep"].append({
        "S": S, "G": G, "H_kv": H_kv, "bq": bq_use,
        "unpacked_ms": dt_g_nopack * 1e3, "packed_ms": dt_g * 1e3, "pack_speedup": dt_g_nopack / dt_g,
    })

print("\n=== 4. Adaptive Ragged CDF Sparsity vs Fixed Top-K (S=16384, Realistic Peaked Attention) ===", flush=True)
# Create realistic peaked attention distribution (sink + local + sparse semantic keys)
q_r = jax.random.normal(k1, (1, 32, 16384, 128), dtype=jnp.bfloat16) * 0.5
k_r = jax.random.normal(k2, (1, 8, 16384, 128), dtype=jnp.bfloat16) * 0.5
# Inject strong semantic anchor keys at blocks 0, 17, 53, 89
k_r = k_r.at[:, :, 0:128, :].set(k_r[:, :, 0:128, :] + 3.0)
k_r = k_r.at[:, :, 17*128:18*128, :].set(k_r[:, :, 17*128:18*128, :] + 2.5)
v_r = jax.random.normal(k3, (1, 8, 16384, 128), dtype=jnp.bfloat16)
for tau in [0.80, 0.90, 0.95, None]:
    dt_t, (_, _, cnt_t) = bench(
        lambda tau=tau: dynasplash_e2e(q_r, k_r, v_r, bq=128, bk=128, k_sel=32, coalesce=4, staging="vmem", precision="asym_int8", adaptive_tau=tau, k_min=4)
    )
    avg_b = float(jnp.mean(cnt_t))
    label = f"Adaptive tau={tau:.2f}" if tau is not None else "Fixed Top-K (K=32)"
    print(f"  {label:20s} | avg_active={avg_b:5.2f} blks | E2E latency={dt_t*1e3:6.2f}ms", flush=True)
    all_results["adaptive_ragged"].append({"mode": label, "avg_active": avg_b, "ms": dt_t * 1e3})

with open("/content/results_ablations.json", "w") as f:
    json.dump(all_results, f, indent=2)
print("Saved /content/results_ablations.json", flush=True)
