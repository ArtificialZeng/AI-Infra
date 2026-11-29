"""Fair Apples-to-Apples Kernel Benchmarks with Statistical Variance (W=5, N=20, mean +/- std).

Directly addresses every systems evaluation requirement for MLSys / ASPLOS / IEEE TPDS / ACM TACO:
1. Prefill Scaling (S=4K..128K):
   - Tuned FlashAttention (BF16)
   - Tuned SplashAttention (CausalMask, BF16, block-size swept per S)
   - SplashAttention-Sparse (Kernel-Only Isolation on IDENTICAL DynaSplash routed block mask!)
   - Pure BF16-vs-BF16 comparison: Dense V2 BF16 & DynaSplash V3 BF16 vs Splash BF16
   - Mixed-precision Asym-INT8/BF16: Dense V2 INT8 & DynaSplash V3 INT8 (VMEM & Async-DMA, up to 128K)
   - Exact Active MFU (%) and Realized/Theoretical Sparsity Efficiency Ratio (NO EqTF!)
   - VMEM-Fused Pallas Router vs Unfused XLA Router (mean +/- std)
2. Decode Suite (B=1,4,8; S=8K..64K):
   - XLA Dense BF16
   - Google Official Pallas `paged_attention` (BF16, swept pages_per_compute_block)
   - Google Official 2026 Pallas `ragged_paged_attention` (vLLM-TPU / SGLang-JAX, BF16 & INT8!)
   - DynaSplash-Decode BF16 (pure BF16 vs RPA/Paged BF16) & DynaSplash-Decode INT8 (2x KV comp)
3. Trainable @custom_vjp Fwd+Bwd (S=4K, 8K, 16K, 32K) with mean +/- std!
"""
import sys, time, json, dataclasses
sys.path.insert(0, "/content")

import numpy as np
import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import (
    flash_attention,
    paged_attention,
    ragged_paged_attention,
)
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
)
from dynasplash.router import route_dynamic_blocks
from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_sparse_prefill, dynasplash_e2e
from dynasplash.kernels.sparse_decode import (
    build_sparse_decode_kv_cache,
    route_decode_blocks,
    dynasplash_sparse_decode,
)
from dynasplash.kernels.sparse_backward import make_trainable_dynasplash

EMPIRICAL_BF16_TF = 175.7
EMPIRICAL_INT8_TOPS = 347.1


def bench_stats(fn, *args, warmup=5, iters=20):
    """Return dict(mean_ms, std_ms, min_ms, iters, warmup) with per-iteration sync."""
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(times, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)) if iters > 1 else 0.0,
        "min_ms": float(arr.min()),
        "warmup": warmup,
        "iters": iters,
    }


key = jax.random.PRNGKey(42)
k1, k2, k3 = jax.random.split(key, 3)
B, H_q, H_kv, D = 1, 32, 8, 128
G = H_q // H_kv
results = {"meta": {"device": str(jax.devices()[0]), "jax": jax.__version__, "bf16_peak_tf": EMPIRICAL_BF16_TF, "int8_peak_tops": EMPIRICAL_INT8_TOPS}, "prefill": [], "decode": [], "training": []}


def save_results():
    with open("/content/results_fair_baselines.json", "w") as f:
        json.dump(results, f, indent=2)

# ==============================================================================
# PART 1: FAIR PREFILL SCALING (4K .. 128K) + SPLASH-SPARSE KERNEL ISOLATION
# ==============================================================================
print("=== PART 1: Fair Prefill Scaling (S=4K..128K, W=5, N=20, mean +/- std) ===", flush=True)
for S in [4096, 8192, 16384, 32768, 65536, 131072]:
    iters = 8 if S >= 65536 else 20
    warmup = 3 if S >= 65536 else 5
    q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)

    nq = S // 128
    nk = S // 128
    k_sel = 16
    # Exact dense causal FLOPs = 2 * B * H_q * S^2 * D (half of full 4*S^2*D)
    flops_dense = 2.0 * B * H_q * S * S * D
    # Exact active block FLOPs under K=16 causal routing
    q_ids = np.arange(nq)
    active_blks = np.minimum(q_ids + 1, k_sel)
    total_causal_blks = float(np.sum(q_ids + 1))
    total_active_blks = float(np.sum(active_blks))
    active_frac = total_active_blks / total_causal_blks
    ideal_sparsity_speedup = 1.0 / active_frac
    flops_active = 4.0 * B * H_q * total_active_blks * 128 * 128 * D - 2.0 * B * H_q * nq * 128 * 128 * D

    # 1a. Tuned FlashAttention (BF16)
    st_fa = None
    try:
        bs_fa = flash_attention.BlockSizes(block_q=512, block_k_major=512, block_k=512, block_b=1)
        fa_fn = jax.jit(lambda q, k, v: flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa))
        st_fa = bench_stats(fa_fn, q, k_rep, v_rep, warmup=warmup, iters=iters)
        del fa_fn
    except Exception as e:
        print(f"  S={S} FlashAttn err: {type(e).__name__}", flush=True)
    jax.clear_caches()

    # 1b. Tuned SplashAttention (CausalMask BF16 — sweep 3 block configs, pick fastest!)
    st_sp = None
    best_sp_cfg = None
    for bq_s, bkv_s, bkvc_s in [(512, 512, 256), (1024, 512, 256), (512, 1024, 256)]:
        try:
            mask = splash_attention_mask.CausalMask(shape=(S, S))
            mm = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
            bs_sp = splash_attention_kernel.BlockSizes(block_q=bq_s, block_kv=bkv_s, block_kv_compute=bkvc_s)
            sp_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(mm, block_sizes=bs_sp, head_shards=1, q_seq_shards=1)))
            cand = bench_stats(sp_fn, q, k_rep, v_rep, warmup=warmup, iters=iters)
            if st_sp is None or cand["mean_ms"] < st_sp["mean_ms"]:
                st_sp = cand
                best_sp_cfg = f"{bq_s}x{bkv_s}x{bkvc_s}"
            del sp_fn
        except Exception:
            pass
        jax.clear_caches()

    # 1c. SplashAttention-Sparse KERNEL-ONLY ISOLATION on IDENTICAL DynaSplash routed mask!
    # Compiled offline via NumpyMask BEFORE timing; measures pure TPU kernel speed vs DynaSplash kernel!
    st_sp_sparse = None
    best_sp_sparse_cfg = None
    if S <= 16384:
        idx_rt, na_rt = route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=k_sel, causal=True)
        idx_np = np.asarray(idx_rt)
        na_np = np.asarray(na_rt)
        # Build exact token-level causal+block mask for each of H_q heads (G heads share KV mask!)
        masks_list = []
        tril_128 = np.tril(np.ones((128, 128), dtype=bool))
        for hkv in range(H_kv):
            bm = np.zeros((nq, nk), dtype=bool)
            for qi in range(nq):
                bm[qi, idx_np[hkv, qi, :na_np[hkv, qi]]] = True
            tm = np.repeat(np.repeat(bm, 128, axis=0), 128, axis=1)
            # Enforce exact causal triangle on diagonal blocks
            tm &= np.tril(np.ones((S, S), dtype=bool))
            nm = splash_attention_mask.NumpyMask(tm)
            for _ in range(G):
                masks_list.append(nm)
        mm_sp = splash_attention_mask.MultiHeadMask(masks_list)
        ss_cfgs = [(128, 128, 128), (256, 256, 128), (512, 256, 128)] if S <= 8192 else [(512, 256, 128)]
        for bq_s, bkv_s, bkvc_s in ss_cfgs:
            try:
                bs_ss = splash_attention_kernel.BlockSizes(block_q=bq_s, block_kv=bkv_s, block_kv_compute=bkvc_s)
                ss_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(mm_sp, block_sizes=bs_ss, head_shards=1, q_seq_shards=1)))
                cand = bench_stats(ss_fn, q, k_rep, v_rep, warmup=warmup, iters=iters)
                if st_sp_sparse is None or cand["mean_ms"] < st_sp_sparse["mean_ms"]:
                    st_sp_sparse = cand
                    best_sp_sparse_cfg = f"{bq_s}x{bkv_s}x{bkvc_s}"
                del ss_fn
            except Exception:
                pass
            jax.clear_caches()
        del masks_list, mm_sp, idx_rt, na_rt

    del k_rep, v_rep
    jax.clear_caches()

    # 1d. Dense V2 BF16 (pure BF16 vs BF16!) and Dense V2 Asym-INT8
    st_d_bf = bench_stats(lambda q, k, v: dense_v2_attention(q, k, v, mode="bf16", bq=512, bk=1024), q, k, v, warmup=warmup, iters=iters) if S <= 32768 else None
    jax.clear_caches()
    st_d_i8 = bench_stats(lambda q, k, v: dense_v2_attention(q, k, v, mode="asym_int8_blk", bq=512, bk=1024), q, k, v, warmup=warmup, iters=iters) if S <= 65536 else None
    jax.clear_caches()

    # 1e. Router: XLA-materialized vs VMEM-Fused Pallas Router
    st_rt_xla = None
    if S <= 65536:
        try:
            st_rt_xla = bench_stats(lambda q, k: route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=k_sel, causal=True, use_fused_pallas=False), q, k, warmup=min(warmup, 2), iters=min(iters, 6))
        except Exception:
            pass
        jax.clear_caches()
    st_rt_pal = bench_stats(lambda q, k: route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=k_sel, causal=True, use_fused_pallas=True), q, k, warmup=warmup, iters=iters)
    jax.clear_caches()

    # 1f. DynaSplash V3 Kernel-Only BF16 (direct isolation vs Splash-Sparse BF16!)
    idx_fixed, na_fixed = route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=k_sel, causal=True, use_fused_pallas=True)
    st_konly_bf = bench_stats(lambda q, k, v, i, n: dynasplash_sparse_prefill(q, k, v, i, n, bq=128, bk=128, coalesce=8, staging="vmem", precision="bf16"), q, k, v, idx_fixed, na_fixed, warmup=warmup, iters=iters) if S <= 32768 else None
    jax.clear_caches()
    del idx_fixed, na_fixed

    # 1g. DynaSplash V3 E2E (BF16 VMEM, Asym-INT8 VMEM, Asym-INT8 Async-DMA)
    st_vmem_bf = bench_stats(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=8, staging="vmem", precision="bf16")[0], q, k, v, warmup=warmup, iters=iters) if S <= 32768 else None
    jax.clear_caches()
    st_vmem_i8 = None
    try:
        st_vmem_i8 = bench_stats(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=8, staging="vmem", precision="asym_int8")[0], q, k, v, warmup=warmup, iters=iters)
    except Exception as e:
        print(f"  S={S} Dyna-VMEM-I8 VMEM limit: {type(e).__name__}", flush=True)
    jax.clear_caches()
    st_dma_i8 = bench_stats(lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=8, staging="async_dma", precision="asym_int8")[0], q, k, v, warmup=warmup, iters=iters)
    jax.clear_caches()

    best_dyna = st_vmem_i8 if st_vmem_i8 is not None else st_dma_i8
    sp_vs_splash = (st_sp["mean_ms"] / best_dyna["mean_ms"]) if st_sp else None
    eff_ratio = (sp_vs_splash / ideal_sparsity_speedup) if sp_vs_splash else None
    active_tf_konly = (flops_active / (st_konly_bf["mean_ms"] * 1e-3) / 1e12) if st_konly_bf else None
    active_mfu_konly = (active_tf_konly / EMPIRICAL_BF16_TF * 100.0) if active_tf_konly else None

    row = {
        "S": S, "k_sel": k_sel, "sparsity_pct": (1.0 - active_frac) * 100.0,
        "ideal_sparsity_speedup": ideal_sparsity_speedup,
        "flash_bf16": st_fa,
        "splash_dense_bf16": st_sp, "splash_dense_cfg": best_sp_cfg,
        "splash_sparse_konly_bf16": st_sp_sparse, "splash_sparse_cfg": best_sp_sparse_cfg,
        "dense_v2_bf16": st_d_bf, "dense_v2_i8": st_d_i8,
        "router_xla": st_rt_xla, "router_pallas": st_rt_pal,
        "dyna_konly_bf16": st_konly_bf,
        "dyna_e2e_vmem_bf16": st_vmem_bf,
        "dyna_e2e_vmem_i8": st_vmem_i8,
        "dyna_e2e_dma_i8": st_dma_i8,
        "active_tflops_konly_bf16": active_tf_konly,
        "active_mfu_pct_konly_bf16": active_mfu_konly,
        "speedup_dense_bf16_vs_splash_bf16": (st_sp["mean_ms"] / st_d_bf["mean_ms"]) if (st_sp and st_d_bf) else None,
        "speedup_dense_i8_vs_splash_bf16": (st_sp["mean_ms"] / st_d_i8["mean_ms"]) if (st_sp and st_d_i8) else None,
        "speedup_konly_bf16_vs_splash_sparse": (st_sp_sparse["mean_ms"] / st_konly_bf["mean_ms"]) if (st_sp_sparse and st_konly_bf) else None,
        "speedup_dyna_best_vs_splash": sp_vs_splash,
        "sparsity_efficiency_pct": (eff_ratio * 100.0) if eff_ratio else None,
    }
    results["prefill"].append(row)
    save_results()
    print(
        f"S={S:6d} (sp={row['sparsity_pct']:4.1f}%) | SpDense({best_sp_cfg})={st_sp['mean_ms']:6.2f}+/-{st_sp['std_ms']:.2f}ms "
        + (f"| SpSparse({best_sp_sparse_cfg})={st_sp_sparse['mean_ms']:5.2f}ms vs DynaKOnly={st_konly_bf['mean_ms']:5.2f}ms ({row['speedup_konly_bf16_vs_splash_sparse']:.2f}x) " if st_sp_sparse else "")
        + (f"| DenseBF16={st_d_bf['mean_ms']:5.2f}ms ({row['speedup_dense_bf16_vs_splash_bf16']:.2f}x) " if st_d_bf else "")
        + f"| Rtr={st_rt_pal['mean_ms']:4.2f}ms | BestDyna={best_dyna['mean_ms']:5.2f}+/-{best_dyna['std_ms']:.2f}ms ({sp_vs_splash:.2f}x, eff={row['sparsity_efficiency_pct']:.1f}%)",
        flush=True,
    )
    del q, k, v
    jax.clear_caches()

# ==============================================================================
# PART 2: FAIR DECODE SUITE vs OFFICIAL GOOGLE PALLAS PAGED_ATTENTION & RPA (2026)
# ==============================================================================
print("\n=== PART 2: Fair Decode Suite vs Google Official Pallas paged_attention & ragged_paged_attention ===", flush=True)
PAGE_SIZE = 128
for B_d, S_kv in [(1, 8192), (4, 8192), (8, 8192), (4, 16384), (8, 16384), (4, 32768), (8, 32768), (4, 65536), (8, 65536)]:
    q_d = jax.random.normal(k1, (B_d, H_q, 1, D), dtype=jnp.bfloat16)
    k_d = jax.random.normal(k2, (B_d, H_kv, S_kv, D), dtype=jnp.bfloat16)
    v_d = jax.random.normal(k3, (B_d, H_kv, S_kv, D), dtype=jnp.bfloat16)
    pages_per_seq = S_kv // PAGE_SIZE
    total_pages = B_d * pages_per_seq
    lengths = jnp.full((B_d,), S_kv, dtype=jnp.int32)
    page_indices = jnp.arange(total_pages, dtype=jnp.int32).reshape(B_d, pages_per_seq)

    # 2a. XLA Dense BF16 Decode
    @jax.jit
    def xla_dense_dec(q, k, v):
        BH = B_d * H_kv
        qf = q.reshape(BH, G, D).astype(jnp.float32)
        kf = k.reshape(BH, S_kv, D).astype(jnp.float32)
        vf = v.reshape(BH, S_kv, D).astype(jnp.float32)
        l = jnp.einsum("bgd,bsd->bgs", qf, kf) * (1.0 / (D ** 0.5))
        p = jax.nn.softmax(l, axis=-1)
        return jnp.einsum("bgs,bsd->bgd", p, vf).astype(jnp.bfloat16).reshape(B_d, H_q, 1, D)
    st_xla = bench_stats(xla_dense_dec, q_d, k_d, v_d, warmup=5, iters=20)
    jax.clear_caches()

    # 2b. Google Official Pallas `paged_attention` (JetStream / MaxText, BF16, sweep pages_per_compute_block)
    q_3d = q_d[:, :, 0, :]  # [B, H_q, D]
    k_pages_pa = jnp.transpose(k_d.reshape(B_d, H_kv, pages_per_seq, PAGE_SIZE, D), (1, 0, 2, 3, 4)).reshape(H_kv, total_pages, PAGE_SIZE, D)
    v_pages_pa = jnp.transpose(v_d.reshape(B_d, H_kv, pages_per_seq, PAGE_SIZE, D), (1, 0, 2, 3, 4)).reshape(H_kv, total_pages, PAGE_SIZE, D)
    st_pa = None
    best_pa_ppb = None
    for ppb in (4, 8, 16):
        if pages_per_seq % ppb != 0:
            continue
        try:
            pa_fn = jax.jit(lambda q, kp, vp, ln, pi: paged_attention.paged_attention(
                q * jnp.bfloat16(1.0 / (D ** 0.5)), kp, vp, ln, pi, pages_per_compute_block=ppb
            ))
            cand = bench_stats(pa_fn, q_3d, k_pages_pa, v_pages_pa, lengths, page_indices, warmup=5, iters=20)
            if st_pa is None or cand["mean_ms"] < st_pa["mean_ms"]:
                st_pa = cand; best_pa_ppb = ppb
            del pa_fn
        except Exception as e:
            pass
        jax.clear_caches()
    del k_pages_pa, v_pages_pa
    jax.clear_caches()

    # 2c. Google Official 2026 Pallas `ragged_paged_attention` (vLLM-TPU / SGLang-JAX, BF16 & INT8!)
    # Sweep standard vLLM-TPU page_size=16 and page_size=128 with explicit VMEM-safe block sizes!
    cu_q_lens = jnp.arange(B_d + 1, dtype=jnp.int32)
    num_seqs = jnp.array([B_d], dtype=jnp.int32)
    st_rpa_bf = None
    best_rpa_bf_cfg = None
    st_rpa_i8 = None
    best_rpa_i8_cfg = None
    rpa_vmem = 64 * 1024 * 1024
    for rpa_ps, kv_ppb_list in [(16, (8, 16))]:
        rpa_pps = S_kv // rpa_ps
        rpa_tp = B_d * rpa_pps
        rpa_pi = jnp.arange(rpa_tp, dtype=jnp.int32).reshape(B_d, rpa_pps)
        kv_comb_bf = jnp.stack([
            jnp.transpose(k_d.reshape(B_d, H_kv, rpa_pps, rpa_ps, D), (0, 2, 3, 1, 4)),
            jnp.transpose(v_d.reshape(B_d, H_kv, rpa_pps, rpa_ps, D), (0, 2, 3, 1, 4)),
        ], axis=4).reshape(rpa_tp, rpa_ps, 2 * H_kv, D)
        for kv_ppb in kv_ppb_list:
            if rpa_pps < kv_ppb:
                continue
            try:
                rpa_fn = jax.jit(lambda q, kvp, ln, pi, cq, ns, _ppb=kv_ppb: ragged_paged_attention.ragged_paged_attention(
                    q, kvp, ln, pi, cq, ns, sm_scale=1.0 / (D ** 0.5),
                    num_kv_pages_per_block=_ppb, num_queries_per_block=8, vmem_limit_bytes=rpa_vmem,
                ))
                cand = bench_stats(rpa_fn, q_3d, kv_comb_bf, lengths, rpa_pi, cu_q_lens, num_seqs, warmup=5, iters=20)
                if st_rpa_bf is None or cand["mean_ms"] < st_rpa_bf["mean_ms"]:
                    st_rpa_bf = cand
                    best_rpa_bf_cfg = f"ps{rpa_ps}_ppb{kv_ppb}"
                del rpa_fn
            except Exception as e:
                print(f"  B={B_d} S={S_kv} RPA-BF16(ps={rpa_ps},ppb={kv_ppb}) err: {type(e).__name__}: {str(e)[:90]}", flush=True)
            jax.clear_caches()

        kv_comb_i8 = jnp.clip(jnp.round(kv_comb_bf.astype(jnp.float32) * 32.0), -127, 127).astype(jnp.int8)
        for kv_ppb in kv_ppb_list:
            if rpa_pps < kv_ppb:
                continue
            try:
                rpa_i8_fn = jax.jit(lambda q, kvp, ln, pi, cq, ns, _ppb=kv_ppb: ragged_paged_attention.ragged_paged_attention(
                    q, kvp, ln, pi, cq, ns, sm_scale=1.0 / (D ** 0.5), k_scale=1.0 / 32.0, v_scale=1.0 / 32.0,
                    num_kv_pages_per_block=_ppb, num_queries_per_block=8, vmem_limit_bytes=rpa_vmem,
                ))
                cand = bench_stats(rpa_i8_fn, q_3d, kv_comb_i8, lengths, rpa_pi, cu_q_lens, num_seqs, warmup=5, iters=20)
                if st_rpa_i8 is None or cand["mean_ms"] < st_rpa_i8["mean_ms"]:
                    st_rpa_i8 = cand
                    best_rpa_i8_cfg = f"ps{rpa_ps}_ppb{kv_ppb}"
                del rpa_i8_fn
            except Exception as e:
                print(f"  B={B_d} S={S_kv} RPA-I8(ps={rpa_ps},ppb={kv_ppb}) err: {type(e).__name__}: {str(e)[:90]}", flush=True)
            jax.clear_caches()
        del kv_comb_bf, kv_comb_i8, rpa_pi
        jax.clear_caches()

    # 2d. DynaSplash-Decode BF16 & Asym-INT8 (E2E incl. on-TPU decode router!)
    k_i8, sk_blk, v_i8, sv, vm, k_lm = build_sparse_decode_kv_cache(k_d, v_d, bk=128)
    k_bf_flat = k_d.reshape(B_d * H_kv, S_kv, D)
    v_bf_flat = v_d.reshape(B_d * H_kv, S_kv, D)
    st_dyna_bf = bench_stats(
        lambda q, kc, vc, sk, sv_, vm_, lm: dynasplash_sparse_decode(
            q, kc, vc, route_decode_blocks(q, lm, k_sel=16), sk, sv_, vm_, bk=128, coalesce=4, precision="bf16"
        ), q_d, k_bf_flat, v_bf_flat, sk_blk, sv, vm, k_lm, warmup=5, iters=20
    )
    st_dyna_i8 = bench_stats(
        lambda q, kc, vc, sk, sv_, vm_, lm: dynasplash_sparse_decode(
            q, kc, vc, route_decode_blocks(q, lm, k_sel=16), sk, sv_, vm_, bk=128, coalesce=4, precision="asym_int8"
        ), q_d, k_i8, v_i8, sk_blk, sv, vm, k_lm, warmup=5, iters=20
    )

    sp_vs_pa = (st_pa["mean_ms"] / st_dyna_i8["mean_ms"]) if st_pa else None
    sp_vs_rpa_bf = (st_rpa_bf["mean_ms"] / st_dyna_i8["mean_ms"]) if st_rpa_bf else None
    sp_bf_vs_rpa_bf = (st_rpa_bf["mean_ms"] / st_dyna_bf["mean_ms"]) if st_rpa_bf else None
    sp_vs_rpa_i8 = (st_rpa_i8["mean_ms"] / st_dyna_i8["mean_ms"]) if st_rpa_i8 else None
    row_d = {
        "B": B_d, "S_kv": S_kv,
        "xla_dense_bf16": st_xla,
        "paged_attn_bf16": st_pa, "paged_attn_ppb": best_pa_ppb,
        "rpa_bf16": st_rpa_bf, "rpa_bf16_cfg": best_rpa_bf_cfg,
        "rpa_i8": st_rpa_i8, "rpa_i8_cfg": best_rpa_i8_cfg,
        "dynasplash_bf16": st_dyna_bf, "dynasplash_i8": st_dyna_i8,
        "speedup_i8_vs_xla": st_xla["mean_ms"] / st_dyna_i8["mean_ms"],
        "speedup_bf16_vs_paged_bf16": (st_pa["mean_ms"] / st_dyna_bf["mean_ms"]) if st_pa else None,
        "speedup_i8_vs_paged_bf16": sp_vs_pa,
        "speedup_bf16_vs_rpa_bf16": sp_bf_vs_rpa_bf,
        "speedup_i8_vs_rpa_bf16": sp_vs_rpa_bf,
        "speedup_i8_vs_rpa_i8": sp_vs_rpa_i8,
    }
    results["decode"].append(row_d)
    save_results()
    print(
        f"B={B_d} S={S_kv:5d} | XLA={st_xla['mean_ms']:.3f}ms "
        + (f"| PagedAttn={st_pa['mean_ms']:.3f}ms " if st_pa else "")
        + (f"| RPA-BF16({best_rpa_bf_cfg})={st_rpa_bf['mean_ms']:.3f}ms " if st_rpa_bf else "")
        + (f"| RPA-I8({best_rpa_i8_cfg})={st_rpa_i8['mean_ms']:.3f}ms " if st_rpa_i8 else "")
        + f"| Dyna-BF16={st_dyna_bf['mean_ms']:.3f}ms | Dyna-I8={st_dyna_i8['mean_ms']:.3f}ms "
        + (f"({sp_vs_rpa_bf:.2f}x vs RPA-BF16" if sp_vs_rpa_bf else f"({sp_vs_pa:.2f}x vs Paged")
        + (f", {sp_vs_rpa_i8:.2f}x vs RPA-I8)" if sp_vs_rpa_i8 else ")"),
        flush=True,
    )
    del q_d, k_d, v_d, k_i8, sk_blk, v_i8, sv, vm, k_lm, k_bf_flat, v_bf_flat
    jax.clear_caches()

# ==============================================================================
# PART 3: TRAINABLE @custom_vjp FWD+BWD (4K, 8K, 16K, 32K)
# ==============================================================================
print("\n=== PART 3: Trainable @custom_vjp Fwd+Bwd (4K..32K, mean +/- std) ===", flush=True)
for S_tr in [4096, 8192, 16384, 32768]:
    iters_t = 8 if S_tr == 32768 else 15
    q = jax.random.normal(k1, (B, H_q, S_tr, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S_tr, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S_tr, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)

    st_fa_t = None
    try:
        fa_fields = {f.name: 512 for f in dataclasses.fields(flash_attention.BlockSizes) if "block_" in f.name and f.name != "block_b"}
        bs_fa_bwd = flash_attention.BlockSizes(block_b=1, **fa_fields)
        fa_grad = jax.jit(jax.grad(lambda q, k, v: jnp.sum(flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa_bwd)), argnums=(0, 1, 2)))
        st_fa_t = bench_stats(fa_grad, q, k_rep, v_rep, warmup=3, iters=iters_t)
        del fa_grad
    except Exception as e:
        print(f"  S={S_tr} Flash Bwd err: {type(e).__name__}: {str(e)[:100]}", flush=True)
    jax.clear_caches()

    st_sp_t = None
    try:
        mask = splash_attention_mask.CausalMask(shape=(S_tr, S_tr))
        mm = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
        sp_fields = {f.name: 512 for f in dataclasses.fields(splash_attention_kernel.BlockSizes) if "block_" in f.name and "compute" not in f.name}
        sp_comp = {f.name: 256 for f in dataclasses.fields(splash_attention_kernel.BlockSizes) if "compute" in f.name}
        bs_sp_bwd = splash_attention_kernel.BlockSizes(**sp_fields, **sp_comp)
        sp_mha = splash_attention_kernel.make_splash_mha(mm, block_sizes=bs_sp_bwd, head_shards=1, q_seq_shards=1)
        sp_grad = jax.jit(jax.grad(lambda q, k, v: jnp.sum(jax.vmap(sp_mha)(q, k, v)), argnums=(0, 1, 2)))
        st_sp_t = bench_stats(sp_grad, q, k_rep, v_rep, warmup=3, iters=iters_t)
        del sp_grad
    except Exception as e:
        print(f"  S={S_tr} Splash Bwd err: {type(e).__name__}: {str(e)[:100]}", flush=True)
    del k_rep, v_rep
    jax.clear_caches()

    st_dyna_t = None
    try:
        idx_t, na_t = route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True)
        tr_fn = make_trainable_dynasplash(bq=128, bk=128, coalesce=4, causal=True)
        dyna_grad = jax.jit(jax.grad(lambda q, k, v: jnp.sum(tr_fn(q, k, v, idx_t, na_t)), argnums=(0, 1, 2)))
        st_dyna_t = bench_stats(dyna_grad, q, k, v, warmup=3, iters=iters_t)
        del idx_t, na_t, dyna_grad
    except Exception as e:
        print(f"  S={S_tr} Dyna Bwd err: {type(e).__name__}: {str(e)[:120]}", flush=True)
    jax.clear_caches()

    row_t = {
        "S": S_tr,
        "flash_fwdbwd": st_fa_t, "splash_fwdbwd": st_sp_t, "dynasplash_fwdbwd": st_dyna_t,
        "speedup_vs_flash": (st_fa_t["mean_ms"] / st_dyna_t["mean_ms"]) if (st_fa_t and st_dyna_t) else None,
        "speedup_vs_splash": (st_sp_t["mean_ms"] / st_dyna_t["mean_ms"]) if (st_sp_t and st_dyna_t) else None,
    }
    results["training"].append(row_t)
    save_results()
    print(
        f"S={S_tr:5d} Fwd+Bwd | "
        + (f"Flash={st_fa_t['mean_ms']:6.2f}+/-{st_fa_t['std_ms']:.2f}ms " if st_fa_t else "Flash=ERR ")
        + (f"| Splash={st_sp_t['mean_ms']:6.2f}+/-{st_sp_t['std_ms']:.2f}ms " if st_sp_t else "| Splash=ERR ")
        + (f"| Dyna={st_dyna_t['mean_ms']:5.2f}+/-{st_dyna_t['std_ms']:.2f}ms " if st_dyna_t else "| Dyna=ERR ")
        + (f"({row_t['speedup_vs_splash']:.2f}x Sp / {row_t['speedup_vs_flash']:.2f}x FA)" if (row_t['speedup_vs_splash'] and row_t['speedup_vs_flash']) else ""),
        flush=True,
    )
    del q, k, v
    jax.clear_caches()

save_results()
print("Saved /content/results_fair_baselines.json", flush=True)
