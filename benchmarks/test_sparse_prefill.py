"""Verify Exact Correctness & Benchmark DynaSplash E2E + Dense V2 vs Google Flash/Splash on TPU v5e-1."""
import sys, time, json
sys.path.insert(0, "/content")

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import flash_attention
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_kernel,
    splash_attention_mask,
)
from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_sparse_prefill, dynasplash_e2e
from dynasplash.router import route_dynamic_blocks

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

def exact_sparse_reference(q, k, v, block_indices, num_active, bq=128, bk=128, causal=True):
    """Ground-truth FP32 dense-masked reference using the EXACT same sparse block schedule."""
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_kv = k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nq, nk = S_q // bq, S_kv // bk
    K_max = block_indices.shape[2]

    # Build exact [BH, nq, nk] boolean block mask from (block_indices, num_active)
    slot = jnp.arange(K_max)[None, None, :]
    valid_slot = slot < num_active[:, :, None]  # [BH, nq, K_max]
    block_mask = jnp.zeros((BH, nq, nk), dtype=jnp.bool_)
    bh_idx = jnp.arange(BH)[:, None, None]
    q_idx = jnp.arange(nq)[None, :, None]
    block_mask = block_mask.at[bh_idx, q_idx, block_indices].max(valid_slot)
    # Expand to token-level [B, H_kv, 1, S_q, S_kv]
    tok_mask = jnp.repeat(jnp.repeat(block_mask, bq, axis=1), bk, axis=2).reshape(B, H_kv, 1, S_q, S_kv)
    if causal:
        c_mask = jnp.tril(jnp.ones((S_q, S_kv), dtype=jnp.bool_))
        tok_mask = tok_mask & c_mask[None, None, None, :, :]

    qf = q.reshape(B, H_kv, G, S_q, D).astype(jnp.float32)
    kf = k[:, :, None, :, :].astype(jnp.float32)
    vf = v[:, :, None, :, :].astype(jnp.float32)
    logits = jnp.einsum("bhgqd,bhgkd->bhgqk", qf, kf) * (1.0 / (D ** 0.5))
    logits = jnp.where(tok_mask, logits, -1e30)
    probs = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bhgqk,bhgkd->bhgqd", probs, vf)
    return out.reshape(B, H_q, S_q, D).astype(jnp.bfloat16)

print("=== 1. Exact Correctness Verification (Fixed Top-K AND Adaptive Ragged Sparsity, S=2048) ===", flush=True)
key = jax.random.PRNGKey(7)
B, H_q, H_kv, S_test, D = 1, 32, 8, 2048, 128
k1, k2, k3 = jax.random.split(key, 3)
q_t = jax.random.normal(k1, (B, H_q, S_test, D), dtype=jnp.bfloat16)
k_t = jax.random.normal(k2, (B, H_kv, S_test, D), dtype=jnp.bfloat16)
v_t = jax.random.normal(k3, (B, H_kv, S_test, D), dtype=jnp.bfloat16)

for tau_name, tau_val in [("Fixed Top-K (k=7, non-mult of C!)", None), ("Adaptive Ragged CDF (tau=0.85)", 0.85)]:
    idx, cnt = route_dynamic_blocks(q_t, k_t, bq=128, bk=128, k_sel=7, n_sink=1, n_local=2, causal=True, adaptive_tau=tau_val, k_min=3)
    ref_sp = exact_sparse_reference(q_t, k_t, v_t, idx, cnt, bq=128, bk=128, causal=True)
    print(f"\n  Case: {tau_name} | mean active blocks = {float(jnp.mean(cnt)):.2f} / 16", flush=True)
    for stag in ["vmem", "async_dma"]:
        for prec in ["bf16", "asym_int8"]:
            for C_val in [1, 4]:
                out = dynasplash_sparse_prefill(
                    q_t, k_t, v_t, idx, cnt, bq=128, bk=128, coalesce=C_val,
                    causal=True, staging=stag, precision=prec,
                )
                err_max = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref_sp.astype(jnp.float32))))
                rmse = float(jnp.sqrt(jnp.mean((out.astype(jnp.float32) - ref_sp.astype(jnp.float32)) ** 2)))
                cs = cosine_sim(out, ref_sp)
                print(
                    f"    staging={stag:9s} prec={prec:9s} C={C_val} | CosSim={cs:.6f} | RMSE={rmse:.5f} | MaxErr={err_max:.4f}",
                    flush=True,
                )

print("\n=== 2. Verified Dense V2 (Exact diag_cnt fix) vs Google Flash & Splash (S=4K..32K, GQA 32/8) ===", flush=True)
# First verify dense V2 accuracy at S=2048!
k_rep_t = jnp.repeat(k_t, H_q // H_kv, axis=1)
v_rep_t = jnp.repeat(v_t, H_q // H_kv, axis=1)
ref_dense = flash_attention.flash_attention(q_t, k_rep_t, v_rep_t, causal=True, sm_scale=1.0/(D**0.5))
for m in ["bf16", "asym_int8_row", "asym_int8_blk"]:
    od = dense_v2_attention(q_t, k_t, v_t, mode=m, causal=True, bq=512, bk=1024)
    print(f"  Dense V2 accuracy ({m:14s}, 512x1024): CosSim={cosine_sim(od, ref_dense):.6f}, RMSE={float(jnp.sqrt(jnp.mean((od.astype(jnp.float32)-ref_dense.astype(jnp.float32))**2))):.5f}", flush=True)

print("\n=== 3. Main Scaling Benchmark: DynaSplash V2 E2E (Router+Kernel) vs Dense V2 vs Google Splash ===", flush=True)
print("Config: B=1, H_q=32, H_kv=8 (GQA G=4), D=128, Causal, bq=128, bk=128, C=8 (512x1024 Super-Tile), K=16", flush=True)
for S in [4096, 8192, 16384, 32768, 65536]:
    q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, H_q // H_kv, axis=1)
    v_rep = jnp.repeat(v, H_q // H_kv, axis=1)

    # Google Tuned SplashAttention (static mask ONLY, excluding CPU process_mask!)
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    multi_mask = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
    bs_sp = splash_attention_kernel.BlockSizes(block_q=1024, block_kv=512, block_kv_compute=256)
    sp_fn = jax.jit(jax.vmap(splash_attention_kernel.make_splash_mha(multi_mask, block_sizes=bs_sp, head_shards=1, q_seq_shards=1)))
    dt_sp, _ = bench(sp_fn, q, k_rep, v_rep, iters=6 if S == 65536 else 12)

    # Dense V2 (0% sparsity, E2E incl. quant) - note BF16 VMEM fits <=32K; INT8 VMEM fits 64K (only 16 MiB)!
    dt_d_i8, _ = bench(lambda q, k, v: dense_v2_attention(q, k, v, mode="asym_int8_blk", bq=512, bk=1024), q, k, v, iters=6 if S == 65536 else 12)

    # DynaSplash V2 E2E (1D Compact SMEM + C=8 Super-Tile + On-TPU Router!)
    dt_router, _ = bench(lambda q, k: route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True), q, k)
    dt_e2e_vmem_i8, _ = bench(
        lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="asym_int8")[0],
        q, k, v,
    )
    dt_e2e_dma_i8, _ = bench(
        lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="async_dma", precision="asym_int8")[0],
        q, k, v,
    )
    if S <= 32768:
        dt_e2e_vmem_bf16, _ = bench(
            lambda q, k, v: dynasplash_e2e(q, k, v, bq=128, bk=128, k_sel=16, coalesce=8, staging="vmem", precision="bf16")[0],
            q, k, v,
        )
        bf16_str = f"{dt_e2e_vmem_bf16*1e3:5.2f}ms ({dt_sp/dt_e2e_vmem_bf16:5.2f}x)"
    else:
        bf16_str = "   VMEM>64M  "

    print(
        f"S={S:5d} | Splash(static): {dt_sp*1e3:7.2f}ms "
        f"| DenseV2-I8: {dt_d_i8*1e3:7.2f}ms ({dt_sp/dt_d_i8:.2f}x) "
        f"| Router: {dt_router*1e3:5.2f}ms "
        f"| Dyna-VMEM-BF16: {bf16_str} "
        f"| Dyna-VMEM-I8: {dt_e2e_vmem_i8*1e3:5.2f}ms ({dt_sp/dt_e2e_vmem_i8:6.2f}x) "
        f"| Dyna-DMA-I8: {dt_e2e_dma_i8*1e3:5.2f}ms ({dt_sp/dt_e2e_dma_i8:6.2f}x)",
        flush=True,
    )
