"""Verify & Benchmark DynaSplash-Decode (Long-Context GQA-Packed Dynamic Sparse Decode) on TPU v5e-1."""
import sys, time, json
sys.path.insert(0, "/content")

import jax
import jax.numpy as jnp
from dynasplash.kernels.sparse_decode import (
    build_sparse_decode_kv_cache,
    route_decode_blocks,
    dynasplash_sparse_decode,
)

def bench(fn, *args, warmup=5, iters=30):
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

@jax.jit
def dense_decode_xla(q, k, v):
    # q: [B, H_q, 1, D], k/v: [B, H_kv, S_kv, D]
    B, H_q, _, D = q.shape
    H_kv = k.shape[1]
    G = H_q // H_kv
    qg = q.reshape(B, H_kv, G, 1, D)
    logits = jnp.einsum("bhgqd,bhkd->bhgqk", qg, k, preferred_element_type=jnp.float32) * (1.0 / (D ** 0.5))
    probs = jax.nn.softmax(logits, axis=-1).astype(jnp.bfloat16)
    out = jnp.einsum("bhgqk,bhkd->bhgqd", probs, v, preferred_element_type=jnp.float32)
    return out.reshape(B, H_q, 1, D).astype(jnp.bfloat16)

def exact_sparse_decode_ref(q, k, v, block_indices, bk=128):
    B, H_q, _, D = q.shape
    H_kv, S_kv = k.shape[1], k.shape[2]
    G = H_q // H_kv
    BH = B * H_kv
    nk = S_kv // bk
    k_blks = k.reshape(BH, nk, bk, D).astype(jnp.float32)
    v_blks = v.reshape(BH, nk, bk, D).astype(jnp.float32)
    # Gather selected blocks: [BH, K_sel, bk, D]
    bh_i = jnp.arange(BH)[:, None]
    k_sel_t = k_blks[bh_i, block_indices].reshape(BH, -1, D)
    v_sel_t = v_blks[bh_i, block_indices].reshape(BH, -1, D)
    qg = q.reshape(BH, G, D).astype(jnp.float32)
    logits = jnp.einsum("bgd,bsd->bgs", qg, k_sel_t) * (1.0 / (D ** 0.5))
    probs = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bgs,bsd->bgd", probs, v_sel_t)
    return out.reshape(B, H_q, 1, D).astype(jnp.bfloat16)

print("=== 1. Decode Accuracy Validation (B=4, H_q=32, H_kv=8, S_kv=8192, K_sel=16) ===", flush=True)
key = jax.random.PRNGKey(123)
k1, k2, k3 = jax.random.split(key, 3)
B_t, H_q, H_kv, S_t, D = 4, 32, 8, 8192, 128
q_t = jax.random.normal(k1, (B_t, H_q, 1, D), dtype=jnp.bfloat16)
k_t = jax.random.normal(k2, (B_t, H_kv, S_t, D), dtype=jnp.bfloat16)
v_t = jax.random.normal(k3, (B_t, H_kv, S_t, D), dtype=jnp.bfloat16)

k_i8, sk_blk, v_i8, sv, v_mean, k_land = build_sparse_decode_kv_cache(k_t, v_t, bk=128)
idx_t = route_decode_blocks(q_t, k_land, k_sel=16, n_sink=1, n_local=2)
ref_t = exact_sparse_decode_ref(q_t, k_t, v_t, idx_t, bk=128)

k_bf16_flat = k_t.reshape(B_t * H_kv, S_t, D)
v_bf16_flat = v_t.reshape(B_t * H_kv, S_t, D)
out_bf16 = dynasplash_sparse_decode(q_t, k_bf16_flat, v_bf16_flat, idx_t, sk_blk, sv, v_mean, bk=128, coalesce=4, precision="bf16")
out_i8 = dynasplash_sparse_decode(q_t, k_i8, v_i8, idx_t, sk_blk, sv, v_mean, bk=128, coalesce=4, precision="asym_int8")

for name, out in [("Decode BF16", out_bf16), ("Decode Asym-INT8", out_i8)]:
    cs = cosine_sim(out, ref_t)
    rmse = float(jnp.sqrt(jnp.mean((out.astype(jnp.float32) - ref_t.astype(jnp.float32)) ** 2)))
    print(f"  {name:18s} | CosSim={cs:.6f} | RMSE={rmse:.5f}", flush=True)

print("\n=== 2. Long-Context Decode Scaling Benchmark (H_q=32, H_kv=8, G=4, D=128, K_sel=16 -> 2048 tok) ===", flush=True)
results = []
for B, S_kv in [(1, 16384), (4, 16384), (8, 16384), (4, 32768), (8, 32768), (4, 65536), (8, 65536)]:
    q = jax.random.normal(k1, (B, H_q, 1, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S_kv, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S_kv, D), dtype=jnp.bfloat16)
    k_i8, sk_blk, v_i8, sv, v_mean, k_land = build_sparse_decode_kv_cache(k, v, bk=128)
    k_bf16_f = k.reshape(B * H_kv, S_kv, D)
    v_bf16_f = v.reshape(B * H_kv, S_kv, D)

    dt_dense, _ = bench(dense_decode_xla, q, k, v)

    e2e_bf16 = jax.jit(lambda q, kf, vf, kl, sk, sv, vm: dynasplash_sparse_decode(
        q, kf, vf, route_decode_blocks(q, kl, k_sel=16), sk, sv, vm, bk=128, coalesce=4, precision="bf16"
    ))
    e2e_i8 = jax.jit(lambda q, ki, vi, kl, sk, sv, vm: dynasplash_sparse_decode(
        q, ki, vi, route_decode_blocks(q, kl, k_sel=16), sk, sv, vm, bk=128, coalesce=4, precision="asym_int8"
    ))
    dt_route, _ = bench(lambda q, kl: route_decode_blocks(q, kl, k_sel=16), q, k_land)
    dt_sp_bf16, _ = bench(e2e_bf16, q, k_bf16_f, v_bf16_f, k_land, sk_blk, sv, v_mean)
    dt_sp_i8, _ = bench(e2e_i8, q, k_i8, v_i8, k_land, sk_blk, sv, v_mean)

    kv_mb_bf16 = (k.nbytes + v.nbytes) / 1e6
    kv_mb_i8 = (k_i8.nbytes + v_i8.nbytes) / 1e6
    row = {
        "B": B, "S_kv": S_kv, "kv_mb_bf16": kv_mb_bf16, "kv_mb_i8": kv_mb_i8,
        "dense_xla_ms": dt_dense * 1e3,
        "router_ms": dt_route * 1e3,
        "dynasplash_bf16_ms": dt_sp_bf16 * 1e3,
        "dynasplash_i8_ms": dt_sp_i8 * 1e3,
        "speedup_bf16": dt_dense / dt_sp_bf16,
        "speedup_i8": dt_dense / dt_sp_i8,
    }
    results.append(row)
    print(
        f"B={B:2d}, S_kv={S_kv:5d} (KV: {kv_mb_bf16:6.0f}->{kv_mb_i8:5.0f}MB) | "
        f"Dense-XLA: {dt_dense*1e3:6.3f}ms | Router: {dt_route*1e3:5.3f}ms | "
        f"Dyna-BF16: {dt_sp_bf16*1e3:6.3f}ms ({dt_dense/dt_sp_bf16:5.2f}x) | "
        f"Dyna-I8: {dt_sp_i8*1e3:6.3f}ms ({dt_dense/dt_sp_i8:5.2f}x)",
        flush=True,
    )
    del q, k, v, k_i8, sk_blk, v_i8, sv, v_mean, k_land, k_bf16_f, v_bf16_f
    jax.clear_caches()

with open("/content/results_decode.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved /content/results_decode.json", flush=True)
