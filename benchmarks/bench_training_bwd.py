"""Verify Exact Gradients (dQ, dK, dV) & Benchmark Trainable DynaSplash Fwd+Bwd on TPU v5e-1."""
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
from dynasplash.kernels.sparse_backward import make_trainable_dynasplash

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
    return (time.perf_counter() - t0) / iters, out

def cosine_sim(a, b):
    a = a.astype(jnp.float32).reshape(-1)
    b = b.astype(jnp.float32).reshape(-1)
    return float(jnp.dot(a, b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12))

print("=== 1. Exact Gradient Verification (dQ, dK, dV) vs JAX Autograd Dense-Masked FP32 Reference ===", flush=True)
key = jax.random.PRNGKey(99)
k1, k2, k3, k4 = jax.random.split(key, 4)
B, H_q, H_kv, S_t, D = 1, 16, 4, 1024, 128
G = H_q // H_kv
q_t = jax.random.normal(k1, (B, H_q, S_t, D), dtype=jnp.bfloat16) * 0.5
k_t = jax.random.normal(k2, (B, H_kv, S_t, D), dtype=jnp.bfloat16) * 0.5
v_t = jax.random.normal(k3, (B, H_kv, S_t, D), dtype=jnp.bfloat16) * 0.5
do_t = jax.random.normal(k4, (B, H_q, S_t, D), dtype=jnp.bfloat16) * 0.5

idx_t, cnt_t = route_dynamic_blocks(q_t, k_t, bq=128, bk=128, k_sel=5, n_sink=1, n_local=2, causal=True)
trainable_fn = make_trainable_dynasplash(bq=128, bk=128, coalesce=4, causal=True)

# Exact FP32 reference loss & autograd
def ref_loss(q, k, v):
    BH = B * H_kv
    nq, nk = S_t // 128, S_t // 128
    K_max = idx_t.shape[2]
    valid = jnp.arange(K_max)[None, None, :] < cnt_t[:, :, None]
    bmask = jnp.zeros((BH, nq, nk), dtype=jnp.bool_)
    bmask = bmask.at[jnp.arange(BH)[:, None, None], jnp.arange(nq)[None, :, None], idx_t].max(valid)
    tmask = jnp.repeat(jnp.repeat(bmask, 128, axis=1), 128, axis=2).reshape(B, H_kv, 1, S_t, S_t)
    tmask = tmask & jnp.tril(jnp.ones((S_t, S_t), dtype=jnp.bool_))[None, None, None, :, :]
    qf = q.reshape(B, H_kv, G, S_t, D).astype(jnp.float32)
    kf = k[:, :, None, :, :].astype(jnp.float32)
    vf = v[:, :, None, :, :].astype(jnp.float32)
    logits = jnp.einsum("bhgqd,bhgkd->bhgqk", qf, kf) * (1.0 / (D ** 0.5))
    logits = jnp.where(tmask, logits, -1e30)
    probs = jax.nn.softmax(logits, axis=-1)
    out = jnp.einsum("bhgqk,bhgkd->bhgqd", probs, vf).reshape(B, H_q, S_t, D)
    return jnp.sum(out * do_t.astype(jnp.float32))

def our_loss(q, k, v):
    out = trainable_fn(q, k, v, idx_t, cnt_t)
    return jnp.sum(out.astype(jnp.float32) * do_t.astype(jnp.float32))

dq_ref, dk_ref, dv_ref = jax.grad(ref_loss, argnums=(0, 1, 2))(q_t, k_t, v_t)
dq_our, dk_our, dv_our = jax.grad(our_loss, argnums=(0, 1, 2))(q_t, k_t, v_t)

for name, ref_g, our_g in [("dQ", dq_ref, dq_our), ("dK", dk_ref, dk_our), ("dV", dv_ref, dv_our)]:
    cs = cosine_sim(ref_g, our_g)
    rel_l2 = float(jnp.linalg.norm((our_g - ref_g).astype(jnp.float32)) / (jnp.linalg.norm(ref_g.astype(jnp.float32)) + 1e-12))
    print(f"  Grad {name}: CosSim={cs:.6f} | Rel-L2={rel_l2:.5f}", flush=True)

print("\n=== 2. Forward + Backward Training Step Benchmark (H_q=32, H_kv=8, D=128, K_sel=16) ===", flush=True)
H_q, H_kv = 32, 8
G = H_q // H_kv
results = []
for S in [4096, 8192, 16384]:
    q = jax.random.normal(k1, (1, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (1, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (1, H_kv, S, D), dtype=jnp.bfloat16)
    k_rep = jnp.repeat(k, G, axis=1)
    v_rep = jnp.repeat(v, G, axis=1)

    # Baseline 1: Google Official Tuned FlashAttention Fwd+Bwd (all fwd+bwd blocks = 512)
    bs_fa = flash_attention.BlockSizes(
        **{
            fname: (1 if "block_b" in fname else 512)
            for fname in flash_attention.BlockSizes.__dataclass_fields__
        }
    )
    def fa_step(q, k, v):
        def loss(q, k, v):
            return jnp.sum(flash_attention.flash_attention(q, k, v, causal=True, sm_scale=1.0/(D**0.5), block_sizes=bs_fa))
        return jax.value_and_grad(loss, argnums=(0, 1, 2))(q, k, v)
    fa_jit = jax.jit(fa_step)
    dt_fa, _ = bench(fa_jit, q, k_rep, v_rep)

    # Baseline 2: Google Official Tuned SplashAttention Fwd+Bwd (static causal)
    mask = splash_attention_mask.CausalMask(shape=(S, S))
    multi_mask = splash_attention_mask.MultiHeadMask([mask for _ in range(H_q)])
    bs_sp = splash_attention_kernel.BlockSizes(
        block_q=512, block_kv=512, block_kv_compute=256,
        block_q_dkv=512, block_kv_dkv=512, block_kv_dkv_compute=256,
        block_q_dq=512, block_kv_dq=512,
    )
    sp_mha = jax.vmap(splash_attention_kernel.make_splash_mha(multi_mask, block_sizes=bs_sp, head_shards=1, q_seq_shards=1))
    def sp_step(q, k, v):
        return jax.value_and_grad(lambda q, k, v: jnp.sum(sp_mha(q, k, v)), argnums=(0, 1, 2))(q, k, v)
    sp_jit = jax.jit(sp_step)
    dt_sp, _ = bench(sp_jit, q, k_rep, v_rep)

    # Ours: Trainable DynaSplash Fwd+Bwd (including On-TPU Router + On-TPU Graph Inversion + Atomic-Free dK/dV!)
    tr_fn = make_trainable_dynasplash(bq=128, bk=128, coalesce=4, causal=True)
    def our_step(q, k, v):
        idx, cnt = route_dynamic_blocks(q, k, bq=128, bk=128, k_sel=16, causal=True)
        return jax.value_and_grad(lambda q, k, v: jnp.sum(tr_fn(q, k, v, idx, cnt)), argnums=(0, 1, 2))(q, k, v)
    our_jit = jax.jit(our_step)
    dt_our, _ = bench(our_jit, q, k, v)

    row = {
        "S": S, "flash_fwdbwd_ms": dt_fa * 1e3, "splash_fwdbwd_ms": dt_sp * 1e3,
        "dynasplash_fwdbwd_ms": dt_our * 1e3,
        "speedup_vs_flash": dt_fa / dt_our, "speedup_vs_splash": dt_sp / dt_our,
    }
    results.append(row)
    print(
        f"S={S:5d} | Flash Fwd+Bwd: {dt_fa*1e3:7.2f}ms | Splash Fwd+Bwd: {dt_sp*1e3:7.2f}ms "
        f"| DynaSplash Fwd+Bwd (K=16): {dt_our*1e3:7.2f}ms ({dt_sp/dt_our:.2f}x vs Splash, {dt_fa/dt_our:.2f}x vs Flash)",
        flush=True,
    )

with open("/content/results_training_bwd.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved /content/results_training_bwd.json", flush=True)
