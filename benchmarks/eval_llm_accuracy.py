"""Real Pretrained LLM End-to-End Evaluation (Qwen2.5-1.5B-Instruct, 28 Layers, GQA G=6, D=128) on TPU v5e-1.

Evaluates:
1. Real Long-Context Perplexity (PPL), Next-Token KL-Divergence, Top-1 Token Match (%),
   and End-to-End 28-Layer Prefill Latency on S=4096 & S=8192 real prose!
2. Long-Context Needle-in-a-Haystack (NIAH) Exact Passkey Retrieval across 5 context depths
   (10%, 30%, 50%, 70%, 90%) at S=8192: comparing Full BF16, Dense Asym-INT8 (No-Smooth vs Dual-Smooth),
   Mean-Only Sparse Router (MoBA-style), and DynaSplash Dual-Envelope Strided-Probe Sparse (BF16 & Asym-INT8)!
"""
import sys, time, json, math, gc
sys.path.insert(0, "/content")

import numpy as np
import jax
import jax.numpy as jnp
from transformers import AutoModelForCausalLM, AutoTokenizer

from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_e2e

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
print(f"=== Loading Pretrained {MODEL_ID} onto TPU v5e-1 ===", flush=True)
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype="bfloat16")
cfg = hf_model.config
print(
    f"Loaded in {time.perf_counter()-t0:.1f}s | layers={cfg.num_hidden_layers}, "
    f"H_q={cfg.num_attention_heads}, H_kv={cfg.num_key_value_heads}, "
    f"D={cfg.hidden_size // cfg.num_attention_heads}, rope_theta={getattr(cfg, 'rope_theta', 1e6)}",
    flush=True,
)

# Convert HF weights cleanly to JAX BF16 arrays on TPU v5e-1 (fits easily in 16 GB HBM: ~3.1 GB!)
def to_jax(t):
    return jnp.asarray(t.detach().float().numpy(), dtype=jnp.bfloat16)

sd = hf_model.state_dict()
embed_w = to_jax(sd["model.embed_tokens.weight"])  # [V, H]
final_norm_w = to_jax(sd["model.norm.weight"])
lm_head_w = embed_w if getattr(cfg, "tie_word_embeddings", True) else to_jax(sd["lm_head.weight"])

layers = []
for i in range(cfg.num_hidden_layers):
    p = f"model.layers.{i}"
    layers.append({
        "ln1": to_jax(sd[f"{p}.input_layernorm.weight"]),
        "wq": to_jax(sd[f"{p}.self_attn.q_proj.weight"]).T,
        "bq": to_jax(sd[f"{p}.self_attn.q_proj.bias"]),
        "wk": to_jax(sd[f"{p}.self_attn.k_proj.weight"]).T,
        "bk": to_jax(sd[f"{p}.self_attn.k_proj.bias"]),
        "wv": to_jax(sd[f"{p}.self_attn.v_proj.weight"]).T,
        "bv": to_jax(sd[f"{p}.self_attn.v_proj.bias"]),
        "wo": to_jax(sd[f"{p}.self_attn.o_proj.weight"]).T,
        "ln2": to_jax(sd[f"{p}.post_attention_layernorm.weight"]),
        "wgate": to_jax(sd[f"{p}.mlp.gate_proj.weight"]).T,
        "wup": to_jax(sd[f"{p}.mlp.up_proj.weight"]).T,
        "wdown": to_jax(sd[f"{p}.mlp.down_proj.weight"]).T,
    })

del hf_model, sd
gc.collect()
print("Weights transferred to TPU v5e-1 HBM!", flush=True)

H_Q = cfg.num_attention_heads
H_KV = cfg.num_key_value_heads
HEAD_DIM = cfg.hidden_size // H_Q
RMS_EPS = float(cfg.rms_norm_eps)
ROPE_THETA = float(getattr(cfg, "rope_theta", 1000000.0))

def build_rope_cache(seq_len: int):
    inv_freq = 1.0 / (ROPE_THETA ** (jnp.arange(0, HEAD_DIM, 2, dtype=jnp.float32) / HEAD_DIM))
    pos = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.outer(pos, inv_freq)  # [S, D/2]
    emb = jnp.concatenate([freqs, freqs], axis=-1)  # [S, D]
    return jnp.cos(emb).astype(jnp.bfloat16)[None, None, :, :], jnp.sin(emb).astype(jnp.bfloat16)[None, None, :, :]

def apply_rope(x, cos, sin):
    # x: [B, H, S, D]
    x1 = x[..., : HEAD_DIM // 2]
    x2 = x[..., HEAD_DIM // 2 :]
    rot = jnp.concatenate([-x2, x1], axis=-1)
    return (x * cos + rot * sin).astype(jnp.bfloat16)

def rms_norm(x, w):
    xf = x.astype(jnp.float32)
    var = jnp.mean(xf * xf, axis=-1, keepdims=True)
    return (xf * jax.lax.rsqrt(var + RMS_EPS)).astype(jnp.bfloat16) * w

def make_forward_fn(attn_mode: str, k_sel: int = 16, alpha_env: float = 0.25, adaptive_tau: float | None = None, last_only: bool = False):
    """Build JIT-compiled 28-layer Qwen2.5 forward pass with selectable attention backend."""

    @jax.jit
    def forward(input_ids, cos, sin, layers_pytree, embed_w, final_norm_w, lm_head_w):
        # input_ids: [1, S]
        x = embed_w[input_ids]  # [1, S, H_dim]
        B, S, _ = x.shape

        for lw in layers_pytree:
            h = rms_norm(x, lw["ln1"])
            q = (h @ lw["wq"] + lw["bq"]).reshape(B, S, H_Q, HEAD_DIM).transpose(0, 2, 1, 3)
            k = (h @ lw["wk"] + lw["bk"]).reshape(B, S, H_KV, HEAD_DIM).transpose(0, 2, 1, 3)
            v = (h @ lw["wv"] + lw["bv"]).reshape(B, S, H_KV, HEAD_DIM).transpose(0, 2, 1, 3)

            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

            if attn_mode == "full_bf16":
                attn_out = dense_v2_attention(q, k, v, mode="bf16", causal=True, bq=512, bk=512)
            elif attn_mode == "dense_i8_nosmooth":
                attn_out = dense_v2_attention(
                    q, k, v, mode="asym_int8_blk", causal=True, bq=512, bk=512,
                    smooth_k=False, smooth_v=False,
                )
            elif attn_mode == "dense_i8_dualsmooth":
                attn_out = dense_v2_attention(
                    q, k, v, mode="asym_int8_blk", causal=True, bq=512, bk=512,
                    smooth_k=True, smooth_v=True,
                )
            elif attn_mode == "sparse_bf16":
                attn_out, _, _ = dynasplash_e2e(
                    q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=4,
                    n_sink=2, n_local=4, num_probes=4, causal=True,
                    alpha_env=alpha_env, staging="vmem", precision="bf16",
                    adaptive_tau=adaptive_tau, k_min=8,
                )
            elif attn_mode == "sparse_i8":
                attn_out, _, _ = dynasplash_e2e(
                    q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=4,
                    n_sink=2, n_local=4, num_probes=4, causal=True,
                    alpha_env=alpha_env, staging="vmem", precision="asym_int8",
                    adaptive_tau=adaptive_tau, k_min=8, smooth_k=True, smooth_v=True,
                )
            else:
                raise ValueError(attn_mode)

            attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, S, H_Q * HEAD_DIM)
            x = x + (attn_out @ lw["wo"])

            # SwiGLU MLP
            h2 = rms_norm(x, lw["ln2"])
            mlp_out = (jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"]
            x = x + mlp_out

        x = rms_norm(x, final_norm_w)
        if last_only:
            return jnp.einsum("bh,vh->bv", x[:, -1, :].astype(jnp.float32), lm_head_w.astype(jnp.float32))
        # Return hidden states [1, S, H] to keep HBM < 4 GB; project LM head in chunks outside!
        return x

    return forward

# Load genuine WikiText-2-raw-v1 test set (1.28M chars, non-repetitive standard LLM benchmark!)
with open("/content/wikitext2_test.txt", "r", encoding="utf-8") as f:
    long_text = f.read()

results = {"perplexity_8k": [], "niah_8k": [], "dataset": "Salesforce/wikitext (wikitext-2-raw-v1 test)"}

print("\n=== 1. Real WikiText-2-raw-v1 8K Perplexity & 28-Layer Prefill Benchmark (Qwen2.5-1.5B, S=8192) ===", flush=True)
S_EVAL = 8192
toks = tokenizer(long_text, return_tensors="np")["input_ids"][0, : S_EVAL + 1]
assert len(toks) == S_EVAL + 1
input_ids_ppl = jnp.asarray(toks[:S_EVAL][None, :], dtype=jnp.int32)
target_ids_ppl = jnp.asarray(toks[1 : S_EVAL + 1], dtype=jnp.int32)
cos_8k, sin_8k = build_rope_cache(S_EVAL)

configs_ppl = [
    ("Full BF16 (Exact Reference)", "full_bf16", 64, 1.0, None),
    ("Dense Asym-INT8 (No-Smooth)", "dense_i8_nosmooth", 64, 1.0, None),
    ("Dense Asym-INT8 (Dual-Smooth)", "dense_i8_dualsmooth", 64, 1.0, None),
    ("Sparse Mean-Only (K=16, 75% sp)", "sparse_bf16", 16, 0.0, None),
    ("DynaSplash-BF16 (K=16, 75% sp)", "sparse_bf16", 16, 1.0, None),
    ("DynaSplash-I8   (K=16, 75% sp)", "sparse_i8", 16, 1.0, None),
    ("DynaSplash-I8   (K=24, 62% sp)", "sparse_i8", 24, 1.0, None),
    ("DynaSplash-I8   (Ragged tau=.95)", "sparse_i8", 32, 1.0, 0.95),
]

@jax.jit
def eval_lm_chunk(h_chunk, ref_h_chunk, tgt_chunk, lm_head_w):
    logits = jnp.einsum("sh,vh->sv", h_chunk.astype(jnp.float32), lm_head_w.astype(jnp.float32))
    lp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(lp, tgt_chunk[:, None], axis=-1)[:, 0]
    preds = jnp.argmax(logits, axis=-1)
    ref_logits = jnp.einsum("sh,vh->sv", ref_h_chunk.astype(jnp.float32), lm_head_w.astype(jnp.float32))
    ref_lp = jax.nn.log_softmax(ref_logits, axis=-1)
    ref_preds = jnp.argmax(ref_logits, axis=-1)
    kl = jnp.sum(jnp.exp(ref_lp) * (ref_lp - lp), axis=-1)
    agree = (preds == ref_preds).astype(jnp.float32)
    return jnp.sum(nll), jnp.sum(kl), jnp.sum(agree)

ref_hidden = None
for label, mode, k_sel, a_env, tau in configs_ppl:
    fwd = make_forward_fn(mode, k_sel=k_sel, alpha_env=a_env, adaptive_tau=tau, last_only=False)
    hidden = fwd(input_ids_ppl, cos_8k, sin_8k, layers, embed_w, final_norm_w, lm_head_w)
    jax.block_until_ready(hidden)
    t0 = time.perf_counter()
    for _ in range(3):
        hidden = fwd(input_ids_ppl, cos_8k, sin_8k, layers, embed_w, final_norm_w, lm_head_w)
        jax.block_until_ready(hidden)
    dt_ms = (time.perf_counter() - t0) / 3 * 1e3

    if ref_hidden is None:
        ref_hidden = hidden

    # Compute exact PPL, KL, Top-1 match in memory-safe 512-token chunks over tokens [512:S_EVAL]!
    nll_sum, kl_sum, agree_sum, n_tok = 0.0, 0.0, 0.0, 0
    for st in range(512, S_EVAL, 512):
        en = min(st + 512, S_EVAL)
        ns, ks, ag = eval_lm_chunk(hidden[0, st:en], ref_hidden[0, st:en], target_ids_ppl[st:en], lm_head_w)
        nll_sum += float(ns)
        kl_sum += float(ks)
        agree_sum += float(ag)
        n_tok += (en - st)
    ppl = math.exp(nll_sum / n_tok)
    kl_div = max(0.0, kl_sum / n_tok)
    top1_agree = agree_sum / n_tok * 100.0
    if label.startswith("Full BF16"):
        kl_div = 0.0
        top1_agree = 100.0

    print(
        f"  {label:33s} | PPL={ppl:6.3f} | KL={kl_div:6.4f} | Top1-Match={top1_agree:5.1f}% | 28-Layer E2E={dt_ms:6.1f} ms",
        flush=True,
    )
    results["perplexity_8k"].append({
        "config": label, "ppl": ppl, "kl_div": kl_div, "top1_match_pct": top1_agree, "e2e_28layer_ms": dt_ms
    })
    if label != "Full BF16 (Exact Reference)":
        del hidden
    jax.clear_caches()

del ref_hidden
jax.clear_caches()

print("\n=== 2. Long-Context Needle-in-a-Haystack (NIAH) Exact Passkey Retrieval (S=8192, 5 Depths) ===", flush=True)
depths = [0.10, 0.30, 0.50, 0.70, 0.90]
passkeys = ["849271", "391046", "627518", "504829", "713964"]
suffix_prompt = "\nQuestion: What is the secret verification passkey for project Orion? Answer with ONLY the 6-digit number.\nAnswer: "
suffix_ids = tokenizer(suffix_prompt, add_special_tokens=False)["input_ids"]

niah_cases = []
for depth, pk in zip(depths, passkeys):
    needle = f"\nIMPORTANT ARCHIVE FACT: The secret verification passkey for project Orion is {pk}. Remember this exact passkey: {pk}.\n"
    needle_ids = tokenizer(needle, add_special_tokens=False)["input_ids"]
    body_budget = S_EVAL - len(suffix_ids) - len(needle_ids)
    ins_pos = int(body_budget * depth)
    dist_ids = toks[:body_budget].tolist()
    full_ids = dist_ids[:ins_pos] + needle_ids + dist_ids[ins_pos:] + suffix_ids
    assert len(full_ids) == S_EVAL
    pk_first_tok = tokenizer(pk, add_special_tokens=False)["input_ids"][0]
    niah_cases.append((depth, pk, jnp.asarray(full_ids, dtype=jnp.int32)[None, :], pk_first_tok))

configs_niah = [
    ("Full BF16 (Exact)", "full_bf16", 64, 1.0, None),
    ("Dense Asym-INT8 (Dual-Smooth)", "dense_i8_dualsmooth", 64, 1.0, None),
    ("Sparse Mean-Only (K=16, alpha=0)", "sparse_bf16", 16, 0.0, None),
    ("DynaSplash-BF16 (K=16, DualEnv)", "sparse_bf16", 16, 1.0, None),
    ("DynaSplash-I8   (K=16, DualEnv)", "sparse_i8", 16, 1.0, None),
    ("DynaSplash-I8   (K=24, DualEnv)", "sparse_i8", 24, 1.0, None),
]

for label, mode, k_sel, a_env, tau in configs_niah:
    fwd = make_forward_fn(mode, k_sel=k_sel, alpha_env=a_env, adaptive_tau=tau, last_only=True)
    hits = 0
    avg_prob = 0.0
    per_depth = []
    for depth, pk, inp_ids, pk_tok0 in niah_cases:
        cur_ids = inp_ids
        last_logits = fwd(cur_ids, cos_8k, sin_8k, layers, embed_w, final_norm_w, lm_head_w)[0]
        probs = jax.nn.softmax(last_logits)
        pred_tok = int(jnp.argmax(last_logits))
        pk_prob = float(probs[pk_tok0])
        gen_toks = [pred_tok]
        pk_expected = tokenizer(pk, add_special_tokens=False)["input_ids"]
        for _ in range(1, len(pk_expected)):
            cur_ids = jnp.concatenate([cur_ids[:, 1:], jnp.asarray([[gen_toks[-1]]], dtype=jnp.int32)], axis=1)
            lg = fwd(cur_ids, cos_8k, sin_8k, layers, embed_w, final_norm_w, lm_head_w)[0]
            gen_toks.append(int(jnp.argmax(lg)))
        gen_str = tokenizer.decode(gen_toks).strip()
        exact_hit = int(pk in gen_str)
        hits += exact_hit
        avg_prob += pk_prob
        per_depth.append({"depth": depth, "expected": pk, "generated": gen_str, "exact_hit": exact_hit, "tok0_prob": pk_prob})

    acc = hits / len(niah_cases) * 100.0
    avg_prob /= len(niah_cases)
    depth_marks = " ".join(f"{int(d['depth']*100)}%:{'OK' if d['exact_hit'] else 'X'}" for d in per_depth)
    print(f"  {label:35s} | Exact 6-Digit NIAH={acc:5.1f}% ({hits}/5) | P(tok0)={avg_prob:.3f} | [{depth_marks}]", flush=True)
    results["niah_8k"].append({
        "config": label, "exact_acc_pct": acc, "hits": hits, "avg_tok0_prob": avg_prob, "depths": per_depth
    })
    jax.clear_caches()

with open("/content/results_llm_qwen25.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved /content/results_llm_qwen25.json", flush=True)
