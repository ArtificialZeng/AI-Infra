"""Real End-to-End TPU Serving & Multi-Model Long-Context LLM Evaluation on Cloud TPU v5e-1.

Evaluates:
1. Qwen2.5-1.5B-Instruct (28L, G=6, D=128) Long-Context Prefill & 32K 5-Depth NIAH:
   - Whole-model 28-layer TTFT at S=8K, 16K, 32K (Full BF16 vs Dense-I8 vs DynaSplash-I8)
   - Real 32K WikiText-2 PPL & 32K 5-Depth 6-Digit NIAH (Mean-Only vs DynaSplash-I8)
2. DynaSplashEngine End-to-End Serving (Prefill + 32-Step Autoregressive Decode):
   - Real 28-layer Qwen2.5-1.5B Decode TPOT (ms/tok), Throughput (tok/s), and KV HBM MB
   - Across B=1, 4, 8 and S=8K, 16K, 32K (comparing Dense BF16 KV vs DynaSplash Paged INT8 KV)
3. Second Real Pretrained Model: Qwen2.5-3B-Instruct (36L, H_q=16, H_kv=2, G=8, D=128):
   - 8K WikiText-2 PPL, KL Divergence, Top-1 Match, and 5-Depth 6-Digit NIAH!
"""
import sys, os, time, json, math, gc
sys.path.insert(0, "/content")

import numpy as np
import jax
import jax.numpy as jnp

from dynasplash.serve import DynaSplashEngine, SamplingParams
from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_e2e

# Ensure WikiText-2 test corpus is cached locally on TPU VM
WT_PATH = "/content/wikitext2_test.txt"
if not os.path.exists(WT_PATH):
    import urllib.request
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    with open(WT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(x["text"] for x in ds if x["text"].strip()))
with open(WT_PATH, "r", encoding="utf-8") as f:
    WT_TEXT = f.read()

out = {"qwen15b_long_prefill": [], "qwen15b_niah_32k": [], "serving_decode": [], "qwen3b_8k": []}

# === 1. Load Qwen2.5-1.5B-Instruct via DynaSplashEngine ===
print("=== Loading Qwen/Qwen2.5-1.5B-Instruct via DynaSplashEngine ===", flush=True)
eng_15b = DynaSplashEngine.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    mode="sparse", precision="asym_int8", kv_quant="int8", sparse_k=16, max_seq_len=32768,
)
tok15 = eng_15b.tokenizer
all_toks = tok15(WT_TEXT, return_tensors="np")["input_ids"][0]
# Repeat WikiText-2 test set only if needed to exceed 32769 tokens
while len(all_toks) < 33000:
    all_toks = np.concatenate([all_toks, all_toks], axis=0)


def run_model_forward(engine, input_ids, attn_mode, k_sel=16, alpha_env=1.0, last_only=False):
    cfg = engine.config
    H_Q, H_KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    S = input_ids.shape[1]
    cos = engine.cos_table[:S][None, None, :, :]
    sin = engine.sin_table[:S][None, None, :, :]

    @jax.jit
    def fwd(ids, cos_p, sin_p, layers, ew, fnw, lmw):
        x = ew[ids]
        B, S_p, _ = x.shape
        for lw in layers:
            xf = x.astype(jnp.float32)
            h = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + cfg.rms_norm_eps)).astype(jnp.bfloat16) * lw["ln1"]
            q = h @ lw["wq"]; k = h @ lw["wk"]; v = h @ lw["wv"]
            if cfg.has_qkv_bias:
                q = q + lw["bq"]; k = k + lw["bk"]; v = v + lw["bv"]
            q = q.reshape(B, S_p, H_Q, D).transpose(0, 2, 1, 3)
            k = k.reshape(B, S_p, H_KV, D).transpose(0, 2, 1, 3)
            v = v.reshape(B, S_p, H_KV, D).transpose(0, 2, 1, 3)
            q = (q * cos_p + jnp.concatenate([-q[..., D//2:], q[..., :D//2]], axis=-1) * sin_p).astype(jnp.bfloat16)
            k = (k * cos_p + jnp.concatenate([-k[..., D//2:], k[..., :D//2]], axis=-1) * sin_p).astype(jnp.bfloat16)

            if attn_mode == "full_bf16":
                ao = dense_v2_attention(q, k, v, mode="bf16", causal=True, bq=512, bk=512)
            elif attn_mode == "dense_i8":
                ao = dense_v2_attention(q, k, v, mode="asym_int8_blk", causal=True, bq=512, bk=512)
            elif attn_mode == "sparse_bf16":
                ao, _, _ = dynasplash_e2e(
                    q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=8 if k_sel >= 16 else 4,
                    n_sink=2, n_local=4, num_probes=4, causal=True, alpha_env=alpha_env,
                    staging="vmem", precision="bf16",
                )
            elif attn_mode == "sparse_i8":
                ao, _, _ = dynasplash_e2e(
                    q, k, v, bq=128, bk=128, k_sel=k_sel, coalesce=8 if k_sel >= 16 else 4,
                    n_sink=2, n_local=4, num_probes=4, causal=True, alpha_env=alpha_env,
                    staging="vmem", precision="asym_int8", smooth_k=True, smooth_v=True,
                )
            else:
                raise ValueError(attn_mode)

            x = x + (ao.transpose(0, 2, 1, 3).reshape(B, S_p, H_Q * D) @ lw["wo"])
            xf2 = x.astype(jnp.float32)
            h2 = (xf2 * jax.lax.rsqrt(jnp.mean(xf2 * xf2, axis=-1, keepdims=True) + cfg.rms_norm_eps)).astype(jnp.bfloat16) * lw["ln2"]
            x = x + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])

        xf3 = x.astype(jnp.float32)
        x = (xf3 * jax.lax.rsqrt(jnp.mean(xf3 * xf3, axis=-1, keepdims=True) + cfg.rms_norm_eps)).astype(jnp.bfloat16) * fnw
        if last_only:
            return jnp.einsum("bh,vh->bv", x[:, -1, :].astype(jnp.float32), lmw.astype(jnp.float32))
        return x

    return fwd(input_ids, cos, sin, engine.layers, engine.embed_w, engine.final_norm_w, engine.lm_head_w), fwd, cos, sin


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


# === Part A: Whole-Model 28-Layer TTFT & PPL at S=8K, 16K, 32K ===
print("\n=== Part A: Qwen2.5-1.5B 28-Layer Long-Context TTFT & PPL (8K, 16K, 32K) ===", flush=True)
for S_ev in [8192, 16384, 32768]:
    ids = jnp.asarray(all_toks[:S_ev][None, :], dtype=jnp.int32)
    tgts = jnp.asarray(all_toks[1 : S_ev + 1], dtype=jnp.int32)
    k_main = 16 if S_ev <= 16384 else 32  # 75% (8K), 87.5% (16K), 87.5% (32K) sparsity!
    ref_h = None
    for name, mode, ks, ae in [
        ("Full BF16", "full_bf16", 64, 1.0),
        ("Dense Asym-INT8", "dense_i8", 64, 1.0),
        (f"DynaSplash-I8 (K={ks_v})" if False else f"DynaSplash-I8 (K={k_main})", "sparse_i8", k_main, 1.0),
        ("DynaSplash-I8 (K=16)", "sparse_i8", 16, 1.0),
    ]:
        if S_ev <= 16384 and name == "DynaSplash-I8 (K=16)" and k_main == 16:
            continue
        h, fwd, cos_p, sin_p = run_model_forward(eng_15b, ids, mode, k_sel=ks, alpha_env=ae)
        jax.block_until_ready(h)
        t0 = time.perf_counter()
        for _ in range(3):
            h = fwd(ids, cos_p, sin_p, eng_15b.layers, eng_15b.embed_w, eng_15b.final_norm_w, eng_15b.lm_head_w)
            jax.block_until_ready(h)
        ttft_ms = (time.perf_counter() - t0) / 3 * 1e3
        if ref_h is None:
            ref_h = h
        # Evaluate PPL/KL over last 4096 tokens for clean fast comparison across lengths
        nll_s, kl_s, ag_s, n_t = 0.0, 0.0, 0.0, 0
        for st in range(max(512, S_ev - 4096), S_ev, 512):
            en = min(st + 512, S_ev)
            ns, kls, ag = eval_lm_chunk(h[0, st:en], ref_h[0, st:en], tgts[st:en], eng_15b.lm_head_w)
            nll_s += float(ns); kl_s += float(kls); ag_s += float(ag); n_t += (en - st)
        ppl = math.exp(nll_s / n_t)
        kl = 0.0 if name == "Full BF16" else max(0.0, kl_s / n_t)
        top1 = 100.0 if name == "Full BF16" else (ag_s / n_t * 100.0)
        print(f"  S={S_ev:5d} | {name:24s} | TTFT={ttft_ms:7.1f} ms | PPL={ppl:6.3f} | KL={kl:6.4f} | Top1={top1:5.1f}%", flush=True)
        out["qwen15b_long_prefill"].append({
            "S": S_ev, "config": name, "ttft_ms": ttft_ms, "ppl": ppl, "kl_div": kl, "top1_pct": top1,
        })
        if name != "Full BF16":
            del h
        jax.clear_caches()
    del ref_h
    jax.clear_caches()

# === Part B: 32K 5-Depth Needle-in-a-Haystack on Qwen2.5-1.5B ===
print("\n=== Part B: Qwen2.5-1.5B 32K 5-Depth 6-Digit NIAH ===", flush=True)
S_N = 32768
depths = [0.10, 0.30, 0.50, 0.70, 0.90]
passkeys = ["849271", "391046", "627518", "504829", "713964"]
suffix = "\nQuestion: What is the secret verification passkey for project Orion? Answer with ONLY the 6-digit number.\nAnswer: "
suffix_ids = tok15(suffix, add_special_tokens=False)["input_ids"]
cases_32k = []
for d, pk in zip(depths, passkeys):
    needle = f"\nIMPORTANT ARCHIVE FACT: The secret verification passkey for project Orion is {pk}. Remember this exact passkey: {pk}.\n"
    n_ids = tok15(needle, add_special_tokens=False)["input_ids"]
    budget = S_N - len(suffix_ids) - len(n_ids)
    pos = int(budget * d)
    body = all_toks[:budget].tolist()
    f_ids = body[:pos] + n_ids + body[pos:] + suffix_ids
    pk0 = tok15(pk, add_special_tokens=False)["input_ids"][0]
    cases_32k.append((d, pk, pk0, f_ids))

for cname, mode, ks, ae in [
    ("Full BF16 (Exact 32K)", "full_bf16", 256, 1.0),
    ("Sparse Mean-Only (K=32, 87.5% sp)", "sparse_bf16", 32, 0.0),
    ("DynaSplash-I8 (K=32, 87.5% sp)", "sparse_i8", 32, 1.0),
    ("DynaSplash-I8 (K=16, 93.8% sp)", "sparse_i8", 16, 1.0),
]:
    hits, prob_sum, det = 0, 0.0, []
    for d, pk, pk0, f_ids in cases_32k:
        cur = list(f_ids)
        gen_toks = []
        p0 = 0.0
        for step in range(6):
            inp = jnp.asarray(cur[-S_N:][None, :], dtype=jnp.int32)
            logits, _, _, _ = run_model_forward(eng_15b, inp, mode, k_sel=ks, alpha_env=ae, last_only=True)
            probs = jax.nn.softmax(logits[0], axis=-1)
            if step == 0:
                p0 = float(probs[pk0])
            nt = int(jnp.argmax(logits[0]))
            gen_toks.append(nt)
            cur.append(nt)
        gen_str = tok15.decode(gen_toks).strip()
        hit = int(pk in gen_str)
        hits += hit; prob_sum += p0
        det.append({"depth": d, "expected": pk, "generated": gen_str, "exact_hit": hit, "tok0_prob": p0})
    acc = hits / len(cases_32k) * 100.0
    print(f"  {cname:34s} | 32K NIAH={acc:5.1f}% ({hits}/5) | avg P(tok0)={prob_sum/5:.3f}", flush=True)
    out["qwen15b_niah_32k"].append({"config": cname, "acc_pct": acc, "hits": hits, "avg_tok0_prob": prob_sum/5, "depths": det})
    jax.clear_caches()

# === Part C: End-to-End 28-Layer Serving Decode Benchmark (TTFT + TPOT + tok/s + KV MB) ===
print("\n=== Part C: DynaSplashEngine 28-Layer E2E Serving Decode (BF16 Dense vs DynaSplash INT8 Sparse) ===", flush=True)
for B_s, S_p in [(1, 8192), (4, 8192), (8, 8192), (4, 16384), (8, 16384), (4, 32768)]:
    max_s = S_p + 128
    pids = np.tile(all_toks[:S_p][None, :], (B_s, 1))
    # 1. DynaSplash Paged INT8 KV + Sparse Decode
    eng_sp = DynaSplashEngine(
        eng_15b.config, eng_15b.embed_w, eng_15b.layers, eng_15b.final_norm_w, eng_15b.lm_head_w,
        mode="sparse", precision="asym_int8", kv_quant="int8", sparse_k=16, max_seq_len=max_s,
    )
    # Warmup 2 steps then measure 24 steps
    _, _ = eng_sp.generate_ids_batch(pids, SamplingParams(max_tokens=3), ignore_eos=True)
    _, m_sp = eng_sp.generate_ids_batch(pids, SamplingParams(max_tokens=24), ignore_eos=True)
    del eng_sp; jax.clear_caches()

    # 2. Dense BF16 KV + Dense Decode baseline
    m_dn = None
    try:
        eng_dn = DynaSplashEngine(
            eng_15b.config, eng_15b.embed_w, eng_15b.layers, eng_15b.final_norm_w, eng_15b.lm_head_w,
            mode="dense", precision="bf16", kv_quant="bf16", sparse_k=16, max_seq_len=max_s,
            dense_decode_fallback=True,
        )
        _, _ = eng_dn.generate_ids_batch(pids, SamplingParams(max_tokens=3), ignore_eos=True)
        _, m_dn = eng_dn.generate_ids_batch(pids, SamplingParams(max_tokens=24), ignore_eos=True)
        del eng_dn
    except Exception as e:
        print(f"  B={B_s} S={S_p} Dense BF16 OOM/Error: {type(e).__name__}", flush=True)
    jax.clear_caches()

    sp_tpot = (m_dn.tpot_ms / m_sp.tpot_ms) if m_dn else None
    sp_ttft = (m_dn.ttft_ms / m_sp.ttft_ms) if m_dn else None
    print(
        f"  B={B_s} S={S_p:5d} | DynaSplash-INT8: TTFT={m_sp.ttft_ms:6.1f}ms TPOT={m_sp.tpot_ms:5.2f}ms ({m_sp.decode_tok_per_sec:6.1f} tok/s) KV={m_sp.kv_cache_mb:6.1f}MB ({m_sp.kv_compression_ratio:.2f}x) "
        + (f"| Dense-BF16: TTFT={m_dn.ttft_ms:6.1f}ms TPOT={m_dn.tpot_ms:5.2f}ms ({m_dn.decode_tok_per_sec:5.1f} tok/s) KV={m_dn.kv_cache_mb:6.1f}MB | Speedup TTFT={sp_ttft:.2f}x TPOT={sp_tpot:.2f}x" if m_dn else "| Dense-BF16: OOM!"),
        flush=True,
    )
    out["serving_decode"].append({
        "B": B_s, "S": S_p,
        "dyna_ttft_ms": m_sp.ttft_ms, "dyna_tpot_ms": m_sp.tpot_ms, "dyna_tok_s": m_sp.decode_tok_per_sec,
        "dyna_kv_mb": m_sp.kv_cache_mb, "kv_comp": m_sp.kv_compression_ratio,
        "dense_ttft_ms": m_dn.ttft_ms if m_dn else None,
        "dense_tpot_ms": m_dn.tpot_ms if m_dn else None,
        "dense_tok_s": m_dn.decode_tok_per_sec if m_dn else None,
        "dense_kv_mb": m_dn.kv_cache_mb if m_dn else None,
        "ttft_speedup": sp_ttft, "tpot_speedup": sp_tpot,
    })

# Free Qwen2.5-1.5B before loading 3B!
del eng_15b
gc.collect()
jax.clear_caches()

# === Part D: Second Pretrained Model — Qwen2.5-3B-Instruct (36L, H_q=16, H_kv=2, G=8, D=128) ===
print("\n=== Part D: Second Pretrained Model — Qwen/Qwen2.5-3B-Instruct (36L, G=8, S=8192) ===", flush=True)
eng_3b = DynaSplashEngine.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    mode="sparse", precision="asym_int8", kv_quant="int8", sparse_k=16, max_seq_len=8192,
)
tok3 = eng_3b.tokenizer
t3 = tok3(WT_TEXT, return_tensors="np")["input_ids"][0]
S_3B = 8192
ids3 = jnp.asarray(t3[:S_3B][None, :], dtype=jnp.int32)
tgts3 = jnp.asarray(t3[1 : S_3B + 1], dtype=jnp.int32)

ref_h3 = None
for name, mode, ks, ae in [
    ("Full BF16 (Ref)", "full_bf16", 64, 1.0),
    ("Dense Asym-INT8 (Dual-Smooth)", "dense_i8", 64, 1.0),
    ("Sparse Mean-Only (K=16, alpha=0)", "sparse_bf16", 16, 0.0),
    ("DynaSplash-I8 (K=16, 75% sp)", "sparse_i8", 16, 1.0),
    ("DynaSplash-I8 (K=24, 62% sp)", "sparse_i8", 24, 1.0),
]:
    h, fwd, cos_p, sin_p = run_model_forward(eng_3b, ids3, mode, k_sel=ks, alpha_env=ae)
    jax.block_until_ready(h)
    t0 = time.perf_counter()
    for _ in range(3):
        h = fwd(ids3, cos_p, sin_p, eng_3b.layers, eng_3b.embed_w, eng_3b.final_norm_w, eng_3b.lm_head_w)
        jax.block_until_ready(h)
    dt = (time.perf_counter() - t0) / 3 * 1e3
    if ref_h3 is None:
        ref_h3 = h
    nll_s, kl_s, ag_s, n_t = 0.0, 0.0, 0.0, 0
    for st in range(512, S_3B, 512):
        en = min(st + 512, S_3B)
        ns, kls, ag = eval_lm_chunk(h[0, st:en], ref_h3[0, st:en], tgts3[st:en], eng_3b.lm_head_w)
        nll_s += float(ns); kl_s += float(kls); ag_s += float(ag); n_t += (en - st)
    ppl = math.exp(nll_s / n_t)
    kl = 0.0 if name.startswith("Full") else max(0.0, kl_s / n_t)
    top1 = 100.0 if name.startswith("Full") else (ag_s / n_t * 100.0)

    # Also run 5-depth 8K NIAH on Qwen2.5-3B!
    hits3, p3_sum = 0, 0.0
    suf3 = tok3(suffix, add_special_tokens=False)["input_ids"]
    for d, pk in zip(depths, passkeys):
        nd = tok3(f"\nIMPORTANT ARCHIVE FACT: The secret verification passkey for project Orion is {pk}. Remember this exact passkey: {pk}.\n", add_special_tokens=False)["input_ids"]
        bdg = S_3B - len(suf3) - len(nd)
        p_i = int(bdg * d)
        cur = t3[:bdg].tolist()
        cur = cur[:p_i] + nd + cur[p_i:] + suf3
        pk0 = tok3(pk, add_special_tokens=False)["input_ids"][0]
        gt = []
        for step in range(6):
            inp = jnp.asarray(cur[-S_3B:][None, :], dtype=jnp.int32)
            lg, _, _, _ = run_model_forward(eng_3b, inp, mode, k_sel=ks, alpha_env=ae, last_only=True)
            if step == 0:
                p3_sum += float(jax.nn.softmax(lg[0], axis=-1)[pk0])
            nt = int(jnp.argmax(lg[0]))
            gt.append(nt); cur.append(nt)
        hits3 += int(pk in tok3.decode(gt).strip())
    acc3 = hits3 / 5.0 * 100.0
    print(f"  Qwen2.5-3B | {name:32s} | PPL={ppl:6.3f} | KL={kl:6.4f} | Top1={top1:5.1f}% | NIAH={acc3:5.1f}% ({hits3}/5) | E2E={dt:6.1f}ms", flush=True)
    out["qwen3b_8k"].append({
        "config": name, "ppl": ppl, "kl_div": kl, "top1_pct": top1, "niah_acc_pct": acc3, "niah_hits": hits3,
        "niah_avg_p0": p3_sum / 5.0, "e2e_36layer_ms": dt,
    })
    if not name.startswith("Full"):
        del h
    jax.clear_caches()

with open("/content/results_serving_llm_e2e.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved /content/results_serving_llm_e2e.json", flush=True)
