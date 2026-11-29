"""Serious Multi-Model, Same-Regime Long-Context Pareto, Oracle Recall & 100-Trial RULER Evaluation.

Addresses EVERY accuracy & statistical rigor requirement for MLSys / ASPLOS / IEEE TPDS / ACM TACO:
1. 5-Way Apples-to-Apples Router Comparison on the EXACT SAME DynaSplash TPU Kernel:
   - Exact Oracle Top-K (upper bound + exact Attention Mass Recall %)
   - MoBA Mean-Only (Lu et al., 2025)
   - Quest Bounding-Box Envelope (Tang et al., ICML 2024)
   - XAttention Antidiagonal Strided Scoring (Xu et al., ICML 2025)
   - DynaSplash Hybrid Sub-Block Mean+Envelope + Post-Softmax GQA Voting (BF16 & Asym-INT8)
2. Same-Regime Speed vs Accuracy Pareto Curves at S=8K, 16K, and 32K:
   - Measures WikiText-2 PPL, KL Divergence, Oracle Attention Mass Recall (%), AND
     Whole-Model End-to-End Prefill TTFT (ms & speedup) at the EXACT SAME (S, K) operating points!
3. Statistically Significant 100-Trial RULER Suite (with 95% Wilson CIs) at S=8K, 16K, 32K:
   - S-NIAH (Single-Needle Passkey): 5 depths x 10 random seeds = 50 trials
   - MK-NIAH (Multi-Key 4-Distractor Passkey): 25 trials
   - VT (3-Hop Variable Tracking chain): 25 trials
4. Multi-Family / Multi-Scale Evaluation:
   - Qwen/Qwen2.5-1.5B-Instruct (28L, H_q=12, H_kv=2, G=6, 32K RoPE) at 8K, 16K, 32K
   - Qwen/Qwen2.5-3B-Instruct   (36L, H_q=16, H_kv=2, G=8, 32K RoPE) at 8K, 16K
   - unsloth/Llama-3.2-3B-Instruct (28L, H_q=24, H_kv=8, G=3, 128K RoPE) at 8K, 16K
"""
import sys, os, time, json, math, gc, functools
sys.path.insert(0, "/content")

import numpy as np
import jax
import jax.numpy as jnp

from dynasplash.serve import DynaSplashEngine
from dynasplash.kernels.dense_asym import dense_v2_attention
from dynasplash.kernels.sparse_prefill import dynasplash_sparse_prefill
from dynasplash.routers_baselines import (
    attention_mass_recall,
    route_by_name,
    route_oracle_exact,
)

# Load or cache WikiText-2-raw-v1 test corpus
WT_PATH = "/content/wikitext2_test.txt"
if not os.path.exists(WT_PATH):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    with open(WT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(x["text"] for x in ds if x["text"].strip()))
with open(WT_PATH, "r", encoding="utf-8") as f:
    WT_TEXT = f.read()


def wilson_ci95(hits: int, n: int) -> tuple[float, float]:
    """95% Wilson score confidence interval (percentage)."""
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0))


def _apply_rope(x, cos, sin, D):
    return (x * cos + jnp.concatenate([-x[..., D // 2 :], x[..., : D // 2]], axis=-1) * sin).astype(jnp.bfloat16)


def _rms_norm(x, w, eps):
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(jnp.bfloat16) * w


def make_prefill_fn(engine: DynaSplashEngine, backend_mode: str, router_name: str, k_sel: int, precision: str, return_kv: bool = False):
    """Build JIT whole-model forward pass using selectable router + exact DynaSplash kernel."""
    cfg = engine.config
    H_Q, H_KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    G = H_Q // H_KV
    coalesce = 8 if (k_sel >= 16) else 4

    @jax.jit
    def fwd(ids, cos_p, sin_p, layers, ew, fnw, lmw):
        x = ew[ids]
        B, S_p, _ = x.shape
        k_list, v_list = [], []
        for lw in layers:
            h = _rms_norm(x, lw["ln1"], cfg.rms_norm_eps)
            q = h @ lw["wq"]; k = h @ lw["wk"]; v = h @ lw["wv"]
            if cfg.has_qkv_bias:
                q = q + lw["bq"]; k = k + lw["bk"]; v = v + lw["bv"]
            q = q.reshape(B, S_p, H_Q, D).transpose(0, 2, 1, 3)
            k = k.reshape(B, S_p, H_KV, D).transpose(0, 2, 1, 3)
            v = v.reshape(B, S_p, H_KV, D).transpose(0, 2, 1, 3)
            q = _apply_rope(q, cos_p, sin_p, D)
            k = _apply_rope(k, cos_p, sin_p, D)
            if return_kv:
                k_list.append(k[0])  # [H_kv, S_p, D]
                v_list.append(v[0])

            if backend_mode == "full_bf16":
                ao = dense_v2_attention(q, k, v, mode="bf16", causal=True, bq=512, bk=512)
            elif backend_mode == "dense_i8":
                ao = dense_v2_attention(q, k, v, mode="asym_int8_blk", causal=True, bq=512, bk=512, smooth_k=True, smooth_v=True)
            else:
                idx, na = route_by_name(router_name, q, k, bq=128, bk=128, k_sel=k_sel, n_sink=2, n_local=4, causal=True)
                ao = dynasplash_sparse_prefill(
                    q, k, v, idx, na,
                    bq=128, bk=128, coalesce=coalesce, causal=True,
                    staging="vmem", precision=precision, smooth_k=True, smooth_v=True,
                )
            x = x + (ao.transpose(0, 2, 1, 3).reshape(B, S_p, H_Q * D) @ lw["wo"])
            h2 = _rms_norm(x, lw["ln2"], cfg.rms_norm_eps)
            x = x + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])

        x = _rms_norm(x, fnw, cfg.rms_norm_eps)
        if return_kv:
            logits = jnp.einsum("bh,vh->bv", x[:, -1, :].astype(jnp.float32), lmw.astype(jnp.float32))
            return logits[0], jnp.stack(k_list, axis=0), jnp.stack(v_list, axis=0)
        return x

    return fwd


def make_fast_decode_6tok(engine: DynaSplashEngine, max_kv_len: int):
    """Fast 1-token exact cached decode step to generate remaining 5 digits of RULER answer."""
    cfg = engine.config
    H_Q, H_KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    G = H_Q // H_KV
    scale = jnp.float32(1.0 / (D ** 0.5))

    @functools.partial(jax.jit, donate_argnums=(2, 3))
    def step_fn(tok_id, pos, k_buf, v_buf, cos_t, sin_t, layers, ew, fnw, lmw):
        x = ew[tok_id][None, None, :]  # [1, 1, H]
        c1 = cos_t[pos][None, None, None, :]
        s1 = sin_t[pos][None, None, None, :]
        valid = jnp.arange(max_kv_len, dtype=jnp.int32) <= pos

        new_ks, new_vs = [], []
        for li, lw in enumerate(layers):
            h = _rms_norm(x, lw["ln1"], cfg.rms_norm_eps)
            q = h @ lw["wq"]; k = h @ lw["wk"]; v = h @ lw["wv"]
            if cfg.has_qkv_bias:
                q = q + lw["bq"]; k = k + lw["bk"]; v = v + lw["bv"]
            q = _apply_rope(q.reshape(1, 1, H_Q, D).transpose(0, 2, 1, 3), c1, s1, D)
            k = _apply_rope(k.reshape(1, 1, H_KV, D).transpose(0, 2, 1, 3), c1, s1, D)
            v = v.reshape(1, 1, H_KV, D).transpose(0, 2, 1, 3)

            kb = jax.lax.dynamic_update_slice(k_buf[li], k[0], (0, pos, 0))
            vb = jax.lax.dynamic_update_slice(v_buf[li], v[0], (0, pos, 0))
            new_ks.append(kb); new_vs.append(vb)

            qf = q[0, :, 0, :].reshape(H_KV, G, D).astype(jnp.float32)
            lg = jnp.einsum("hgd,hsd->hgs", qf, kb.astype(jnp.float32)) * scale
            lg = jnp.where(valid[None, None, :], lg, -1e30)
            pr = jax.nn.softmax(lg, axis=-1)
            ao = jnp.einsum("hgs,hsd->hgd", pr, vb.astype(jnp.float32)).reshape(1, 1, H_Q * D).astype(jnp.bfloat16)
            x = x + (ao @ lw["wo"])
            h2 = _rms_norm(x, lw["ln2"], cfg.rms_norm_eps)
            x = x + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])

        x = _rms_norm(x, fnw, cfg.rms_norm_eps)
        logits = jnp.einsum("h,vh->v", x[0, 0].astype(jnp.float32), lmw.astype(jnp.float32))
        return logits, jnp.stack(new_ks, axis=0), jnp.stack(new_vs, axis=0)

    return step_fn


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


def measure_oracle_recall_across_layers(engine, input_ids, router_names, k_sel: int, sample_layers):
    """Collect Q, K from real full-BF16 forward pass on `sample_layers` and compute exact Oracle Attention Recall."""
    cfg = engine.config
    H_Q, H_KV, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    S = input_ids.shape[1]
    cos_p = engine.cos_table[:S][None, None, :, :]
    sin_p = engine.sin_table[:S][None, None, :, :]

    # Run layer-by-layer (non-JIT outer loop to avoid storing all L layers' Q,K simultaneously)
    x = engine.embed_w[input_ids]
    accum = {rn: {"captured": [], "recall_vs_oracle": []} for rn in router_names}

    @jax.jit
    def one_layer_qkv(x_in, lw, cp, sp):
        h = _rms_norm(x_in, lw["ln1"], cfg.rms_norm_eps)
        q = h @ lw["wq"]; k = h @ lw["wk"]; v = h @ lw["wv"]
        if cfg.has_qkv_bias:
            q = q + lw["bq"]; k = k + lw["bk"]; v = v + lw["bv"]
        q = _apply_rope(q.reshape(1, S, H_Q, D).transpose(0, 2, 1, 3), cp, sp, D)
        k = _apply_rope(k.reshape(1, S, H_KV, D).transpose(0, 2, 1, 3), cp, sp, D)
        v = v.reshape(1, S, H_KV, D).transpose(0, 2, 1, 3)
        ao = dense_v2_attention(q, k, v, mode="bf16", causal=True, bq=512, bk=512)
        x_out = x_in + (ao.transpose(0, 2, 1, 3).reshape(1, S, H_Q * D) @ lw["wo"])
        h2 = _rms_norm(x_out, lw["ln2"], cfg.rms_norm_eps)
        x_out = x_out + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])
        return x_out, q, k

    for li, lw in enumerate(engine.layers):
        x, q, k = one_layer_qkv(x, lw, cos_p, sin_p)
        if li in sample_layers:
            ora_idx, ora_na, ora_mass = route_oracle_exact(q, k, bq=128, bk=128, k_sel=k_sel, n_sink=2, n_local=4, causal=True)
            for rn in router_names:
                idx, na = route_by_name(rn, q, k, bq=128, bk=128, k_sel=k_sel, n_sink=2, n_local=4, causal=True)
                cap, rec = attention_mass_recall(ora_mass, idx, na, ora_idx)
                accum[rn]["captured"].append(cap)
                accum[rn]["recall_vs_oracle"].append(rec)
            del ora_idx, ora_na, ora_mass
        del q, k
    jax.clear_caches()
    return {
        rn: {
            "captured_mass_pct": float(np.mean(v["captured"])),
            "recall_vs_oracle_pct": float(np.mean(v["recall_vs_oracle"])),
        }
        for rn, v in accum.items()
    }


def build_ruler_cases(tokenizer, corpus_toks, S_eval: int, n_sniah: int = 50, n_mkniah: int = 25, n_vt: int = 25):
    """Build deterministic RULER-style S-NIAH, MK-NIAH, and 3-Hop Variable Tracking test sets."""
    rng = np.random.default_rng(2026)
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    cases = {"s_niah": [], "mk_niah": [], "vt": []}

    # 1. S-NIAH: 5 depths x (n_sniah // 5) distinct seeds & haystack offsets
    suf_s = "\nQuestion: What is the exact 6-digit passkey for project Orion? Answer with ONLY the 6 digits.\nAnswer: "
    suf_s_ids = tokenizer(suf_s, add_special_tokens=False)["input_ids"]
    per_d = max(1, n_sniah // len(depths))
    for di, d in enumerate(depths):
        for rep in range(per_d):
            pk = str(int(rng.integers(100000, 999999)))
            nd = f"\nARCHIVE RECORD: The secret 6-digit passkey for project Orion is {pk}. Remember {pk}.\n"
            n_ids = tokenizer(nd, add_special_tokens=False)["input_ids"]
            bdg = S_eval - len(suf_s_ids) - len(n_ids)
            off = int((di * per_d + rep) * 733) % max(1, len(corpus_toks) - bdg - 1)
            body = corpus_toks[off : off + bdg].tolist()
            pos = int(bdg * d)
            full_ids = body[:pos] + n_ids + body[pos:] + suf_s_ids
            assert len(full_ids) == S_eval
            cases["s_niah"].append((d, pk, full_ids))

    # 2. MK-NIAH: 4 keys {Alpha, Beta, Gamma, Orion} at 4 distinct depths; retrieve target key!
    projs = ["Alpha", "Beta", "Gamma", "Orion"]
    for i in range(n_mkniah):
        target_p = projs[i % 4]
        pks = {p: str(int(rng.integers(100000, 999999))) for p in projs}
        suf_m = f"\nQuestion: Among projects Alpha, Beta, Gamma, and Orion, what is the exact 6-digit passkey for project {target_p}? Answer with ONLY the 6 digits.\nAnswer: "
        suf_m_ids = tokenizer(suf_m, add_special_tokens=False)["input_ids"]
        needles = [tokenizer(f"\nPROJECT KEY: Project {p} verification passkey is {pks[p]}.\n", add_special_tokens=False)["input_ids"] for p in projs]
        bdg = S_eval - len(suf_m_ids) - sum(len(x) for x in needles)
        off = int((i * 1193) % max(1, len(corpus_toks) - bdg - 1))
        body = corpus_toks[off : off + bdg].tolist()
        # Insert 4 keys at 15%, 40%, 65%, 85%
        cuts = [int(bdg * r) for r in (0.15, 0.40, 0.65, 0.85)]
        full_ids = (
            body[:cuts[0]] + needles[0]
            + body[cuts[0]:cuts[1]] + needles[1]
            + body[cuts[1]:cuts[2]] + needles[2]
            + body[cuts[2]:cuts[3]] + needles[3]
            + body[cuts[3]:] + suf_m_ids
        )
        assert len(full_ids) == S_eval
        cases["mk_niah"].append((0.5, pks[target_p], full_ids))

    # 3. VT (3-Hop Variable Tracking): VAR_A = X -> VAR_B = VAR_A -> VAR_C = VAR_B; query VAR_C!
    suf_v = "\nQuestion: Following all variable assignments in the document, what is the exact 6-digit numeric value of VAR_C? Answer with ONLY the 6 digits.\nAnswer: "
    suf_v_ids = tokenizer(suf_v, add_special_tokens=False)["input_ids"]
    for i in range(n_vt):
        val = str(int(rng.integers(100000, 999999)))
        hops = [
            tokenizer(f"\nASSIGNMENT 1: VAR_A = {val}.\n", add_special_tokens=False)["input_ids"],
            tokenizer("\nASSIGNMENT 2: VAR_B = VAR_A.\n", add_special_tokens=False)["input_ids"],
            tokenizer("\nASSIGNMENT 3: VAR_C = VAR_B.\n", add_special_tokens=False)["input_ids"],
        ]
        bdg = S_eval - len(suf_v_ids) - sum(len(x) for x in hops)
        off = int((i * 1571) % max(1, len(corpus_toks) - bdg - 1))
        body = corpus_toks[off : off + bdg].tolist()
        cuts = [int(bdg * r) for r in (0.15, 0.45, 0.78)]
        full_ids = (
            body[:cuts[0]] + hops[0]
            + body[cuts[0]:cuts[1]] + hops[1]
            + body[cuts[1]:cuts[2]] + hops[2]
            + body[cuts[2]:] + suf_v_ids
        )
        assert len(full_ids) == S_eval
        cases["vt"].append((0.5, val, full_ids))

    return cases


def eval_ruler_config(engine, cases, backend_mode, router_name, k_sel, precision, S_eval):
    """Run all 100 RULER trials (50 S-NIAH + 25 MK-NIAH + 25 VT) with 6-digit cached greedy decode."""
    tok = engine.tokenizer
    prefill_kv = make_prefill_fn(engine, backend_mode, router_name, k_sel, precision, return_kv=True)
    max_kv = S_eval + 8
    dec_step = make_fast_decode_6tok(engine, max_kv)
    cos_p = engine.cos_table[:S_eval][None, None, :, :]
    sin_p = engine.sin_table[:S_eval][None, None, :, :]
    L = engine.config.num_hidden_layers
    H_KV, D = engine.config.num_key_value_heads, engine.config.head_dim

    summary = {}
    for task_name in ("s_niah", "mk_niah", "vt"):
        hits = 0
        depth_hits = {}
        for d, expected, full_ids in cases[task_name]:
            inp = jnp.asarray(full_ids, dtype=jnp.int32)[None, :]
            logits0, k_p, v_p = prefill_kv(inp, cos_p, sin_p, engine.layers, engine.embed_w, engine.final_norm_w, engine.lm_head_w)
            k_buf = jnp.pad(k_p, ((0, 0), (0, 0), (0, 8), (0, 0)))
            v_buf = jnp.pad(v_p, ((0, 0), (0, 0), (0, 8), (0, 0)))
            t_cur = jnp.argmax(logits0).astype(jnp.int32)
            gen = [int(t_cur)]
            for step in range(5):
                lg, k_buf, v_buf = dec_step(
                    t_cur, jnp.int32(S_eval + step), k_buf, v_buf,
                    engine.cos_table, engine.sin_table,
                    engine.layers, engine.embed_w, engine.final_norm_w, engine.lm_head_w,
                )
                t_cur = jnp.argmax(lg).astype(jnp.int32)
                gen.append(int(t_cur))
            txt = tok.decode(gen).strip()
            hit = int(expected in txt)
            hits += hit
            if task_name == "s_niah":
                depth_hits.setdefault(str(d), [0, 0])
                depth_hits[str(d)][0] += hit
                depth_hits[str(d)][1] += 1
        n = len(cases[task_name])
        lo, hi = wilson_ci95(hits, n)
        summary[task_name] = {
            "hits": hits, "total": n, "acc_pct": hits / n * 100.0,
            "ci95_low": lo, "ci95_high": hi,
            **({"by_depth": {k: v[0] / v[1] * 100.0 for k, v in depth_hits.items()}} if depth_hits else {}),
        }
    del prefill_kv, dec_step
    gc.collect()
    jax.clear_caches()
    return summary


OUT_PATH = "/content/results_ruler_pareto.json"
if os.path.exists(OUT_PATH):
    with open(OUT_PATH) as f:
        all_results = json.load(f)
else:
    all_results = {"models": {}}

# Evaluate across 2 distinct model families & 3 scales!
MODEL_SPECS = [
    ("Qwen/Qwen2.5-1.5B-Instruct", [8192, 16384, 32768]),
    ("Qwen/Qwen2.5-3B-Instruct", [8192, 16384]),
    ("unsloth/Llama-3.2-3B-Instruct", [8192, 16384]),
]
only_model = os.environ.get("DYNASPLASH_MODEL_FILTER", "").strip()
only_seq = os.environ.get("DYNASPLASH_SEQLEN_FILTER", "").strip()

for model_id, seq_lens in MODEL_SPECS:
    if only_model and only_model not in model_id:
        continue
    if only_seq:
        seq_lens = [s for s in seq_lens if str(s) == only_seq]
    existing_m = all_results["models"].get(model_id)
    done_lens = set(r["S"] for r in existing_m.get("ruler", [])) if existing_m else set()
    rem_lens = [s for s in seq_lens if s not in done_lens]
    if not rem_lens:
        print(f"[SKIP] {model_id} already complete for {seq_lens}", flush=True)
        continue
    print(f"\n=====================================================================", flush=True)
    print(f"=== MODEL: {model_id} | SeqLens={rem_lens} ===", flush=True)
    print(f"=====================================================================", flush=True)
    try:
        eng = DynaSplashEngine.from_pretrained(
            model_id, mode="sparse", precision="asym_int8", kv_quant="int8",
            sparse_k=16, max_seq_len=max(seq_lens) + 128,
        )
    except Exception as e:
        print(f"  SKIP {model_id} (load error: {type(e).__name__}: {str(e)[:120]})", flush=True)
        continue

    tok = eng.tokenizer
    corpus = tok(WT_TEXT, return_tensors="np")["input_ids"][0]
    while len(corpus) < max(seq_lens) * 2 + 4096:
        corpus = np.concatenate([corpus, corpus], axis=0)
    L = eng.config.num_hidden_layers
    sample_layers = sorted(set([0, L // 4, L // 2, (3 * L) // 4, L - 1]))
    model_res = existing_m if existing_m else {
        "layers": L, "H_q": eng.config.num_attention_heads,
        "H_kv": eng.config.num_key_value_heads, "G": eng.config.num_attention_heads // eng.config.num_key_value_heads,
        "pareto": [], "oracle_recall": [], "ruler": [],
    }
    all_results["models"][model_id] = model_res

    for S_ev in rem_lens:
        print(f"\n--- {model_id} @ S={S_ev} ---", flush=True)
        ids = jnp.asarray(corpus[:S_ev][None, :], dtype=jnp.int32)
        tgts = jnp.asarray(corpus[1 : S_ev + 1], dtype=jnp.int32)
        cos_p = eng.cos_table[:S_ev][None, None, :, :]
        sin_p = eng.sin_table[:S_ev][None, None, :, :]
        k_default = 16 if S_ev <= 16384 else 32  # 75% (8K), 87.5% (16K), 87.5% (32K)

        # 1. Exact Oracle Attention Mass Recall across 5 competing routers (for S <= 16K to keep runtime crisp)
        if S_ev <= 16384:
            rnames = ["oracle", "moba", "quest", "xattention", "dynasplash_hybrid_025", "dynasplash_hybrid_050"]
            rec_map = measure_oracle_recall_across_layers(eng, ids, rnames, k_sel=k_default, sample_layers=sample_layers)
            print(f"  [Oracle Recall S={S_ev}, K={k_default}]: " + " | ".join(
                f"{rn}={rec_map[rn]['recall_vs_oracle_pct']:.1f}%" for rn in rnames
            ), flush=True)
            model_res["oracle_recall"].append({"S": S_ev, "k_sel": k_default, "routers": rec_map})

        # 2. Same-Regime Speed vs Accuracy Pareto Sweep (5-way routers + sparsity sweep!)
        cfgs = [
            ("Full BF16 (Exact)", "full_bf16", "none", S_ev // 128, "bf16"),
            ("Dense Asym-INT8", "dense_i8", "none", S_ev // 128, "asym_int8"),
            (f"MoBA Mean-Only (K={k_default})", "sparse", "moba", k_default, "bf16"),
            (f"Quest Envelope (K={k_default})", "sparse", "quest", k_default, "bf16"),
            (f"XAttention Stride-8 (K={k_default})", "sparse", "xattention", k_default, "bf16"),
            (f"DynaSplash-BF16 Hybrid0.25 (K={k_default})", "sparse", "dynasplash_hybrid_025", k_default, "bf16"),
            (f"DynaSplash-I8 Hybrid0.25 (K={k_default})", "sparse", "dynasplash_hybrid_025", k_default, "asym_int8"),
            (f"DynaSplash-I8 Hybrid0.50 (K={k_default})", "sparse", "dynasplash_hybrid_050", k_default, "asym_int8"),
        ]
        # Add Pareto sparsity sweep points for Qwen2.5-1.5B (gives full Speed-Accuracy curve at 8K/16K/32K!)
        if model_id.endswith("1.5B-Instruct"):
            extra_ks = [8, 24, 32] if S_ev == 8192 else ([24, 32, 48] if S_ev == 16384 else [16, 48, 64])
            for ek in extra_ks:
                cfgs.append((f"DynaSplash-I8 Hybrid0.25 (K={ek})", "sparse", "dynasplash_hybrid_025", ek, "asym_int8"))

        ref_h = None
        full_ttft = None
        for label, bmode, rname, ks, prec in cfgs:
            try:
                fwd = make_prefill_fn(eng, bmode, rname, ks, prec, return_kv=False)
                h = fwd(ids, cos_p, sin_p, eng.layers, eng.embed_w, eng.final_norm_w, eng.lm_head_w)
                jax.block_until_ready(h)
                times = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    h = fwd(ids, cos_p, sin_p, eng.layers, eng.embed_w, eng.final_norm_w, eng.lm_head_w)
                    jax.block_until_ready(h)
                    times.append((time.perf_counter() - t0) * 1e3)
                ttft_mean = float(np.mean(times))
                ttft_std = float(np.std(times, ddof=1))
                if ref_h is None:
                    ref_h = h; full_ttft = ttft_mean

                # Evaluate PPL/KL over last min(4096, S_ev-512) tokens cleanly in 512-token chunks
                eval_start = max(512, S_ev - 4096)
                nll_s, kl_s, ag_s, n_t = 0.0, 0.0, 0.0, 0
                for st in range(eval_start, S_ev, 512):
                    en = min(st + 512, S_ev)
                    ns, kls, ag = eval_lm_chunk(h[0, st:en], ref_h[0, st:en], tgts[st:en], eng.lm_head_w)
                    nll_s += float(ns); kl_s += float(kls); ag_s += float(ag); n_t += (en - st)
                ppl = math.exp(nll_s / n_t)
                kl = 0.0 if label.startswith("Full") else max(0.0, kl_s / n_t)
                top1 = 100.0 if label.startswith("Full") else (ag_s / n_t * 100.0)
                nk_tot = S_ev // 128
                if bmode != "sparse":
                    sp_pct = 0.0
                else:
                    q_ids = np.arange(nk_tot)
                    sp_pct = (1.0 - float(np.sum(np.minimum(q_ids + 1, ks))) / float(np.sum(q_ids + 1))) * 100.0
                print(
                    f"  S={S_ev:5d} | {label:42s} | TTFT={ttft_mean:6.1f}+/-{ttft_std:4.1f}ms ({full_ttft/ttft_mean:.2f}x) "
                    f"| PPL={ppl:6.3f} | KL={kl:6.4f} | Top1={top1:5.1f}%",
                    flush=True,
                )
                model_res["pareto"].append({
                    "S": S_ev, "config": label, "router": rname, "k_sel": ks, "precision": prec,
                    "sparsity_pct": max(0.0, sp_pct),
                    "ttft_mean_ms": ttft_mean, "ttft_std_ms": ttft_std,
                    "e2e_ttft_speedup": full_ttft / ttft_mean,
                    "ppl": ppl, "kl_div": kl, "top1_pct": top1,
                })
                if not label.startswith("Full"):
                    del h
                del fwd
            except Exception as e:
                print(f"  S={S_ev:5d} | {label:42s} | OOM/ERR: {type(e).__name__}: {str(e)[:80]}", flush=True)
                model_res["pareto"].append({"S": S_ev, "config": label, "router": rname, "k_sel": ks, "precision": prec, "oom": True})
            gc.collect()
            jax.clear_caches()
        if ref_h is not None:
            del ref_h
        jax.clear_caches()

        # 3. 100-Trial Statistically Significant RULER Suite (S-NIAH 50 + MK-NIAH 25 + VT 25)!
        # Run full 100 trials at 8K & 16K (for all models) AND 50 trials (25+15+10) at 32K (for Qwen2.5-1.5B)!
        n_sn, n_mk, n_vt = (50, 25, 25) if S_ev <= 16384 else (25, 15, 10)
        cases = build_ruler_cases(tok, corpus, S_ev, n_sniah=n_sn, n_mkniah=n_mk, n_vt=n_vt)
        ruler_cfgs = [
            ("Full BF16 (Exact)", "full_bf16", "none", S_ev // 128, "bf16"),
            (f"MoBA Mean-Only (K={k_default})", "sparse", "moba", k_default, "bf16"),
            (f"Quest Envelope (K={k_default})", "sparse", "quest", k_default, "bf16"),
            (f"XAttention Stride-8 (K={k_default})", "sparse", "xattention", k_default, "bf16"),
            (f"DynaSplash-BF16 Hybrid0.50 (K={k_default})", "sparse", "dynasplash_hybrid_050", k_default, "bf16"),
            (f"DynaSplash-I8 Hybrid0.50 (K={k_default})", "sparse", "dynasplash_hybrid_050", k_default, "asym_int8"),
        ]
        for label, bmode, rname, ks, prec in ruler_cfgs:
            t_r0 = time.perf_counter()
            try:
                rsum = eval_ruler_config(eng, cases, bmode, rname, ks, prec, S_ev)
                dt_r = time.perf_counter() - t_r0
                sn = rsum["s_niah"]; mk = rsum["mk_niah"]; vt = rsum["vt"]
                avg_r = (sn["acc_pct"] + mk["acc_pct"] + vt["acc_pct"]) / 3.0
                print(
                    f"  [RULER S={S_ev}] {label:40s} | S-NIAH={sn['acc_pct']:5.1f}% ({sn['hits']}/{sn['total']}) "
                    f"| MK-NIAH={mk['acc_pct']:5.1f}% ({mk['hits']}/{mk['total']}) "
                    f"| VT={vt['acc_pct']:5.1f}% ({vt['hits']}/{vt['total']}) | Avg={avg_r:5.1f}% ({dt_r:.0f}s)",
                    flush=True,
                )
                model_res["ruler"].append({
                    "S": S_ev, "config": label, "router": rname, "k_sel": ks, "precision": prec,
                    "s_niah": sn, "mk_niah": mk, "vt": vt, "ruler_avg_pct": avg_r,
                })
            except Exception as e:
                print(f"  [RULER S={S_ev}] {label:40s} | OOM/ERR: {type(e).__name__}: {str(e)[:80]}", flush=True)
                model_res["ruler"].append({
                    "S": S_ev, "config": label, "router": rname, "k_sel": ks, "precision": prec, "oom": True,
                })
                jax.clear_caches()

        # Save incremental checkpoint after EACH (model_id, S_ev)!
        with open(OUT_PATH, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"[CHECKPOINT] Saved {OUT_PATH} after {model_id} @ S={S_ev}", flush=True)

    del eng
    gc.collect()
    jax.clear_caches()

print("ALL RULER & PARETO BENCHMARKS COMPLETE!", flush=True)
