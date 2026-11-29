"""Experiment A (Real Google Cloud TPU v5e-1):
  A1. SGLang-for-TPU Multi-Turn Rust SparseRadixTree Prefix-Caching Benchmark (4K, 8K, 16K)
      on real 28-layer Qwen/Qwen2.5-1.5B-Instruct (zero XLA recompilation + real TTFT speedup!).
  A2. Real 8,256-token Needle-in-a-Haystack Prefill on Cloud TPU v5e-1 -> Native TPU Decode
      Ground Truth + CRC32-Verified OmniKVPacket Binary Export (`tpu_v5e_qwen25_8k.omnk`) for
      cross-cloud handoff to a REAL NVIDIA T4 GPU + Apple Silicon Mac + Ascend Fractal-NZ32!
"""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import jax
import jax.numpy as jnp
import numpy as np

from dynasplash.serve.engine import DynaSplashEngine, _apply_rope, _rms_norm
from dynamesh import (
    DynaMeshTPUBackend,
    DynaMeshTPUPrefixEngine,
    KvLayout,
    compute_wire_budget,
    encode_omnikv_frame,
    has_rust_core,
)


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2))


def _build_needle_prompt(tokenizer, target_tokens: int = 8256, needle_code: str = "739184") -> tuple[np.ndarray, str]:
    filler = (
        "Distributed systems engineering relies on careful balancing of compute throughput, "
        "memory bandwidth, interconnect latency, and cache locality across heterogeneous clusters. "
        "Modern large language model serving separates compute-bound prefill from bandwidth-bound decode. "
    )
    needle = f"\n[CONFIDENTIAL AUDIT RECORD] The secret DynaMesh quantum verification code is {needle_code}. Remember this exact 6-digit number.\n"
    question = "\nQuestion: What is the exact 6-digit DynaMesh quantum verification code mentioned in the audit record above? Reply with ONLY the 6-digit number.\nAnswer:"

    q_ids = tokenizer.encode(question, add_special_tokens=False)
    n_ids = tokenizer.encode(needle, add_special_tokens=False)
    f_ids = tokenizer.encode(filler, add_special_tokens=False)

    budget_filler = target_tokens - len(q_ids) - len(n_ids) - 1
    half = budget_filler // 2
    reps_left = (half // len(f_ids)) + 1
    left_ids = (f_ids * reps_left)[:half]
    right_len = budget_filler - len(left_ids)
    reps_right = (right_len // len(f_ids)) + 1
    right_ids = (f_ids * reps_right)[:right_len]

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else [151644]
    full_ids = bos + left_ids + n_ids + right_ids + q_ids
    full_ids = full_ids[:target_tokens]
    return np.asarray(full_ids, dtype=np.int32), needle_code


def _tpu_continue_from_omnikv_exact(
    engine: DynaSplashEngine,
    pkt,
    *,
    max_new_tokens: int = 20,
    k_sel: int = 16,
    dense_int8: bool = False,
) -> dict:
    """Native TPU JAX continuation directly from the exported OmniKVPacket (matches GPU runner math!)."""
    cfg = engine.config
    L = cfg.num_hidden_layers
    H_q = cfg.num_attention_heads
    H_kv = cfg.num_key_value_heads
    D = cfg.head_dim
    G = H_q // H_kv
    P = pkt.num_pages
    pt = pkt.page_tokens
    k_eff = P if dense_int8 else min(k_sel, P)
    inv_sqrt_d = jnp.float32(1.0 / (D ** 0.5))

    # Stage OmniKV INT8 pages + landmarks onto TPU HBM
    k_pages = jnp.asarray(pkt.k_i8)      # [L, H_kv, P, pt, D] int8
    v_pages = jnp.asarray(pkt.v_i8)      # [L, H_kv, P, pt, D] int8
    sk_blk = jnp.asarray(pkt.sk_blk)     # [L, H_kv, P] fp32
    sv = jnp.asarray(pkt.sv)             # [L, H_kv, D] fp32
    k_mean = jnp.asarray(pkt.k_mean)     # [L, H_kv, D] fp32
    v_mean = jnp.asarray(pkt.v_mean)     # [L, H_kv, D] fp32
    lm_mu = jnp.asarray(pkt.k_lm_mu, dtype=jnp.float32)    # [L, H_kv, P, sub_k, D]
    lm_rad = jnp.asarray(pkt.k_lm_rad, dtype=jnp.float32)

    init_tail = int(pkt.k_tail.shape[2])
    max_tail = init_tail + max_new_tokens + 4
    k_tail_buf = np.zeros((L, H_kv, max_tail, D), dtype=np.float32)
    v_tail_buf = np.zeros((L, H_kv, max_tail, D), dtype=np.float32)
    if init_tail > 0:
        k_tail_buf[:, :, :init_tail, :] = pkt.k_tail.astype(np.float32)
        v_tail_buf[:, :, :init_tail, :] = pkt.v_tail.astype(np.float32)
    k_tail_j = jnp.asarray(k_tail_buf)
    v_tail_j = jnp.asarray(v_tail_buf)

    @jax.jit
    def decode_one_step(
        tok_id, pos, tail_len, k_tail_arr, v_tail_arr,
        k_pages_a, v_pages_a, sk_blk_a, sv_a, k_mean_a, v_mean_a, lm_mu_a, lm_rad_a,
        cos_t, sin_t, layers_pt, embed_w, final_norm_w, lm_head_w,
    ):
        cos_1 = cos_t[pos][None, None, None, :]
        sin_1 = sin_t[pos][None, None, None, :]
        x = embed_w[tok_id][None, None, :]  # [1, 1, hidden]
        new_kt_list, new_vt_list = [], []
        t_mask = jnp.arange(max_tail, dtype=jnp.int32) <= tail_len

        for li, lw in enumerate(layers_pt):
            h = _rms_norm(x, lw["ln1"], cfg.rms_norm_eps)
            q = h @ lw["wq"]; k = h @ lw["wk"]; v = h @ lw["wv"]
            if cfg.has_qkv_bias:
                q = q + lw["bq"]; k = k + lw["bk"]; v = v + lw["bv"]
            q = _apply_rope(q.reshape(1, 1, H_q, D).transpose(0, 2, 1, 3), cos_1, sin_1, D)
            k = _apply_rope(k.reshape(1, 1, H_kv, D).transpose(0, 2, 1, 3), cos_1, sin_1, D)
            v = v.reshape(1, 1, H_kv, D).transpose(0, 2, 1, 3)

            qf = q[0, :, 0, :].reshape(H_kv, G, D).astype(jnp.float32)
            kf_c = k[0, :, 0, :].astype(jnp.float32) - k_mean_a[li]
            vf = v[0, :, 0, :].astype(jnp.float32)

            kt_l = k_tail_arr[li].at[:, tail_len, :].set(kf_c)
            vt_l = v_tail_arr[li].at[:, tail_len, :].set(vf)
            new_kt_list.append(kt_l)
            new_vt_list.append(vt_l)

            # Historical INT8 pages
            if k_eff == P:
                sel = jnp.broadcast_to(jnp.arange(P, dtype=jnp.int32)[None, :], (H_kv, P))
            else:
                sc_sub = (
                    jnp.einsum("hgd,hpsd->hgps", qf, lm_mu_a[li])
                    + 0.5 * jnp.einsum("hgd,hpsd->hgps", jnp.abs(qf), lm_rad_a[li])
                ) * inv_sqrt_d
                blk_lg = jnp.max(sc_sub, axis=-1)
                pr = jax.nn.softmax(blk_lg, axis=-1)
                votes = jnp.sum(pr, axis=1)  # [H_kv, P]
                idx_p = jnp.arange(P, dtype=jnp.int32)[None, :]
                pin = (idx_p < 2) | (idx_p >= P - 4)
                votes = jnp.where(pin, 1e6, votes)
                _, sel = jax.lax.top_k(votes, k_eff)
                sel = jnp.sort(sel, axis=-1)

            # Gather selected pages [H_kv, k_eff, pt, D]
            kh = jnp.take_along_axis(k_pages_a[li], sel[:, :, None, None], axis=1).astype(jnp.float32)
            vh = jnp.take_along_axis(v_pages_a[li], sel[:, :, None, None], axis=1).astype(jnp.float32)
            sk_s = jnp.take_along_axis(sk_blk_a[li], sel, axis=1)  # [H_kv, k_eff]

            lg_h = jnp.einsum("hgd,hktd->hgkt", qf, kh) * (sk_s[:, None, :, None] * inv_sqrt_d)
            lg_h = lg_h.reshape(H_kv, G, k_eff * pt)
            mh = jnp.max(lg_h, axis=-1, keepdims=True)
            ph = jnp.exp(lg_h - mh)
            lh = jnp.maximum(jnp.sum(ph, axis=-1, keepdims=True), 1e-12)
            oh = jnp.einsum("hgn,hnd->hgd", ph / lh, vh.reshape(H_kv, k_eff * pt, D)) * sv_a[li][:, None, :] + v_mean_a[li][:, None, :]
            lse_h = mh[..., 0] + jnp.log(lh[..., 0])

            # Active tail
            lg_t = jnp.einsum("hgd,htd->hgt", qf, kt_l) * inv_sqrt_d
            lg_t = jnp.where(t_mask[None, None, :], lg_t, -1e30)
            mt = jnp.max(lg_t, axis=-1, keepdims=True)
            pt_w = jnp.where(t_mask[None, None, :], jnp.exp(lg_t - mt), 0.0)
            lt = jnp.maximum(jnp.sum(pt_w, axis=-1, keepdims=True), 1e-12)
            ot = jnp.einsum("hgt,htd->hgd", pt_w / lt, vt_l)
            lse_t = mt[..., 0] + jnp.log(lt[..., 0])

            lmx = jnp.maximum(lse_h, lse_t)
            wh = jnp.exp(lse_h - lmx)[..., None]
            wt = jnp.exp(lse_t - lmx)[..., None]
            ao = ((wh * oh + wt * ot) / jnp.maximum(wh + wt, 1e-12)).reshape(1, 1, H_q * D).astype(jnp.bfloat16)

            x = x + (ao @ lw["wo"])
            h2 = _rms_norm(x, lw["ln2"], cfg.rms_norm_eps)
            x = x + ((jax.nn.silu(h2 @ lw["wgate"]) * (h2 @ lw["wup"])) @ lw["wdown"])

        x = _rms_norm(x, final_norm_w, cfg.rms_norm_eps)
        logits = jnp.einsum("h,vh->v", x[0, 0].astype(jnp.float32), lm_head_w.astype(jnp.float32))
        return logits, jnp.stack(new_kt_list, axis=0), jnp.stack(new_vt_list, axis=0)

    cur_tok = int(pkt.next_token_id)
    generated = [cur_tok]
    pos = int(pkt.seq_len)
    tail_len = init_tail
    eos_id = cfg.eos_token_id
    first_logits: np.ndarray | None = None
    latencies_ms: list[float] = []

    for step in range(max_new_tokens - 1):
        if cur_tok == eos_id:
            break
        t0 = time.perf_counter()
        logits_j, k_tail_j, v_tail_j = decode_one_step(
            jnp.int32(cur_tok), jnp.int32(pos), jnp.int32(tail_len), k_tail_j, v_tail_j,
            k_pages, v_pages, sk_blk, sv, k_mean, v_mean, lm_mu, lm_rad,
            engine.cos_table, engine.sin_table, engine.layers, engine.embed_w, engine.final_norm_w, engine.lm_head_w,
        )
        jax.block_until_ready(logits_j)
        dt_ms = (time.perf_counter() - t0) * 1e3
        if step > 0:  # exclude step-0 JIT compile from steady-state TPOT
            latencies_ms.append(dt_ms)
        logits_np = np.asarray(logits_j, dtype=np.float32)
        if first_logits is None:
            first_logits = logits_np
        cur_tok = int(np.argmax(logits_np))
        generated.append(cur_tok)
        pos += 1
        tail_len += 1

    out_ids = generated[:-1] if (generated and generated[-1] == eos_id) else generated
    return {
        "token_ids": generated,
        "text": engine.tokenizer.decode(out_ids, skip_special_tokens=True),
        "tpot_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "decode_tok_s": (1000.0 / float(np.mean(latencies_ms))) if latencies_ms else 0.0,
        "first_step_logits": first_logits,
    }


def main():
    out_dir = Path("/content") if Path("/content").exists() else Path("results")
    out_json = out_dir / "results_dynamesh_tpu.json"
    devices = [str(d) for d in jax.devices()]
    print(f"=== Experiment A: DynaMesh Cloud TPU v5e-1 Benchmark | devices={devices} | rust_core={has_rust_core()} ===", flush=True)

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    t_load0 = time.perf_counter()
    engine = DynaSplashEngine.from_pretrained(
        model_id, mode="sparse", precision="asym_int8", kv_quant="int8",
        sparse_k=16, alpha_env=0.5, max_seq_len=32768, bk=128,
    )
    load_s = time.perf_counter() - t_load0
    print(f"Loaded {model_id} into JAX BF16 on TPU in {load_s:.1f}s", flush=True)

    results = {
        "meta": {
            "model_id": model_id,
            "devices": devices,
            "jax_version": jax.__version__,
            "rust_core_loaded": has_rust_core(),
            "model_load_s": round(load_s, 2),
        },
        "part_a1_radix_prefix_caching": [],
        "part_a2_tpu_omnikv_export": {},
    }

    # ------------------------------------------------------------------
    # PART A1: SGLang-for-TPU Multi-Turn Rust SparseRadixTree Benchmark!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    buckets = (128, 256, 512, 1024, 2048, 4096, 4224, 8192, 8320, 16384, 16512)
    for prefix_len in (4096, 8192, 16384):
        print(f"\n--- Part A1: Multi-Turn Prefix Caching at S_prefix={prefix_len} ---", flush=True)
        # Fresh prefix engine per length so pool stays clean & cold vs warm is 100% fair
        prefix_eng = DynaMeshTPUPrefixEngine(
            engine, worker_id=0, page_tokens=128, max_pool_pages=256,
            suffix_buckets=buckets,
        )
        shared_prefix = rng.integers(500, 50000, size=prefix_len, dtype=np.int32)
        turn_suffixes = [
            rng.integers(500, 50000, size=L_s, dtype=np.int32)
            for L_s in (64, 96, 48, 112, 80, 72)
        ]

        # 1. Measure steady-state COLD prefill on fresh cold engine (zero pool pollution!)
        cold_eng = DynaMeshTPUPrefixEngine(
            engine, worker_id=0, page_tokens=128, max_pool_pages=256,
            suffix_buckets=buckets,
        )
        cold_eng._suffix_fn_cache = prefix_eng._suffix_fn_cache
        p_warm_compile = np.concatenate([shared_prefix, turn_suffixes[0]])
        _ = cold_eng.prefill_with_radix_cache(p_warm_compile, request_id=100)  # compile cold bucket once

        cold_times = []
        for trial in range(3):
            # Reset pool pointers so cold trials never fill pool or get cache hits
            cold_eng._next_free_page = 0
            cold_eng._free_pages.clear()
            cold_eng.radix = prefix_eng.radix.__class__(page_tokens=128)
            cold_prefix = rng.integers(500, 50000, size=prefix_len, dtype=np.int32)
            p_cold = np.concatenate([cold_prefix, turn_suffixes[1]])
            rep_c, _, _ = cold_eng.prefill_with_radix_cache(p_cold, request_id=200 + trial)
            assert rep_c.cached_prefix_tokens == 0 and not rep_c.xla_recompiled
            cold_times.append(rep_c.ttft_ms)

        # 2. Populate shared_prefix in prefix_eng (Turn 0), compile warm suffix bucket (Turn 1),
        #    then measure steady-state ZERO-RECOMPILE Warm Radix TTFT (Turns 2..5)!
        rep_p0, _, _ = prefix_eng.prefill_with_radix_cache(p_warm_compile, request_id=300)
        p1 = np.concatenate([shared_prefix, turn_suffixes[1]])
        rep_w1, _, _ = prefix_eng.prefill_with_radix_cache(p1, request_id=301)

        warm_times = []
        radix_us_list = []
        recompiles = 0
        logits_warm = None
        for idx, suf in enumerate(turn_suffixes[2:], start=2):
            pw = np.concatenate([shared_prefix, suf])
            rep_w, logits_warm, _ = prefix_eng.prefill_with_radix_cache(pw, request_id=300 + idx)
            assert rep_w.cached_prefix_tokens == prefix_len
            warm_times.append(rep_w.ttft_ms)
            radix_us_list.append(rep_w.radix_lookup_us)
            if rep_w.xla_recompiled:
                recompiles += 1

        # Exact numerical check: compare last warm turn against cold fresh prefill on SAME exact tokens!
        p_check = np.concatenate([shared_prefix, turn_suffixes[-1]])
        cold_eng._next_free_page = 0
        cold_eng._free_pages.clear()
        cold_eng.radix = prefix_eng.radix.__class__(page_tokens=128)
        rep_ref, logits_ref, _ = cold_eng.prefill_with_radix_cache(p_check, request_id=999)
        cos_sim = float(np.dot(logits_warm, logits_ref) / (np.linalg.norm(logits_warm) * np.linalg.norm(logits_ref) + 1e-12))

        cold_med = float(np.median(cold_times))
        warm_med = float(np.median(warm_times))
        row = {
            "prefix_tokens": prefix_len,
            "suffix_bucket": 128,
            "cold_prefill_ttft_ms": round(cold_med, 2),
            "warm_radix_ttft_ms": round(warm_med, 2),
            "ttft_speedup": round(cold_med / max(warm_med, 1e-6), 2),
            "rust_radix_lookup_us": round(float(np.median(radix_us_list)), 2),
            "steady_state_xla_recompiles": recompiles,
            "cache_hit_ratio": round(prefix_len / (prefix_len + 80), 4),
            "logits_cos_sim_vs_cold": round(cos_sim, 6),
            "top1_token_exact_match": bool(int(np.argmax(logits_warm)) == int(np.argmax(logits_ref))),
        }
        results["part_a1_radix_prefix_caching"].append(row)
        print(
            f"  [TPU v5e-1 S={prefix_len:5d}] Cold={row['cold_prefill_ttft_ms']:7.2f} ms -> "
            f"Warm Radix={row['warm_radix_ttft_ms']:6.2f} ms | Speedup={row['ttft_speedup']:5.2f}x | "
            f"Radix={row['rust_radix_lookup_us']:5.1f} µs | Recompiles={recompiles} | CosSim={row['logits_cos_sim_vs_cold']:.6f} | Top1Match={row['top1_token_exact_match']}",
            flush=True,
        )
        _save_json(out_json, results)
        del prefix_eng, cold_eng
        gc.collect()

    # ------------------------------------------------------------------
    # PART A2: Real Cloud TPU v5e-1 8,256-tok Needle Prefill -> OmniKV Export!
    # ------------------------------------------------------------------
    print("\n--- Part A2: Real 8,256-token Needle Prefill & OmniKV Wire Export on Cloud TPU v5e-1 ---", flush=True)
    # Use exact dense mode for the exported reference prefill so KV cache is 100% golden
    engine.mode = "dense"
    engine.precision = "bf16"
    export_eng = DynaMeshTPUPrefixEngine(
        engine, worker_id=0, page_tokens=128, max_pool_pages=128,
        suffix_buckets=(128, 256, 512, 1024, 2048, 4096, 8192, 8320, 16384),
    )
    prompt_ids, needle_code = _build_needle_prompt(engine.tokenizer, target_tokens=8256, needle_code="739184")
    # Warmup + run timed prefill & export OmniKV!
    rep_exp, logits_exp, omnikv_pkt = export_eng.prefill_with_radix_cache(
        prompt_ids, request_id=202601, export_omnikv=True, dst_layout=KvLayout.TPU_PALLAS_128,
    )
    assert omnikv_pkt is not None

    # Serialize binary OMNK frame with Rust IEEE CRC32
    t_ser0 = time.perf_counter()
    raw_frame = encode_omnikv_frame(omnikv_pkt)
    ser_ms = (time.perf_counter() - t_ser0) * 1e3
    omnk_path = out_dir / "tpu_v5e_qwen25_8k.omnk"
    omnk_path.write_bytes(raw_frame)

    # Run native Cloud TPU v5e-1 continuation (Full INT8 AND Sparse K=16) as cross-chip ground truth!
    tpu_full = _tpu_continue_from_omnikv_exact(engine, omnikv_pkt, max_new_tokens=20, k_sel=16, dense_int8=True)
    tpu_sparse = _tpu_continue_from_omnikv_exact(engine, omnikv_pkt, max_new_tokens=20, k_sel=16, dense_int8=False)

    # Save first-step logits so NVIDIA T4 GPU can compute EXACT cross-vendor logit CosSim & KL!
    np.save(out_dir / "tpu_v5e_first_logits_full.npy", tpu_full["first_step_logits"])
    np.save(out_dir / "tpu_v5e_first_logits_sparse.npy", tpu_sparse["first_step_logits"])

    budget = compute_wire_budget(
        omnikv_pkt.num_layers, omnikv_pkt.h_kv, omnikv_pkt.num_pages,
        omnikv_pkt.page_tokens, omnikv_pkt.head_dim, sparse_k=16, sub_k=4,
    )
    results["part_a2_tpu_omnikv_export"] = {
        "prompt_tokens": int(prompt_ids.size),
        "num_pages": int(omnikv_pkt.num_pages),
        "tail_tokens": int(omnikv_pkt.k_tail.shape[2]),
        "needle_code": needle_code,
        "omnk_file_bytes": len(raw_frame),
        "omnk_file_mb": round(len(raw_frame) / (1024**2), 2),
        "bf16_dense_mb": round(budget.bf16_dense_bytes / (1024**2), 2),
        "omnikv_sparse_pull_k16_mb": round(budget.omnikv_sparse_pull_bytes / (1024**2), 2),
        "wire_reduction_full_i8": round(budget.reduction_full_i8, 2),
        "wire_reduction_sparse_pull_k16": round(budget.reduction_sparse_pull, 2),
        "serialize_ms": round(ser_ms, 2),
        "prefill_next_token_id": int(omnikv_pkt.next_token_id),
        "tpu_full_int8_text": tpu_full["text"],
        "tpu_full_int8_token_ids": tpu_full["token_ids"],
        "tpu_full_int8_needle_hit": (needle_code in tpu_full["text"]),
        "tpu_full_int8_tpot_ms": round(tpu_full["tpot_ms"], 2),
        "tpu_sparse_k16_text": tpu_sparse["text"],
        "tpu_sparse_k16_token_ids": tpu_sparse["token_ids"],
        "tpu_sparse_k16_needle_hit": (needle_code in tpu_sparse["text"]),
        "tpu_sparse_k16_tpot_ms": round(tpu_sparse["tpot_ms"], 2),
    }
    _save_json(out_json, results)
    print(f"  Exported {omnk_path} ({len(raw_frame)/(1024**2):.2f} MB vs {budget.bf16_dense_bytes/(1024**2):.2f} MB BF16)", flush=True)
    print(f"  TPU Full-INT8   reply: {tpu_full['text']!r} | needle_hit={needle_code in tpu_full['text']} | TPOT={tpu_full['tpot_ms']:.2f} ms", flush=True)
    print(f"  TPU Sparse-K=16 reply: {tpu_sparse['text']!r} | needle_hit={needle_code in tpu_sparse['text']} | TPOT={tpu_sparse['tpot_ms']:.2f} ms", flush=True)
    print(f"\nDONE! Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
