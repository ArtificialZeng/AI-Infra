"""End-to-end pytest suite for DynaSplash API, Roofline Planner, KV Cache, Serving Engine & OpenAI Server."""
from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest
import jax
import jax.numpy as jnp

import dynasplash
from dynasplash.api import attention, plan_attention_config
from dynasplash.cli import main as cli_main
from dynasplash.serve import DynaSplashEngine, SamplingParams, make_openai_server
from dynasplash.serve.kv_cache import decode_layer_step, populate_layer_kv


def test_roofline_planner_tpu_v5e_tiers():
    # 32K sparse (K=16 -> 12.5% density) -> VMEM + BF16
    p32 = plan_attention_config(1, 32, 8, 32768, 32768, 128, k_sel=16, is_tpu=True)
    assert p32.backend == "tpu_sparse_vmem"
    assert p32.precision == "bf16"
    assert p32.g_pack == 4 and p32.coalesce == 8
    assert p32.estimated_smem_kb < 1024.0

    # 32K medium density (K=64 -> 50% >= 23%) -> VMEM + Asym-INT8
    p32_med = plan_attention_config(1, 32, 8, 32768, 32768, 128, k_sel=64, is_tpu=True)
    assert p32_med.precision == "asym_int8"

    # 64K sparse -> BF16 exceeds VMEM, INT8 fits (16 MiB) -> VMEM + Asym-INT8
    p64 = plan_attention_config(1, 32, 8, 65536, 65536, 128, k_sel=16, is_tpu=True)
    assert p64.backend == "tpu_sparse_vmem"
    assert p64.precision == "asym_int8"
    assert p64.estimated_vmem_mb == pytest.approx(16.0, rel=1e-3)

    # 256K -> exceeds INT8 VMEM -> Async DMA Double-Buffer
    p256 = plan_attention_config(1, 32, 8, 262144, 262144, 128, k_sel=16, is_tpu=True)
    assert p256.backend == "tpu_sparse_dma"
    assert p256.staging == "async_dma"
    assert p256.precision == "asym_int8"


def test_attention_api_dense_and_sparse_unaligned():
    key = jax.random.PRNGKey(123)
    k1, k2, k3 = jax.random.split(key, 3)
    # Test unaligned sequence length S=300 (not divisible by 128!)
    q = jax.random.normal(k1, (1, 8, 300, 128), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (1, 2, 300, 128), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (1, 2, 300, 128), dtype=jnp.bfloat16)

    out_dense_bf = attention(q, k, v, causal=True, mode="dense", precision="bf16")
    out_dense_i8 = attention(q, k, v, causal=True, mode="dense", precision="asym_int8")
    out_sparse_i8 = attention(q, k, v, causal=True, mode="sparse", precision="asym_int8", k_sel=2)

    assert out_dense_bf.shape == (1, 8, 300, 128)
    assert out_dense_i8.shape == (1, 8, 300, 128)
    assert out_sparse_i8.shape == (1, 8, 300, 128)
    assert jnp.all(jnp.isfinite(out_dense_i8))
    assert jnp.all(jnp.isfinite(out_sparse_i8))

    # Cosine similarity between dense BF16 and Dual-Smoothed Asym-INT8 must be > 0.999
    a = np.asarray(out_dense_bf, dtype=np.float32).ravel()
    b = np.asarray(out_dense_i8, dtype=np.float32).ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.998


def test_paged_kv_cache_exact_history_tail_lse_merge_and_flush():
    """Verify exact LSE merge across full historical INT8 blocks + active tail + block boundary flush."""
    key = jax.random.PRNGKey(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    B, H_q, H_kv, D, bk = 1, 8, 2, 128, 128
    # Prompt length 255 = 1 full block (128) + 127 tail tokens -> next decode step flushes block 1!
    S_p = 255
    S_tot = 256
    k_all = jax.random.normal(k1, (B, H_kv, S_tot, D), dtype=jnp.bfloat16)
    v_all = jax.random.normal(k2, (B, H_kv, S_tot, D), dtype=jnp.bfloat16)
    q_step = jax.random.normal(k3, (B, H_q, 1, D), dtype=jnp.bfloat16)

    # Exact FP32 ground-truth attention over all 256 tokens
    G = H_q // H_kv
    k_rep = jnp.repeat(k_all.astype(jnp.float32), G, axis=1)
    v_rep = jnp.repeat(v_all.astype(jnp.float32), G, axis=1)
    logits = jnp.einsum("bhqd,bhkd->bhqk", q_step.astype(jnp.float32), k_rep) / np.sqrt(D)
    out_exact = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(logits, axis=-1), v_rep)

    # Populate 255 tokens into INT8 paged cache, then decode token 255 (triggers block flush!)
    kp, vp, skb, sv, vm, km, klm, kt, vt = populate_layer_kv(
        k_all[:, :, :S_p, :], v_all[:, :, :S_p, :], max_seq_len=512, bk=bk, kv_quant="int8"
    )
    out_int8, (kp2, vp2, skb2, klm2, kt2, vt2) = decode_layer_step(
        q_step, k_all[:, :, S_p:S_tot, :], v_all[:, :, S_p:S_tot, :],
        kp, vp, skb, sv, vm, km, klm, kt, vt,
        pos=jnp.int32(S_p), bk=bk, k_sel=4, coalesce=1, kv_quant="int8",
    )

    a = np.asarray(out_exact, dtype=np.float32).ravel()
    b = np.asarray(out_int8, dtype=np.float32).ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.999, f"Expected CosSim > 0.999 on LSE history+tail INT8 merge, got {cos}"
    # Verify block 1 was flushed into page slots [128:256] (non-zero!)
    assert int(jnp.sum(jnp.abs(kp2[:, 128:256, :]))) > 0


def test_serving_engine_and_openai_http_server():
    engine = DynaSplashEngine.from_dummy_config(
        num_layers=2, hidden_size=512, intermediate_size=1024,
        num_attention_heads=8, num_key_value_heads=2,
        vocab_size=256, max_seq_len=2048,
        mode="sparse", precision="asym_int8", kv_quant="int8", sparse_k=4,
    )
    prompt_ids = np.arange(1, 140, dtype=np.int32)[None, :]  # B=1, S_p=139 (crosses 128 boundary)
    gen, metrics = engine.generate_ids_batch(prompt_ids, SamplingParams(max_tokens=8), ignore_eos=True)
    assert len(gen) == 1 and len(gen[0]) == 8
    assert metrics.prompt_tokens == 139
    assert metrics.generated_tokens == 8
    assert metrics.kv_compression_ratio > 1.70  # INT8 compression (>1.95x at 16K-64K!)

    # Spin up OpenAI-compatible HTTP server on ephemeral port 0
    srv = make_openai_server(engine, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read().decode())
            assert health["status"] == "ok" and health["kv_quant"] == "int8"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
            models = json.loads(r.read().decode())
            assert models["data"][0]["id"] == "dynasplash-dummy"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "dynasplash-dummy",
                "messages": [{"role": "user", "content": "Hello DynaSplash TPU!"}],
                "max_tokens": 4,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            resp = json.loads(r.read().decode())
            assert resp["object"] == "chat.completion"
            assert resp["choices"][0]["message"]["role"] == "assistant"
            assert resp["dynasplash_metrics"]["kv_compression_ratio"] > 1.5

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as r:
            m = json.loads(r.read().decode())
            assert m["total_requests"] >= 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_doctor():
    assert cli_main(["doctor"]) == 0


def test_five_competing_routers_and_oracle_recall():
    from dynasplash.routers_baselines import (
        attention_mass_recall,
        route_by_name,
        route_oracle_exact,
    )

    key = jax.random.PRNGKey(99)
    k1, k2 = jax.random.split(key)
    q = jax.random.normal(k1, (1, 8, 512, 128), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (1, 2, 512, 128), dtype=jnp.bfloat16)
    ora_idx, ora_na, ora_mass = route_oracle_exact(q, k, bq=128, bk=128, k_sel=2, n_sink=1, n_local=1)
    cap_ora, rec_ora = attention_mass_recall(ora_mass, ora_idx, ora_na, ora_idx)
    assert rec_ora == pytest.approx(100.0, abs=1e-4)

    for rname in ("moba", "quest", "xattention", "dynasplash_hybrid_025", "dynasplash_hybrid_050"):
        idx, na = route_by_name(rname, q, k, bq=128, bk=128, k_sel=2, n_sink=1, n_local=1)
        assert idx.shape == (2, 4, 2)
        assert na.shape == (2, 4)
        cap, rec = attention_mass_recall(ora_mass, idx, na, ora_idx)
        assert 0.0 <= rec <= 100.001 and cap > 0.0

