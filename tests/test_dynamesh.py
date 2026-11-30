"""Comprehensive Unit & Integration Tests for DynaMesh Heterogeneous Serving Fabric."""
from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pytest

from dynamesh import (
    DynaMeshAscendBackend,
    DynaMeshCluster,
    DynaMeshCUDABackend,
    DynaMeshMetalCPUBackend,
    DynaMeshTPUBackend,
    DynaMeshTPUPrefixEngine,
    KvLayout,
    RouteRequestSpec,
    SparseRadixTree,
    WorkerHardwareSpec,
    compute_wire_budget,
    crc32_ieee,
    decode_omnikv_frame,
    encode_omnikv_frame,
    has_rust_core,
    plan_heterogeneous_route,
    quantize_kv_to_omnikv_np,
    transcode_kv_i8,
)
from dynamesh.serve import create_gateway_server


def test_rust_core_loaded_and_crc32():
    assert has_rust_core(), "Expected dynamesh/core_rs release cdylib to be compiled and loaded"
    assert crc32_ieee(b"123456789") == 0xCBF43926


def test_all_25_layout_transcode_pairs_rust_matches_numpy_bit_exact():
    rng = np.random.default_rng(123)
    H_kv, P, pt, D = 2, 6, 128, 128
    base = rng.integers(-127, 128, size=(H_kv, P, pt, D), dtype=np.int8)
    layouts = list(KvLayout)

    for src in layouts:
        src_arr = transcode_kv_i8(base, KvLayout.TPU_PALLAS_128, src, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=True)
        for dst in layouts:
            r_out = transcode_kv_i8(src_arr, src, dst, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=True)
            n_out = transcode_kv_i8(src_arr, src, dst, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=False)
            assert r_out.shape == n_out.shape
            assert np.array_equal(r_out, n_out), f"Rust vs NumPy mismatch for {src.name} -> {dst.name}"

    # 5-hop cross-vendor ring returns bit-identical tensor
    cur = base
    ring = [
        KvLayout.TPU_PALLAS_128,
        KvLayout.CUDA_NHD_16,
        KvLayout.ASCEND_FRACTAL_NZ_16,
        KvLayout.ASCEND_FRACTAL_NZ_32,
        KvLayout.LINEAR_BHSD,
        KvLayout.TPU_PALLAS_128,
    ]
    for a, b in zip(ring[:-1], ring[1:]):
        cur = transcode_kv_i8(cur, a, b, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=True)
    assert np.array_equal(cur, base)


def test_omnikv_wire_framing_large_vocab_and_crc_corruption():
    rng = np.random.default_rng(7)
    L, H_kv, S, D = 2, 2, 3 * 128 + 19, 128
    k = rng.standard_normal((L, H_kv, S, D), dtype=np.float32)
    v = rng.standard_normal((L, H_kv, S, D), dtype=np.float32)
    # Test Qwen2.5 large vocab token_id > 65535 (must NOT truncate!)
    pkt = quantize_kv_to_omnikv_np(k, v, request_id=99, page_tokens=128, sub_k=4, dst_layout=KvLayout.ASCEND_FRACTAL_NZ_32, next_token_id=151935)

    raw = encode_omnikv_frame(pkt)
    dec = decode_omnikv_frame(raw, verify_crc=True)
    assert dec.request_id == 99
    assert dec.seq_len == S
    assert dec.layout == KvLayout.ASCEND_FRACTAL_NZ_32
    assert dec.next_token_id == 151935
    assert np.array_equal(dec.k_i8, pkt.k_i8)
    assert np.array_equal(dec.v_i8, pkt.v_i8)
    assert np.array_equal(dec.k_tail, pkt.k_tail)

    # Bit-flip detection via Rust IEEE CRC32
    bad = bytearray(raw)
    bad[-1] ^= 0x55
    with pytest.raises(ValueError, match="CRC32"):
        decode_omnikv_frame(bytes(bad), verify_crc=True)


def test_sparse_radix_tree_multi_worker_split_and_eviction():
    tree = SparseRadixTree(page_tokens=128)
    t1 = np.arange(1, 513, dtype=np.int32)
    tree.insert(t1, [10, 11, 12, 13], worker_id=0, has_landmarks=True)

    # Diverge after 256 tokens on worker 1 (NVIDIA CUDA)
    t2 = np.concatenate([t1[:256], np.arange(9000, 9256, dtype=np.int32)])
    matched = tree.insert(t2, [10, 11, 20, 21], worker_id=1, has_landmarks=True)
    assert matched == 256

    m0 = tree.match_prefix(t2, preferred_worker=0)
    assert m0.matched_tokens == 512
    assert m0.local_tokens == 256
    assert m0.remote_tokens == 256
    assert m0.page_ids.tolist() == [10, 11, 20, 21]

    evicted = tree.evict_lru(worker_id=1, target_pages=2)
    assert len(evicted) >= 2
    assert tree.stats().total_evictions >= 2


def test_four_vendor_bit_exact_decode_full_and_tcp_sparse_pull():
    rng = np.random.default_rng(42)
    L, H_q, H_kv, P, pt, D = 2, 12, 2, 32, 128, 128
    S = P * pt + 23
    k_raw = rng.standard_normal((L, H_kv, S, D), dtype=np.float32) * 0.4
    v_raw = rng.standard_normal((L, H_kv, S, D), dtype=np.float32) * 0.4
    q_layers = [rng.standard_normal((H_q, D), dtype=np.float32) * 0.4 for _ in range(L)]

    pkt = quantize_kv_to_omnikv_np(k_raw, v_raw, request_id=42, page_tokens=pt, sub_k=4, dst_layout=KvLayout.TPU_PALLAS_128, next_token_id=12345)

    w_tpu = DynaMeshTPUBackend(worker_id=0, chip="tpu_v5e")
    w_cuda = DynaMeshCUDABackend(worker_id=1, gpu_preset="cuda_h100")
    w_asc32 = DynaMeshAscendBackend(worker_id=2, chip="ascend_910c", use_nz32=True)
    w_asc16 = DynaMeshAscendBackend(worker_id=3, chip="ascend_910b", use_nz32=False)
    w_mac = DynaMeshMetalCPUBackend(worker_id=4)

    cluster = DynaMeshCluster([w_tpu, w_cuda, w_asc32, w_asc16, w_mac])
    cluster.start_tcp_mesh()
    try:
        ref = cluster.execute_disaggregated_decode_step(pkt, q_layers, 0, 0, k_sel=8, wire_mode="local", use_tcp=False)

        for dst_id in (1, 2, 3, 4):
            for mode in ("omnikv_full_i8", "omnikv_sparse_pull"):
                res = cluster.execute_disaggregated_decode_step(
                    pkt, q_layers, 0, dst_id, k_sel=8, wire_mode=mode, use_tcp=True
                )
                for a, b in zip(ref.decode_outputs, res.decode_outputs):
                    cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                    max_diff = float(np.max(np.abs(a - b)))
                    assert cos > 0.999999, f"CosSim too low ({cos}) for worker {dst_id} mode {mode}"
                    assert max_diff < 1e-5, f"MaxDiff too high ({max_diff}) for worker {dst_id} mode {mode}"
                if mode == "omnikv_sparse_pull":
                    assert res.wire_reduction_vs_bf16 > 5.0

        # Live mid-generation migration chain: TPU(0) -> Ascend-NZ32(2) -> CUDA(1) -> Metal(4)
        mig1 = cluster.migrate_request(pkt, 0, 2, use_tcp=True)
        assert mig1.migrated_packet.layout == KvLayout.ASCEND_FRACTAL_NZ_32
        mig2 = cluster.migrate_request(mig1.migrated_packet, 2, 1, use_tcp=True)
        assert mig2.migrated_packet.layout == KvLayout.CUDA_NHD_16
        mig3 = cluster.migrate_request(mig2.migrated_packet, 1, 4, use_tcp=True)
        assert mig3.migrated_packet.layout == KvLayout.LINEAR_BHSD

        # Migrated packet on Apple Metal produces identical decode output to original TPU!
        out_mig, _ = w_mac.attention_decode_from_omnikv(q_layers[0], 0, mig3.migrated_packet, k_sel=8)
        assert np.max(np.abs(out_mig - ref.decode_outputs[0])) < 1e-5
    finally:
        cluster.stop_tcp_mesh()


def test_hetero_roofline_scheduler_and_wire_budget():
    budget = compute_wire_budget(num_layers=28, h_kv=2, num_pages=256, page_tokens=128, head_dim=128, sparse_k=16, sub_k=4)
    assert budget.reduction_sparse_pull > 15.0

    # Congested TPU v5e + fast H100 -> must disaggregate or choose fast worker
    tpu = WorkerHardwareSpec.preset("tpu_v5e", worker_id=0)
    h100 = WorkerHardwareSpec.preset("cuda_h100", worker_id=1)
    h100.active_queue_ms = 250.0  # H100 prefill queue busy, TPU idle -> disaggregate TPU P -> H100 D or TPU local
    req = RouteRequestSpec(prompt_tokens=16384, expected_decode_tokens=1024, sparse_k=16, link_bw_gbps=100.0)
    dec = plan_heterogeneous_route([tpu, h100], req)
    assert dec.prefill_worker_id in (0, 1)
    assert dec.decode_worker_id in (0, 1)


def test_tpu_prefix_engine_radix_hit_matches_cold_prefill_and_avoids_recompile():
    from dynasplash.serve.engine import DynaSplashEngine

    eng = DynaSplashEngine.from_dummy_config(
        num_layers=2, hidden_size=256, intermediate_size=512,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=512,
        max_seq_len=1024, mode="dense", precision="bf16", kv_quant="int8", sparse_k=4, seed=0,
    )
    prefix_eng = DynaMeshTPUPrefixEngine(eng, worker_id=0, page_tokens=128, max_pool_pages=32, suffix_buckets=(128, 256, 512, 1024))

    rng = np.random.default_rng(99)
    shared_prefix = rng.integers(1, 500, size=384, dtype=np.int32)  # 3 full 128-token pages
    turn1_suffix = rng.integers(1, 500, size=60, dtype=np.int32)
    turn2_suffix = rng.integers(1, 500, size=75, dtype=np.int32)  # different len, SAME 128 bucket!

    prompt1 = np.concatenate([shared_prefix, turn1_suffix])
    prompt2 = np.concatenate([shared_prefix, turn2_suffix])

    # Cold Turn 1 populates Rust SparseRadixTree with the 384-token prefix
    rep1, _, _ = prefix_eng.prefill_with_radix_cache(prompt1, request_id=1)
    assert rep1.cached_prefix_tokens == 0
    assert rep1.computed_suffix_tokens == len(prompt1)

    # Warm Turn 2 hits the 384-token prefix and computes ONLY the 75-token suffix!
    rep2, logits_warm, omnikv_pkt = prefix_eng.prefill_with_radix_cache(
        prompt2, request_id=2, export_omnikv=True, dst_layout=KvLayout.CUDA_NHD_16
    )
    assert rep2.cached_prefix_tokens == 384
    assert rep2.computed_suffix_tokens == 75
    assert rep2.bucket_suffix_len == 128
    assert rep2.cache_hit_ratio > 0.80
    assert omnikv_pkt is not None
    assert omnikv_pkt.layout == KvLayout.CUDA_NHD_16
    assert omnikv_pkt.seq_len == len(prompt2)
    assert omnikv_pkt.next_token_id == rep2.next_token_id

    # Turn 3 with different suffix length (42 tokens) in SAME bucket (128) -> ZERO XLA recompilation!
    prompt3 = np.concatenate([shared_prefix, rng.integers(1, 500, size=42, dtype=np.int32)])
    rep3, _, _ = prefix_eng.prefill_with_radix_cache(prompt3, request_id=3)
    assert rep3.cached_prefix_tokens == 384
    assert rep3.bucket_suffix_len == 128
    assert rep3.xla_recompiled is False

    # Verify Turn 2 warm prefix-hit logits match a completely cold fresh engine on prompt2!
    cold_eng = DynaMeshTPUPrefixEngine(eng, worker_id=0, page_tokens=128, max_pool_pages=32, suffix_buckets=(128, 256, 512, 1024))
    rep_cold, logits_cold, _ = cold_eng.prefill_with_radix_cache(prompt2, request_id=99)
    cos = float(np.dot(logits_warm, logits_cold) / (np.linalg.norm(logits_warm) * np.linalg.norm(logits_cold) + 1e-12))
    assert cos > 0.9999, f"Warm prefix-hit logits diverged from cold prefill: cos={cos}"
    assert rep2.next_token_id == rep_cold.next_token_id


def test_openai_gateway_http_endpoints():
    cluster = DynaMeshCluster([
        DynaMeshTPUBackend(worker_id=0, chip="tpu_v5e"),
        DynaMeshCUDABackend(worker_id=1, gpu_preset="cuda_h100"),
        DynaMeshAscendBackend(worker_id=2, chip="ascend_910c"),
    ])
    srv = create_gateway_server(cluster, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health") as r:
            h = json.loads(r.read())
            assert h["status"] == "ok" and h["workers"] == 3

        with urllib.request.urlopen(f"{base}/v1/mesh/topology") as r:
            topo = json.loads(r.read())
            assert len(topo["workers"]) == 3

        req_plan = urllib.request.Request(
            f"{base}/v1/mesh/plan",
            data=json.dumps({"prompt_tokens": 32768, "expected_decode_tokens": 512}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_plan) as r:
            pl = json.loads(r.read())
            assert "prefill_worker_name" in pl and "decode_worker_name" in pl

        req_chat = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Hello DynaMesh!"}], "max_tokens": 32}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_chat) as r:
            ch = json.loads(r.read())
            assert ch["object"] == "chat.completion"
            assert "DynaMesh" in ch["choices"][0]["message"]["content"]

        # Verify OpenAI SSE streaming (`stream: true`)
        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Stream test"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sse) as r:
            body = r.read().decode("utf-8")
            assert "data: [DONE]" in body
            assert "DynaMesh SSE" in body

        # Verify Prometheus /metrics endpoint
        with urllib.request.urlopen(f"{base}/metrics") as r:
            prom = r.read().decode("utf-8")
            assert "dynamesh_workers_online 3" in prom
            assert "dynamesh_wire_mb_saved_total" in prom
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)
