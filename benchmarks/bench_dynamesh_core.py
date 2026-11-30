"""DynaMesh Control-Plane, Rust SIMD OmniKV Transcoder & Heterogeneous Wire/Roofline Benchmarks.

Produces reproducible empirical measurements saved to `results/results_dynamesh_core.json`:
  1. Rust `SparseRadixTree` vs Pure-Python SGLang-style RadixTree (1K -> 25K prefixes)
  2. Rust SIMD `OmniKV` Layout Transcoder vs NumPy across TPU/CUDA/Ascend-NZ32/Metal (8K -> 64K)
  3. OmniKV Wire Bandwidth & Transfer Latency (BF16 Dense vs FP8 vs OmniKV Full-INT8 vs Two-Phase Sparse-Pull)
  4. Rust `HeteroRooflineScheduler` Latency & Cross-Chip Disaggregation Benefit Matrix
"""
from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from dynamesh.core_ffi import (
    KvLayout,
    RouteRequestSpec,
    SparseRadixTree,
    WorkerHardwareSpec,
    compute_wire_budget,
    has_rust_core,
    plan_heterogeneous_route,
    transcode_kv_i8,
)


class _PurePythonRadixNode:
    __slots__ = ("children", "key", "pages", "worker")

    def __init__(self, key: tuple[int, ...], pages: list[int], worker: int):
        self.children: dict[int, _PurePythonRadixNode] = {}
        self.key = key
        self.pages = pages
        self.worker = worker


class _PurePythonRadixTree:
    """Representative pure-Python SGLang-style RadixAttention prefix tree baseline."""

    def __init__(self, page_tokens: int = 128):
        self.page_tokens = page_tokens
        self.root = _PurePythonRadixNode((), [], 0)

    def insert(self, tokens: list[int], page_ids: list[int], worker_id: int) -> None:
        n_full = (len(tokens) // self.page_tokens) * self.page_tokens
        toks = tuple(tokens[:n_full])
        pids = list(page_ids[: n_full // self.page_tokens])
        node = self.root
        pos = 0
        while pos < len(toks):
            first = toks[pos]
            child = node.children.get(first)
            if child is None:
                node.children[first] = _PurePythonRadixNode(toks[pos:], pids[pos // self.page_tokens :], worker_id)
                return
            ck = child.key
            rem = toks[pos:]
            common = 0
            lim = min(len(ck), len(rem))
            while common < lim and ck[common] == rem[common]:
                common += 1
            common = (common // self.page_tokens) * self.page_tokens
            if common == 0:
                return
            if common < len(ck):
                split_p = common // self.page_tokens
                tail = _PurePythonRadixNode(ck[common:], child.pages[split_p:], child.worker)
                tail.children = child.children
                child.key = ck[:common]
                child.pages = child.pages[:split_p]
                child.children = {tail.key[0]: tail}
            pos += common
            node = child

    def match_prefix(self, tokens: list[int]) -> int:
        n_full = (len(tokens) // self.page_tokens) * self.page_tokens
        toks = tuple(tokens[:n_full])
        node = self.root
        pos = 0
        while pos < len(toks):
            child = node.children.get(toks[pos])
            if child is None:
                break
            ck = child.key
            rem = toks[pos:]
            common = 0
            lim = min(len(ck), len(rem))
            while common < lim and ck[common] == rem[common]:
                common += 1
            common = (common // self.page_tokens) * self.page_tokens
            pos += common
            if common < len(ck):
                break
            node = child
        return pos


def bench_radix_tree() -> list[dict]:
    rng = np.random.default_rng(42)
    pt = 128
    shared_sys = rng.integers(100, 30000, size=1024, dtype=np.int32)  # 8-page system prompt
    results = []

    for n_prefixes in (1000, 5000, 10000, 25000):
        # Generate realistic multi-tenant shared-prefix tree (64 system prompts x branching turns)
        sys_pool = [rng.integers(100, 30000, size=512, dtype=np.int32) for _ in range(32)]
        seqs_np = []
        seqs_py = []
        pids_np = []
        pids_py = []
        for i in range(n_prefixes):
            s0 = sys_pool[i % 32]
            turn1 = rng.integers(100, 30000, size=256, dtype=np.int32)
            # Encode unique branch id at start of turn1 so every prefix is a real tree branch
            turn1[0] = 40000 + (i // 32)
            seq = np.concatenate([shared_sys[:256], s0, turn1])  # 1024 tokens = 8 pages
            pid = np.arange(i * 8, (i + 1) * 8, dtype=np.uint32)
            seqs_np.append(seq)
            seqs_py.append(seq.tolist())
            pids_np.append(pid)
            pids_py.append(pid.tolist())

        # Rust SparseRadixTree insert + lookup
        rtree = SparseRadixTree(page_tokens=pt)
        t0 = time.perf_counter()
        for i in range(n_prefixes):
            rtree.insert(seqs_np[i], pids_np[i], worker_id=i % 4, has_landmarks=True)
        rust_ins_ms = (time.perf_counter() - t0) * 1e3

        n_queries = 2000
        q_idx = rng.integers(0, n_prefixes, size=n_queries)
        t0 = time.perf_counter()
        hit_r = 0
        for idx in q_idx:
            hit_r += rtree.match_prefix(seqs_np[idx], preferred_worker=0).matched_tokens
        rust_q_us = ((time.perf_counter() - t0) * 1e6) / n_queries

        # Pure-Python RadixTree insert + lookup
        ptree = _PurePythonRadixTree(page_tokens=pt)
        t0 = time.perf_counter()
        for i in range(n_prefixes):
            ptree.insert(seqs_py[i], pids_py[i], worker_id=i % 4)
        py_ins_ms = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        hit_p = 0
        for idx in q_idx:
            hit_p += ptree.match_prefix(seqs_py[idx])
        py_q_us = ((time.perf_counter() - t0) * 1e6) / n_queries

        assert hit_r == hit_p, f"Hit mismatch: {hit_r} vs {hit_p}"
        row = {
            "num_prefixes": n_prefixes,
            "seq_len": 1024,
            "rust_insert_total_ms": round(rust_ins_ms, 2),
            "python_insert_total_ms": round(py_ins_ms, 2),
            "insert_speedup": round(py_ins_ms / max(rust_ins_ms, 1e-6), 2),
            "rust_lookup_us": round(rust_q_us, 3),
            "python_lookup_us": round(py_q_us, 3),
            "lookup_speedup": round(py_q_us / max(rust_q_us, 1e-6), 2),
        }
        results.append(row)
        print(
            f"  [Radix N={n_prefixes:5d}] Rust={row['rust_lookup_us']:6.2f} µs | "
            f"Py={row['python_lookup_us']:7.2f} µs | Lookup Speedup={row['lookup_speedup']:6.2f}x | "
            f"Insert Speedup={row['insert_speedup']:5.2f}x"
        )
    return results


def bench_omnikv_transcoder() -> list[dict]:
    rng = np.random.default_rng(7)
    H_kv, pt, D = 2, 128, 128  # Qwen2.5-1.5B per-layer KV heads (scale x28 for full model)
    hops = [
        ("TPU_PALLAS_128 -> CUDA_NHD_16", KvLayout.TPU_PALLAS_128, KvLayout.CUDA_NHD_16),
        ("TPU_PALLAS_128 -> ASCEND_NZ32", KvLayout.TPU_PALLAS_128, KvLayout.ASCEND_FRACTAL_NZ_32),
        ("CUDA_NHD_16 -> ASCEND_NZ32", KvLayout.CUDA_NHD_16, KvLayout.ASCEND_FRACTAL_NZ_32),
        ("ASCEND_NZ32 -> TPU_PALLAS_128", KvLayout.ASCEND_FRACTAL_NZ_32, KvLayout.TPU_PALLAS_128),
        ("TPU_PALLAS_128 -> LINEAR_BHSD", KvLayout.TPU_PALLAS_128, KvLayout.LINEAR_BHSD),
    ]
    results = []
    for seq_len in (8192, 16384, 32768):
        P = seq_len // pt
        base = rng.integers(-127, 128, size=(H_kv, P, pt, D), dtype=np.int8)
        nbytes = base.size  # 1 byte per INT8 element
        iters = 30 if seq_len <= 16384 else 15
        for label, src_l, dst_l in hops:
            src_arr = transcode_kv_i8(base, KvLayout.TPU_PALLAS_128, src_l, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=True)
            # Warmup
            _ = transcode_kv_i8(src_arr, src_l, dst_l, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=True)
            _ = transcode_kv_i8(src_arr, src_l, dst_l, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=False)

            t0 = time.perf_counter()
            for _ in range(iters):
                out_r = transcode_kv_i8(src_arr, src_l, dst_l, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=True)
            rust_ms = ((time.perf_counter() - t0) * 1e3) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                out_n = transcode_kv_i8(src_arr, src_l, dst_l, h_kv=H_kv, num_pages=P, page_tokens=pt, head_dim=D, use_rust=False)
            np_ms = ((time.perf_counter() - t0) * 1e3) / iters
            assert np.array_equal(out_r, out_n)

            # Read + write bandwidth (2x tensor bytes)
            rust_gbps = (2.0 * nbytes / 1e9) / (rust_ms / 1e3)
            np_gbps = (2.0 * nbytes / 1e9) / (np_ms / 1e3)
            # Full 28-layer K+V sparse-pull (K=16 pages = 2048 tokens) transcode latency!
            full_28l_k16_ms = rust_ms * (16.0 / P) * 28.0 * 2.0
            row = {
                "seq_len": seq_len,
                "hop": label,
                "tensor_mb": round(nbytes / (1024 * 1024), 2),
                "rust_ms": round(rust_ms, 4),
                "numpy_ms": round(np_ms, 4),
                "speedup": round(np_ms / max(rust_ms, 1e-6), 2),
                "rust_effective_gbps": round(rust_gbps, 2),
                "numpy_effective_gbps": round(np_gbps, 2),
                "est_28L_sparse_k16_kv_ms": round(full_28l_k16_ms, 3),
            }
            results.append(row)
            print(
                f"  [Transcode S={seq_len:5d} {label:30s}] Rust={row['rust_ms']:6.3f} ms ({row['rust_effective_gbps']:5.2f} GB/s) | "
                f"NumPy={row['numpy_ms']:6.3f} ms | Speedup={row['speedup']:5.2f}x | 28L K=16 KV={row['est_28L_sparse_k16_kv_ms']:5.2f} ms"
            )
    return results


def bench_wire_budgets_and_scheduler() -> dict:
    wire_rows = []
    # 28L Qwen2.5-1.5B (H_kv=2) AND 32L Llama-3.1-8B (H_kv=8)
    models = [
        ("Qwen2.5-1.5B (28L, H_kv=2)", 28, 2, 128),
        ("Qwen2.5-7B (28L, H_kv=4)", 28, 4, 128),
        ("Llama-3.1-8B (32L, H_kv=8)", 32, 8, 128),
    ]
    for mname, L, hkv, D in models:
        for seq_len in (8192, 16384, 32768, 65536, 131072):
            P = seq_len // 128
            for k_sel in (16, 32):
                b = compute_wire_budget(L, hkv, P, 128, D, sparse_k=k_sel, sub_k=4)
                wire_rows.append({
                    "model": mname,
                    "seq_len": seq_len,
                    "sparse_k": k_sel,
                    "bf16_dense_mb": round(b.bf16_dense_bytes / (1024**2), 2),
                    "omnikv_full_i8_mb": round(b.omnikv_full_i8_bytes / (1024**2), 2),
                    "omnikv_landmarks_mb": round(b.omnikv_landmarks_bytes / (1024**2), 2),
                    "omnikv_sparse_pull_mb": round(b.omnikv_sparse_pull_bytes / (1024**2), 2),
                    "reduction_full_i8": round(b.reduction_full_i8, 2),
                    "reduction_sparse_pull": round(b.reduction_sparse_pull, 2),
                    "transfer_25gbps_bf16_ms": round((b.bf16_dense_bytes * 8.0) / (25e9) * 1e3, 2),
                    "transfer_25gbps_sparse_ms": round((b.omnikv_sparse_pull_bytes * 8.0) / (25e9) * 1e3, 2),
                    "transfer_100gbps_bf16_ms": round((b.bf16_dense_bytes * 8.0) / (100e9) * 1e3, 2),
                    "transfer_100gbps_sparse_ms": round((b.omnikv_sparse_pull_bytes * 8.0) / (100e9) * 1e3, 2),
                })

    # Benchmark Rust HeteroRooflineScheduler latency (10,000 plans over 8 heterogeneous workers)
    workers = [
        WorkerHardwareSpec.preset("tpu_v5e", 0),
        WorkerHardwareSpec.preset("tpu_v6e", 1),
        WorkerHardwareSpec.preset("cuda_t4", 2),
        WorkerHardwareSpec.preset("cuda_h100", 3),
        WorkerHardwareSpec.preset("ascend_910b", 4),
        WorkerHardwareSpec.preset("ascend_910c", 5),
        WorkerHardwareSpec.preset("apple_metal", 6),
        WorkerHardwareSpec.preset("cuda_l4", 7),
    ]
    req = RouteRequestSpec(prompt_tokens=32768, expected_decode_tokens=512, num_layers=32, h_q=32, h_kv=8, head_dim=128, hidden_size=4096, sparse_k=16, link_bw_gbps=100.0)
    for _ in range(100):
        plan_heterogeneous_route(workers, req)
    t0 = time.perf_counter()
    for _ in range(10000):
        dec = plan_heterogeneous_route(workers, req)
    sched_us = ((time.perf_counter() - t0) * 1e6) / 10000

    # Heterogeneous Cluster Cost Comparison: TPU v6e (prefill-strong) + H100 (decode-HBM-strong)
    # vs TPU-only vs H100-only under realistic queue load!
    disagg_scenarios = []
    for S in (8192, 16384, 32768, 65536):
        for link_gbps in (25.0, 100.0):
            w_tpu = WorkerHardwareSpec.preset("tpu_v6e", 0)
            w_h100 = WorkerHardwareSpec.preset("cuda_h100", 1)
            w_asc = WorkerHardwareSpec.preset("ascend_910c", 2)
            # Simulate realistic serving load: H100 decode pool has lower decode latency; TPU prefill pool is idle
            w_h100.active_queue_ms = 80.0
            r = RouteRequestSpec(prompt_tokens=S, expected_decode_tokens=512, num_layers=32, h_q=32, h_kv=8, head_dim=128, hidden_size=4096, sparse_k=16, link_bw_gbps=link_gbps)
            d_mesh = plan_heterogeneous_route([w_tpu, w_h100, w_asc], r)
            d_tpu_only = plan_heterogeneous_route([w_tpu], r)
            d_h100_only = plan_heterogeneous_route([w_h100], r)
            disagg_scenarios.append({
                "seq_len": S,
                "link_gbps": link_gbps,
                "dynamesh_route": f"W{d_mesh.prefill_worker_id}->{d_mesh.decode_worker_id} ({d_mesh.wire_mode})",
                "dynamesh_cost_ms": round(d_mesh.est_total_cost_ms, 2),
                "tpu_only_cost_ms": round(d_tpu_only.est_total_cost_ms, 2),
                "h100_only_cost_ms": round(d_h100_only.est_total_cost_ms, 2),
                "wire_reduction_vs_bf16": round(d_mesh.wire_reduction_vs_bf16, 2),
            })

    print(f"  [Roofline Scheduler] 8-worker global P/D plan latency = {sched_us:.2f} µs/req | 32K Llama-8B sparse pull = {dec.wire_reduction_vs_bf16:.2f}x vs BF16")
    return {
        "scheduler_latency_us": round(sched_us, 3),
        "wire_budgets": wire_rows,
        "disagg_scenarios": disagg_scenarios,
    }


def main():
    assert has_rust_core(), "Build dynamesh/core_rs with `cargo build --release` first!"
    print("=== DynaMesh Core Control-Plane & SIMD Transcoder Benchmarks ===")
    radix = bench_radix_tree()
    transcode = bench_omnikv_transcoder()
    wire_sched = bench_wire_budgets_and_scheduler()

    out = {
        "meta": {
            "host_platform": f"{platform.system()} {platform.machine()}",
            "cpu_count": os.cpu_count(),
            "rust_core_loaded": has_rust_core(),
        },
        "radix_benchmark": radix,
        "transcode_benchmark": transcode,
        "wire_and_scheduler": wire_sched,
    }
    out_path = Path("results/results_dynamesh_core.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
