"""Multi-Tenant Heterogeneous Serving Trace & Live Preemption Failover Benchmark.

Drives a realistic 64-request multi-turn RAG/Agent workload (4K-32K shared prefixes, 4 turns per
session) through the REAL Rust `SparseRadixTree` and REAL Rust `HeteroRooflineScheduler` across
a 3-vendor heterogeneous cluster (`Cloud TPU v5e-1` + `NVIDIA H100` + `Huawei Ascend 910C`),
comparing:
  1. Homogeneous No-Cache BF16 (baseline)
  2. Single-Chip Radix BF16 (SGLang-style, no cross-chip sharing)
  3. Disaggregated P/D BF16 (Mooncake/Nixl-style dense KV transfer)
  4. DynaMesh Fabric (Global Rust SparseRadixTree + OmniKV Two-Phase Sparse-Pull + Roofline P/D)

Also benchmarks REAL live loopback TCP preemption failover (`TPU -> CUDA` and `TPU -> Ascend-NZ32`)
on real 28-layer KV caches, saving all results to `results/results_dynamesh_serving_trace.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from dynamesh import (
    DynaMeshAscendBackend,
    DynaMeshCluster,
    DynaMeshCUDABackend,
    DynaMeshTPUBackend,
    KvLayout,
    RouteRequestSpec,
    SparseRadixTree,
    WorkerHardwareSpec,
    compute_wire_budget,
    plan_heterogeneous_route,
    quantize_kv_to_omnikv_np,
)


def run_multi_tenant_trace() -> dict:
    """Evaluate 64 multi-turn long-context requests over a 3-vendor heterogeneous cluster."""
    rng = np.random.default_rng(2026)
    pt = 128
    L, H_q, H_kv, D, hidden = 32, 32, 8, 128, 4096  # Llama-3.1-8B serving profile!
    sparse_k = 16

    # Build 16 multi-turn sessions x 4 turns each = 64 requests
    # Shared document/system prefix in {4096, 8192, 16384, 32768} + incremental turn suffixes!
    sessions = []
    prefix_sizes = [4096, 8192, 16384, 32768]
    for sid in range(16):
        plen = prefix_sizes[sid % 4]
        sys_doc = rng.integers(100, 120000, size=plen, dtype=np.int32)
        sys_doc[0] = 100000 + sid  # unique session root
        hist = sys_doc
        for turn in range(4):
            q_len = int(rng.choice([128, 256, 384]))
            q_toks = rng.integers(100, 120000, size=q_len, dtype=np.int32)
            hist = np.concatenate([hist, q_toks])
            sessions.append({
                "session_id": sid,
                "turn": turn,
                "tokens": hist.copy(),
                "decode_tokens": int(rng.choice([128, 256, 512])),
            })

    # Interleave turns across sessions (realistic concurrent multi-tenant arrivals!)
    trace = sorted(sessions, key=lambda r: (r["turn"], r["session_id"]))

    scenarios = []
    for link_gbps in (25.0, 100.0):
        # 3-vendor heterogeneous cluster:
        # W0: Cloud TPU v6e (prefill powerhouse, high BF16/INT8 compute, lower HBM BW than H100)
        # W1: NVIDIA H100 (ultra-high 3350 GB/s HBM BW for decode, busy prefill queue under burst)
        # W2: Huawei Ascend 910C (3200 GB/s HBM BW, strong Cube INT8 decode & prefill)
        base_workers = [
            WorkerHardwareSpec.preset("tpu_v6e", 0),
            WorkerHardwareSpec.preset("cuda_h100", 1),
            WorkerHardwareSpec.preset("ascend_910c", 2),
        ]

        # Compare 4 policies using exact Rust Roofline + Rust SparseRadixTree!
        policies = [
            "homogeneous_tpu_no_cache",
            "single_chip_radix_bf16",
            "mooncake_disagg_bf16",
            "dynamesh_hetero_sparse_pull",
        ]
        pol_metrics = {}
        for pol in policies:
            radix = SparseRadixTree(page_tokens=pt)
            next_pid = 0
            ttft_list, jct_list = [], []
            total_wire_bytes = 0
            total_prompt_toks = 0
            total_hit_toks = 0
            ctrl_us_list = []

            for i, req in enumerate(trace):
                toks = req["tokens"]
                S = int(toks.size)
                P = S // pt
                dec_toks = req["decode_tokens"]
                total_prompt_toks += S

                # Realistic bursty prefill queue on decode-heavy H100
                ws = [
                    WorkerHardwareSpec(
                        w.worker_id, w.layout, w.bf16_tflops, w.int8_tops,
                        w.hbm_bw_gbps, w.hbm_free_gb,
                        active_queue_ms=(120.0 if (w.worker_id == 1 and i % 2 == 0) else 15.0),
                        cached_prefix_toks=0, name=w.name,
                    )
                    for w in base_workers
                ]

                t_c0 = time.perf_counter()
                if pol == "homogeneous_tpu_no_cache":
                    r_spec = RouteRequestSpec(S, dec_toks, L, H_q, H_kv, D, hidden, sparse_k, link_gbps)
                    dec = plan_heterogeneous_route([ws[0]], r_spec)
                    wire_b = 0
                    hit_t = 0
                    ttft = dec.est_ttft_ms
                    jct = dec.est_total_cost_ms
                elif pol == "single_chip_radix_bf16":
                    # Single-chip Radix (W0 only): hits local prefix, no cross-chip high-BW decode offload
                    m = radix.match_prefix(toks, preferred_worker=0)
                    ws[0].cached_prefix_toks = int(m.local_tokens)
                    hit_t = int(m.local_tokens)
                    r_spec = RouteRequestSpec(S, dec_toks, L, H_q, H_kv, D, hidden, sparse_k, link_gbps)
                    dec = plan_heterogeneous_route([ws[0]], r_spec)
                    n_new = P - len(m.page_ids)
                    pids = list(m.page_ids.tolist()) + list(range(next_pid, next_pid + max(0, n_new)))
                    next_pid += max(0, n_new)
                    radix.insert(toks, pids[:P], worker_id=0, has_landmarks=False)
                    wire_b = 0
                    ttft = dec.est_ttft_ms
                    jct = dec.est_total_cost_ms
                elif pol == "mooncake_disagg_bf16":
                    # Disaggregated P/D with DENSE BF16 KV transfer (W0 Prefill -> W1/W2 Decode, no Sparse-Pull!)
                    m = radix.match_prefix(toks, preferred_worker=0)
                    ws[0].cached_prefix_toks = int(m.local_tokens)
                    hit_t = int(m.local_tokens)
                    r_spec = RouteRequestSpec(S, dec_toks, L, H_q, H_kv, D, hidden, sparse_k, link_gbps)
                    d_p = plan_heterogeneous_route([ws[0]], r_spec)
                    d_d = plan_heterogeneous_route([ws[1]], r_spec)
                    wb = compute_wire_budget(L, H_kv, max(1, P), pt, D, sparse_k=sparse_k, sub_k=4)
                    wire_b = wb.bf16_dense_bytes
                    xfer_ms = (wire_b / (link_gbps * 1e9 / 8.0)) * 1e3
                    n_new = P - len(m.page_ids)
                    pids = list(m.page_ids.tolist()) + list(range(next_pid, next_pid + max(0, n_new)))
                    next_pid += max(0, n_new)
                    radix.insert(toks, pids[:P], worker_id=0, has_landmarks=False)
                    ttft = d_p.est_ttft_ms + xfer_ms
                    jct = ttft + d_d.est_decode_ms
                else:
                    # DynaMesh: Global Rust SparseRadixTree + Roofline P/D + OmniKV Two-Phase Sparse-Pull!
                    for w in ws:
                        m = radix.match_prefix(toks, preferred_worker=w.worker_id)
                        w.cached_prefix_toks = int(m.local_tokens)
                    r_spec = RouteRequestSpec(S, dec_toks, L, H_q, H_kv, D, hidden, sparse_k, link_gbps)
                    dec = plan_heterogeneous_route(ws, r_spec)
                    pw = dec.prefill_worker_id
                    m_pw = radix.match_prefix(toks, preferred_worker=pw)
                    hit_t = int(m_pw.matched_tokens)
                    n_new = P - len(m_pw.page_ids)
                    pids = list(m_pw.page_ids.tolist()) + list(range(next_pid, next_pid + max(0, n_new)))
                    next_pid += max(0, n_new)
                    radix.insert(toks, pids[:P], worker_id=pw, has_landmarks=True)
                    wire_b = dec.wire_bytes
                    ttft = dec.est_ttft_ms + dec.est_transfer_ms
                    jct = dec.est_total_cost_ms

                ctrl_us_list.append((time.perf_counter() - t_c0) * 1e6)
                ttft_list.append(ttft)
                jct_list.append(jct)
                total_wire_bytes += wire_b
                total_hit_toks += hit_t

            pol_metrics[pol] = {
                "p50_ttft_ms": round(float(np.median(ttft_list)), 2),
                "p99_ttft_ms": round(float(np.percentile(ttft_list, 99)), 2),
                "mean_jct_ms": round(float(np.mean(jct_list)), 2),
                "p99_jct_ms": round(float(np.percentile(jct_list, 99)), 2),
                "total_wire_gb": round(total_wire_bytes / (1024**3), 3),
                "prefix_hit_rate": round(total_hit_toks / max(total_prompt_toks, 1), 4),
                "mean_control_plane_us": round(float(np.mean(ctrl_us_list)), 2),
            }

        dm = pol_metrics["dynamesh_hetero_sparse_pull"]
        mc = pol_metrics["mooncake_disagg_bf16"]
        ho = pol_metrics["homogeneous_tpu_no_cache"]
        wire_ratio = mc["total_wire_gb"] / max(dm["total_wire_gb"], 1e-6)
        scenarios.append({
            "link_gbps": link_gbps,
            "policies": pol_metrics,
            "dynamesh_vs_mooncake_wire_reduction": round(wire_ratio, 2),
            "dynamesh_vs_mooncake_p99_ttft_speedup": round(mc["p99_ttft_ms"] / max(dm["p99_ttft_ms"], 1e-6), 2),
            "dynamesh_vs_homog_p50_ttft_speedup": round(ho["p50_ttft_ms"] / max(dm["p50_ttft_ms"], 1e-6), 2),
        })
        print(
            f"  [Trace Link={link_gbps:5.1f} Gbps] "
            f"Homog P50 TTFT={ho['p50_ttft_ms']:6.1f} ms | "
            f"Mooncake-BF16 P99 TTFT={mc['p99_ttft_ms']:7.1f} ms (Wire={mc['total_wire_gb']:5.2f} GB) | "
            f"DynaMesh P99 TTFT={dm['p99_ttft_ms']:6.1f} ms (Wire={dm['total_wire_gb']:5.2f} GB, "
            f"{wire_ratio:.2f}x less wire, {mc['p99_ttft_ms']/dm['p99_ttft_ms']:.2f}x faster P99 TTFT!)"
        )

    return {"num_requests": len(trace), "model_profile": "Llama-3.1-8B (32L, H_kv=8)", "scenarios": scenarios}


def bench_live_tcp_failover_migration() -> list[dict]:
    """Measure real TCP mid-generation preemption failover across heterogeneous vendors."""
    rng = np.random.default_rng(11)
    L, H_q, H_kv, D = 28, 12, 2, 128  # Qwen2.5-1.5B full 28 layers!
    cluster = DynaMeshCluster([
        DynaMeshTPUBackend(worker_id=0, chip="tpu_v5e"),
        DynaMeshCUDABackend(worker_id=1, gpu_preset="cuda_h100"),
        DynaMeshAscendBackend(worker_id=2, chip="ascend_910c", use_nz32=True),
    ])
    cluster.start_tcp_mesh()
    rows = []
    try:
        for seq_len in (4096, 8192, 16384):
            P = seq_len // 128
            k = rng.standard_normal((L, H_kv, seq_len, D), dtype=np.float32) * 0.4
            v = rng.standard_normal((L, H_kv, seq_len, D), dtype=np.float32) * 0.4
            q_layers = [rng.standard_normal((H_q, D), dtype=np.float32) * 0.4 for _ in range(L)]
            pkt = quantize_kv_to_omnikv_np(k, v, request_id=seq_len, page_tokens=128, sub_k=4, dst_layout=KvLayout.TPU_PALLAS_128, next_token_id=777)

            for dst_id, label in ((1, "TPU_v5e -> CUDA_H100 (NHD-16)"), (2, "TPU_v5e -> Ascend_910C (Fractal-NZ32)")):
                # Measure Two-Phase Sparse-Pull instant failover (K=16) over REAL TCP socket!
                res = cluster.execute_disaggregated_decode_step(
                    pkt, q_layers, 0, dst_id, k_sel=16, wire_mode="omnikv_sparse_pull", use_tcp=True
                )
                # Also measure full-KV live migration
                mig = cluster.migrate_request(pkt, 0, dst_id, use_tcp=True)
                row = {
                    "seq_len": seq_len,
                    "migration_path": label,
                    "bf16_dense_mb": round(res.bf16_dense_bytes / (1024**2), 2),
                    "full_omnikv_mb": round(mig.wire_bytes / (1024**2), 2),
                    "full_migration_tcp_ms": round(mig.migration_ms, 2),
                    "sparse_pull_k16_mb": round(res.wire_bytes / (1024**2), 2),
                    "sparse_failover_tcp_ms": round(res.transfer_ms, 2),
                    "wire_reduction_sparse_pull": round(res.wire_reduction_vs_bf16, 2),
                }
                rows.append(row)
                print(
                    f"  [Live TCP Failover S={seq_len:5d} {label:38s}] "
                    f"Sparse-Pull={row['sparse_pull_k16_mb']:5.1f} MB ({row['wire_reduction_sparse_pull']:5.2f}x vs BF16) "
                    f"in {row['sparse_failover_tcp_ms']:6.1f} ms | Full INT8={row['full_omnikv_mb']:5.1f} MB in {row['full_migration_tcp_ms']:6.1f} ms"
                )
    finally:
        cluster.stop_tcp_mesh()
    return rows


def main():
    print("=== DynaMesh Multi-Tenant Serving Trace & Live Preemption Failover Benchmark ===")
    trace_res = run_multi_tenant_trace()
    failover_res = bench_live_tcp_failover_migration()

    out = {
        "multi_tenant_trace": trace_res,
        "live_tcp_failover": failover_res,
    }
    p = Path("results/results_dynamesh_serving_trace.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {p}")


if __name__ == "__main__":
    main()
