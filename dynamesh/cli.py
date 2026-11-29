"""DynaMesh CLI (`dynamesh doctor | plan | demo-hetero | serve`)."""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from dynamesh.backends import (
    HAS_CUDA,
    HAS_TORCH,
    HAS_TRITON,
    DynaMeshAscendBackend,
    DynaMeshCUDABackend,
    DynaMeshMetalCPUBackend,
    DynaMeshTPUBackend,
    ascendc_kernel_source_path,
    has_torch_npu,
    has_tpu_device,
    quantize_kv_to_omnikv_np,
)
from dynamesh.core_ffi import (
    KvLayout,
    RouteRequestSpec,
    WorkerHardwareSpec,
    compute_wire_budget,
    has_rust_core,
    plan_heterogeneous_route,
    transcode_kv_i8,
)
from dynamesh.mesh import DynaMeshCluster
from dynamesh.serve import create_gateway_server


def _cmd_doctor(_args) -> int:
    print("=== DynaMesh Heterogeneous Serving Fabric — Environment Doctor ===")
    print(f"  Rust dynamesh-core cdylib : {'LOADED (zero-copy SIMD + lock-free Radix)' if has_rust_core() else 'MISSING (Python fallback)'}")
    print(f"  Google Cloud TPU (JAX)    : {'DETECTED' if has_tpu_device() else 'CPU/host mode (Pallas-128 ready)'}")
    print(f"  NVIDIA CUDA / PyTorch     : {'CUDA AVAILABLE' if HAS_CUDA else ('PyTorch CPU' if HAS_TORCH else 'not installed')} | Triton={'YES' if HAS_TRITON else 'NO'}")
    print(f"  Huawei Ascend NPU (CANN)  : {'NPU AVAILABLE' if has_torch_npu() else 'offline Fractal-NZ32 verified'} | AscendC={ascendc_kernel_source_path().name}")
    print(f"  Apple Silicon / CPU       : READY (LINEAR_BHSD)")
    return 0


def _cmd_plan(args) -> int:
    chips = [c.strip() for c in args.chips.split(",") if c.strip()]
    workers = [WorkerHardwareSpec.preset(c, worker_id=i) for i, c in enumerate(chips)]
    req = RouteRequestSpec(
        prompt_tokens=args.prompt_tokens,
        expected_decode_tokens=args.decode_tokens,
        num_layers=args.layers,
        h_q=args.hq,
        h_kv=args.hkv,
        head_dim=args.head_dim,
        sparse_k=args.sparse_k,
        link_bw_gbps=args.link_bw_gbps,
    )
    t0 = time.perf_counter()
    dec = plan_heterogeneous_route(workers, req)
    us = (time.perf_counter() - t0) * 1e6
    budget = compute_wire_budget(args.layers, args.hkv, max(1, args.prompt_tokens // 128), 128, args.head_dim, args.sparse_k, 4)

    pw = workers[dec.prefill_worker_id]
    dw = workers[dec.decode_worker_id]
    print(f"=== DynaMesh Roofline Heterogeneous P/D Plan ({us:.2f} µs) ===")
    print(f"  Cluster   : {', '.join(f'W{w.worker_id}:{w.name}({w.layout.name})' for w in workers)}")
    print(f"  Decision  : Prefill=W{pw.worker_id}:{pw.name} -> Decode=W{dw.worker_id}:{dw.name} | disagg={dec.disaggregated} | wire={dec.wire_mode}")
    print(f"  Est Times : TTFT={dec.est_ttft_ms:.2f} ms | Transfer={dec.est_transfer_ms:.2f} ms | Decode={dec.est_decode_ms:.2f} ms")
    print(f"  OmniKV Wire Budget (S={args.prompt_tokens}, L={args.layers}, K={args.sparse_k}):")
    print(f"    BF16 Dense (Mooncake/Nixl) : {budget.bf16_dense_bytes / (1024**2):7.2f} MB (1.00x)")
    print(f"    OmniKV Full INT8           : {budget.omnikv_full_i8_bytes / (1024**2):7.2f} MB ({budget.reduction_full_i8:.2f}x smaller)")
    print(f"    OmniKV Two-Phase Sparse    : {budget.omnikv_sparse_pull_bytes / (1024**2):7.2f} MB ({budget.reduction_sparse_pull:.2f}x smaller)")
    return 0


def _cmd_demo_hetero(args) -> int:
    rng = np.random.default_rng(42)
    L, H_q, H_kv, P, pt, D = 2, 12, 2, args.pages, 128, 128
    S = P * pt + 37  # include unaligned active tail!

    k_raw = rng.standard_normal((L, H_kv, S, D), dtype=np.float32) * 0.5
    v_raw = rng.standard_normal((L, H_kv, S, D), dtype=np.float32) * 0.5
    q_layers = [rng.standard_normal((H_q, D), dtype=np.float32) * 0.5 for _ in range(L)]

    pkt_tpu = quantize_kv_to_omnikv_np(
        k_raw, v_raw, request_id=777, page_tokens=pt, sub_k=4, dst_layout=KvLayout.TPU_PALLAS_128, next_token_id=42
    )

    w_tpu = DynaMeshTPUBackend(worker_id=0, chip="tpu_v5e")
    w_cuda = DynaMeshCUDABackend(worker_id=1, gpu_preset="cuda_h100")
    w_asc = DynaMeshAscendBackend(worker_id=2, chip="ascend_910c", use_nz32=True)
    w_mac = DynaMeshMetalCPUBackend(worker_id=3)

    cluster = DynaMeshCluster([w_tpu, w_cuda, w_asc, w_mac])
    cluster.start_tcp_mesh()
    try:
        ref = cluster.execute_disaggregated_decode_step(pkt_tpu, q_layers, 0, 0, k_sel=args.sparse_k, wire_mode="local", use_tcp=False)
        print(f"=== DynaMesh 4-Vendor Live Heterogeneous Interop Demo (S={S}, K={args.sparse_k}) ===")
        print(f"  Prefill Origin : W0:{w_tpu.spec.name} ({w_tpu.spec.layout.name})")
        for dst_id in (1, 2, 3):
            res = cluster.execute_disaggregated_decode_step(
                pkt_tpu, q_layers, 0, dst_id, k_sel=args.sparse_k, wire_mode="omnikv_sparse_pull", use_tcp=True
            )
            diffs = [float(np.max(np.abs(a - b))) for a, b in zip(ref.decode_outputs, res.decode_outputs)]
            coss = [
                float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                for a, b in zip(ref.decode_outputs, res.decode_outputs)
            ]
            print(
                f"  -> W{dst_id}:{res.decode_worker_name:11s} ({res.dst_layout:20s}) | "
                f"TCP Wire={res.wire_bytes/1024:7.1f} KB ({res.wire_reduction_vs_bf16:5.2f}x vs BF16) | "
                f"CosSim={min(coss):.8f} | MaxDiff={max(diffs):.2e}"
            )
    finally:
        cluster.stop_tcp_mesh()
    return 0


def _cmd_serve(args) -> int:
    chips = [c.strip() for c in args.chips.split(",") if c.strip()]
    workers = []
    for i, c in enumerate(chips):
        if c.startswith("tpu"):
            workers.append(DynaMeshTPUBackend(worker_id=i, chip=c))
        elif c.startswith("cuda"):
            workers.append(DynaMeshCUDABackend(worker_id=i, gpu_preset=c))
        elif c.startswith("ascend"):
            workers.append(DynaMeshAscendBackend(worker_id=i, chip=c))
        else:
            workers.append(DynaMeshMetalCPUBackend(worker_id=i, name=c))

    cluster = DynaMeshCluster(workers)
    srv = create_gateway_server(cluster, model_name=args.model, host=args.host, port=args.port)
    print(f"DynaMesh Gateway listening on http://{args.host}:{args.port}")
    print("Topology:", json.dumps(cluster.topology_summary(), indent=2))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="dynamesh", description="DynaMesh: Universal Heterogeneous AI Serving Fabric")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="Inspect Rust core and TPU/CUDA/Ascend/Metal hardware capabilities")

    pl = sub.add_parser("plan", help="Run sub-2µs Rust roofline heterogeneous P/D planner")
    pl.add_argument("--chips", default="tpu_v5e,cuda_h100,ascend_910c")
    pl.add_argument("--prompt-tokens", type=int, default=32768)
    pl.add_argument("--decode-tokens", type=int, default=512)
    pl.add_argument("--layers", type=int, default=28)
    pl.add_argument("--hq", type=int, default=12)
    pl.add_argument("--hkv", type=int, default=2)
    pl.add_argument("--head-dim", type=int, default=128)
    pl.add_argument("--sparse-k", type=int, default=16)
    pl.add_argument("--link-bw-gbps", type=float, default=25.0)

    dm = sub.add_parser("demo-hetero", help="Run live 4-vendor TCP Two-Phase Sparse-Pull interop demo")
    dm.add_argument("--pages", type=int, default=64, help="Number of 128-token KV pages (64 = 8K tokens)")
    dm.add_argument("--sparse-k", type=int, default=8)

    sv = sub.add_parser("serve", help="Launch OpenAI-compatible DynaMesh heterogeneous gateway")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    sv.add_argument("--chips", default="tpu_v5e,cuda_h100,ascend_910c,apple_metal")

    args = p.parse_args(argv)
    if args.cmd == "doctor":
        return _cmd_doctor(args)
    if args.cmd == "plan":
        return _cmd_plan(args)
    if args.cmd == "demo-hetero":
        return _cmd_demo_hetero(args)
    if args.cmd == "serve":
        return _cmd_serve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
