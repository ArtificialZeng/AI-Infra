"""DynaMeshCluster: Heterogeneous Multi-Vendor P/D Disaggregated Serving & Live Migration Orchestrator.

Unites heterogeneous workers (Cloud TPU v5e/v6e, NVIDIA CUDA/Triton GPU, Huawei Ascend 910B/910C NPU,
Apple Silicon / CPU) behind ONE lock-free Rust control plane:
  - Global `SparseRadixTree` prefix cache tracking cross-chip KV residency & 6% landmarks,
  - Analytical `plan_heterogeneous_route` roofline optimizer (`<2 µs`),
  - Automatic Full-INT8 or Two-Phase Sparse-Pull cross-chip KV handoff over `OMNK` wire frames,
  - Zero-downtime mid-generation live request migration across arbitrary accelerator vendors!
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from dynamesh.backends.base import AcceleratorBackend, route_decode_top_k_from_landmarks_np
from dynamesh.core_ffi import (
    KvLayout,
    PrefixMatchResult,
    RadixStats,
    RouteDecision,
    RouteRequestSpec,
    SparseRadixTree,
    WorkerHardwareSpec,
    compute_wire_budget,
    plan_heterogeneous_route,
)
from dynamesh.mesh.transport import OmniKVStoreClient, OmniKVStoreServer, WireTransferStats
from dynamesh.omnikv_wire import (
    OmniKVPacket,
    decode_omnikv_frame,
    encode_omnikv_frame,
)


@dataclass
class DisaggregatedStepResult:
    route: RouteDecision
    prefill_worker_name: str
    decode_worker_name: str
    src_layout: str
    dst_layout: str
    decode_outputs: list[np.ndarray]  # [L] of [H_q, D]
    wire_bytes: int
    bf16_dense_bytes: int
    wire_reduction_vs_bf16: float
    transfer_ms: float
    decode_ms: float


@dataclass
class LiveMigrationResult:
    request_id: int
    src_worker_id: int
    dst_worker_id: int
    src_layout: str
    dst_layout: str
    wire_bytes: int
    bf16_dense_bytes: int
    wire_reduction_vs_bf16: float
    migration_ms: float
    migrated_packet: OmniKVPacket


class DynaMeshCluster:
    """Multi-vendor heterogeneous serving mesh powered by Rust SparseRadixTree + OmniKV."""

    def __init__(self, workers: Sequence[AcceleratorBackend], page_tokens: int = 128):
        if not workers:
            raise ValueError("DynaMeshCluster requires at least one AcceleratorBackend worker")
        self.page_tokens = page_tokens
        self.workers: dict[int, AcceleratorBackend] = {w.spec.worker_id: w for w in workers}
        self.radix = SparseRadixTree(page_tokens=page_tokens)
        self._servers: dict[int, OmniKVStoreServer] = {}
        self._total_requests = 0
        self._total_migrations = 0
        self._total_wire_bytes_saved = 0

    def register_worker(self, worker: AcceleratorBackend) -> None:
        self.workers[worker.spec.worker_id] = worker

    def start_tcp_mesh(self, host: str = "127.0.0.1") -> dict[int, tuple[str, int]]:
        """Start real TCP OmniKV servers for every worker (loopback or multi-node IP)."""
        endpoints: dict[int, tuple[str, int]] = {}
        for wid in self.workers:
            srv = OmniKVStoreServer(host=host, port=0)
            srv.start()
            self._servers[wid] = srv
            endpoints[wid] = (srv.host, srv.port)
        return endpoints

    def stop_tcp_mesh(self) -> None:
        for srv in self._servers.values():
            srv.stop()
        self._servers.clear()

    def topology_summary(self) -> list[dict]:
        return [
            {
                "worker_id": w.spec.worker_id,
                "name": w.spec.name,
                "layout": w.spec.layout.name,
                "bf16_tflops": w.spec.bf16_tflops,
                "int8_tops": w.spec.int8_tops,
                "hbm_bw_gbps": w.spec.hbm_bw_gbps,
                "hbm_free_gb": w.spec.hbm_free_gb,
                "active_queue_ms": w.spec.active_queue_ms,
                "tcp_endpoint": (
                    f"{self._servers[wid].host}:{self._servers[wid].port}"
                    if wid in self._servers else "in-process"
                ),
            }
            for wid, w in sorted(self.workers.items())
        ]

    def match_global_prefix(self, tokens: Sequence[int] | np.ndarray, preferred_worker: int = 0) -> PrefixMatchResult:
        return self.radix.match_prefix(tokens, preferred_worker=preferred_worker)

    def record_prefix(
        self,
        tokens: Sequence[int] | np.ndarray,
        page_ids: Sequence[int] | np.ndarray,
        worker_id: int,
        has_landmarks: bool = True,
    ) -> int:
        return self.radix.insert(tokens, page_ids, worker_id, has_landmarks=has_landmarks)

    def plan_request(
        self,
        req: RouteRequestSpec,
        prompt_tokens: Sequence[int] | np.ndarray | None = None,
    ) -> RouteDecision:
        """Select optimal (prefill_worker, decode_worker, wire_mode) considering live prefix hits & roofline."""
        specs: list[WorkerHardwareSpec] = []
        for wid, w in sorted(self.workers.items()):
            sp = WorkerHardwareSpec(
                worker_id=w.spec.worker_id,
                layout=w.spec.layout,
                bf16_tflops=w.spec.bf16_tflops,
                int8_tops=w.spec.int8_tops,
                hbm_bw_gbps=w.spec.hbm_bw_gbps,
                hbm_free_gb=w.spec.hbm_free_gb,
                active_queue_ms=w.spec.active_queue_ms,
                cached_prefix_toks=w.spec.cached_prefix_toks,
                name=w.spec.name,
            )
            if prompt_tokens is not None:
                m = self.radix.match_prefix(prompt_tokens, preferred_worker=wid)
                sp.cached_prefix_toks = int(m.local_tokens)
            specs.append(sp)
        return plan_heterogeneous_route(specs, req)

    def execute_disaggregated_decode_step(
        self,
        pkt: OmniKVPacket,
        q_layers: list[np.ndarray],  # [L] of [H_q, D]
        prefill_worker_id: int,
        decode_worker_id: int,
        *,
        k_sel: int = 16,
        alpha_env: float = 0.5,
        wire_mode: str = "omnikv_sparse_pull",
        use_tcp: bool = True,
    ) -> DisaggregatedStepResult:
        """Execute a complete cross-vendor P/D handoff + decode step over real TCP or in-process wire!"""
        p_worker = self.workers[prefill_worker_id]
        d_worker = self.workers[decode_worker_id]
        dst_layout = d_worker.spec.layout
        L = pkt.num_layers

        budget = compute_wire_budget(
            L, pkt.h_kv, pkt.num_pages, pkt.page_tokens, pkt.head_dim, sparse_k=k_sel, sub_k=pkt.sub_k
        )

        # Ensure source packet sits in Prefill worker's native layout
        src_pkt = pkt.transcode_to(p_worker.spec.layout) if pkt.layout != p_worker.spec.layout else pkt
        tcp_active = use_tcp and (prefill_worker_id in self._servers) and (prefill_worker_id != decode_worker_id)

        t_wire0 = time.perf_counter()
        wire_bytes = 0
        outputs: list[np.ndarray] = []
        decode_ms = 0.0

        if prefill_worker_id == decode_worker_id:
            # Colocated local execution (0 wire bytes)
            for li in range(L):
                o, met = d_worker.attention_decode_from_omnikv(q_layers[li], li, src_pkt, k_sel=k_sel, alpha_env=alpha_env)
                outputs.append(o)
                decode_ms += met.latency_ms
            transfer_ms = 0.0
        elif wire_mode == "omnikv_sparse_pull" and pkt.num_pages > 0:
            # Two-Phase Landmark-Guided Sparse-Pull!
            if tcp_active:
                srv = self._servers[prefill_worker_id]
                srv.register_packet(src_pkt)
                with OmniKVStoreClient(srv.host, srv.port) as cli:
                    lm, b1, _ = cli.fetch_landmarks(src_pkt.request_id)
                    # Decode worker routes Top-K pages locally on Phase-1 landmarks!
                    sel_all = np.stack([
                        route_decode_top_k_from_landmarks_np(
                            q_layers[li], lm.k_lm_mu[li], lm.k_lm_rad[li],
                            k_sel=k_sel, alpha_env=alpha_env,
                        )
                        for li in range(L)
                    ], axis=0)
                    sp, b2, _ = cli.pull_sparse_pages(src_pkt.request_id, sel_all, dst_layout)
                    wire_bytes = b1 + b2
                srv.unregister_packet(src_pkt.request_id)
            else:
                raw1 = encode_omnikv_frame(src_pkt.extract_phase1_landmarks())
                lm = decode_omnikv_frame(raw1, verify_crc=True)
                sel_all = np.stack([
                    route_decode_top_k_from_landmarks_np(
                        q_layers[li], lm.k_lm_mu[li], lm.k_lm_rad[li],
                        k_sel=k_sel, alpha_env=alpha_env,
                    )
                    for li in range(L)
                ], axis=0)
                raw2 = encode_omnikv_frame(src_pkt.extract_phase2_sparse_pages(sel_all, dst_layout=dst_layout))
                sp = decode_omnikv_frame(raw2, verify_crc=True)
                wire_bytes = len(raw1) + len(raw2)

            transfer_ms = (time.perf_counter() - t_wire0) * 1e3
            for li in range(L):
                o, met = d_worker.attention_decode_from_sparse_pull(q_layers[li], li, lm, sp)
                outputs.append(o)
                decode_ms += met.latency_ms
        else:
            # Full Dual-Smoothed INT8 OmniKV transfer (~2x smaller than BF16)
            if tcp_active:
                srv = self._servers[prefill_worker_id]
                srv.register_packet(src_pkt)
                with OmniKVStoreClient(srv.host, srv.port) as cli:
                    rx_pkt, wstat = cli.fetch_full(src_pkt.request_id, dst_layout)
                    wire_bytes = wstat.total_wire_bytes
                srv.unregister_packet(src_pkt.request_id)
            else:
                raw = encode_omnikv_frame(src_pkt.transcode_to(dst_layout))
                rx_pkt = decode_omnikv_frame(raw, verify_crc=True)
                wire_bytes = len(raw)

            transfer_ms = (time.perf_counter() - t_wire0) * 1e3
            for li in range(L):
                o, met = d_worker.attention_decode_from_omnikv(q_layers[li], li, rx_pkt, k_sel=k_sel, alpha_env=alpha_env)
                outputs.append(o)
                decode_ms += met.latency_ms

        self._total_requests += 1
        if budget.bf16_dense_bytes > wire_bytes:
            self._total_wire_bytes_saved += (budget.bf16_dense_bytes - wire_bytes)

        route = RouteDecision(
            prefill_worker_id=prefill_worker_id,
            decode_worker_id=decode_worker_id,
            disaggregated=(prefill_worker_id != decode_worker_id),
            wire_mode="local" if prefill_worker_id == decode_worker_id else wire_mode,
            est_ttft_ms=0.0, est_transfer_ms=transfer_ms, est_decode_ms=decode_ms,
            est_total_cost_ms=transfer_ms + decode_ms,
            wire_bytes=wire_bytes,
            wire_reduction_vs_bf16=(budget.bf16_dense_bytes / max(wire_bytes, 1)) if wire_bytes > 0 else float("inf"),
        )
        return DisaggregatedStepResult(
            route=route,
            prefill_worker_name=p_worker.spec.name,
            decode_worker_name=d_worker.spec.name,
            src_layout=p_worker.spec.layout.name,
            dst_layout=dst_layout.name,
            decode_outputs=outputs,
            wire_bytes=wire_bytes,
            bf16_dense_bytes=budget.bf16_dense_bytes,
            wire_reduction_vs_bf16=(budget.bf16_dense_bytes / max(wire_bytes, 1)) if wire_bytes > 0 else 1.0,
            transfer_ms=transfer_ms,
            decode_ms=decode_ms,
        )

    def migrate_request(
        self,
        pkt: OmniKVPacket,
        src_worker_id: int,
        dst_worker_id: int,
        *,
        use_tcp: bool = True,
    ) -> LiveMigrationResult:
        """Live mid-generation request migration across heterogeneous vendors (e.g., preempted TPU -> CUDA/Ascend)!"""
        src_w = self.workers[src_worker_id]
        dst_w = self.workers[dst_worker_id]
        src_pkt = pkt.transcode_to(src_w.spec.layout) if pkt.layout != src_w.spec.layout else pkt
        budget = compute_wire_budget(
            pkt.num_layers, pkt.h_kv, pkt.num_pages, pkt.page_tokens, pkt.head_dim, sparse_k=16, sub_k=pkt.sub_k
        )

        t0 = time.perf_counter()
        if use_tcp and src_worker_id in self._servers:
            srv = self._servers[src_worker_id]
            srv.register_packet(src_pkt)
            with OmniKVStoreClient(srv.host, srv.port) as cli:
                migrated, wstat = cli.fetch_full(src_pkt.request_id, dst_w.spec.layout)
                wire_bytes = wstat.total_wire_bytes
            srv.unregister_packet(src_pkt.request_id)
        else:
            raw = encode_omnikv_frame(src_pkt.transcode_to(dst_w.spec.layout))
            migrated = decode_omnikv_frame(raw, verify_crc=True)
            wire_bytes = len(raw)

        ms = (time.perf_counter() - t0) * 1e3
        self._total_migrations += 1
        return LiveMigrationResult(
            request_id=pkt.request_id,
            src_worker_id=src_worker_id,
            dst_worker_id=dst_worker_id,
            src_layout=src_w.spec.layout.name,
            dst_layout=dst_w.spec.layout.name,
            wire_bytes=wire_bytes,
            bf16_dense_bytes=budget.bf16_dense_bytes,
            wire_reduction_vs_bf16=budget.bf16_dense_bytes / max(wire_bytes, 1),
            migration_ms=ms,
            migrated_packet=migrated,
        )

    def metrics(self) -> dict:
        rs: RadixStats = self.radix.stats()
        return {
            "workers": len(self.workers),
            "total_requests": self._total_requests,
            "total_migrations": self._total_migrations,
            "total_wire_mb_saved": round(self._total_wire_bytes_saved / (1024 * 1024), 3),
            "radix_nodes": rs.total_nodes,
            "radix_cached_tokens": rs.total_cached_tokens,
            "radix_queries": rs.total_queries,
            "radix_hit_tokens": rs.total_hit_tokens,
            "radix_evictions": rs.total_evictions,
        }
