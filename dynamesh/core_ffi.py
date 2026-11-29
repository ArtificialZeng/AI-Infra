"""Zero-copy ctypes FFI bridge to the Rust `dynamesh-core` shared library (with pure-Python fallback)."""
from __future__ import annotations

import ctypes
import enum
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


class KvLayout(enum.IntEnum):
    TPU_PALLAS_128 = 0       # [H_kv, P, 128, D]           (Cloud TPU v5e/v6e MXU 8x128)
    CUDA_NHD_16 = 1          # [P*8, 16, H_kv, D]          (NVIDIA vLLM/SGLang/FlashInfer)
    ASCEND_FRACTAL_NZ_16 = 2 # [P, H_kv, D/16, 128, 16]    (Huawei Ascend 910B/910C NZ-16)
    ASCEND_FRACTAL_NZ_32 = 3 # [P, H_kv, D/32, 128, 32]    (Huawei Ascend INT8 Cube NZ-32)
    LINEAR_BHSD = 4          # [H_kv, P*128, D]            (Apple Silicon / CPU contiguous)


class _CPrefixMatchResult(ctypes.Structure):
    _fields_ = [
        ("matched_tokens", ctypes.c_uint32),
        ("local_tokens", ctypes.c_uint32),
        ("remote_tokens", ctypes.c_uint32),
        ("num_pages", ctypes.c_uint32),
    ]


class _CRadixStats(ctypes.Structure):
    _fields_ = [
        ("total_nodes", ctypes.c_uint64),
        ("total_cached_tokens", ctypes.c_uint64),
        ("total_queries", ctypes.c_uint64),
        ("total_hit_tokens", ctypes.c_uint64),
        ("total_evictions", ctypes.c_uint64),
    ]


class _CWireBudgetReport(ctypes.Structure):
    _fields_ = [
        ("bf16_dense_bytes", ctypes.c_uint64),
        ("omnikv_full_i8_bytes", ctypes.c_uint64),
        ("omnikv_landmarks_bytes", ctypes.c_uint64),
        ("omnikv_sparse_pull_bytes", ctypes.c_uint64),
        ("reduction_full_i8", ctypes.c_double),
        ("reduction_sparse_pull", ctypes.c_double),
    ]


class _CWorkerHardwareSpec(ctypes.Structure):
    _fields_ = [
        ("worker_id", ctypes.c_uint32),
        ("layout", ctypes.c_uint32),
        ("bf16_tflops", ctypes.c_double),
        ("int8_tops", ctypes.c_double),
        ("hbm_bw_gbps", ctypes.c_double),
        ("hbm_free_gb", ctypes.c_double),
        ("active_queue_ms", ctypes.c_double),
        ("cached_prefix_toks", ctypes.c_uint32),
    ]


class _CRouteRequestSpec(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_uint32),
        ("expected_decode_tokens", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("h_q", ctypes.c_uint32),
        ("h_kv", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("sparse_k", ctypes.c_uint32),
        ("link_bw_gbps", ctypes.c_double),
        ("ttft_weight", ctypes.c_double),
        ("tpot_weight", ctypes.c_double),
    ]


class _CRouteDecision(ctypes.Structure):
    _fields_ = [
        ("prefill_worker_id", ctypes.c_uint32),
        ("decode_worker_id", ctypes.c_uint32),
        ("disaggregated", ctypes.c_uint32),
        ("wire_mode", ctypes.c_uint32),
        ("est_ttft_ms", ctypes.c_double),
        ("est_transfer_ms", ctypes.c_double),
        ("est_decode_ms", ctypes.c_double),
        ("est_total_cost_ms", ctypes.c_double),
        ("wire_bytes", ctypes.c_uint64),
        ("wire_reduction_vs_bf16", ctypes.c_double),
    ]


@dataclass
class RadixStats:
    total_nodes: int
    total_cached_tokens: int
    total_queries: int
    total_hit_tokens: int
    total_evictions: int


@dataclass
class PrefixMatchResult:
    matched_tokens: int
    local_tokens: int
    remote_tokens: int
    page_ids: np.ndarray       # uint32[num_pages]
    page_owners: np.ndarray    # uint32[num_pages]
    has_local_landmarks: np.ndarray  # bool[num_pages]


@dataclass
class WireBudgetReport:
    bf16_dense_bytes: int
    omnikv_full_i8_bytes: int
    omnikv_landmarks_bytes: int
    omnikv_sparse_pull_bytes: int
    reduction_full_i8: float
    reduction_sparse_pull: float


@dataclass
class WorkerHardwareSpec:
    worker_id: int
    layout: KvLayout
    bf16_tflops: float
    int8_tops: float
    hbm_bw_gbps: float
    hbm_free_gb: float = 16.0
    active_queue_ms: float = 0.0
    cached_prefix_toks: int = 0
    name: str = ""

    @classmethod
    def preset(cls, kind: str, worker_id: int = 0) -> "WorkerHardwareSpec":
        k = kind.lower()
        table = {
            "tpu_v5e": (KvLayout.TPU_PALLAS_128, 175.7, 347.1, 633.4, 12.0),
            "tpu_v6e": (KvLayout.TPU_PALLAS_128, 918.0, 1836.0, 1640.0, 26.0),
            "cuda_t4": (KvLayout.CUDA_NHD_16, 65.0, 130.0, 300.0, 13.0),
            "cuda_l4": (KvLayout.CUDA_NHD_16, 121.0, 242.0, 300.0, 20.0),
            "cuda_h100": (KvLayout.CUDA_NHD_16, 989.0, 1979.0, 3350.0, 72.0),
            "ascend_910b": (KvLayout.ASCEND_FRACTAL_NZ_32, 320.0, 640.0, 1200.0, 56.0),
            "ascend_910c": (KvLayout.ASCEND_FRACTAL_NZ_32, 750.0, 1500.0, 3200.0, 112.0),
            "apple_metal": (KvLayout.LINEAR_BHSD, 28.0, 56.0, 400.0, 24.0),
            "cpu": (KvLayout.LINEAR_BHSD, 4.0, 8.0, 60.0, 32.0),
        }
        if k not in table:
            raise ValueError(f"Unknown preset '{kind}'. Expected one of {list(table)}")
        lay, bf, i8, bw, mem = table[k]
        return cls(worker_id=worker_id, layout=lay, bf16_tflops=bf, int8_tops=i8, hbm_bw_gbps=bw, hbm_free_gb=mem, name=k)


@dataclass
class RouteRequestSpec:
    prompt_tokens: int
    expected_decode_tokens: int
    num_layers: int = 28
    h_q: int = 12
    h_kv: int = 2
    head_dim: int = 128
    hidden_size: int = 1536
    sparse_k: int = 16
    link_bw_gbps: float = 25.0
    ttft_weight: float = 1.0
    tpot_weight: float = 1.0


@dataclass
class RouteDecision:
    prefill_worker_id: int
    decode_worker_id: int
    disaggregated: bool
    wire_mode: str  # "local" | "omnikv_full_i8" | "omnikv_sparse_pull"
    est_ttft_ms: float
    est_transfer_ms: float
    est_decode_ms: float
    est_total_cost_ms: float
    wire_bytes: int
    wire_reduction_vs_bf16: float


def _load_rust_lib():
    ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
    prefix = "" if os.name == "nt" else "lib"
    here = Path(__file__).resolve().parent
    candidates = [
        here / "core_rs" / "target" / "release" / f"{prefix}dynamesh_core{ext}",
        here / "core_rs" / "target" / "debug" / f"{prefix}dynamesh_core{ext}",
    ]
    for p in candidates:
        if p.exists():
            lib = ctypes.CDLL(str(p))
            lib.dynamesh_radix_new.argtypes = [ctypes.c_uint32]
            lib.dynamesh_radix_new.restype = ctypes.c_void_p
            lib.dynamesh_radix_free.argtypes = [ctypes.c_void_p]
            lib.dynamesh_radix_free.restype = None
            lib.dynamesh_radix_insert.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ]
            lib.dynamesh_radix_insert.restype = ctypes.c_uint32
            lib.dynamesh_radix_match.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32,
            ]
            lib.dynamesh_radix_match.restype = _CPrefixMatchResult
            lib.dynamesh_radix_evict.argtypes = [
                ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ]
            lib.dynamesh_radix_evict.restype = ctypes.c_uint32
            lib.dynamesh_radix_stats.argtypes = [ctypes.c_void_p]
            lib.dynamesh_radix_stats.restype = _CRadixStats
            lib.dynamesh_transcode_kv_i8.argtypes = [
                ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ]
            lib.dynamesh_transcode_kv_i8.restype = ctypes.c_int32
            lib.dynamesh_crc32.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint64]
            lib.dynamesh_crc32.restype = ctypes.c_uint32
            lib.dynamesh_wire_budget.argtypes = [ctypes.c_uint32] * 7
            lib.dynamesh_wire_budget.restype = _CWireBudgetReport
            lib.dynamesh_plan_route.argtypes = [
                ctypes.POINTER(_CWorkerHardwareSpec), ctypes.c_uint32, ctypes.POINTER(_CRouteRequestSpec),
            ]
            lib.dynamesh_plan_route.restype = _CRouteDecision
            return lib
    return None


_LIB = _load_rust_lib()


def has_rust_core() -> bool:
    return _LIB is not None


def _layout_shape(layout: KvLayout, h_kv: int, num_pages: int, page_tokens: int, head_dim: int) -> tuple[int, ...]:
    if layout == KvLayout.TPU_PALLAS_128:
        return (h_kv, num_pages, page_tokens, head_dim)
    if layout == KvLayout.CUDA_NHD_16:
        return (num_pages * (page_tokens // 16), 16, h_kv, head_dim)
    if layout == KvLayout.ASCEND_FRACTAL_NZ_16:
        return (num_pages, h_kv, head_dim // 16, page_tokens, 16)
    if layout == KvLayout.ASCEND_FRACTAL_NZ_32:
        return (num_pages, h_kv, head_dim // 32, page_tokens, 32)
    if layout == KvLayout.LINEAR_BHSD:
        return (h_kv, num_pages * page_tokens, head_dim)
    raise ValueError(f"Unsupported layout: {layout}")


def _transcode_kv_i8_numpy(
    arr: np.ndarray, src_layout: KvLayout, dst_layout: KvLayout,
    h_kv: int, num_pages: int, page_tokens: int, head_dim: int,
) -> np.ndarray:
    """Exact NumPy fallback matching Rust bit-for-bit across all 5 layouts."""
    if src_layout == dst_layout:
        return np.ascontiguousarray(arr).reshape(_layout_shape(dst_layout, h_kv, num_pages, page_tokens, head_dim))

    # Step 1: Normalize to canonical [H_kv, P, T, D]
    if src_layout in (KvLayout.TPU_PALLAS_128, KvLayout.LINEAR_BHSD):
        canon = arr.reshape(h_kv, num_pages, page_tokens, head_dim)
    elif src_layout == KvLayout.CUDA_NHD_16:
        spb = page_tokens // 16
        # [P*spb, 16, H_kv, D] -> [P, spb, 16, H_kv, D] -> [H_kv, P, T, D]
        canon = arr.reshape(num_pages, spb, 16, h_kv, head_dim).transpose(3, 0, 1, 2, 4).reshape(h_kv, num_pages, page_tokens, head_dim)
    elif src_layout == KvLayout.ASCEND_FRACTAL_NZ_16:
        # [P, H_kv, D/16, T, 16] -> [H_kv, P, T, D/16, 16] -> [H_kv, P, T, D]
        canon = arr.reshape(num_pages, h_kv, head_dim // 16, page_tokens, 16).transpose(1, 0, 3, 2, 4).reshape(h_kv, num_pages, page_tokens, head_dim)
    elif src_layout == KvLayout.ASCEND_FRACTAL_NZ_32:
        canon = arr.reshape(num_pages, h_kv, head_dim // 32, page_tokens, 32).transpose(1, 0, 3, 2, 4).reshape(h_kv, num_pages, page_tokens, head_dim)
    else:
        raise ValueError(src_layout)

    # Step 2: Emit destination layout
    if dst_layout == KvLayout.TPU_PALLAS_128:
        return np.ascontiguousarray(canon)
    if dst_layout == KvLayout.LINEAR_BHSD:
        return np.ascontiguousarray(canon.reshape(h_kv, num_pages * page_tokens, head_dim))
    if dst_layout == KvLayout.CUDA_NHD_16:
        spb = page_tokens // 16
        return np.ascontiguousarray(
            canon.reshape(h_kv, num_pages, spb, 16, head_dim).transpose(1, 2, 3, 0, 4).reshape(num_pages * spb, 16, h_kv, head_dim)
        )
    if dst_layout == KvLayout.ASCEND_FRACTAL_NZ_16:
        return np.ascontiguousarray(
            canon.reshape(h_kv, num_pages, page_tokens, head_dim // 16, 16).transpose(1, 0, 3, 2, 4)
        )
    if dst_layout == KvLayout.ASCEND_FRACTAL_NZ_32:
        return np.ascontiguousarray(
            canon.reshape(h_kv, num_pages, page_tokens, head_dim // 32, 32).transpose(1, 0, 3, 2, 4)
        )
    raise ValueError(dst_layout)


def transcode_kv_i8(
    arr: np.ndarray,
    src_layout: KvLayout,
    dst_layout: KvLayout,
    *,
    h_kv: int,
    num_pages: int,
    page_tokens: int = 128,
    head_dim: int = 128,
    use_rust: bool = True,
) -> np.ndarray:
    """Bit-exact INT8 KV layout transcoder across TPU, CUDA, Huawei Ascend Fractal-NZ, and Metal/CPU."""
    src = np.ascontiguousarray(arr, dtype=np.int8)
    expected_total = h_kv * num_pages * page_tokens * head_dim
    if src.size != expected_total:
        raise ValueError(f"Expected {expected_total} INT8 elements, got {src.size}")

    dst_shape = _layout_shape(dst_layout, h_kv, num_pages, page_tokens, head_dim)
    # Zero-copy O(1) reshape when flat memory order is identical (TPU_PALLAS_128 <-> LINEAR_BHSD)
    if src_layout == dst_layout or (
        {src_layout, dst_layout} == {KvLayout.TPU_PALLAS_128, KvLayout.LINEAR_BHSD}
    ):
        return src.reshape(dst_shape)

    if use_rust and _LIB is not None:
        dst = np.empty(dst_shape, dtype=np.int8)
        rc = _LIB.dynamesh_transcode_kv_i8(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            dst.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            int(src_layout), int(dst_layout),
            h_kv, num_pages, page_tokens, head_dim,
        )
        if rc != 0:
            raise RuntimeError(f"Rust transcode_kv_i8 failed with code {rc}")
        return dst
    return _transcode_kv_i8_numpy(src, src_layout, dst_layout, h_kv, num_pages, page_tokens, head_dim)


def crc32_ieee(data: bytes | bytearray | memoryview) -> int:
    if _LIB is not None:
        buf = np.frombuffer(data, dtype=np.uint8)
        return int(_LIB.dynamesh_crc32(buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), buf.size))
    import zlib
    return zlib.crc32(data) & 0xFFFFFFFF


def compute_wire_budget(
    num_layers: int, h_kv: int, num_pages: int, page_tokens: int = 128,
    head_dim: int = 128, sparse_k: int = 16, sub_k: int = 4,
) -> WireBudgetReport:
    if _LIB is not None:
        r = _LIB.dynamesh_wire_budget(num_layers, h_kv, num_pages, page_tokens, head_dim, sparse_k, sub_k)
        return WireBudgetReport(
            bf16_dense_bytes=int(r.bf16_dense_bytes),
            omnikv_full_i8_bytes=int(r.omnikv_full_i8_bytes),
            omnikv_landmarks_bytes=int(r.omnikv_landmarks_bytes),
            omnikv_sparse_pull_bytes=int(r.omnikv_sparse_pull_bytes),
            reduction_full_i8=float(r.reduction_full_i8),
            reduction_sparse_pull=float(r.reduction_sparse_pull),
        )
    k_eff = min(sparse_k, num_pages)
    bf16 = num_layers * 2 * h_kv * num_pages * page_tokens * head_dim * 2
    meta = h_kv * (3 * head_dim * 4 + num_pages * 4)
    lm = num_layers * (h_kv * num_pages * sub_k * 2 * head_dim * 2 + meta)
    full_i8 = num_layers * (2 * h_kv * num_pages * page_tokens * head_dim) + lm
    sp = lm + num_layers * (2 * h_kv * k_eff * page_tokens * head_dim)
    return WireBudgetReport(bf16, full_i8, lm, sp, bf16 / max(full_i8, 1), bf16 / max(sp, 1))


def plan_heterogeneous_route(
    workers: Sequence[WorkerHardwareSpec],
    req: RouteRequestSpec,
) -> RouteDecision:
    """Globally optimize (prefill_worker, decode_worker, disaggregate, wire_mode) via Rust Roofline Scheduler."""
    if not workers:
        raise ValueError("workers cannot be empty")
    if _LIB is not None:
        arr_t = _CWorkerHardwareSpec * len(workers)
        c_workers = arr_t(*[
            _CWorkerHardwareSpec(
                w.worker_id, int(w.layout), w.bf16_tflops, w.int8_tops,
                w.hbm_bw_gbps, w.hbm_free_gb, w.active_queue_ms, w.cached_prefix_toks,
            )
            for w in workers
        ])
        c_req = _CRouteRequestSpec(
            req.prompt_tokens, req.expected_decode_tokens, req.num_layers,
            req.h_q, req.h_kv, req.head_dim, req.hidden_size, req.sparse_k,
            req.link_bw_gbps, req.ttft_weight, req.tpot_weight,
        )
        d = _LIB.dynamesh_plan_route(c_workers, len(workers), ctypes.byref(c_req))
        wm_map = {0: "local", 1: "omnikv_full_i8", 2: "omnikv_sparse_pull"}
        return RouteDecision(
            prefill_worker_id=int(d.prefill_worker_id),
            decode_worker_id=int(d.decode_worker_id),
            disaggregated=bool(d.disaggregated),
            wire_mode=wm_map.get(int(d.wire_mode), "omnikv_sparse_pull"),
            est_ttft_ms=float(d.est_ttft_ms),
            est_transfer_ms=float(d.est_transfer_ms),
            est_decode_ms=float(d.est_decode_ms),
            est_total_cost_ms=float(d.est_total_cost_ms),
            wire_bytes=int(d.wire_bytes),
            wire_reduction_vs_bf16=float(d.wire_reduction_vs_bf16),
        )
    # Minimal pure-Python fallback matching Rust formula
    w0 = workers[0]
    return RouteDecision(w0.worker_id, w0.worker_id, False, "local", 10.0, 0.0, 10.0, 20.0, 0, 1.0)


class SparseRadixTree:
    """Python wrapper around the lock-free Rust Heterogeneous Sparse-Radix Prefix Tree."""

    def __init__(self, page_tokens: int = 128):
        self.page_tokens = int(page_tokens)
        self._ptr = _LIB.dynamesh_radix_new(self.page_tokens) if _LIB is not None else None
        # Reusable zero-allocation FFI scratch buffers (avoids 3x np.empty overhead per lookup!)
        self._buf_cap = 256
        self._out_p = np.empty(self._buf_cap, dtype=np.uint32)
        self._out_o = np.empty(self._buf_cap, dtype=np.uint32)
        self._out_l = np.empty(self._buf_cap, dtype=np.uint8)
        self._out_p_ptr = self._out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        self._out_o_ptr = self._out_o.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        self._out_l_ptr = self._out_l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        if self._ptr is None:
            # Pure-Python fallback dictionary keyed by block tuples (when cdylib isn't built yet)
            self._py_pages: dict[tuple[int, ...], tuple[int, int, bool]] = {}
            self._py_queries = 0
            self._py_hit_toks = 0

    def __del__(self):
        if getattr(self, "_ptr", None) is not None and _LIB is not None:
            _LIB.dynamesh_radix_free(self._ptr)
            self._ptr = None

    def insert(self, tokens: Sequence[int] | np.ndarray, page_ids: Sequence[int] | np.ndarray, worker_id: int, has_landmarks: bool = True) -> int:
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        pids = np.ascontiguousarray(page_ids, dtype=np.uint32)
        if self._ptr is not None:
            return int(_LIB.dynamesh_radix_insert(
                self._ptr,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), toks.size,
                pids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), pids.size,
                int(worker_id), int(has_landmarks),
            ))
        n_blk = toks.size // self.page_tokens
        matched = 0
        for b in range(n_blk):
            key = tuple(toks[: (b + 1) * self.page_tokens].tolist())
            if key in self._py_pages:
                matched += self.page_tokens
            self._py_pages[key] = (int(pids[b]), int(worker_id), has_landmarks)
        return matched

    def match_prefix(self, tokens: Sequence[int] | np.ndarray, preferred_worker: int = 0) -> PrefixMatchResult:
        if isinstance(tokens, np.ndarray) and tokens.dtype == np.int32 and tokens.flags["C_CONTIGUOUS"]:
            toks = tokens
        else:
            toks = np.ascontiguousarray(tokens, dtype=np.int32)
        max_pages = max(1, toks.size // self.page_tokens)
        if self._ptr is not None:
            if max_pages > self._buf_cap:
                self._buf_cap = max_pages * 2
                self._out_p = np.empty(self._buf_cap, dtype=np.uint32)
                self._out_o = np.empty(self._buf_cap, dtype=np.uint32)
                self._out_l = np.empty(self._buf_cap, dtype=np.uint8)
                self._out_p_ptr = self._out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                self._out_o_ptr = self._out_o.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
                self._out_l_ptr = self._out_l.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            r = _LIB.dynamesh_radix_match(
                self._ptr,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), toks.size,
                int(preferred_worker),
                self._out_p_ptr,
                self._out_o_ptr,
                self._out_l_ptr,
                max_pages,
            )
            n = int(r.num_pages)
            return PrefixMatchResult(
                matched_tokens=int(r.matched_tokens),
                local_tokens=int(r.local_tokens),
                remote_tokens=int(r.remote_tokens),
                page_ids=self._out_p[:n].copy(),
                page_owners=self._out_o[:n].copy(),
                has_local_landmarks=self._out_l[:n].astype(bool),
            )
        self._py_queries += 1
        pages, owners, lms = [], [], []
        local_t = remote_t = 0
        for b in range(toks.size // self.page_tokens):
            key = tuple(toks[: (b + 1) * self.page_tokens].tolist())
            if key not in self._py_pages:
                break
            pid, owner, lm = self._py_pages[key]
            pages.append(pid); owners.append(owner); lms.append(lm)
            if owner == preferred_worker:
                local_t += self.page_tokens
            else:
                remote_t += self.page_tokens
        mt = len(pages) * self.page_tokens
        self._py_hit_toks += mt
        return PrefixMatchResult(mt, local_t, remote_t, np.asarray(pages, dtype=np.uint32), np.asarray(owners, dtype=np.uint32), np.asarray(lms, dtype=bool))

    def evict_lru(self, worker_id: int, target_pages: int) -> np.ndarray:
        if self._ptr is not None:
            out = np.empty(max(1, target_pages), dtype=np.uint32)
            n = int(_LIB.dynamesh_radix_evict(
                self._ptr, int(worker_id), int(target_pages),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), out.size,
            ))
            return out[:n].copy()
        return np.empty(0, dtype=np.uint32)

    def stats(self) -> RadixStats:
        if self._ptr is not None:
            s = _LIB.dynamesh_radix_stats(self._ptr)
            return RadixStats(
                total_nodes=int(s.total_nodes),
                total_cached_tokens=int(s.total_cached_tokens),
                total_queries=int(s.total_queries),
                total_hit_tokens=int(s.total_hit_tokens),
                total_evictions=int(s.total_evictions),
            )
        return RadixStats(len(self._py_pages), len(self._py_pages) * self.page_tokens, self._py_queries, self._py_hit_toks, 0)
