"""DynaMesh: Universal Heterogeneous AI Serving Fabric (TPU + CUDA GPU + Huawei Ascend NPU + Metal/CPU).

Built on top of DynaSplash's systolic sparse attention kernels, DynaMesh unifies heterogeneous
accelerators through three core primitives:
  1. Lock-free Rust SparseRadixTree (multi-accelerator prefix cache with 6% block landmarks)
  2. OmniKV Wire Protocol & SIMD Layout Transcoder (Dual-Smoothed INT8 + Two-Phase Sparse-Pull
     saving 8x-16x cross-chip KV bandwidth across TPU Pallas-128, CUDA NHD-16, Ascend Fractal-NZ16/32,
     and Apple Metal/CPU)
  3. HeteroRooflineScheduler & Zero-Recompilation Continuous Batching Mesh
"""
from dynamesh.backends import (
    AcceleratorBackend,
    DynaMeshAscendBackend,
    DynaMeshCUDABackend,
    DynaMeshMetalCPUBackend,
    DynaMeshTPUBackend,
    DynaMeshTPUPrefixEngine,
    detect_local_backend,
    quantize_kv_to_omnikv_np,
    route_decode_top_k_from_landmarks_np,
)
from dynamesh.core_ffi import (
    KvLayout,
    PrefixMatchResult,
    RadixStats,
    RouteDecision,
    RouteRequestSpec,
    SparseRadixTree,
    WireBudgetReport,
    WorkerHardwareSpec,
    compute_wire_budget,
    crc32_ieee,
    has_rust_core,
    plan_heterogeneous_route,
    transcode_kv_i8,
)
from dynamesh.mesh import (
    DisaggregatedStepResult,
    DynaMeshCluster,
    LiveMigrationResult,
    OmniKVStoreClient,
    OmniKVStoreServer,
)
from dynamesh.omnikv_wire import (
    OmniKVLandmarksPacket,
    OmniKVPacket,
    OmniKVSparsePagesPacket,
    decode_omnikv_frame,
    encode_omnikv_frame,
)

__version__ = "0.1.0"

__all__ = [
    "KvLayout",
    "PrefixMatchResult",
    "RadixStats",
    "RouteDecision",
    "RouteRequestSpec",
    "SparseRadixTree",
    "WireBudgetReport",
    "WorkerHardwareSpec",
    "compute_wire_budget",
    "crc32_ieee",
    "has_rust_core",
    "plan_heterogeneous_route",
    "transcode_kv_i8",
    "OmniKVLandmarksPacket",
    "OmniKVPacket",
    "OmniKVSparsePagesPacket",
    "decode_omnikv_frame",
    "encode_omnikv_frame",
    "AcceleratorBackend",
    "DynaMeshTPUBackend",
    "DynaMeshTPUPrefixEngine",
    "DynaMeshCUDABackend",
    "DynaMeshAscendBackend",
    "DynaMeshMetalCPUBackend",
    "detect_local_backend",
    "quantize_kv_to_omnikv_np",
    "route_decode_top_k_from_landmarks_np",
    "DynaMeshCluster",
    "DisaggregatedStepResult",
    "LiveMigrationResult",
    "OmniKVStoreServer",
    "OmniKVStoreClient",
]
