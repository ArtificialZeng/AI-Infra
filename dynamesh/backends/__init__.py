"""DynaMesh Multi-Vendor Accelerator Backends (Cloud TPU, NVIDIA CUDA/Triton, Huawei Ascend NPU, Metal/CPU)."""
from dynamesh.backends.ascend_npu import DynaMeshAscendBackend, ascendc_kernel_source_path, has_torch_npu
from dynamesh.backends.base import (
    AcceleratorBackend,
    StepMetrics,
    quantize_kv_to_omnikv_np,
    route_decode_top_k_from_landmarks_np,
)
from dynamesh.backends.cuda_triton import (
    HAS_CUDA,
    HAS_TORCH,
    HAS_TRITON,
    DynaMeshCUDABackend,
    TorchCUDACausalLMRunner,
)
from dynamesh.backends.metal_cpu import DynaMeshMetalCPUBackend
from dynamesh.backends.tpu_dynasplash import (
    DynaMeshTPUBackend,
    DynaMeshTPUPrefixEngine,
    RadixPrefillReport,
    has_tpu_device,
)


def detect_local_backend(worker_id: int = 0) -> AcceleratorBackend:
    """Auto-detect the highest-priority local accelerator (Cloud TPU > NVIDIA CUDA > Huawei Ascend > Metal/CPU)."""
    if has_tpu_device():
        return DynaMeshTPUBackend(worker_id=worker_id)
    if HAS_CUDA:
        return DynaMeshCUDABackend(worker_id=worker_id)
    if has_torch_npu():
        return DynaMeshAscendBackend(worker_id=worker_id)
    return DynaMeshMetalCPUBackend(worker_id=worker_id)


__all__ = [
    "AcceleratorBackend",
    "StepMetrics",
    "quantize_kv_to_omnikv_np",
    "route_decode_top_k_from_landmarks_np",
    "DynaMeshTPUBackend",
    "DynaMeshTPUPrefixEngine",
    "RadixPrefillReport",
    "DynaMeshCUDABackend",
    "TorchCUDACausalLMRunner",
    "DynaMeshAscendBackend",
    "DynaMeshMetalCPUBackend",
    "ascendc_kernel_source_path",
    "detect_local_backend",
    "has_tpu_device",
    "has_torch_npu",
    "HAS_CUDA",
    "HAS_TORCH",
    "HAS_TRITON",
]
