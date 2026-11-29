"""DynaSplash: Hardware-Aligned Dynamic Sparse & Asymmetric-Quantized Attention for Cloud TPUs."""
from dynasplash.api import AttentionPlan, attention, plan_attention_config
from dynasplash.quantization import (
    quantize_qkv_asymmetric,
    smooth_and_quantize_kv,
    quantize_q_blocks,
)
from dynasplash.router import route_dynamic_blocks
from dynasplash.kernels.dense_asym import dense_v2_attention, quantize_qkv_v2
from dynasplash.kernels.sparse_prefill import dynasplash_sparse_prefill, dynasplash_e2e
from dynasplash.kernels.sparse_decode import (
    build_sparse_decode_kv_cache,
    route_decode_blocks,
    dynasplash_sparse_decode,
)
from dynasplash.kernels.sparse_backward import (
    invert_schedule_on_tpu,
    make_trainable_dynasplash,
)
from dynasplash.serve import (
    DynaSplashEngine,
    PagedDualSmoothKVCache,
    SamplingParams,
    serve_openai,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AttentionPlan",
    "attention",
    "plan_attention_config",
    "quantize_qkv_asymmetric",
    "smooth_and_quantize_kv",
    "quantize_q_blocks",
    "quantize_qkv_v2",
    "route_dynamic_blocks",
    "dense_v2_attention",
    "dynasplash_sparse_prefill",
    "dynasplash_e2e",
    "build_sparse_decode_kv_cache",
    "route_decode_blocks",
    "dynasplash_sparse_decode",
    "invert_schedule_on_tpu",
    "make_trainable_dynasplash",
    "DynaSplashEngine",
    "PagedDualSmoothKVCache",
    "SamplingParams",
    "serve_openai",
]
