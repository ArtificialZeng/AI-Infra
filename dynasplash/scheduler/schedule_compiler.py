"""Python ctypes/FFI interface to DynaSplash's C++20/AVX2/OpenMP TPU Schedule Compiler."""
from __future__ import annotations

import ctypes
import os
import subprocess
import numpy as np

_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_DIR, "schedule_compiler.cpp")
_SO = os.path.join(_DIR, "libdynasplash_sched.so")
_LIB = None


def _ensure_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if not os.path.exists(_SO) or os.path.getmtime(_SRC) > os.path.getmtime(_SO):
        cmd = [
            "g++", "-O3", "-std=c++20", "-march=native", "-fopenmp",
            "-shared", "-fPIC", _SRC, "-o", _SO,
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(_SO)
    lib.compile_block_schedule_avx2.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.compile_splash_smem_tables_avx2.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.compile_splash_smem_tables_avx2.restype = ctypes.c_int32
    lib.reorder_q_blocks_locality.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.invert_schedule_for_bwd.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    _LIB = lib
    return lib


def compile_block_schedule(block_mask: np.ndarray, k_max: int):
    """Compile [H, NQ, NK] uint8 block mask into TPU SMEM (indices, mask_types, counts)."""
    lib = _ensure_lib()
    m = np.ascontiguousarray(block_mask, dtype=np.uint8)
    H, NQ, NK = m.shape
    indices = np.empty((H, NQ, k_max), dtype=np.int32)
    types = np.empty((H, NQ, k_max), dtype=np.int8)
    counts = np.empty((H, NQ), dtype=np.int32)
    lib.compile_block_schedule_avx2(
        m.ctypes.data, H, NQ, NK, k_max,
        indices.ctypes.data, types.ctypes.data, counts.ctypes.data,
    )
    return indices, types, counts


def compile_splash_smem_tables(block_mask: np.ndarray):
    """Compile SplashAttention-compatible data_next & active_mask SMEM tables via AVX2+OpenMP."""
    lib = _ensure_lib()
    m = np.ascontiguousarray(block_mask, dtype=np.uint8)
    H, NQ, NK = m.shape
    data_next = np.empty((H, NQ, NK), dtype=np.int32)
    active_mask = np.empty((H, NQ, NK), dtype=np.int8)
    max_active = lib.compile_splash_smem_tables_avx2(
        m.ctypes.data, H, NQ, NK, data_next.ctypes.data, active_mask.ctypes.data
    )
    return data_next, active_mask, int(max_active)


def reorder_q_blocks_locality(indices: np.ndarray, counts: np.ndarray, window_radius: int = 32):
    """Compute locality-aware Q-block order minimizing TPU VMEM KV cache misses."""
    lib = _ensure_lib()
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    cnt = np.ascontiguousarray(counts, dtype=np.int32)
    H, NQ, K_max = idx.shape
    q_order = np.empty((H, NQ), dtype=np.int32)
    misses_before = np.empty((H,), dtype=np.int64)
    misses_after = np.empty((H,), dtype=np.int64)
    lib.reorder_q_blocks_locality(
        idx.ctypes.data, cnt.ctypes.data, H, NQ, K_max, window_radius,
        q_order.ctypes.data, misses_before.ctypes.data, misses_after.ctypes.data,
    )
    return q_order, misses_before, misses_after


def invert_schedule_for_bwd(indices: np.ndarray, counts: np.ndarray, nk: int, q_max: int):
    """Invert Q->KV sparse schedule to KV->Q for atomic-free TPU Pallas dK/dV backward kernel."""
    lib = _ensure_lib()
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    cnt = np.ascontiguousarray(counts, dtype=np.int32)
    H, NQ, K_max = idx.shape
    k2q_idx = np.empty((H, nk, q_max), dtype=np.int32)
    k2q_cnt = np.empty((H, nk), dtype=np.int32)
    lib.invert_schedule_for_bwd(
        idx.ctypes.data, cnt.ctypes.data, H, NQ, nk, K_max, q_max,
        k2q_idx.ctypes.data, k2q_cnt.ctypes.data,
    )
    return k2q_idx, k2q_cnt
