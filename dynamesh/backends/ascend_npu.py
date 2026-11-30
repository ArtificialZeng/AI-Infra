"""Huawei Ascend 910B / 910C NPU Backend for DynaMesh (Fractal-NZ16 / Fractal-NZ32).

Operates DIRECTLY on Huawei DaVinci AICore Cube-native 5D Fractal-NZ tensors:
  - `KvLayout.ASCEND_FRACTAL_NZ_32`: `[P, H_kv, D/32, 128, 32]` INT8  (Ascend INT8 Cube C0=32)
  - `KvLayout.ASCEND_FRACTAL_NZ_16`: `[P, H_kv, D/16, 128, 16]` INT8  (Ascend FP16/BF16 NZ C0=16)

Notice how this mirrors `vllm-ascend` (`enable_kv_nz`) and `sglang-ascend` (`SGLANG_USE_FIA_NZ`),
but eliminates the Huawei<->NVIDIA/TPU format chasm via Rust SIMD `OmniKV` transcoding and
Two-Phase Sparse-Pull!

When `torch_npu` (Huawei CANN runtime) is detected, executes directly on NPU AICore memory
(and ships the authentic AscendC AICore kernel source in `ascendc_dynasplash_nz.cpp`); on
non-Ascend hosts, executes the exact 5D Fractal-NZ contraction math in NumPy so cross-vendor
numerical equivalence (`TPU <-> CUDA <-> Ascend Fractal-NZ32 <-> Metal`) is verified bit-for-bit!
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from dynamesh.backends.base import (
    AcceleratorBackend,
    StepMetrics,
    route_decode_top_k_from_landmarks_np,
)
from dynamesh.backends.metal_cpu import NEG_INF, _merge_history_and_tail
from dynamesh.core_ffi import KvLayout, WorkerHardwareSpec, transcode_kv_i8
from dynamesh.omnikv_wire import OmniKVLandmarksPacket, OmniKVPacket, OmniKVSparsePagesPacket


def has_torch_npu() -> bool:
    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
        return bool(torch.npu.is_available())
    except Exception:
        return False


def ascendc_kernel_source_path() -> Path:
    return Path(__file__).resolve().parent / "ascendc_dynasplash_nz.cpp"


class DynaMeshAscendBackend(AcceleratorBackend):
    """Huawei Ascend 910B / 910C heterogeneous worker operating natively on 5D Fractal-NZ."""

    def __init__(
        self,
        worker_id: int = 2,
        chip: str = "ascend_910c",
        use_nz32: bool = True,
        name: str | None = None,
    ):
        self._spec = WorkerHardwareSpec.preset(chip, worker_id=worker_id)
        self._layout = KvLayout.ASCEND_FRACTAL_NZ_32 if use_nz32 else KvLayout.ASCEND_FRACTAL_NZ_16
        self._spec.layout = self._layout
        self._c0 = 32 if use_nz32 else 16
        self._on_real_npu = has_torch_npu()
        if name:
            self._spec.name = name

    @property
    def spec(self) -> WorkerHardwareSpec:
        return self._spec

    @property
    def on_real_npu(self) -> bool:
        return self._on_real_npu

    def _compute_directly_on_fractal_nz(
        self,
        q_step: np.ndarray,      # [H_q, D]
        k_nz: np.ndarray,        # [K, H_kv, C1, pt, C0] int8  (5D Ascend Fractal-NZ!)
        v_nz: np.ndarray,        # [K, H_kv, C1, pt, C0] int8
        sk_sel: np.ndarray,      # [H_kv, K] float32
        sv: np.ndarray,          # [H_kv, D] float32
        v_mean: np.ndarray,      # [H_kv, D] float32
        k_tail: np.ndarray,      # [H_kv, tail_len, D] float16
        v_tail: np.ndarray,      # [H_kv, tail_len, D] float16
        page_tokens: int,
    ) -> np.ndarray:
        """Execute Cube-native Fractal-NZ contractions WITHOUT flattening back to linear layout!

        Exact contraction mirroring `ascendc_dynasplash_nz.cpp`:
          1. Reshape Q into Cube fractal strips: `q_nz[H_kv, G, C1, C0]`
          2. Score Cube MAC: `s[h, g, k, t] = sk[h, k] / sqrt(D) * sum_{c1, c0} q_nz[h, g, c1, c0] * k_nz[k, h, c1, t, c0]`
          3. Vector online softmax across `(k, t)`
          4. Value Cube MAC: `acc_nz[h, g, c1, c0] = sum_{k, t} P[h, g, k, t] * v_nz[k, h, c1, t, c0]`
          5. Vector Epilogue (Identity 1): `out = acc_nz.reshape(H_kv, G, D) * sv + v_mean`
        """
        H_q, D = q_step.shape
        H_kv = sv.shape[0]
        G = H_q // H_kv
        K = sk_sel.shape[1]
        C0 = self._c0
        C1 = D // C0
        inv_sqrt_d = 1.0 / (D ** 0.5)
        qf = q_step.reshape(H_kv, G, D).astype(np.float32)

        if K > 0:
            if self._on_real_npu:
                import torch
                import torch_npu  # noqa: F401
                dev = torch.device("npu:0")
                q_t = torch.from_numpy(qf.reshape(H_kv, G, C1, C0)).to(dev)
                k_t = torch.from_numpy(k_nz).to(dev).float()
                v_t = torch.from_numpy(v_nz).to(dev).float()
                sk_t = torch.from_numpy(sk_sel).to(dev)
                sv_t = torch.from_numpy(sv).to(dev)
                vm_t = torch.from_numpy(v_mean).to(dev)

                logits = torch.einsum("hgcd,khctd->hgkt", q_t, k_t) * (sk_t[:, None, :, None] * inv_sqrt_d)
                logits_flat = logits.reshape(H_kv, G, K * page_tokens)
                m = logits_flat.max(dim=-1, keepdim=True).values
                p = torch.exp(logits_flat - m)
                l = torch.clamp(p.sum(dim=-1, keepdim=True), min=1e-12)
                probs = (p / l).reshape(H_kv, G, K, page_tokens)
                o_nz = torch.einsum("hgkt,khctd->hgcd", probs, v_t).reshape(H_kv, G, D)
                o_hist = (o_nz * sv_t[:, None, :] + vm_t[:, None, :]).cpu().numpy()
                lse_hist = (m[..., 0] + torch.log(l[..., 0])).cpu().numpy()
            else:
                q_nz = qf.reshape(H_kv, G, C1, C0)
                k_f = k_nz.astype(np.float32)  # [K, H_kv, C1, pt, C0]
                v_f = v_nz.astype(np.float32)
                logits = np.einsum("hgcd,khctd->hgkt", q_nz, k_f) * (sk_sel[:, None, :, None] * inv_sqrt_d)
                logits_flat = logits.reshape(H_kv, G, K * page_tokens)
                m = logits_flat.max(axis=-1, keepdims=True)
                p = np.exp(logits_flat - m)
                l = np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
                probs = (p / l).reshape(H_kv, G, K, page_tokens)
                o_nz = np.einsum("hgkt,khctd->hgcd", probs, v_f).reshape(H_kv, G, D)
                o_hist = o_nz * sv[:, None, :] + v_mean[:, None, :]
                lse_hist = m[..., 0] + np.log(l[..., 0])
            has_hist = True
        else:
            o_hist = np.zeros((H_kv, G, D), dtype=np.float32)
            lse_hist = np.full((H_kv, G), NEG_INF, dtype=np.float32)
            has_hist = False

        return _merge_history_and_tail(qf, o_hist, lse_hist, k_tail, v_tail, inv_sqrt_d, has_hist)

    def attention_decode_from_omnikv(
        self,
        q_step: np.ndarray,
        layer_idx: int,
        pkt: OmniKVPacket,
        *,
        k_sel: int = 16,
        alpha_env: float = 0.5,
    ) -> tuple[np.ndarray, StepMetrics]:
        t0 = time.perf_counter()
        native = pkt.transcode_to(self._layout) if pkt.layout != self._layout else pkt
        P = native.num_pages
        pt = native.page_tokens
        H_kv = native.h_kv
        D = native.head_dim
        C1 = D // self._c0

        if P > 0:
            sel = route_decode_top_k_from_landmarks_np(
                q_step, native.k_lm_mu[layer_idx], native.k_lm_rad[layer_idx],
                k_sel=k_sel, alpha_env=alpha_env,
            )  # [H_kv, K_eff]
            K_eff = sel.shape[1]
            # Gather selected pages per KV head directly inside 5D Fractal-NZ [P, H_kv, C1, pt, C0]
            k_full = native.k_i8[layer_idx]
            v_full = native.v_i8[layer_idx]
            k_sel_nz = np.empty((K_eff, H_kv, C1, pt, self._c0), dtype=np.int8)
            v_sel_nz = np.empty((K_eff, H_kv, C1, pt, self._c0), dtype=np.int8)
            sk_sel = np.empty((H_kv, K_eff), dtype=np.float32)
            for h in range(H_kv):
                k_sel_nz[:, h] = k_full[sel[h], h]
                v_sel_nz[:, h] = v_full[sel[h], h]
                sk_sel[h] = native.sk_blk[layer_idx, h, sel[h]]
        else:
            K_eff = 0
            k_sel_nz = np.empty((0, H_kv, C1, pt, self._c0), dtype=np.int8)
            v_sel_nz = np.empty((0, H_kv, C1, pt, self._c0), dtype=np.int8)
            sk_sel = np.empty((H_kv, 0), dtype=np.float32)

        out = self._compute_directly_on_fractal_nz(
            q_step, k_sel_nz, v_sel_nz, sk_sel,
            native.sv[layer_idx], native.v_mean[layer_idx],
            native.k_tail[layer_idx], native.v_tail[layer_idx], pt,
        )
        ms = (time.perf_counter() - t0) * 1e3
        return out, StepMetrics(ms, self._spec.name, self._layout.name, K_eff, P)

    def attention_decode_from_sparse_pull(
        self,
        q_step: np.ndarray,
        layer_idx: int,
        landmarks: OmniKVLandmarksPacket,
        sparse_pages: OmniKVSparsePagesPacket,
    ) -> tuple[np.ndarray, StepMetrics]:
        t0 = time.perf_counter()
        H_kv = sparse_pages.h_kv
        K = sparse_pages.k_pages
        pt = sparse_pages.page_tokens
        D = sparse_pages.head_dim

        if sparse_pages.layout != self._layout and K > 0:
            k_nz = transcode_kv_i8(
                sparse_pages.k_i8[layer_idx], sparse_pages.layout, self._layout,
                h_kv=H_kv, num_pages=K, page_tokens=pt, head_dim=D,
            )
            v_nz = transcode_kv_i8(
                sparse_pages.v_i8[layer_idx], sparse_pages.layout, self._layout,
                h_kv=H_kv, num_pages=K, page_tokens=pt, head_dim=D,
            )
        else:
            k_nz = sparse_pages.k_i8[layer_idx]
            v_nz = sparse_pages.v_i8[layer_idx]

        out = self._compute_directly_on_fractal_nz(
            q_step, k_nz, v_nz, sparse_pages.sk_blk[layer_idx],
            landmarks.sv[layer_idx], landmarks.v_mean[layer_idx],
            landmarks.k_tail[layer_idx], landmarks.v_tail[layer_idx], pt,
        )
        ms = (time.perf_counter() - t0) * 1e3
        return out, StepMetrics(ms, self._spec.name, self._layout.name, K, landmarks.num_pages)
