"""Unified Multi-Vendor Accelerator Backend Protocol & Mathematical OmniKV Reference Ops."""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any

import numpy as np

from dynamesh.core_ffi import KvLayout, WorkerHardwareSpec
from dynamesh.omnikv_wire import OmniKVLandmarksPacket, OmniKVPacket, OmniKVSparsePagesPacket


def quantize_kv_to_omnikv_np(
    k_layers: np.ndarray,  # [L, H_kv, S, D] float32/float16
    v_layers: np.ndarray,  # [L, H_kv, S, D] float32/float16
    *,
    request_id: int = 0,
    page_tokens: int = 128,
    sub_k: int = 4,
    dst_layout: KvLayout = KvLayout.TPU_PALLAS_128,
    next_token_id: int = 0,
) -> OmniKVPacket:
    """Universal Dual-Smoothed INT8 + Sub-Block Landmark Encoder (exact math shared by ALL vendors!).

    Implements Identity 1 (shift-invariant K centering + loop-commuted V centering/scaling) and
    Observation 1 (M=4 sub-block centroid + half-range landmarks) so ANY backend (TPU, CUDA GPU,
    Huawei Ascend NPU, Apple Metal/CPU) produces bit-compatible OmniKV packets!
    """
    k_f = np.asarray(k_layers, dtype=np.float32)
    v_f = np.asarray(v_layers, dtype=np.float32)
    L, H_kv, S, D = k_f.shape
    num_pages = S // page_tokens
    hist_len = num_pages * page_tokens
    tail_len = S - hist_len
    sub_sz = page_tokens // sub_k

    # Per-head channel means (shift-invariant K, epilogue-restored V)
    k_mean = k_f.mean(axis=2)  # [L, H_kv, D]
    v_mean = v_f.mean(axis=2)  # [L, H_kv, D]
    k_c = k_f - k_mean[:, :, None, :]
    v_c = v_f - v_mean[:, :, None, :]

    # Per-channel V scale (commuted out of inner loop)
    sv = np.maximum(np.max(np.abs(v_c), axis=2) / 127.0, 1e-6).astype(np.float32)  # [L, H_kv, D]

    if num_pages > 0:
        k_hist = k_c[:, :, :hist_len, :].reshape(L, H_kv, num_pages, page_tokens, D)
        v_hist = v_c[:, :, :hist_len, :].reshape(L, H_kv, num_pages, page_tokens, D)
        # Per-block K scale
        sk_blk = np.maximum(np.max(np.abs(k_hist), axis=(3, 4)) / 127.0, 1e-6).astype(np.float32)  # [L, H_kv, P]
        k_i8 = np.clip(np.round(k_hist / sk_blk[:, :, :, None, None]), -127, 127).astype(np.int8)
        v_i8 = np.clip(np.round(v_hist / sv[:, :, None, None, :]), -127, 127).astype(np.int8)

        # Sub-block hybrid centroid + half-range landmarks on centered K!
        k_sub = k_hist.reshape(L, H_kv, num_pages, sub_k, sub_sz, D)
        k_lm_mu = k_sub.mean(axis=4).astype(np.float16)
        k_lm_rad = (0.5 * (k_sub.max(axis=4) - k_sub.min(axis=4))).astype(np.float16)
    else:
        sk_blk = np.ones((L, H_kv, 0), dtype=np.float32)
        k_i8 = np.empty((L, H_kv, 0, page_tokens, D), dtype=np.int8)
        v_i8 = np.empty((L, H_kv, 0, page_tokens, D), dtype=np.int8)
        k_lm_mu = np.empty((L, H_kv, 0, sub_k, D), dtype=np.float16)
        k_lm_rad = np.empty((L, H_kv, 0, sub_k, D), dtype=np.float16)

    # Active tail kept centered in FP16 for exact shared k_mean-shifted LSE merging!
    k_tail = k_c[:, :, hist_len:, :].astype(np.float16) if tail_len > 0 else np.empty((L, H_kv, 0, D), dtype=np.float16)
    v_tail = v_f[:, :, hist_len:, :].astype(np.float16) if tail_len > 0 else np.empty((L, H_kv, 0, D), dtype=np.float16)

    pkt = OmniKVPacket(
        request_id=request_id, seq_len=S, num_layers=L, h_kv=H_kv,
        num_pages=num_pages, page_tokens=page_tokens, head_dim=D, sub_k=sub_k,
        layout=KvLayout.TPU_PALLAS_128,
        k_i8=k_i8, v_i8=v_i8, sk_blk=sk_blk, sv=sv, k_mean=k_mean, v_mean=v_mean,
        k_lm_mu=k_lm_mu, k_lm_rad=k_lm_rad, k_tail=k_tail, v_tail=v_tail,
        next_token_id=next_token_id,
    )
    if dst_layout != KvLayout.TPU_PALLAS_128 and num_pages > 0:
        pkt = pkt.transcode_to(dst_layout)
    return pkt


def route_decode_top_k_from_landmarks_np(
    q_step: np.ndarray,     # [H_q, D] float32 (single decode step query for 1 layer)
    k_lm_mu: np.ndarray,    # [H_kv, P, sub_k, D] float16/float32
    k_lm_rad: np.ndarray,   # [H_kv, P, sub_k, D] float16/float32
    *,
    k_sel: int = 16,
    n_sink: int = 2,
    n_local: int = 4,
    alpha_env: float = 0.5,
) -> np.ndarray:
    """Exact Hybrid Sub-Block Centroid+Envelope + Post-Softmax GQA Router over OmniKV Phase-1 Landmarks!

    Used by ANY receiving decode worker (CUDA GPU / Ascend NPU / Metal / TPU) during Phase 1->2
    of Two-Phase Sparse-Pull to select which Top-K pages to fetch over the interconnect!
    Returns `[H_kv, K_eff]` ascending int32 page indices.
    """
    H_q, D = q_step.shape
    H_kv, P, sub_k, _ = k_lm_mu.shape
    G = H_q // H_kv
    k_eff = min(k_sel, P)
    if P == 0:
        return np.empty((H_kv, 0), dtype=np.int32)
    if k_eff == P:
        return np.broadcast_to(np.arange(P, dtype=np.int32)[None, :], (H_kv, P)).copy()

    qf = q_step.reshape(H_kv, G, D).astype(np.float32)
    qabs = np.abs(qf)
    mu = k_lm_mu.astype(np.float32)
    rad = k_lm_rad.astype(np.float32)
    inv_sqrt_d = 1.0 / (D ** 0.5)

    # [H_kv, G, P, sub_k]
    scores_sub = (
        np.einsum("hgd,hpsd->hgps", qf, mu)
        + alpha_env * np.einsum("hgd,hpsd->hgps", qabs, rad)
    ) * inv_sqrt_d
    blk_logits = scores_sub.max(axis=-1)  # [H_kv, G, P]

    # Post-Softmax scale-invariant GQA voting!
    mx = blk_logits.max(axis=-1, keepdims=True)
    probs = np.exp(blk_logits - mx)
    probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
    votes = probs.sum(axis=1)  # [H_kv, P]

    # Pin mandatory sink + local pages
    votes[:, : min(n_sink, P)] = 1e6
    votes[:, max(0, P - n_local) :] = 1e6
    topk = np.argpartition(-votes, k_eff - 1, axis=-1)[:, :k_eff]
    topk.sort(axis=-1)
    return topk.astype(np.int32)


@dataclass
class StepMetrics:
    latency_ms: float
    backend_name: str
    layout: str
    active_kv_pages: int
    total_kv_pages: int


class AcceleratorBackend(abc.ABC):
    """Unified interface implemented by Cloud TPU, NVIDIA CUDA/Triton, Huawei Ascend NPU, and Apple Metal/CPU."""

    @property
    @abc.abstractmethod
    def spec(self) -> WorkerHardwareSpec:
        ...

    @abc.abstractmethod
    def attention_decode_from_omnikv(
        self,
        q_step: np.ndarray,           # [H_q, D]
        layer_idx: int,
        pkt: OmniKVPacket,
        *,
        k_sel: int = 16,
        alpha_env: float = 0.5,
    ) -> tuple[np.ndarray, StepMetrics]:
        """Compute single-layer decode attention directly from a native-layout OmniKV packet."""
        ...

    @abc.abstractmethod
    def attention_decode_from_sparse_pull(
        self,
        q_step: np.ndarray,
        layer_idx: int,
        landmarks: OmniKVLandmarksPacket,
        sparse_pages: OmniKVSparsePagesPacket,
    ) -> tuple[np.ndarray, StepMetrics]:
        """Compute single-layer decode attention from Phase-1 Landmarks + Phase-2 Top-K Sparse Pages ONLY!"""
        ...
