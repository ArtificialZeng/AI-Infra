"""Apple Silicon / ARM64 / x86-64 Linear-BHSD Backend for DynaMesh.

Operates directly on `KvLayout.LINEAR_BHSD` (`[H_kv, P * page_tokens, D]` INT8)
executing exact Dual-Smoothed INT8 attention with loop-commuted V scaling/bias
and exact Log-Sum-Exp online merge with the active FP16 tail.
"""
from __future__ import annotations

import platform
import time

import numpy as np

from dynamesh.backends.base import (
    AcceleratorBackend,
    StepMetrics,
    route_decode_top_k_from_landmarks_np,
)
from dynamesh.core_ffi import KvLayout, WorkerHardwareSpec
from dynamesh.omnikv_wire import OmniKVLandmarksPacket, OmniKVPacket, OmniKVSparsePagesPacket

NEG_INF = -1e30


def _merge_history_and_tail(
    q_hgd: np.ndarray,       # [H_kv, G, D] float32
    o_hist: np.ndarray,      # [H_kv, G, D] float32
    lse_hist: np.ndarray,    # [H_kv, G] float32 (natural log)
    k_tail: np.ndarray,      # [H_kv, tail_len, D] float16/float32 (already -k_mean shifted)
    v_tail: np.ndarray,      # [H_kv, tail_len, D] float16/float32 (raw unshifted)
    inv_sqrt_d: float,
    has_history: bool,
) -> np.ndarray:
    """Exact online Log-Sum-Exp merge of historical INT8 sparse output + active FP16 tail."""
    H_kv, G, D = q_hgd.shape
    tail_len = int(k_tail.shape[1])
    if tail_len == 0:
        return o_hist.reshape(H_kv * G, D)

    kt = k_tail.astype(np.float32)
    vt = v_tail.astype(np.float32)
    s_tail = np.einsum("hgd,htd->hgt", q_hgd, kt) * inv_sqrt_d  # [H_kv, G, tail_len]
    m_tail = s_tail.max(axis=-1, keepdims=True)
    p_tail = np.exp(s_tail - m_tail)
    l_tail = np.maximum(p_tail.sum(axis=-1, keepdims=True), 1e-12)
    o_tail = np.einsum("hgt,htd->hgd", p_tail / l_tail, vt)
    lse_tail = m_tail[..., 0] + np.log(l_tail[..., 0])

    if not has_history:
        return o_tail.reshape(H_kv * G, D)

    lse_max = np.maximum(lse_hist, lse_tail)
    w_h = np.exp(lse_hist - lse_max)[..., None]
    w_t = np.exp(lse_tail - lse_max)[..., None]
    out = (w_h * o_hist + w_t * o_tail) / np.maximum(w_h + w_t, 1e-12)
    return out.reshape(H_kv * G, D)


class DynaMeshMetalCPUBackend(AcceleratorBackend):
    """Apple Silicon / CPU heterogeneous worker operating natively on `LINEAR_BHSD`."""

    def __init__(self, worker_id: int = 0, name: str | None = None):
        is_apple_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
        preset = "apple_metal" if is_apple_arm else "cpu"
        self._spec = WorkerHardwareSpec.preset(preset, worker_id=worker_id)
        if name:
            self._spec.name = name

    @property
    def spec(self) -> WorkerHardwareSpec:
        return self._spec

    def _compute_from_selected_linear_bhsd(
        self,
        q_step: np.ndarray,    # [H_q, D]
        k_i8_bhsd: np.ndarray, # [H_kv, K*pt, D] int8
        v_i8_bhsd: np.ndarray, # [H_kv, K*pt, D] int8
        sk_sel: np.ndarray,    # [H_kv, K] float32
        sv: np.ndarray,        # [H_kv, D] float32
        v_mean: np.ndarray,    # [H_kv, D] float32
        k_tail: np.ndarray,    # [H_kv, tail_len, D] float16
        v_tail: np.ndarray,    # [H_kv, tail_len, D] float16
        page_tokens: int,
    ) -> np.ndarray:
        H_q, D = q_step.shape
        H_kv = sv.shape[0]
        G = H_q // H_kv
        K = sk_sel.shape[1]
        inv_sqrt_d = 1.0 / (D ** 0.5)
        qf = q_step.reshape(H_kv, G, D).astype(np.float32)

        if K > 0:
            # Operate directly on LINEAR_BHSD [H_kv, K*pt, D]
            k_blk = k_i8_bhsd.reshape(H_kv, K, page_tokens, D).astype(np.float32)
            v_blk = v_i8_bhsd.reshape(H_kv, K, page_tokens, D).astype(np.float32)
            # Logits with per-page sk_blk scaling (exact Identity 1 shifted space)
            logits = np.einsum("hgd,hktd->hgkt", qf, k_blk) * (sk_sel[:, None, :, None] * inv_sqrt_d)
            logits = logits.reshape(H_kv, G, K * page_tokens)
            m = logits.max(axis=-1, keepdims=True)
            p = np.exp(logits - m)
            l = np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
            probs = p / l  # [H_kv, G, K*pt]
            # Loop-commuted V projection: (P @ V_i8) * sv + v_mean (Identity 1!)
            v_flat = v_blk.reshape(H_kv, K * page_tokens, D)
            o_hist = np.einsum("hgn,hnd->hgd", probs, v_flat) * sv[:, None, :] + v_mean[:, None, :]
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
        native = pkt.transcode_to(KvLayout.LINEAR_BHSD) if pkt.layout != KvLayout.LINEAR_BHSD else pkt
        P = native.num_pages
        pt = native.page_tokens
        H_kv = native.h_kv
        D = native.head_dim

        if P > 0:
            sel = route_decode_top_k_from_landmarks_np(
                q_step, native.k_lm_mu[layer_idx], native.k_lm_rad[layer_idx],
                k_sel=k_sel, alpha_env=alpha_env,
            )  # [H_kv, K_eff]
            K_eff = sel.shape[1]
            k_layer = native.k_i8[layer_idx].reshape(H_kv, P, pt, D)
            v_layer = native.v_i8[layer_idx].reshape(H_kv, P, pt, D)
            k_sel_bhsd = np.empty((H_kv, K_eff * pt, D), dtype=np.int8)
            v_sel_bhsd = np.empty((H_kv, K_eff * pt, D), dtype=np.int8)
            sk_sel = np.empty((H_kv, K_eff), dtype=np.float32)
            for h in range(H_kv):
                k_sel_bhsd[h] = k_layer[h, sel[h]].reshape(K_eff * pt, D)
                v_sel_bhsd[h] = v_layer[h, sel[h]].reshape(K_eff * pt, D)
                sk_sel[h] = native.sk_blk[layer_idx, h, sel[h]]
        else:
            K_eff = 0
            k_sel_bhsd = np.empty((H_kv, 0, D), dtype=np.int8)
            v_sel_bhsd = np.empty((H_kv, 0, D), dtype=np.int8)
            sk_sel = np.empty((H_kv, 0), dtype=np.float32)

        out = self._compute_from_selected_linear_bhsd(
            q_step, k_sel_bhsd, v_sel_bhsd, sk_sel,
            native.sv[layer_idx], native.v_mean[layer_idx],
            native.k_tail[layer_idx], native.v_tail[layer_idx], pt,
        )
        ms = (time.perf_counter() - t0) * 1e3
        return out, StepMetrics(ms, self._spec.name, KvLayout.LINEAR_BHSD.name, K_eff, P)

    def attention_decode_from_sparse_pull(
        self,
        q_step: np.ndarray,
        layer_idx: int,
        landmarks: OmniKVLandmarksPacket,
        sparse_pages: OmniKVSparsePagesPacket,
    ) -> tuple[np.ndarray, StepMetrics]:
        t0 = time.perf_counter()
        from dynamesh.core_ffi import transcode_kv_i8

        H_kv = sparse_pages.h_kv
        K = sparse_pages.k_pages
        pt = sparse_pages.page_tokens
        D = sparse_pages.head_dim

        if sparse_pages.layout != KvLayout.LINEAR_BHSD and K > 0:
            k_bhsd = transcode_kv_i8(
                sparse_pages.k_i8[layer_idx], sparse_pages.layout, KvLayout.LINEAR_BHSD,
                h_kv=H_kv, num_pages=K, page_tokens=pt, head_dim=D,
            )
            v_bhsd = transcode_kv_i8(
                sparse_pages.v_i8[layer_idx], sparse_pages.layout, KvLayout.LINEAR_BHSD,
                h_kv=H_kv, num_pages=K, page_tokens=pt, head_dim=D,
            )
        else:
            k_bhsd = sparse_pages.k_i8[layer_idx]
            v_bhsd = sparse_pages.v_i8[layer_idx]

        out = self._compute_from_selected_linear_bhsd(
            q_step, k_bhsd, v_bhsd, sparse_pages.sk_blk[layer_idx],
            landmarks.sv[layer_idx], landmarks.v_mean[layer_idx],
            landmarks.k_tail[layer_idx], landmarks.v_tail[layer_idx], pt,
        )
        ms = (time.perf_counter() - t0) * 1e3
        return out, StepMetrics(ms, self._spec.name, KvLayout.LINEAR_BHSD.name, K, landmarks.num_pages)
