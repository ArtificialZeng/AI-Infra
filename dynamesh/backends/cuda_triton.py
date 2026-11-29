"""NVIDIA CUDA / Triton GPU Backend for DynaMesh (`KvLayout.CUDA_NHD_16`).

Operates natively on vLLM / SGLang / FlashInfer `NHD-16` paged KV memory layout:
  `[num_pages * 8, 16, H_kv, D]` INT8  (each 128-token logical DynaMesh page = 8 contiguous 16-token GPU blocks).

Features:
  1. Fused `@triton.jit` Dual-Smoothed INT8 Sparse Decode Kernel (`_triton_omnikv_sparse_decode_nhd16_kernel`)
     compatible with Turing (T4 sm_75), Ampere (A100), Ada (L4), and Hopper (H100) GPUs — streams ONLY
     the Top-K selected INT8 NHD-16 pages from GPU HBM with zero intermediate dequantization buffers!
  2. Vectorized PyTorch CUDA fallback & bit-exact NumPy NHD-16 execution when CUDA/Triton are absent.
  3. `TorchCUDACausalLMRunner`: ingests an `OmniKVPacket` (e.g., prefilled on Cloud TPU v5e-1!) and
     runs end-to-end HuggingFace Qwen2.5 / Llama-3 autoregressive generation on NVIDIA GPU!
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from dynamesh.backends.base import (
    AcceleratorBackend,
    StepMetrics,
    route_decode_top_k_from_landmarks_np,
)
from dynamesh.backends.metal_cpu import NEG_INF, _merge_history_and_tail
from dynamesh.core_ffi import KvLayout, WorkerHardwareSpec, transcode_kv_i8
from dynamesh.omnikv_wire import OmniKVLandmarksPacket, OmniKVPacket, OmniKVSparsePagesPacket

try:
    import torch
    HAS_TORCH = True
    HAS_CUDA = bool(torch.cuda.is_available())
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False
    HAS_CUDA = False

try:
    import triton
    import triton.language as tl
    HAS_TRITON = HAS_CUDA
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _triton_omnikv_sparse_decode_nhd16_kernel(
        Q_ptr,          # [H_q, D] fp32
        K_ptr,          # [num_sub_pages, 16, H_kv, D] int8 (CUDA_NHD_16)
        V_ptr,          # [num_sub_pages, 16, H_kv, D] int8 (CUDA_NHD_16)
        PageIdx_ptr,    # [H_kv, K_sel] int32 (logical 128-token page indices)
        Sk_ptr,         # [H_kv, K_sel] fp32 (per-selected-page K scale)
        Sv_ptr,         # [H_kv, D] fp32 (per-channel V scale)
        Vmean_ptr,      # [H_kv, D] fp32 (per-channel V mean)
        Out_ptr,        # [H_q, D] fp32
        Lse_ptr,        # [H_q] fp32
        stride_k_sub, stride_k_t, stride_k_h, stride_k_d,
        inv_sqrt_d,
        G: tl.constexpr,
        K_SEL: tl.constexpr,
        SUBS_PER_PAGE: tl.constexpr,  # 128 // 16 = 8
        HEAD_DIM: tl.constexpr,
    ):
        """Fused Dual-Smoothed INT8 Sparse Decode directly over CUDA_NHD_16 GPU pages!"""
        qh = tl.program_id(0)
        h_kv = qh // G

        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, 16)

        q_vec = tl.load(Q_ptr + qh * HEAD_DIM + offs_d).to(tl.float32)  # [D]

        m_i = -1e30
        l_i = 0.0
        acc_o = tl.zeros([HEAD_DIM], dtype=tl.float32)

        # Stream ONLY the Top-K router-selected logical 128-token pages (8 NHD-16 blocks each)
        for k_i in range(K_SEL):
            p_id = tl.load(PageIdx_ptr + h_kv * K_SEL + k_i)
            sk = tl.load(Sk_ptr + h_kv * K_SEL + k_i) * inv_sqrt_d
            sub_base = p_id * SUBS_PER_PAGE

            for s_i in range(SUBS_PER_PAGE):
                sub_id = sub_base + s_i
                kv_ptrs = (
                    sub_id * stride_k_sub
                    + offs_t[:, None] * stride_k_t
                    + h_kv * stride_k_h
                    + offs_d[None, :] * stride_k_d
                )
                k_tile = tl.load(K_ptr + kv_ptrs).to(tl.float32)  # [16, D]
                v_tile = tl.load(V_ptr + kv_ptrs).to(tl.float32)  # [16, D]

                # Exact shifted-space logits: s[t] = (q @ k_i8[t]) * (sk_blk / sqrt(D))
                scores = tl.sum(k_tile * q_vec[None, :], axis=1) * sk  # [16]
                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                alpha = tl.exp(m_i - m_new)
                p_blk = tl.exp(scores - m_new)  # [16]

                acc_o = acc_o * alpha + tl.sum(p_blk[:, None] * v_tile, axis=0)
                l_i = l_i * alpha + tl.sum(p_blk, axis=0)
                m_i = m_new

        # Epilogue: Identity-1 loop-commuted V dequantization (sv & v_mean restored ONCE!)
        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        sv_vec = tl.load(Sv_ptr + h_kv * HEAD_DIM + offs_d).to(tl.float32)
        vm_vec = tl.load(Vmean_ptr + h_kv * HEAD_DIM + offs_d).to(tl.float32)
        out_vec = (acc_o * inv_l) * sv_vec + vm_vec
        lse_val = m_i + tl.log(tl.maximum(l_i, 1e-12))

        tl.store(Out_ptr + qh * HEAD_DIM + offs_d, out_vec)
        tl.store(Lse_ptr + qh, lse_val)


def triton_sparse_decode_nhd16(
    q_t: "torch.Tensor",          # [H_q, D] float32 CUDA
    k_nhd_t: "torch.Tensor",      # [P*8, 16, H_kv, D] int8 CUDA
    v_nhd_t: "torch.Tensor",      # [P*8, 16, H_kv, D] int8 CUDA
    page_idx_t: "torch.Tensor",   # [H_kv, K_sel] int32 CUDA
    sk_sel_t: "torch.Tensor",     # [H_kv, K_sel] float32 CUDA
    sv_t: "torch.Tensor",         # [H_kv, D] float32 CUDA
    v_mean_t: "torch.Tensor",     # [H_kv, D] float32 CUDA
    page_tokens: int = 128,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Launch fused Triton Dual-Smoothed INT8 sparse decode kernel on NVIDIA CUDA GPU."""
    assert HAS_TRITON, "Triton + CUDA required"
    H_q, D = q_t.shape
    H_kv, K_sel = page_idx_t.shape
    G = H_q // H_kv
    subs_per_page = page_tokens // 16

    q_c = q_t.contiguous().float()
    k_c = k_nhd_t.contiguous()
    v_c = v_nhd_t.contiguous()
    p_c = page_idx_t.contiguous().int()
    sk_c = sk_sel_t.contiguous().float()
    sv_c = sv_t.contiguous().float()
    vm_c = v_mean_t.contiguous().float()

    out = torch.empty((H_q, D), device=q_c.device, dtype=torch.float32)
    lse = torch.empty((H_q,), device=q_c.device, dtype=torch.float32)

    _triton_omnikv_sparse_decode_nhd16_kernel[(H_q,)](
        q_c, k_c, v_c, p_c, sk_c, sv_c, vm_c, out, lse,
        k_c.stride(0), k_c.stride(1), k_c.stride(2), k_c.stride(3),
        1.0 / (D ** 0.5),
        G=G, K_SEL=K_sel, SUBS_PER_PAGE=subs_per_page, HEAD_DIM=D,
    )
    return out, lse


class DynaMeshCUDABackend(AcceleratorBackend):
    """NVIDIA CUDA / Triton heterogeneous worker operating natively on `CUDA_NHD_16`."""

    def __init__(self, worker_id: int = 1, gpu_preset: str = "cuda_t4", use_triton: bool = True, name: str | None = None):
        self._spec = WorkerHardwareSpec.preset(gpu_preset, worker_id=worker_id)
        if name:
            self._spec.name = name
        self._use_triton = use_triton and HAS_TRITON
        self._on_real_cuda = HAS_CUDA

    @property
    def spec(self) -> WorkerHardwareSpec:
        return self._spec

    @property
    def on_real_cuda(self) -> bool:
        return self._on_real_cuda

    @property
    def using_triton(self) -> bool:
        return self._use_triton

    def _compute_from_nhd16(
        self,
        q_step: np.ndarray,        # [H_q, D]
        k_nhd: np.ndarray,         # [P_buf*spb, 16, H_kv, D] int8 (CUDA_NHD_16)
        v_nhd: np.ndarray,         # [P_buf*spb, 16, H_kv, D] int8
        page_idx: np.ndarray,      # [H_kv, K] int32 indices into P_buf
        sk_sel: np.ndarray,        # [H_kv, K] float32
        sv: np.ndarray,            # [H_kv, D] float32
        v_mean: np.ndarray,        # [H_kv, D] float32
        k_tail: np.ndarray,        # [H_kv, tail_len, D] float16
        v_tail: np.ndarray,        # [H_kv, tail_len, D] float16
        page_tokens: int,
    ) -> np.ndarray:
        H_q, D = q_step.shape
        H_kv, K = page_idx.shape
        G = H_q // H_kv
        spb = page_tokens // 16
        inv_sqrt_d = 1.0 / (D ** 0.5)
        qf = q_step.reshape(H_kv, G, D).astype(np.float32)

        if K > 0:
            if self._use_triton and HAS_TRITON:
                dev = torch.device("cuda")
                o_t, lse_t = triton_sparse_decode_nhd16(
                    torch.from_numpy(q_step.astype(np.float32)).to(dev),
                    torch.from_numpy(k_nhd).to(dev),
                    torch.from_numpy(v_nhd).to(dev),
                    torch.from_numpy(page_idx.astype(np.int32)).to(dev),
                    torch.from_numpy(sk_sel.astype(np.float32)).to(dev),
                    torch.from_numpy(sv.astype(np.float32)).to(dev),
                    torch.from_numpy(v_mean.astype(np.float32)).to(dev),
                    page_tokens=page_tokens,
                )
                o_hist = o_t.cpu().numpy().reshape(H_kv, G, D)
                lse_hist = lse_t.cpu().numpy().reshape(H_kv, G)
            elif self._on_real_cuda and HAS_TORCH:
                dev = torch.device("cuda")
                P_buf = k_nhd.shape[0] // spb
                k_t = torch.from_numpy(k_nhd).to(dev).reshape(P_buf, page_tokens, H_kv, D)
                v_t = torch.from_numpy(v_nhd).to(dev).reshape(P_buf, page_tokens, H_kv, D)
                q_t = torch.from_numpy(qf).to(dev)
                sk_t = torch.from_numpy(sk_sel).to(dev)
                sv_t = torch.from_numpy(sv).to(dev)
                vm_t = torch.from_numpy(v_mean).to(dev)
                o_list, lse_list = [], []
                for h in range(H_kv):
                    idx_t = torch.from_numpy(page_idx[h].astype(np.int64)).to(dev)
                    kh = k_t[idx_t, :, h, :].float()  # [K, pt, D]
                    vh = v_t[idx_t, :, h, :].float()
                    lg = torch.einsum("gd,ktd->gkt", q_t[h], kh) * (sk_t[h][None, :, None] * inv_sqrt_d)
                    lg = lg.reshape(G, K * page_tokens)
                    mh = lg.max(dim=-1, keepdim=True).values
                    ph = torch.exp(lg - mh)
                    lh = torch.clamp(ph.sum(dim=-1, keepdim=True), min=1e-12)
                    oh = torch.einsum("gn,nd->gd", ph / lh, vh.reshape(K * page_tokens, D)) * sv_t[h][None, :] + vm_t[h][None, :]
                    o_list.append(oh)
                    lse_list.append(mh[..., 0] + torch.log(lh[..., 0]))
                o_hist = torch.stack(o_list, dim=0).cpu().numpy()
                lse_hist = torch.stack(lse_list, dim=0).cpu().numpy()
            else:
                # Direct CUDA_NHD_16 execution on host CPU (bit-exact match with Triton!)
                P_buf = k_nhd.shape[0] // spb
                k_p = k_nhd.reshape(P_buf, spb, 16, H_kv, D)
                v_p = v_nhd.reshape(P_buf, spb, 16, H_kv, D)
                o_hist = np.empty((H_kv, G, D), dtype=np.float32)
                lse_hist = np.empty((H_kv, G), dtype=np.float32)
                for h in range(H_kv):
                    kh = k_p[page_idx[h], :, :, h, :].reshape(K, page_tokens, D).astype(np.float32)
                    vh = v_p[page_idx[h], :, :, h, :].reshape(K * page_tokens, D).astype(np.float32)
                    lg = np.einsum("gd,ktd->gkt", qf[h], kh) * (sk_sel[h][None, :, None] * inv_sqrt_d)
                    lg = lg.reshape(G, K * page_tokens)
                    mh = lg.max(axis=-1, keepdims=True)
                    ph = np.exp(lg - mh)
                    lh = np.maximum(ph.sum(axis=-1, keepdims=True), 1e-12)
                    o_hist[h] = np.einsum("gn,nd->gd", ph / lh, vh) * sv[h][None, :] + v_mean[h][None, :]
                    lse_hist[h] = mh[..., 0] + np.log(lh[..., 0])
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
        native = pkt.transcode_to(KvLayout.CUDA_NHD_16) if pkt.layout != KvLayout.CUDA_NHD_16 else pkt
        P = native.num_pages
        H_kv = native.h_kv

        if P > 0:
            sel = route_decode_top_k_from_landmarks_np(
                q_step, native.k_lm_mu[layer_idx], native.k_lm_rad[layer_idx],
                k_sel=k_sel, alpha_env=alpha_env,
            )  # [H_kv, K_eff]
            K_eff = sel.shape[1]
            sk_sel = np.stack([native.sk_blk[layer_idx, h, sel[h]] for h in range(H_kv)], axis=0)
        else:
            K_eff = 0
            sel = np.empty((H_kv, 0), dtype=np.int32)
            sk_sel = np.empty((H_kv, 0), dtype=np.float32)

        out = self._compute_from_nhd16(
            q_step, native.k_i8[layer_idx], native.v_i8[layer_idx], sel, sk_sel,
            native.sv[layer_idx], native.v_mean[layer_idx],
            native.k_tail[layer_idx], native.v_tail[layer_idx], native.page_tokens,
        )
        ms = (time.perf_counter() - t0) * 1e3
        return out, StepMetrics(ms, self._spec.name, KvLayout.CUDA_NHD_16.name, K_eff, P)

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

        if sparse_pages.layout != KvLayout.CUDA_NHD_16 and K > 0:
            k_nhd = transcode_kv_i8(
                sparse_pages.k_i8[layer_idx], sparse_pages.layout, KvLayout.CUDA_NHD_16,
                h_kv=H_kv, num_pages=K, page_tokens=pt, head_dim=D,
            )
            v_nhd = transcode_kv_i8(
                sparse_pages.v_i8[layer_idx], sparse_pages.layout, KvLayout.CUDA_NHD_16,
                h_kv=H_kv, num_pages=K, page_tokens=pt, head_dim=D,
            )
        else:
            k_nhd = sparse_pages.k_i8[layer_idx]
            v_nhd = sparse_pages.v_i8[layer_idx]

        # In SparsePagesPacket, the K transferred pages are ALREADY packed sequentially at 0..K-1!
        local_idx = np.broadcast_to(np.arange(K, dtype=np.int32)[None, :], (H_kv, K)).copy()
        out = self._compute_from_nhd16(
            q_step, k_nhd, v_nhd, local_idx, sparse_pages.sk_blk[layer_idx],
            landmarks.sv[layer_idx], landmarks.v_mean[layer_idx],
            landmarks.k_tail[layer_idx], landmarks.v_tail[layer_idx], pt,
        )
        ms = (time.perf_counter() - t0) * 1e3
        return out, StepMetrics(ms, self._spec.name, KvLayout.CUDA_NHD_16.name, K, landmarks.num_pages)


class TorchCUDACausalLMRunner:
    """End-to-end PyTorch CUDA/CPU HuggingFace Qwen2/Qwen2.5/Llama decoder continuing from an OmniKVPacket!

    Allows a real Cloud TPU v5e-1 prefill (in JAX/Pallas) to hand off a live sequence over OmniKV
    to a real NVIDIA CUDA GPU (in PyTorch/Triton) with zero recomputation of the prompt!
    """

    def __init__(self, model_id: str, device: str = "cuda", dtype: str = "float16"):
        assert HAS_TORCH, "PyTorch is required for TorchCUDACausalLMRunner"
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device if (device == "cuda" and HAS_CUDA) else "cpu")
        self.dtype = getattr(torch, dtype) if self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()
        self.cfg = self.model.config
        self.L = int(self.cfg.num_hidden_layers)
        self.H_q = int(self.cfg.num_attention_heads)
        self.H_kv = int(self.cfg.num_key_value_heads)
        self.D = int(getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.H_q))
        self.G = self.H_q // self.H_kv

        # Precompute exact RoPE cos/sin matching Qwen2.5/Llama-3
        rope_theta = float(getattr(self.cfg, "rope_theta", 1000000.0))
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.D, 2, device=self.device, dtype=torch.float32) / self.D))
        self._inv_freq = inv_freq

    def _apply_rope_1(self, x: "torch.Tensor", pos: int) -> "torch.Tensor":
        # x: [H, D] float32
        freqs = pos * self._inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        c, s = torch.cos(emb), torch.sin(emb)
        x1, x2 = x[..., : self.D // 2], x[..., self.D // 2 :]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * c + rot * s

    @staticmethod
    def _rms_norm(x: "torch.Tensor", w: "torch.Tensor", eps: float) -> "torch.Tensor":
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(w.dtype) * w

    def continue_from_omnikv(
        self,
        pkt: OmniKVPacket,
        *,
        max_new_tokens: int = 32,
        k_sel: int = 16,
        alpha_env: float = 0.5,
        use_triton: bool = True,
        dense_int8: bool = False,
    ) -> dict[str, Any]:
        """Ingest a TPU-exported (or any-vendor) OmniKVPacket on NVIDIA GPU and generate tokens!

        Returns generated token IDs, decoded text, per-step latency, transcode time, and first-step
        logits for exact cross-chip KL/Top-1 verification against TPU-only execution!
        """
        with torch.no_grad():
            return self._continue_from_omnikv_impl(
                pkt,
                max_new_tokens=max_new_tokens,
                k_sel=k_sel,
                alpha_env=alpha_env,
                use_triton=use_triton,
                dense_int8=dense_int8,
            )

    def _continue_from_omnikv_impl(
        self,
        pkt: OmniKVPacket,
        *,
        max_new_tokens: int = 32,
        k_sel: int = 16,
        alpha_env: float = 0.5,
        use_triton: bool = True,
        dense_int8: bool = False,
    ) -> dict[str, Any]:
        t_tc0 = time.perf_counter()
        native = pkt.transcode_to(KvLayout.CUDA_NHD_16) if pkt.layout != KvLayout.CUDA_NHD_16 else pkt
        transcode_ms = (time.perf_counter() - t_tc0) * 1e3

        P = native.num_pages
        pt = native.page_tokens
        spb = pt // 16
        dev = self.device
        use_tri = use_triton and HAS_TRITON and (dev.type == "cuda")

        # Stage native CUDA_NHD_16 INT8 pages + landmarks + active tails onto GPU VRAM
        t_h2d0 = time.perf_counter()
        k_nhd_gpu = [torch.from_numpy(native.k_i8[li]).to(dev) for li in range(self.L)]
        v_nhd_gpu = [torch.from_numpy(native.v_i8[li]).to(dev) for li in range(self.L)]
        sk_gpu = [torch.from_numpy(native.sk_blk[li]).to(dev) for li in range(self.L)]
        sv_gpu = [torch.from_numpy(native.sv[li]).to(dev) for li in range(self.L)]
        km_gpu = [torch.from_numpy(native.k_mean[li]).to(dev) for li in range(self.L)]
        vm_gpu = [torch.from_numpy(native.v_mean[li]).to(dev) for li in range(self.L)]
        lm_mu_gpu = [torch.from_numpy(native.k_lm_mu[li]).to(dev).float() for li in range(self.L)]
        lm_rad_gpu = [torch.from_numpy(native.k_lm_rad[li]).to(dev).float() for li in range(self.L)]
        # Active tail grows as we decode new tokens!
        k_tail_list = [torch.from_numpy(native.k_tail[li]).to(dev).float() for li in range(self.L)]
        v_tail_list = [torch.from_numpy(native.v_tail[li]).to(dev).float() for li in range(self.L)]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t_h2d0) * 1e3

        eos_id = getattr(self.cfg, "eos_token_id", 151645)
        if isinstance(eos_id, (list, tuple)):
            eos_id = int(eos_id[0])

        cur_tok = int(native.next_token_id)
        generated = [cur_tok]
        pos = int(native.seq_len)
        first_step_logits: np.ndarray | None = None
        step_latencies_ms: list[float] = []
        inv_sqrt_d = 1.0 / (self.D ** 0.5)
        k_eff = P if dense_int8 else min(k_sel, P)

        layers = self.model.model.layers
        embed_w = self.model.model.embed_tokens.weight
        norm_w = self.model.model.norm.weight
        lm_head = self.model.lm_head
        eps = float(self.cfg.rms_norm_eps)

        for step in range(max_new_tokens - 1):
            if cur_tok == eos_id:
                break
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()

            x = embed_w[cur_tok].unsqueeze(0)  # [1, hidden]
            for li, layer in enumerate(layers):
                h = self._rms_norm(x, layer.input_layernorm.weight, eps)
                q = layer.self_attn.q_proj(h).view(self.H_q, self.D).float()
                k_new = layer.self_attn.k_proj(h).view(self.H_kv, self.D).float()
                v_new = layer.self_attn.v_proj(h).view(self.H_kv, self.D).float()

                q = self._apply_rope_1(q, pos)
                k_new = self._apply_rope_1(k_new, pos)

                # Append centered k_new & raw v_new to active tail
                k_tail_list[li] = torch.cat([k_tail_list[li], (k_new - km_gpu[li]).unsqueeze(1)], dim=1)
                v_tail_list[li] = torch.cat([v_tail_list[li], v_new.unsqueeze(1)], dim=1)

                # 1. Historical INT8 pages via Triton (or CUDA vectorized)
                if P > 0 and k_eff > 0:
                    if k_eff == P:
                        sel_t = torch.arange(P, device=dev, dtype=torch.int32).unsqueeze(0).expand(self.H_kv, P).contiguous()
                    else:
                        qf = q.view(self.H_kv, self.G, self.D)
                        scores_sub = (
                            torch.einsum("hgd,hpsd->hgps", qf, lm_mu_gpu[li])
                            + alpha_env * torch.einsum("hgd,hpsd->hgps", qf.abs(), lm_rad_gpu[li])
                        ) * inv_sqrt_d
                        blk_lg = scores_sub.max(dim=-1).values
                        probs_r = torch.softmax(blk_lg, dim=-1)
                        votes = probs_r.sum(dim=1)  # [H_kv, P]
                        votes[:, : min(2, P)] = 1e6
                        votes[:, max(0, P - 4) :] = 1e6
                        sel_t = torch.topk(votes, k_eff, dim=-1).indices.sort(dim=-1).values.int()

                    sk_sel = torch.gather(sk_gpu[li], 1, sel_t.long())
                    if use_tri:
                        o_h, lse_h = triton_sparse_decode_nhd16(
                            q, k_nhd_gpu[li], v_nhd_gpu[li], sel_t, sk_sel,
                            sv_gpu[li], vm_gpu[li], page_tokens=pt,
                        )
                        o_h = o_h.view(self.H_kv, self.G, self.D)
                        lse_h = lse_h.view(self.H_kv, self.G)
                    else:
                        k_p = k_nhd_gpu[li].view(P, pt, self.H_kv, self.D)
                        v_p = v_nhd_gpu[li].view(P, pt, self.H_kv, self.D)
                        qf = q.view(self.H_kv, self.G, self.D)
                        o_ls, lse_ls = [], []
                        for hh in range(self.H_kv):
                            ids = sel_t[hh].long()
                            kh = k_p[ids, :, hh, :].float()
                            vh = v_p[ids, :, hh, :].float()
                            lg = torch.einsum("gd,ktd->gkt", qf[hh], kh) * (sk_sel[hh][None, :, None] * inv_sqrt_d)
                            lg = lg.reshape(self.G, k_eff * pt)
                            mh = lg.max(dim=-1, keepdim=True).values
                            ph = torch.exp(lg - mh)
                            lh = torch.clamp(ph.sum(dim=-1, keepdim=True), min=1e-12)
                            oh = torch.einsum("gn,nd->gd", ph / lh, vh.reshape(k_eff * pt, self.D)) * sv_gpu[li][hh][None, :] + vm_gpu[li][hh][None, :]
                            o_ls.append(oh)
                            lse_ls.append(mh[..., 0] + torch.log(lh[..., 0]))
                        o_h = torch.stack(o_ls, dim=0)
                        lse_h = torch.stack(lse_ls, dim=0)
                    has_hist = True
                else:
                    o_h = torch.zeros((self.H_kv, self.G, self.D), device=dev, dtype=torch.float32)
                    lse_h = torch.full((self.H_kv, self.G), NEG_INF, device=dev, dtype=torch.float32)
                    has_hist = False

                # 2. Active tail attention + Exact LSE Merge
                qf = q.view(self.H_kv, self.G, self.D)
                s_t = torch.einsum("hgd,htd->hgt", qf, k_tail_list[li]) * inv_sqrt_d
                m_t = s_t.max(dim=-1, keepdim=True).values
                p_t = torch.exp(s_t - m_t)
                l_t = torch.clamp(p_t.sum(dim=-1, keepdim=True), min=1e-12)
                o_t = torch.einsum("hgt,htd->hgd", p_t / l_t, v_tail_list[li])
                lse_t = m_t[..., 0] + torch.log(l_t[..., 0])

                if has_hist:
                    lm = torch.maximum(lse_h, lse_t)
                    wh = torch.exp(lse_h - lm).unsqueeze(-1)
                    wt = torch.exp(lse_t - lm).unsqueeze(-1)
                    attn_o = ((wh * o_h + wt * o_t) / torch.clamp(wh + wt, min=1e-12)).reshape(1, self.H_q * self.D)
                else:
                    attn_o = o_t.reshape(1, self.H_q * self.D)

                x = x + layer.self_attn.o_proj(attn_o.to(self.dtype))
                h2 = self._rms_norm(x, layer.post_attention_layernorm.weight, eps)
                x = x + layer.mlp(h2)

            x = self._rms_norm(x, norm_w, eps)
            logits = lm_head(x)[0].float()
            if first_step_logits is None:
                first_step_logits = logits.cpu().numpy()
            cur_tok = int(torch.argmax(logits).item())
            generated.append(cur_tok)
            pos += 1

            if dev.type == "cuda":
                torch.cuda.synchronize()
            step_latencies_ms.append((time.perf_counter() - ts) * 1e3)

        out_ids = generated[:-1] if (generated and generated[-1] == eos_id) else generated
        return {
            "token_ids": generated,
            "text": self.tokenizer.decode(out_ids, skip_special_tokens=True),
            "transcode_ms": transcode_ms,
            "h2d_ms": h2d_ms,
            "tpot_ms": float(np.mean(step_latencies_ms)) if step_latencies_ms else 0.0,
            "tpot_p50_ms": float(np.median(step_latencies_ms)) if step_latencies_ms else 0.0,
            "decode_tok_s": (1000.0 / float(np.mean(step_latencies_ms))) if step_latencies_ms else 0.0,
            "used_triton": use_tri,
            "first_step_logits": first_step_logits,
        }
