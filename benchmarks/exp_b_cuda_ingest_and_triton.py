"""Experiment B (Real NVIDIA CUDA / Triton GPU — Colab T4):
  B1. REAL Cross-Cloud Disaggregated Inference (Google Cloud TPU v5e-1 Prefill -> OmniKV Wire ->
      NVIDIA CUDA/Triton GPU Decode) on 28-layer Qwen/Qwen2.5-1.5B-Instruct (S=8,256 Needle Prompt!).
      Verifies IEEE CRC32, Rust/SIMD TPU_PALLAS_128 -> CUDA_NHD_16 transcoding, Two-Phase Sparse-Pull
      wire reduction, needle recall on GPU, exact token agreement & cross-vendor Logit CosSim/KL!
  B2. REAL NVIDIA GPU Fused Triton Dual-Smoothed INT8 CUDA_NHD_16 Sparse Decode Kernel Benchmark
      vs PyTorch CUDA Dense FP16 SDPA across S = 4K..64K (Qwen2.5-1.5B & Llama-3.1-8B shapes!).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F

from dynamesh import (
    KvLayout,
    compute_wire_budget,
    decode_omnikv_frame,
    encode_omnikv_frame,
    has_rust_core,
)
from dynamesh.backends.cuda_triton import (
    HAS_CUDA,
    HAS_TRITON,
    TorchCUDACausalLMRunner,
    triton_sparse_decode_nhd16,
)


def _kl_div_from_logits(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    p = p_logits.astype(np.float64)
    q = q_logits.astype(np.float64)
    p = p - np.max(p)
    q = q - np.max(q)
    lp = p - np.log(np.sum(np.exp(p)))
    lq = q - np.log(np.sum(np.exp(q)))
    probs = np.exp(lp)
    return float(np.sum(probs * (lp - lq)))


def bench_triton_sparse_decode_vs_sdpa() -> list[dict]:
    """Part B2: Real NVIDIA GPU Fused Triton Dual-Smoothed INT8 NHD-16 Sparse Decode vs PyTorch Dense FP16 SDPA!"""
    assert HAS_CUDA, "CUDA GPU required!"
    dev = torch.device("cuda")
    rows = []

    configs = [
        ("Qwen2.5-1.5B (H_q=12, H_kv=2)", 12, 2, 128),
        ("Llama-3.1-8B (H_q=32, H_kv=8)", 32, 8, 128),
    ]
    for cname, H_q, H_kv, D in configs:
        G = H_q // H_kv
        for seq_len in (4096, 8192, 16384, 32768, 65536):
            P = seq_len // 128
            k_sel = 16
            if P < k_sel:
                continue

            # Allocate realistic Dense FP16 KV (for PyTorch SDPA) vs INT8 NHD-16 KV (for DynaMesh Triton)
            try:
                q_fp16 = torch.randn((1, H_q, 1, D), device=dev, dtype=torch.float16)
                k_fp16 = torch.randn((1, H_kv, seq_len, D), device=dev, dtype=torch.float16)
                v_fp16 = torch.randn((1, H_kv, seq_len, D), device=dev, dtype=torch.float16)

                # Expand KV for GQA SDPA (standard PyTorch SDPA without enable_gqa on older builds)
                def run_sdpa_dense():
                    try:
                        return F.scaled_dot_product_attention(q_fp16, k_fp16, v_fp16, enable_gqa=True)
                    except TypeError:
                        ke = k_fp16.repeat_interleave(G, dim=1)
                        ve = v_fp16.repeat_interleave(G, dim=1)
                        return F.scaled_dot_product_attention(q_fp16, ke, ve)

                # Warmup SDPA
                for _ in range(15):
                    _ = run_sdpa_dense()
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                sdpa_times = []
                for _ in range(60):
                    ev0.record()
                    _ = run_sdpa_dense()
                    ev1.record()
                    torch.cuda.synchronize()
                    sdpa_times.append(ev0.elapsed_time(ev1))
                sdpa_ms = float(np.median(sdpa_times))
                del k_fp16, v_fp16
                torch.cuda.empty_cache()
            except RuntimeError as e:
                sdpa_ms = -1.0
                print(f"  [SDPA OOM/err {cname} S={seq_len}]: {e}", flush=True)

            # DynaMesh Fused Triton Dual-Smoothed INT8 CUDA_NHD_16 Sparse Decode (K=16)
            q_f32 = torch.randn((H_q, D), device=dev, dtype=torch.float32)
            k_nhd = torch.randint(-127, 128, (P * 8, 16, H_kv, D), device=dev, dtype=torch.int8)
            v_nhd = torch.randint(-127, 128, (P * 8, 16, H_kv, D), device=dev, dtype=torch.int8)
            page_idx = torch.linspace(0, P - 1, k_sel, device=dev).long().int().unsqueeze(0).expand(H_kv, k_sel).contiguous()
            sk_sel = torch.full((H_kv, k_sel), 0.02, device=dev, dtype=torch.float32)
            sv = torch.full((H_kv, D), 0.02, device=dev, dtype=torch.float32)
            vm = torch.zeros((H_kv, D), device=dev, dtype=torch.float32)

            if HAS_TRITON:
                for _ in range(20):
                    _ = triton_sparse_decode_nhd16(q_f32, k_nhd, v_nhd, page_idx, sk_sel, sv, vm, page_tokens=128)
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                tri_times = []
                for _ in range(100):
                    ev0.record()
                    _ = triton_sparse_decode_nhd16(q_f32, k_nhd, v_nhd, page_idx, sk_sel, sv, vm, page_tokens=128)
                    ev1.record()
                    torch.cuda.synchronize()
                    tri_times.append(ev0.elapsed_time(ev1))
                tri_ms = float(np.median(tri_times))
            else:
                tri_ms = -1.0

            del k_nhd, v_nhd
            torch.cuda.empty_cache()

            speedup = (sdpa_ms / tri_ms) if (sdpa_ms > 0 and tri_ms > 0) else 0.0
            row = {
                "config": cname,
                "seq_len": seq_len,
                "k_sel": k_sel,
                "sdpa_dense_fp16_ms": round(sdpa_ms, 4),
                "triton_dynamesh_int8_sparse_ms": round(tri_ms, 4),
                "speedup_vs_sdpa": round(speedup, 2),
                "kv_vram_compression": 2.0,
            }
            rows.append(row)
            print(
                f"  [CUDA {cname} S={seq_len:5d}] SDPA Dense FP16={sdpa_ms:7.3f} ms | "
                f"DynaMesh Triton INT8 NHD-16 (K=16)={tri_ms:6.3f} ms | Speedup={speedup:5.2f}x",
                flush=True,
            )
    return rows


def main():
    out_dir = Path("/content") if Path("/content").exists() else Path("results")
    gpu_name = torch.cuda.get_device_name(0) if HAS_CUDA else "CPU"
    triton_ver = ""
    if HAS_TRITON:
        import triton
        triton_ver = triton.__version__
    print(f"=== Experiment B: DynaMesh Real NVIDIA CUDA/Triton GPU ({gpu_name}) | triton={triton_ver} | rust_core={has_rust_core()} ===", flush=True)

    # Part B2 first (pure kernel microbenchmark — super fast, 15s!)
    print("\n--- Part B2: Real NVIDIA GPU Triton INT8 NHD-16 Sparse Decode vs Dense FP16 SDPA ---", flush=True)
    kernel_rows = bench_triton_sparse_decode_vs_sdpa()

    # Part B1: Real Cloud TPU v5e-1 -> OmniKV -> NVIDIA T4 GPU Cross-Vendor Continuation!
    print("\n--- Part B1: REAL Cloud TPU v5e-1 Prefill -> OmniKV Wire -> NVIDIA T4 GPU Decode ---", flush=True)
    omnk_path = out_dir / "tpu_v5e_qwen25_8k.omnk"
    tpu_json_path = out_dir / "results_dynamesh_tpu.json"
    tpu_res = json.loads(tpu_json_path.read_text()) if tpu_json_path.exists() else {}
    tpu_a2 = tpu_res.get("part_a2_tpu_omnikv_export", {})
    needle_code = tpu_a2.get("needle_code", "739184")

    raw_bytes = omnk_path.read_bytes()
    t_dec0 = time.perf_counter()
    pkt = decode_omnikv_frame(raw_bytes, verify_crc=True)
    crc_decode_ms = (time.perf_counter() - t_dec0) * 1e3
    print(
        f"  Decoded TPU-exported OMNK frame: {len(raw_bytes)/(1024**2):.2f} MB | CRC32=OK ({crc_decode_ms:.2f} ms) | "
        f"src_layout={pkt.layout.name} | S={pkt.seq_len} (P={pkt.num_pages}, tail={pkt.k_tail.shape[2]})",
        flush=True,
    )

    # Also measure exact Two-Phase Sparse-Pull wire frame bytes (Phase 1 landmarks + Phase 2 K=16 pages in CUDA_NHD_16)!
    lm_frame = encode_omnikv_frame(pkt.extract_phase1_landmarks())
    dummy_sel = np.broadcast_to(np.arange(min(16, pkt.num_pages), dtype=np.int32)[None, None, :], (pkt.num_layers, pkt.h_kv, min(16, pkt.num_pages))).copy()
    sp_frame = encode_omnikv_frame(pkt.extract_phase2_sparse_pages(dummy_sel, dst_layout=KvLayout.CUDA_NHD_16))
    sparse_wire_bytes = len(lm_frame) + len(sp_frame)

    runner = TorchCUDACausalLMRunner("Qwen/Qwen2.5-1.5B-Instruct", device="cuda", dtype="float16")
    # Run BOTH Full-INT8 AND Sparse-K=16 (Triton NHD-16) on REAL NVIDIA T4 GPU!
    gpu_full = runner.continue_from_omnikv(pkt, max_new_tokens=20, k_sel=16, use_triton=True, dense_int8=True)
    gpu_sparse = runner.continue_from_omnikv(pkt, max_new_tokens=20, k_sel=16, use_triton=True, dense_int8=False)

    # Cross-vendor fidelity comparison against REAL Cloud TPU v5e-1 ground truth!
    tpu_full_ids = tpu_a2.get("tpu_full_int8_token_ids", [])
    tpu_sparse_ids = tpu_a2.get("tpu_sparse_k16_token_ids", [])
    n_cmp_f = min(len(tpu_full_ids), len(gpu_full["token_ids"]))
    n_cmp_s = min(len(tpu_sparse_ids), len(gpu_sparse["token_ids"]))
    match_full = sum(int(a == b) for a, b in zip(tpu_full_ids[:n_cmp_f], gpu_full["token_ids"][:n_cmp_f]))
    match_sparse = sum(int(a == b) for a, b in zip(tpu_sparse_ids[:n_cmp_s], gpu_sparse["token_ids"][:n_cmp_s]))

    logits_metrics = {}
    tpu_lf_path = out_dir / "tpu_v5e_first_logits_full.npy"
    tpu_ls_path = out_dir / "tpu_v5e_first_logits_sparse.npy"
    if tpu_lf_path.exists() and gpu_full["first_step_logits"] is not None:
        tlf = np.load(tpu_lf_path)
        glf = gpu_full["first_step_logits"]
        logits_metrics["full_cos_sim_tpu_vs_gpu"] = round(float(np.dot(tlf, glf) / (np.linalg.norm(tlf) * np.linalg.norm(glf) + 1e-12)), 6)
        logits_metrics["full_kl_tpu_to_gpu"] = round(_kl_div_from_logits(tlf, glf), 6)
    if tpu_ls_path.exists() and gpu_sparse["first_step_logits"] is not None:
        tls = np.load(tpu_ls_path)
        gls = gpu_sparse["first_step_logits"]
        logits_metrics["sparse_cos_sim_tpu_vs_gpu"] = round(float(np.dot(tls, gls) / (np.linalg.norm(tls) * np.linalg.norm(gls) + 1e-12)), 6)
        logits_metrics["sparse_kl_tpu_to_gpu"] = round(_kl_div_from_logits(tls, gls), 6)

    budget = compute_wire_budget(pkt.num_layers, pkt.h_kv, pkt.num_pages, pkt.page_tokens, pkt.head_dim, sparse_k=16, sub_k=4)
    out = {
        "meta": {
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "triton_version": triton_ver,
            "rust_core_loaded": has_rust_core(),
        },
        "part_b1_tpu_to_gpu_cross_vendor": {
            "src_accelerator": "Google Cloud TPU v5e-1 (JAX/Pallas TPU_PALLAS_128)",
            "dst_accelerator": f"NVIDIA {gpu_name} (PyTorch/Triton CUDA_NHD_16)",
            "prompt_tokens": int(pkt.seq_len),
            "needle_code": needle_code,
            "crc32_verified": True,
            "crc_decode_ms": round(crc_decode_ms, 2),
            "bf16_dense_wire_mb": round(budget.bf16_dense_bytes / (1024**2), 2),
            "omnikv_full_wire_mb": round(len(raw_bytes) / (1024**2), 2),
            "omnikv_two_phase_sparse_k16_wire_mb": round(sparse_wire_bytes / (1024**2), 2),
            "wire_reduction_two_phase_k16": round(budget.bf16_dense_bytes / max(sparse_wire_bytes, 1), 2),
            "gpu_full_int8": {
                "text": gpu_full["text"],
                "token_ids": gpu_full["token_ids"],
                "needle_hit": (needle_code in gpu_full["text"]),
                "exact_token_match_vs_tpu": f"{match_full}/{n_cmp_f}",
                "transcode_tpu_to_cuda_ms": round(gpu_full["transcode_ms"], 2),
                "h2d_ms": round(gpu_full["h2d_ms"], 2),
                "tpot_ms": round(gpu_full["tpot_ms"], 2),
                "decode_tok_s": round(gpu_full["decode_tok_s"], 2),
                "used_triton": gpu_full["used_triton"],
            },
            "gpu_sparse_k16_triton": {
                "text": gpu_sparse["text"],
                "token_ids": gpu_sparse["token_ids"],
                "needle_hit": (needle_code in gpu_sparse["text"]),
                "exact_token_match_vs_tpu": f"{match_sparse}/{n_cmp_s}",
                "transcode_tpu_to_cuda_ms": round(gpu_sparse["transcode_ms"], 2),
                "h2d_ms": round(gpu_sparse["h2d_ms"], 2),
                "tpot_ms": round(gpu_sparse["tpot_ms"], 2),
                "decode_tok_s": round(gpu_sparse["decode_tok_s"], 2),
                "used_triton": gpu_sparse["used_triton"],
            },
            "cross_vendor_logits": logits_metrics,
        },
        "part_b2_triton_vs_sdpa_kernel": kernel_rows,
    }

    out_path = out_dir / "results_dynamesh_cuda.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n  [TPU -> NVIDIA {gpu_name} Full-INT8]  reply={gpu_full['text']!r} | needle={needle_code in gpu_full['text']} | match_vs_TPU={match_full}/{n_cmp_f} | TPOT={gpu_full['tpot_ms']:.2f} ms", flush=True)
    print(f"  [TPU -> NVIDIA {gpu_name} Sparse-K16] reply={gpu_sparse['text']!r} | needle={needle_code in gpu_sparse['text']} | match_vs_TPU={match_sparse}/{n_cmp_s} | TPOT={gpu_sparse['tpot_ms']:.2f} ms | Triton={gpu_sparse['used_triton']}", flush=True)
    print(f"  Cross-vendor Logits: {logits_metrics}", flush=True)
    print(f"\nDONE! Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
