# DynaSplash: Hardware-Aligned Dynamic Sparse & Asymmetric-Quantized Attention and Serving Engine for Cloud TPUs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![JAX / Pallas](https://img.shields.io/badge/JAX-Pallas%2FMosaic-orange.svg)](https://jax.readthedocs.io/en/latest/pallas/)
[![C++20 / Rust](https://img.shields.io/badge/Systems-C%2B%2B20%2FAVX2%20%2B%20Rust-green.svg)](dynasplash/scheduler/)
[![Hardware Verified](https://img.shields.io/badge/Verified-Cloud%20TPU%20v5e--1-red.svg)](results/)

**DynaSplash** is a full-stack **Google Cloud TPU attention engine and vLLM/SGLang-style OpenAI-compatible serving runtime**, co-designed from first principles across **JAX Pallas/Mosaic**, **C++20/AVX2/OpenMP**, and **Rust**.

> **Technical Paper:** Read the camera-ready 2-column PDF ([`paper/dynasplash_paper.pdf`](paper/dynasplash_paper.pdf)) or full Markdown paper ([`paper/dynasplash_paper.md`](paper/dynasplash_paper.md)). Every number below was measured on real **Google Cloud TPU v5e-1** (`JAX 0.11.2`, `libtpu 0.0.50`) and saved verbatim in [`results/`](results/).

---

## Headline Results on Cloud TPU v5e-1

| Benchmark / Workload | Baseline | **DynaSplash (Ours)** | Speedup / Gain |
| :--- | :---: | :---: | :---: |
| **Dense Prefill (0% Sparsity, $S{=}64\text{K}$)** | Google `SplashAttn`: 296.52 ms (118.7 TF) | **Dense V2-I8: 231.15 ms (152.2 TF)** | **1.28$\times$ faster** *(0% sparsity!)* |
| **Dynamic Sparse Prefill ($S{=}64\text{K}, K{=}16$)** | `SplashAttn`: 296.52 ms / `FlashAttn`: 303.97 ms | **VMEM-I8: 21.97 ms (1,601.6 EqTF)** | **13.50$\times$ vs Splash / 13.84$\times$ vs Flash** |
| **On-TPU Needle-Safe Router ($S{=}64\text{K}$)** | Unfused XLA Router: 41.87 ms | **VMEM-Fused Pallas Router: 1.44 ms** | **29.0$\times$ faster** *(84$\times$ less HBM, exact 1.000)* |
| **Long-Context Sparse Decode ($B{=}8, 64\text{K}$)** | XLA Dense BF16: 3.125 ms (2.15 GB KV) | **Dyna-Decode INT8: 0.390 ms (1.07 GB)** | **8.02$\times$ faster + 2$\times$ KV compression** |
| **Trainable Fwd+Bwd (`@custom_vjp`, $S{=}16\text{K}$)** | `Flash`: 95.98 ms / `Splash`: 87.46 ms | **DynaSplash Bwd: 39.31 ms (0 atomics)** | **2.22$\times$–2.44$\times$** *(Grad CosSim 0.999998)* |
| **Host Mask Compiler ($S{=}16\text{K}$ / $64\text{K}$)** | Google `process_mask`: 11,605 ms / NumPy: 15.9 ms | **C++20/AVX2: 0.021 ms / 0.077 ms** | **546,106$\times$ vs Google / 205.5$\times$ vs NumPy** |
| **Real 28L `Qwen2.5-1.5B` Dense INT8 ($8\text{K}$)** | No-Smooth INT8: KL 0.0251 ($\Delta$PPL +0.213) | **Dual-Smooth INT8: KL 0.0012 ($\Delta$PPL +0.014)** | **21$\times$ lower KL**, 98.1% Top-1, 100% NIAH |
| **Real 28L `Qwen2.5-1.5B` Sparse 8K NIAH** | Mean-Only (`MoBA`-style): **20.0% (1/5)** | **DynaSplash-I8 (75% sp): 100.0% (5/5)** | **+80% NIAH rescue** *(avg $P{=}0.998$, zero-shot)* |

<p align="center">
  <img src="paper/figures/fig3_prefill_scaling_and_sparsity.png" width="96%" alt="Prefill Scaling, Sparsity Crossover & GQA Packing" />
</p>

<p align="center">
  <img src="paper/figures/fig5_llm_qwen25_pareto.png" width="94%" alt="Real Qwen2.5-1.5B-Instruct 8K WikiText-2 PPL & 5-Depth NIAH" />
</p>

---

## 30-Second Quickstart (vLLM / SGLang-Style)

### 1. Install
```bash
git clone https://github.com/ArtificialZeng/AI-Infra.git
cd AI-Infra
pip install -e ".[serve,dev]"

# Verify environment, schedulers, and TPU v5e roofline tile recommendations
dynasplash doctor
```
*(Runs natively with Pallas/Mosaic kernels on Google Cloud TPU, and automatically falls back to an exact pure-JAX reference on CPU/GPU for local development and CI testing.)*

### 2. Drop-In 1-Line Attention Acceleration (JAX / Flax / MaxText)
```python
import jax.numpy as jnp
import dynasplash

# Automatically picks optimal TPU v5e tier (Dense V2, VMEM-Resident, or Async-DMA)
# and precision (BF16 vs Dual-Smoothed Asym-INT8), and handles arbitrary unaligned lengths!
out = dynasplash.attention(
    q, k, v,
    causal=True,
    mode="auto",        # "auto" | "dense" | "sparse"
    precision="auto",   # "auto" | "bf16" | "asym_int8"
    k_sel=16,           # active 128-token KV blocks per Q-block
)
```

### 3. Plug-and-Play LLM Inference & OpenAI-Compatible Serving Server
```python
from dynasplash.serve import DynaSplashEngine, SamplingParams

engine = DynaSplashEngine.from_pretrained(
    "Qwen/Qwen2.5-1.5B-Instruct",
    mode="sparse",
    precision="asym_int8",
    kv_quant="int8",       # 2x Paged Dual-Smoothed INT8 KV cache compression
    sparse_k=16,
    max_seq_len=32768,
)
result = engine.generate("Explain TPU systolic arrays concisely:", SamplingParams(max_tokens=128))
print(result.text)
print(result.metrics)      # TTFT (ms), TPOT (ms/tok), tok/s, KV MB & compression ratio
```

Or launch an **OpenAI-compatible HTTP server** (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`, with SSE streaming) in one command:
```bash
dynasplash serve \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --port 8000 \
  --mode sparse \
  --kv-quant int8 \
  --sparse-k 16 \
  --max-seq-len 32768
```
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [{"role": "user", "content": "Summarize DynaSplash in 3 bullets."}],
    "max_tokens": 128
  }'
```

---

## Core Architectural Findings (Measured on Real TPU v5e-1)

1. **Wall 1 — Static CPU Mask Compilation:** Google's `SplashAttention` (`process_mask`) requires **308 ms (4K) → 2,966 ms (8K) → 11,605 ms (16K)** on CPU per layer—up to **580× slower than dense attention**—prohibiting dynamic content-dependent sparsity.
2. **Wall 2 — Fine-Grained Systolic Collapse:** Shrinking tiles from `512×512` to `128×128` cuts FLOPs 16× yet slashes MXU throughput **10.4×** (`77.2 → 7.4 TOPS`, `3.8%` peak), causing naive Pallas dynamic sparse kernels to run **1.5× slower than dense attention** even at 77% sparsity.
3. **Wall 3 — VPU Quantization Trap & 3D SMEM Padding Bloat:** TPU v5e lacks FP8 (`BF16=175.7 TF`, `INT8=347.1 TOPS`, `INT4=348.7 TOPS`), VPU `softmax` (`1.41 µs/tile`) exceeds `QK^T` (`1.10 µs`), GPU-style `fp32→int8` probability casting *regresses* VPU latency **+28%** (`1.80 µs`), and Mosaic pads 3D SMEM tensors 8× to 128 lanes (SMEM OOM at 32K).

### Five Co-Designed Innovations
- **VMEM-Fused Zero-Materialization Dual-Envelope Router** (`dynasplash/router.py`): Sub-block bounding-box upper bound ($q\cdot c_m + |q|\cdot r_m$, Theorem 3) + endpoint-inclusive strided probes + Scale-Invariant Post-Softmax GQA Head Voting fused inside `<4 MiB` VMEM (`0.33–1.44 ms` for `4K–64K`, **29.0× faster** than XLA-materialized routing, `1.000000` exact match).
- **2D Systolic Super-Tile Coalescing & Zero-Copy GQA Packing** (`dynasplash/kernels/sparse_prefill.py`): Zero-copy `BlockSpec` GQA row packing (`M=512`, eliminates 1.07–2.15 GB transpose traffic) + $C \in \{4, 8\}$ KV super-tile coalescing (`N=512/1024`), lifting active sparse throughput **6.0×** (`17.6 → 105.8 TFLOPS`).
- **TPU-Native Asymmetric Mixed-Precision Attention** (`dynasplash/kernels/dense_asym.py`, `quantization.py`): `INT8×INT8→INT32` `QK^T` + `FP32 exp2→BF16` Softmax + native `BF16×INT8→FP32` `PV` with mathematically exact dual-channel $K/V$ smoothing & loop-commuted $s_v$ (Theorems 1–2) and fused in-VREG $Q$ quantization.
- **16× SMEM Descriptor Compaction & Dual-Tier 128 MiB VMEM Staging**: 1D flat 2-in-1 `uint16`-in-`int32` packing + VMEM-resident staging up to `64K` INT8 (`16 MiB`) and double-buffered indirect async DMA for `1M+` contexts in `<1 MiB` VMEM.
- **Full-Lifecycle Stack & C++20/AVX2 + Rust Systems Engine**: Paged INT8 sparse decode with exact LSE history+tail merging (`dynasplash/serve/`), atomic-free `@custom_vjp` backward passes (`sparse_backward.py`), C++20/AVX2/OpenMP SIMD schedule compiler (`schedule_compiler.cpp`), and memory-safe Rust `cdylib` + analytical TPU v5e roofline planner (`rust_sched/`).

---

## Repository Layout
```text
├── dynasplash/
│   ├── api.py                       # Drop-in dynasplash.attention() & TPU v5e roofline auto-planner
│   ├── cli.py                       # CLI: dynasplash {doctor, bench, serve, chat}
│   ├── quantization.py              # Exact dual-channel K & V smoothing + loop-commuted s_v
│   ├── router.py                    # VMEM-fused Pallas dual-envelope + GQA voting router (29x vs XLA)
│   ├── kernels/
│   │   ├── dense_asym.py            # VMEM-resident split-loop asymmetric dense attention (152+ TFLOPS)
│   │   ├── sparse_prefill.py        # DynaSplash V3 2D super-tile coalesced sparse prefill (VMEM + DMA)
│   │   ├── sparse_decode.py         # Long-context GQA-packed INT8/BF16 sparse decode + LSE output
│   │   └── sparse_backward.py       # Trainable @custom_vjp Fwd+Bwd (atomic-free KV-centric dK/dV)
│   ├── serve/
│   │   ├── kv_cache.py              # PagedDualSmoothKVCache (donated PyTree, exact LSE history+tail merge)
│   │   ├── engine.py                # DynaSplashEngine (HF Qwen2/Qwen2.5/Llama/Mistral -> JAX/TPU)
│   │   └── server.py                # OpenAI-compatible HTTP server (/v1/chat/completions + SSE)
│   └── scheduler/
│       ├── schedule_compiler.cpp    # C++20/AVX2/OpenMP parallel TPU SMEM compiler & locality reorderer
│       ├── schedule_compiler.py     # Zero-overhead ctypes FFI bindings
│       └── rust_sched/              # Rust crate: 16-bit SMEM bit-packer, C-ABI compiler & roofline planner
├── benchmarks/                      # Reproducible TPU v5e-1 & real Qwen2.5 evaluation scripts
├── tests/                           # Pytest suite: theorems, API, KV cache, serving engine, OpenAI server, Rust FFI
├── results/                         # Raw JSON benchmark dumps from real Cloud TPU v5e-1 runs
├── scripts/                         # TPU sync/runner scripts & 300-DPI figure generator
└── paper/                           # Camera-ready 2-column PDF, LaTeX source, BibTeX, Markdown & 300-DPI figures
```

---

## Testing & Reproducibility
```bash
# 1. Build & test Rust crate (3 unit tests)
cd dynasplash/scheduler/rust_sched && cargo build --release && cargo test --release && cd ../../..

# 2. Run full Python pytest suite (math theorems, Rust FFI, API, KV cache LSE merge, serving engine & HTTP server)
pytest -v

# 3. Reproduce TPU v5e-1 benchmarks via google-colab-cli
colab new --tpu v5e1 -s tpu-research
./scripts/sync_tpu.sh tpu-research
python3 scripts/run_tpu.py benchmarks/bench_ablations.py
python3 scripts/run_tpu.py benchmarks/bench_prefill_scaling_full.py
python3 scripts/run_tpu.py benchmarks/bench_decode.py
python3 scripts/run_tpu.py benchmarks/bench_training_bwd.py
python3 scripts/run_tpu.py benchmarks/bench_scheduler_cpp.py
python3 scripts/run_tpu.py benchmarks/eval_llm_accuracy.py

# 4. Regenerate all 5 publication figures & compile camera-ready PDF
python3 scripts/generate_figures.py
cd paper && pdflatex dynasplash_paper.tex && bibtex dynasplash_paper && pdflatex dynasplash_paper.tex && pdflatex dynasplash_paper.tex
```

## Citation
```bibtex
@misc{dynasplash2026,
  title={{DynaSplash}: Hardware-Aligned Dynamic Sparse and Asymmetric-Quantized Attention on Cloud {TPUs}},
  author={ArtificialZeng},
  year={2026},
  howpublished={\url{https://github.com/ArtificialZeng/AI-Infra}}
}
```
