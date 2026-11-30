# DynaMesh Architecture: Universal Heterogeneous AI Serving Fabric

**DynaMesh** is the distributed heterogeneous serving layer built atop **DynaSplash**. It breaks vendor lock-in across **Google Cloud TPUs**, **NVIDIA CUDA/Triton GPUs**, **Huawei Ascend 910B/910C NPUs**, and **Apple Silicon / CPU** hosts by unifying prefix caching, KV wire compression, hardware memory layout transcoding, and roofline-optimal Prefill/Decode (P/D) scheduling inside one zero-dependency Rust control plane.

---

## 1. End-to-End Heterogeneous Architecture

```mermaid
flowchart LR
    Client["OpenAI Client / Agent"] --> GW["DynaMesh HTTP Gateway\n(/v1/chat/completions SSE, /metrics, /v1/mesh/*)"]
    GW --> CP["Lock-Free Rust Control Plane (dynamesh/core_rs)"]

    subgraph CP_BOX ["Rust dynamesh-core (C-ABI Zero-Copy FFI)"]
        RT["SparseRadixTree\n(FxHash, 6.3-8.2 us)\nresidency_mask + landmark_mask"]
        RS["HeteroRooflineScheduler\n(11.2 us / 8 workers)\nPrefill/Decode/Wire Optimizer"]
        TC["Multi-Core SIMD Transcoder\n(64.5 GB/s TPU->CUDA\n31.8 GB/s Ascend-NZ32)"]
    end

    CP --> W0["W0: Cloud TPU v5e/v6e\nTPU_PALLAS_128\nJAX Pallas + Zero-Recompile Radix"]
    CP --> W1["W1: NVIDIA CUDA GPU\nCUDA_NHD_16\nFused Triton 3.8 INT8 Decode"]
    CP --> W2["W2: Huawei Ascend 910B/910C\nASCEND_FRACTAL_NZ_32\n5D Cube + AscendC AICore"]
    CP --> W3["W3: Apple Silicon / CPU\nLINEAR_BHSD\nZero-Copy O(1) View"]

    W0 -- "Phase 1: 6.25% Landmarks\nPhase 2: Top-K INT8 Pages (6-25x less wire!)\nOMNK Binary Frame + Rust IEEE CRC32" --> W1
    W0 -. "Live Preemption Failover\n(Two-Phase Sparse-Pull)" .-> W2
```

---

## 2. Five Hardware KV Memory Layouts Unified Bit-Exactly

| `KvLayout` ID | Name | Physical INT8 Tensor Shape | Target Matrix Engine | Measured Rust SIMD Bandwidth (`S=32K`) |
| :---: | :--- | :--- | :--- | :---: |
| `0` | `TPU_PALLAS_128` | `[H_kv, P, 128, D]` | TPU v5e (`128x128`) / v6e (`256x256`) MXU | Source / `31.8 GB/s` from Ascend-NZ32 |
| `1` | `CUDA_NHD_16` | `[P * 8, 16, H_kv, D]` | NVIDIA vLLM / SGLang / FlashInfer / Triton | **`64.5 GB/s`** from TPU-P128 (`2.86×` vs NumPy) |
| `2` | `ASCEND_FRACTAL_NZ_16` | `[P, H_kv, D/16, 128, 16]` | Huawei Ascend FP16/BF16 Cube (`C0=16`) | Bit-exact 5D fractal tile |
| `3` | `ASCEND_FRACTAL_NZ_32` | `[P, H_kv, D/32, 128, 32]` | Huawei Ascend INT8 Cube (`C0=32`) | **`31.3 GB/s`** from TPU (`5.87×`), **`30.9 GB/s`** from CUDA (`6.11×`) |
| `4` | `LINEAR_BHSD` | `[H_kv, P * 128, D]` | Apple Silicon NEON / x86 AVX2 | **Zero-copy `O(1)` view (`0.002 ms`)** from TPU-P128 |

All **25 directed pairs** (`A -> B -> A`) and the full 5-hop ring (`TPU -> CUDA -> Ascend-NZ16 -> Ascend-NZ32 -> Metal -> TPU`) are unit-tested bit-for-bit in both Rust (`cargo test --release`) and Python (`pytest -v`).

---

## 3. `OMNK` Binary Wire Protocol & Two-Phase Sparse-Pull

Every cross-chip transfer is framed with a **56-byte little-endian header** (`HEADER_FMT = "<4sHHIIIIIIIIIIII"`):
- `magic` (`b"OMNK"`), `version` (`1`), `flags` (`1=FULL_KV`, `2=LANDMARK_ONLY`, `3=SPARSE_PAGES`)
- `request_id`, `seq_len`, `num_layers`, `h_kv`, `num_pages` (or `k_pages`), `page_tokens` (`128`), `head_dim` (`128`), `sub_k` (`4`), `layout` (`KvLayout`), `tail_len` (`uint32`), `next_token_id` (`uint32` — full support for 151K+ vocabularies), and `crc32` (table-driven Rust IEEE CRC32).

### Why Two-Phase Sparse-Pull Breaks the Cross-Chip KV Wall
1. **Universal Dual-Smoothed INT8:** Works natively on every accelerator (no FP8 vendor lock-in!), cutting full KV volume by **1.88×–2.0×** with shift-invariant K centering and loop-commuted FP32 V epilogue (`(P @ V_i8) * sv + v_mean`).
2. **Phase 1 (`LANDMARK_ONLY`, ~6.25%):** Prefill chip pushes only `M=4` sub-block `(centroid, half-range)` landmarks, scales, channel means, and active tail (`<128` tokens).
3. **Phase 2 (`SPARSE_PAGES`):** Decode chip runs hybrid centroid+envelope + post-softmax GQA routing locally and pulls **only** the Top-`K` active pages transcoded directly into its native `KvLayout`!
   - **Llama-3.1-8B (`32L, H_kv=8, K=16`) Wire Reduction vs BF16 Mooncake/NIXL:**
     - `8K`: `1,024 MB -> 161 MB` (**6.4×**)
     - `32K`: `4,096 MB -> 257 MB` (**16.0×**)
     - `128K`: `16,384 MB -> 641 MB` (**25.6×**)

---

## 4. Module Directory Map

| Path | Responsibility |
| :--- | :--- |
| `dynamesh/core_rs/` | Zero-dependency Rust crate (`SparseRadixTree`, multi-core SIMD `transcode_kv_i8`, table-driven `crc32_ieee`, `HeteroRooflineScheduler`, C-ABI) |
| `dynamesh/core_ffi.py` | Zero-allocation `ctypes` FFI bridge with exact NumPy fallback |
| `dynamesh/omnikv_wire.py` | `OmniKVPacket`, `OmniKVLandmarksPacket`, `OmniKVSparsePagesPacket`, `OMNK` framing & CRC32 |
| `dynamesh/backends/tpu_dynasplash.py` | **SGLang-for-TPU**: `DynaMeshTPUBackend` + zero-recompile bucketed `DynaMeshTPUPrefixEngine` |
| `dynamesh/backends/cuda_triton.py` | **NVIDIA CUDA/Triton**: `@triton.jit` Dual-Smoothed INT8 `CUDA_NHD_16` sparse decode kernel + `TorchCUDACausalLMRunner` |
| `dynamesh/backends/ascend_npu.py` | **Huawei Ascend 910B/910C**: 5D `Fractal-NZ32` direct contraction backend + `torch_npu` dispatch |
| `dynamesh/backends/ascendc_dynasplash_nz.cpp` | Authentic **AscendC** DaVinci AICore Cube+Vector sparse decode kernel source |
| `dynamesh/backends/metal_cpu.py` | **Apple Silicon / CPU**: zero-copy `LINEAR_BHSD` backend |
| `dynamesh/mesh/transport.py` | Threaded TCP `OmniKVStoreServer` & `OmniKVStoreClient` (Two-Phase Sparse-Pull + Full-INT8) |
| `dynamesh/mesh/cluster.py` | `DynaMeshCluster` orchestrating heterogeneous P/D handoff & live mid-generation preemption migration |
| `dynamesh/serve/gateway.py` | OpenAI-compatible HTTP gateway (`/v1/chat/completions` with `stream: true` SSE, `/metrics` Prometheus, `/v1/mesh/*`) |
| `dynamesh/cli.py` | `dynamesh doctor \| plan \| demo-hetero \| serve` CLI |

---

## 5. CLI & API Quickstart

```bash
# 1. Build the Rust control plane & install
(cd dynamesh/core_rs && cargo build --release)
pip install -e ".[dev]"

# 2. Check local hardware & Rust core status
dynamesh doctor

# 3. Compute optimal heterogeneous P/D plan & wire savings (<15 us)
dynamesh plan --prompt-tokens 32768 --decode-tokens 512 --chips tpu_v6e,cuda_h100,ascend_910c

# 4. Run live 4-vendor TCP Two-Phase Sparse-Pull interoperability demo
dynamesh demo-hetero --pages 64 --sparse-k 8

# 5. Launch OpenAI-compatible Gateway (SSE + Prometheus /metrics)
dynamesh serve --host 127.0.0.1 --port 8080 --chips tpu_v5e,cuda_h100,ascend_910c,apple_metal
```
