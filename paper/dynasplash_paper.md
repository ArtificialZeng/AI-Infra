# DynaSplash: Decoupling Selection and Execution Granularity for On-TPU Dynamic Sparse Attention

*Double-Blind Submission — Evaluated on Google Cloud TPU v5e-1 (`JAX 0.11.2`, `libtpu 0.0.50`)*

---

## Abstract

Content-dependent dynamic block-sparse attention (e.g., NSA, MoBA, Quest, XAttention) enables long-context large language models (LLMs), yet mapping it onto systolic-array Cloud TPUs encounters a fundamental architectural mismatch: accurate retrieval requires fine-grained selection (128-token blocks), whereas TPU Matrix Multiply Units (MXUs) require coarse execution tiles ($\ge 512 \times 512$) to sustain high Model FLOPs Utilization (MFU). On Google Cloud TPU v5e-1, shrinking in-VMEM tiles from $512 \times 512$ to $128 \times 128$ collapses MXU throughput **10.4×** (`77.2 → 7.4 TOPS`, `3.8%` of spec), causing even Google's official `SplashAttention` to run **1.69× slower** when executing a dynamic 77%-sparse block mask (`33.70 ms`) than when executing dense causal attention (`19.91 ms`).

We present **DynaSplash**, an on-TPU dynamic sparse and asymmetric-quantized attention engine built in JAX Pallas/Mosaic. DynaSplash introduces three co-designed mechanisms:
1. **Selection–Execution Granularity Decoupling**, which preserves 128-token block routing while packing GQA query heads along the MXU row axis ($M = 512$) and coalescing $C \in \{4, 8\}$ scattered KV blocks along the column axis ($N \in \{512, 1024\}$) over 16×-compacted 1D SMEM descriptors and dual-tier 128 MiB VMEM / async-DMA staging—lifting sparse active throughput **6.0×** (`17.6 → 105.8 TFLOPS`, **60.2%** of empirical BF16 peak, matching dense `SplashAttention`'s MFU);
2. **100% On-TPU VMEM-Fused Dynamic Routing**, eliminating host-side mask compilation and cutting 64K routing latency **25.7×** over unfused XLA (`42.03 → 1.64 ms`; `5.12 ms` at 128K) via sub-block hybrid centroid+envelope scoring and post-softmax GQA voting; and
3. **TPU-Native Asymmetric Quantization & Full-Lifecycle Support**, bypassing TPU v5e's `+28%` VPU `fp32 → int8` cast penalty via `INT8×INT8 QK^T` and native mixed `BF16×INT8 PV` across prefill, paged INT8 decode, and atomic-free `@custom_vjp` backpropagation.

On Cloud TPU v5e-1 (`W=5, N=20`, `mean ± std`), DynaSplash outperforms `SplashAttention` in pure-BF16 kernel-only isolation on identical dynamic masks by **2.32×–6.62×** (`4K–16K`), scales end-to-end prefill up to **25.57×** at `128K` (`46.12 ± 0.07 ms` vs. `1,179.49 ms`, sustaining **79.3%–87.6%** sparsity efficiency), beats Google's official Pallas `paged_attention` by **8.56×** and 2026 `ragged_paged_attention` by **11.94×** in 64K decode with 2× KV compression, and accelerates 32K trainable Fwd+Bwd by **4.26×**. Across three pretrained LLMs (`Qwen2.5-1.5B`, `Qwen2.5-3B`, `Llama-3.2-3B`) at `8K–32K`, DynaSplash achieves **#1 Oracle attention-mass recall (`98.2%–99.4%`)**, outperforms MoBA, Quest, and XAttention by up to **+68.0 pp** on 100-trial RULER retrieval at identical sparsity while accelerating whole-model 32K TTFT by **1.76×–1.95×**, doubles max serving batch capacity at 32K, and closes 100% of the 75%-sparsity validation PPL gap in 20 sparse fine-tuning steps.

---

## 1. Empirical Microarchitectural Diagnosis of Cloud TPU v5e-1

All measurements were collected on a Google Cloud TPU v5e-1 (single TensorCore, 16 GB HBM, 128 MiB VMEM, 1 MiB SMEM, four $128\times 128$ MXUs, 197 TF BF16 / 394 TOPS INT8 nominal spec) running `JAX 0.11.2` and `libtpu 0.0.50`.

| Hardware Metric / Micro-Op | Measured Value | Co-Design Implication |
| :--- | :--- | :--- |
| HBM Copy (FP32 / BF16 / INT8) | **633.4 / 576.5 / 516.4 GB/s** | BF16 ridge point: 277 FLOPs/B |
| XLA $8192^3$ GEMM (`BF16→FP32`) | **175.7 TFLOPS** (89.2% spec) | Empirical BF16 compute ceiling |
| XLA $8192^3$ GEMM (`INT8→INT32`) | **347.1 TOPS** (**1.98×**) | Near-2× systolic speedup |
| XLA $8192^3$ GEMM (`INT4→INT32`) | **348.7 TOPS** (1.00× INT8) | Bandwidth-only gain over INT8 |
| Pallas VMEM $QK^\top$ ($512^2\times 128$) | **1.33 / 1.10 / 1.04 µs** (BF/I8/I4) | INT8 speeds $QK^\top$ 1.21–1.46× |
| Pallas VMEM $PV$ (`BF16×BF16` vs `BF16×I8`) | **1.22 vs 1.25 µs/tile** | Native mixed `BF16×I8` halves $V$ |
| Pallas VPU Softmax ($512\times 512$) | **0.73 / 1.41 / 1.80 µs** | `fp32→int8` regresses **+28%** |
| Google `FlashAttention` (32K, BF16) | **77.59 ms (113.4 TF, 64.5% MFU)** | Dense BF16 baseline |
| Google `SplashAttention` (32K, BF16) | **75.82 ms (116.0 TF, 66.0% MFU)** | Tuned `CausalMask` baseline |

![Empirical TPU v5e-1 Diagnosis, Pure-BF16 Kernel Isolation & On-TPU Router Fusion](figures/fig1_hw_walls_roofline.png)

Three architectural bottlenecks govern dynamic sparse attention on Cloud TPU v5e:
1. **Fine-Grained Systolic Collapse:** Shrinking tiles from $512\times 512$ to $128\times 128$ cuts FLOPs 16× yet latency by only 1.55×, collapsing throughput **10.4×** (`77.2 → 7.4 TOPS`). Even Google's `SplashAttention`, given our exact 77%-sparse 16K mask offline, regresses from `19.91 ms` (dense) to **`33.70 ms`** (`1.69×` slower).
2. **On-TPU Dynamic Routing Materialization:** Host-side `process_mask` prohibits dynamic sparsity (`11.6 s` at 16K, OOM at ≥32K), while unfused XLA on-TPU routing materializes `537 + 134 MB` of 5D score/softmax tensors at 64K (`42.03 ms`, OOM at 128K).
3. **VPU Quantization Trap & 3D SMEM Padding Bloat:** TPU v5e (and TPU v6e Trillium; native FP8 debuted only in TPU v7 Ironwood) lacks FP8 MXUs, suffers a **+28%** VPU regression on `fp32→int8` softmax casting (`1.41 → 1.80 µs`), supports native mixed `BF16×INT8→FP32` $PV$ at parity (`1.25 µs`), and incurs **8× 128-lane padding bloat** on 3D SMEM index tables (`128 KiB → 1.00 MiB`, causing immediate SMEM OOM at `S=32K`).

---

## 2. DynaSplash Architecture & Co-Design

### 2.1 Selection–Execution Granularity Decoupling & 16× SMEM Compaction
- **Row Axis ($M$) — Zero-Copy In-VMEM GQA Packing:** Packs $g_{\text{pack}} = \min(G, \lfloor 512 / B_q \rfloor)$ GQA query heads sharing each KV head into $M_{\text{tile}} = g_{\text{pack}} B_q \in \{384, 512\}$ zero-copy via `BlockSpec((None, None, g_pack, bq, D))` and in-VMEM reshape (eliminating `1.07–2.15 GB` HBM transpose traffic at `32K–64K`).
- **Column Axis ($N$) — $C$-Block KV Super-Tile Coalescing:** Dynamically gathers $C \in \{4, 8\}$ scattered active KV blocks into contiguous $[C B_k, D]$ ($512\times 128$ or $1024\times 128$) VMEM super-tiles before firing one 4-MXU-saturated `dot_general`. Unlike GPU warp-remapping systems (SparTA, PIT), coalescing runs dynamically per input sequence via VMEM slices or parallel async-DMA slots with zero recompilation.
- **Split Hot/Boundary Loop Specialization:** Strictly-past super-tiles $[0, n_{\text{hot}})$ execute branchlessly with zero causal masks or `iota`; only the 1–2 diagonal/tail super-tiles apply unified masking.
- **16× SMEM Compaction & Dual-Tier Staging:** 1D flattening eliminates 8× lane padding and 2-in-1 `uint16`-in-`int32` packing halves footprint again (`8.0 MiB → 512 KiB` at `32K, K=128`). Tier 1 (`staging="vmem"`) pins entire KV heads in TPU v5e's 128 MiB VMEM (up to 128K INT8 in 32 MiB); Tier 2 (`staging="async_dma"`) double-buffers parallel async DMAs for 1M+ contexts in `<1 MiB` VMEM.

### 2.2 VMEM-Fused Zero-Materialization Dynamic Router
Generalizing Quest's per-channel bounding box ($q\cdot c_m + |q|\cdot r_m$) to $M=4$ sub-blocks of 32 tokens with hybrid centroid+envelope scoring $\hat{s}(q, \mathcal{B}_{j,m}) = q\cdot \mu_m + \alpha |q|\cdot r_m$ ($\alpha \in [0.25, 0.50]$), endpoint-inclusive strided probes ($\{31, 63, 95, 127\}$), and NSA-style post-softmax GQA voting ($\sum_g \max_p \mathrm{softmax}_j(\hat{s}_{g,q,p,j})$), our Pallas/Mosaic router fuses all $M=4$ sub-block contractions, causal masking, hardware `exp2` softmax, and GQA reduction inside `<4 MiB` VMEM—cutting HBM traffic **84×** and accelerating 64K routing **25.7×** (`42.03 → 1.64 ms`, `5.12 ms` at 128K, `1.000000` exact match).

### 2.3 TPU-Native Asymmetric Quantization & Full-Lifecycle Stack
Using SageAttention/SageAttention2's exact shift-invariant $K$-centering and loop-commuted $V$-centering+scaling ($\sum P_t V_t = (\sum P_t ((V_t - \bar{v}) \oslash s_v)) \odot s_v + \bar{v}$), DynaSplash executes `INT8×INT8` $QK^\top$ (with fused in-VREG $Q$ quantization) + `FP32 exp2→BF16` softmax + native `BF16×INT8` $PV$. The stack spans paged dual-smoothed INT8 decode (exact LSE history+tail merge in donated JAX PyTrees), atomic-free `@custom_vjp` backward passes (on-TPU $Q{\to}KV \implies KV{\to}Q$ inversion + KV-centric $dK/dV$ with 1D SMEM compaction and KV-head chunking), a zero-PyTorch `safetensors`-streaming serving runtime, and an auxiliary C++20/AVX2 + Rust scheduler/roofline planner (`dynasplash-sched`).

---

## 3. Experimental Evaluation on Cloud TPU v5e-1

### 3.1 Six-Stage Decoupling Ablation

![Six-Stage Selection-Execution Decoupling Ablation](figures/fig2_ablation_staircase.png)

| Optimization Stage ($H_q{=}32, H_{kv}{=}8, G{=}4, D{=}128, K{=}16$) | 16K (ms) | 32K (ms) | Active TF | Active MFU | vs Splash |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Google `SplashAttn` Dense BF16 (Tuned) | 19.91 | 75.82 | 116.0 | 66.0% | 1.00× |
| Google `SplashAttn` Sparse (Same Mask, BF16) | 33.70 | — | 14.9 | 8.5% | 0.59× |
| S0: XLA HBM Gather Sparse | 30.55 | OOM | 16.9 | 9.6% | 0.65× |
| S1: Naive Pallas `128×128` | 29.58 | 60.53 | 17.6 | 10.0% | 1.25× |
| S2: + GQA Row Packing ($M{=}512$) | 13.00 | 26.34 | 40.5 | 23.1% | 2.88× |
| S3a: + KV Coalesce $C{=}4$ (DMA) | 6.76 | 13.45 | 79.4 | 45.2% | 5.64× |
| S3b: + KV Coalesce $C{=}8$ (DMA) | 6.47 | 12.75 | 83.7 | 47.6% | 5.95× |
| S4: + VMEM-Resident KV (BF16) | **5.07** | **10.09** | **105.8** | **60.2%** | **7.52×** |
| S5: + Asym INT8/BF16 (2× VMEM capacity) | 5.22 | 10.38 | 102.8 | 58.5% | 7.31× |
| S6: Full E2E (+ Fused Pallas Router) | 5.39 | 10.79 | 98.1 | 55.8% | 7.03× |

### 3.2 Fair Prefill Scaling (4K–128K) & Pure-BF16 Isolation

![Prefill Scaling 4K-128K, Sparsity Crossover & GQA Packing](figures/fig3_prefill_scaling_and_sparsity.png)

| $S$ | Sparsity (Ideal) | Splash Dense (BF16) | Splash Sparse (Same Mask) | Dyna Dense (BF16 / I8) | Fused Router (vs XLA) | Dyna E2E (BF16) | Dyna E2E (VMEM-I8 / DMA-I8) | Speedup / Sp. Eff. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4K** | 25.8% (1.35×) | 1.72 ± 0.01 | 3.09 ± 0.02 | 1.64 (1.05×) / 1.62 | 0.30 (1.17×) | 1.51 ± 0.04 | **1.49 ± 0.01** / 1.71 | 1.15× / 85.4% |
| **8K** | 56.5% (2.30×) | 5.59 ± 0.04 | 10.56 ± 0.04 | 5.28 (1.06×) / 4.84 | 0.36 (2.31×) | **2.78 ± 0.02** | 2.85 ± 0.01 / 3.37 | 2.01× / 87.3% |
| **16K** | 76.6% (4.28×) | 19.91 ± 0.06 | 33.70 ± 0.06 | 17.90 (1.11×) / 16.53 | 0.47 (6.03×) | **5.31 ± 0.02** | 5.39 ± 0.03 / 6.46 | 3.75× / 87.6% |
| **32K** | 87.9% (8.27×) | 75.82 ± 0.07 | — | 66.65 (1.14×) / 60.61 | 0.72 (15.2×) | **10.65 ± 0.04** | 10.79 ± 0.02 / 12.30 | 7.12× / 86.1% |
| **64K** | 93.9% (16.3×) | 296.46 ± 0.06 | — | — / **231.09 (1.28×)** | **1.64 (25.7×)** | — | **22.17 ± 0.03** / 25.31 | 13.37× / 82.2% |
| **128K** | 96.9% (32.3×) | 1,179.49 ± 0.06 | — | — | **5.12 (XLA OOM)** | — | **46.12 ± 0.07** / 52.72 | **25.57× / 79.3%** |

### 3.3 Fair Decode (vs. Google `paged_attention` & 2026 `RPA`), 32K Training & Sparse Fine-Tuning

![Fair Decode vs PagedAttn & RPA, 32K Training & 100-Step Sparse FT](figures/fig4_decode_training_finetune.png)

- **Decode (`B=8, S=64K`, `mean ± std`, `N=20`):** Google `paged_attention` = `3.103 ± 0.010 ms`, Google 2026 `ragged_paged_attention` = `4.317 ms` (BF16) / `4.329 ms` (INT8), **`DynaSplash-BF16` = `0.424 ms` (`7.32× PA / 10.18× RPA`)**, **`DynaSplash-INT8` = `0.363 ± 0.014 ms` (`8.56× PA / 11.90× RPA-BF16 / 11.94× RPA-INT8`, 2× KV compression)**. (At single-request `B=1, 8K`, all Pallas kernels are launch-bound at `0.235–0.272 ms`.)
- **Trainable `@custom_vjp` Fwd+Bwd (`4K–32K`):** `8K`: `17.65 ± 0.07 ms` (`1.29×` Splash / `1.49×` Flash); `16K`: `38.79 ± 0.06 ms` (`2.25× / 2.47×`); **`32K`: `79.06 ± 0.06 ms` (`4.26×` Splash `337.08 ms` / `4.57×` Flash `361.42 ms`)**, gradient CosSim `0.999995–0.999998`.
- **Real 100-Step Sparse Continual Fine-Tuning (`Qwen2.5-1.5B`, layers 20–27, `S=4096, K=8, 75% sp`):** Pre-FT held-out sparse val PPL `6.130` (Dense ref `6.046`) drops to **`6.017`** at step 20 (100% gap closed in 1.9 s!) and **`5.985`** at optimal early-stop step 40 (`95.7 ± 0.2 ms/step`, `42.8K tok/s`).

### 3.4 Multi-Model 5-Way Router Recall, Same-Regime Pareto, 28L Serving & 100-Trial RULER

![Oracle Mass Recall, 32K Speed-PPL Pareto & 28-Layer Serving OOM Boundary](figures/fig5_multimodel_pareto_serving.png)

![100-Trial Multi-Model RULER Evaluation with 95% Wilson CIs](figures/fig6_ruler_multimodel.png)

| Model / Context ($K$, Sp.) | Method | Oracle Rec. | E2E TTFT | PPL | KL | S-NIAH | MK-NIAH | VT | RULER Avg |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B` 8K (`G=6`)** | Full BF16 / MoBA / Quest / XAttn | 100 / 99.0 / 97.1 / 99.0% | 171 / 148 / 148 / 186 ms | 10.96 / 11.19 / 11.32 / 11.17 | — | 100 / 36 / 70 / 94% | 100 / 44 / 60 / 72% | 88 / 24 / 60 / 80% | 96.0 / 34.7 / 63.3 / 82.0% |
| *(K=16, 56.5% sp)* | **DynaSplash-BF16 / -I8** | **99.1% / 98.8%** | **148.0 / 148.7 ms (1.16×)** | **11.146 / 11.151** | .021/.022 | **100% / 100% (50/50)** | **84% / 80%** | **84% / 84%** | **89.3% / 88.0%** |
| **`Qwen2.5-1.5B` 16K (`G=6`)** | Full BF16 / MoBA / Quest / XAttn | 100 / 98.4 / 96.0 / 98.5% | 436 / 303 / 303 / 485 ms | 5.12 / 5.44 / 5.46 / 5.30 | — | 100 / 14 / 28 / 76% | 96 / 8 / 52 / 52% | 88 / 4 / 56 / 72% | 94.7 / 8.7 / 45.3 / 66.7% |
| *(K=16, 76.6% sp)* | **DynaSplash-BF16 / -I8** | **98.8% / 98.5%** | **303.3 / 304.8 ms (1.44×)** | 5.343 / 5.360 | .049/.051 | **84% / 84% (42/50)** | **64% / 56%** | 60% / 64% | **69.3% / 68.0%** |
| **`Qwen2.5-1.5B` 32K (`G=6`)** | Full BF16 / MoBA / Quest / XAttn | — | 1237 / 701 / 703 / 1398 ms | 8.31 / 8.43 / 8.69 / 8.41 | — | 100 / 24 / 52 / OOM | 100 / 13 / 53 / OOM | 20 / 0 / 40 / OOM | 73.3 / 12.4 / 48.4 / OOM |
| *(K=32, 76.7% sp)* | **DynaSplash-BF16 / -I8** | — | **702.7 / 702.5 ms (1.76×)** | 8.519 / 8.513 | .049/.047 | 84% / **88% (22/25)** | 53% / **60%** | **40% / 40%** | 59.1% / **62.7%** |
| **`Qwen2.5-3B` 16K (`G=8`)** | Full BF16 / MoBA / Quest / XAttn | 100 / 97.2 / 96.8 / 97.5% | 877 / 650 / 651 / 946 ms | 4.40 / 4.72 / 4.77 / 4.56 | — | 100 / 20 / 32 / 72% | 100 / 8 / 32 / 52% | 80 / 4 / 16 / 32% | 93.3 / 10.7 / 26.7 / 52.0% |
| *(K=16, 76.6% sp)* | **DynaSplash-BF16 / -I8** | **98.2% / 98.2%** | **650.8 / 649.7 ms (1.35×)** | 4.616 / 4.606 | .053/.059 | **100% / 100% (50/50)** | 52% / **60%** | 72% / **76%** | 74.7% / **78.7%** |
| **`Llama-3.2-3B` 8K (`G=3`)** | Full BF16 / MoBA / Quest / XAttn | 100 / 99.3 / 98.4 / 99.1% | 377 / 324 / 324 / 425 ms | 11.29 / 11.51 / 11.67 / 11.53 | — | 100 / 30 / 62 / 88% | 84 / 16 / 48 / 68% | 72 / 28 / 40 / 28% | 85.3 / 24.7 / 50.0 / 61.3% |
| *(K=16, 56.5% sp)* | **DynaSplash-BF16 / -I8** | **99.4% / 99.3%** | **324.1 / 336.5 ms (1.16×)** | 11.542 / 11.670 | **.019**/.021 | **100% / 98%** | 60% / 60% | **56% / 56%** | **72.0% / 71.3%** |

- **28-Layer Real Serving Load (`Qwen2.5-1.5B`):** At `B=16, 8K`, decode throughput increases from `460.7 → 594.3 tok/s` (**1.29×**); at `B=4, 32K`, TTFT improves **1.72×** and TPOT **1.34×**; at **`B=8, 32K` (262K concurrent KV tokens)**, Dense BF16 **OOMs (>16 GB)** while DynaSplash-INT8 serves **`187.2 tok/s`** (`3,683 MB` KV, `1.95×` compression)—**2× max servable batch capacity**.
- **Analytical TPU v6e Trillium Generalization:** TPU v6e doubles MXU geometry to $256\times 256$ (`918 TF BF16`, `1,836 TOPS INT8`, `32 GB HBM @ 1.64 TB/s`) and still lacks native FP8 MXUs (introduced on TPU v7 Ironwood). Our parameterized roofline planner (`dynasplash-sched`) predicts optimal super-tile $(M_{\text{tile}}{=}1024, N_{\text{tile}}{=}2048)$ via $g_{\text{pack}}{=}8, C{=}16$.
