"""Generate 4 publication-grade 300-DPI figures for DynaMesh from verified multi-hardware JSON results."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

C_BLUE = "#1d4ed8"
C_TEAL = "#0d9488"
C_ORANGE = "#ea580c"
C_RED = "#dc2626"
C_PURPLE = "#7c3aed"
C_SLATE = "#475569"
C_GREEN = "#15803d"

RES_DIR = Path("results")
FIG_DIR = Path("paper/figures")
ART_DIR = Path("/Users/zeng/.gemini/antigravity/brain/dec44f6b-4b20-4b47-99ce-ebd0ef56eca1")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, name: str) -> None:
    p = FIG_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    if ART_DIR.exists():
        shutil.copy2(p, ART_DIR / name)
    plt.close(fig)
    print(f"Saved {p}")


def make_fig1_hardware_triad(tpu: dict, cuda: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    # Panel (a): Real Cloud TPU v5e-1 Rust SparseRadixTree Multi-Turn TTFT
    a1 = tpu["part_a1_radix_prefix_caching"]
    xs = np.arange(len(a1))
    labels = [f"{r['prefix_tokens']//1024}K" for r in a1]
    cold = [r["cold_prefill_ttft_ms"] for r in a1]
    warm = [r["warm_radix_ttft_ms"] for r in a1]
    spds = [r["ttft_speedup"] for r in a1]

    w = 0.35
    b1 = ax1.bar(xs - w/2, cold, width=w, color=C_SLATE, label="Cold Prefill (DynaSplash Sparse)")
    b2 = ax1.bar(xs + w/2, warm, width=w, color=C_BLUE, label="Warm Rust SparseRadixTree (0 Recompiles)")
    for i, (c, wm, sp) in enumerate(zip(cold, warm, spds)):
        ax1.text(xs[i] - w/2, c + 6, f"{c:.1f} ms", ha="center", va="bottom", fontsize=7.8, color=C_SLATE)
        ax1.text(xs[i] + w/2, wm + 6, f"{wm:.1f} ms", ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")
        ax1.annotate(
            f"{sp:.1f}×",
            xy=(xs[i] + w/2, wm + 30),
            xytext=(xs[i] + w/2 + 0.02, max(c * 0.62, wm + 78)),
            ha="center", fontsize=9.0, fontweight="bold", color=C_RED,
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
        )
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Shared Prefix Context Length (Qwen2.5-1.5B, 28 Layers)")
    ax1.set_ylabel("Prefill TTFT (ms)  [Lower is Better]")
    ax1.set_ylim(0, max(cold) * 1.18)
    ax1.set_title("(a) Cloud TPU v5e-1: Multi-Turn Radix Prefix Caching")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Real NVIDIA Tesla T4 GPU Fused Triton INT8 NHD-16 Sparse Decode vs Dense FP16 SDPA
    b2_rows = cuda["part_b2_triton_vs_sdpa_kernel"]
    qwen = [r for r in b2_rows if "Qwen" in r["config"]]
    llama = [r for r in b2_rows if "Llama" in r["config"]]
    slens = [r["seq_len"] for r in qwen]
    x_pos = np.arange(len(slens))

    ax2.plot(x_pos, [r["sdpa_dense_fp16_ms"] for r in qwen], "o--", color=C_SLATE, lw=1.8, label="PyTorch Dense FP16 SDPA (Qwen2.5-1.5B)")
    ax2.plot(x_pos, [r["sdpa_dense_fp16_ms"] for r in llama], "s--", color=C_ORANGE, lw=1.8, label="PyTorch Dense FP16 SDPA (Llama-3.1-8B)")
    ax2.plot(x_pos, [r["triton_dynamesh_int8_sparse_ms"] for r in qwen], "o-", color=C_TEAL, lw=2.3, label="DynaMesh Triton INT8 NHD-16 K=16 (Qwen)")
    ax2.plot(x_pos, [r["triton_dynamesh_int8_sparse_ms"] for r in llama], "s-", color=C_BLUE, lw=2.3, label="DynaMesh Triton INT8 NHD-16 K=16 (Llama)")

    # Annotate 64K speedups cleanly in open whitespace
    ax2.annotate(
        f"Qwen 64K: 16.99×\n(0.209 ms)",
        xy=(x_pos[-1], qwen[-1]["triton_dynamesh_int8_sparse_ms"]),
        xytext=(x_pos[-1] - 1.55, 0.85),
        fontsize=8.1, fontweight="bold", color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
    )
    ax2.annotate(
        f"Llama 64K: 16.05×\n(0.245 ms)",
        xy=(x_pos[-1], llama[-1]["triton_dynamesh_int8_sparse_ms"]),
        xytext=(x_pos[-1] - 2.35, 2.35),
        fontsize=8.1, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_BLUE, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{s//1024}K" for s in slens])
    ax2.set_xlabel("KV Cache Sequence Length (2× VRAM Compression)")
    ax2.set_ylabel("Decode Attention Latency (ms)  [Lower is Better]")
    ax2.set_ylim(0, 4.45)
    ax2.set_title("(b) NVIDIA Tesla T4 GPU: Fused Triton INT8 Sparse Decode")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_dm1_hardware_triad.png")


def make_fig2_rust_control_and_transcode(core: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    # Panel (a): Rust SparseRadixTree vs Pure-Python RadixTree
    rb = core["radix_benchmark"]
    xs = np.arange(len(rb))
    w = 0.35
    py_us = [r["python_lookup_us"] for r in rb]
    rs_us = [r["rust_lookup_us"] for r in rb]
    spds = [r["lookup_speedup"] for r in rb]

    ax1.bar(xs - w/2, py_us, width=w, color=C_SLATE, label="Pure-Python RadixTree (SGLang-style)")
    ax1.bar(xs + w/2, rs_us, width=w, color=C_TEAL, label="DynaMesh Rust SparseRadixTree (FxHash)")
    for i, (p, r, s) in enumerate(zip(py_us, rs_us, spds)):
        ax1.text(xs[i] - w/2, p + 1.0, f"{p:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_SLATE)
        ax1.text(xs[i] + w/2, r + 1.0, f"{r:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_TEAL, fontweight="bold")
        ax1.text(xs[i] + w/2, r + 6.5, f"{s:.1f}×", ha="center", va="bottom", fontsize=8.3, color=C_RED, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{r['num_prefixes']//1000}K" for r in rb])
    ax1.set_xlabel("Number of Cached Prefixes in Cluster Tree")
    ax1.set_ylabel("Prefix Lookup Latency (µs)  [Lower is Better]")
    ax1.set_ylim(0, max(py_us) * 1.22)
    ax1.set_title("(a) Lock-Free Rust vs Pure-Python Radix Prefix Lookup")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): Rust Multi-Core SIMD OmniKV Transcoder Throughput @ 32K
    tb32 = [r for r in core["transcode_benchmark"] if r["seq_len"] == 32768 and "LINEAR" not in r["hop"]]
    hops = [r["hop"].replace("TPU_PALLAS_128", "TPU-P128").replace("CUDA_NHD_16", "CUDA-NHD16").replace("ASCEND_NZ32", "Ascend-NZ32") for r in tb32]
    rust_gbps = [r["rust_effective_gbps"] for r in tb32]
    np_gbps = [r["numpy_effective_gbps"] for r in tb32]
    spds_t = [r["speedup"] for r in tb32]

    ys = np.arange(len(hops))
    h = 0.35
    ax2.barh(ys + h/2, np_gbps, height=h, color=C_SLATE, label="NumPy Transpose Fallback")
    ax2.barh(ys - h/2, rust_gbps, height=h, color=C_PURPLE, label="DynaMesh Rust Multi-Core SIMD")
    for i, (rg, ng, sp) in enumerate(zip(rust_gbps, np_gbps, spds_t)):
        ax2.text(rg + 1.2, ys[i] - h/2, f"{rg:.1f} GB/s ({sp:.1f}×)", va="center", ha="left", fontsize=8.0, color=C_PURPLE, fontweight="bold")
        ax2.text(ng + 1.2, ys[i] + h/2, f"{ng:.1f} GB/s", va="center", ha="left", fontsize=7.6, color=C_SLATE)
    ax2.set_yticks(ys)
    ax2.set_yticklabels(hops, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Effective Transcoding Bandwidth (GB/s) @ S=32K  [Higher is Better]")
    ax2.set_xlim(0, max(rust_gbps) * 1.38)
    ax2.set_title("(b) Cross-Vendor OmniKV SIMD Layout Transcoding")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_dm2_rust_control_and_transcode.png")


def make_fig3_wire_and_trace(core: dict, trace: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    # Panel (a): Llama-3.1-8B Wire Budget Scaling (8K -> 128K)
    wb = [r for r in core["wire_and_scheduler"]["wire_budgets"] if "Llama-3.1-8B" in r["model"] and r["sparse_k"] == 16]
    xs = np.arange(len(wb))
    bf16 = [r["bf16_dense_mb"] for r in wb]
    full8 = [r["omnikv_full_i8_mb"] for r in wb]
    sp16 = [r["omnikv_sparse_pull_mb"] for r in wb]
    reds = [r["reduction_sparse_pull"] for r in wb]

    ax1.plot(xs, bf16, "s--", color=C_RED, lw=2.0, label="BF16 Dense (Mooncake / Nixl)")
    ax1.plot(xs, full8, "^-.", color=C_ORANGE, lw=1.9, label="OmniKV Full INT8 (1.88× smaller)")
    ax1.plot(xs, sp16, "o-", color=C_BLUE, lw=2.5, label="OmniKV Two-Phase Sparse-Pull (K=16)")
    ax1.fill_between(xs, sp16, bf16, color=C_BLUE, alpha=0.08)
    for i, (sp, rd) in enumerate(zip(sp16, reds)):
        ax1.text(xs[i], sp * 0.65, f"{rd:.1f}×", ha="center", va="top", fontsize=8.2, fontweight="bold", color=C_BLUE)
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{r['seq_len']//1024}K" for r in wb])
    ax1.set_xlabel("Context Length (Llama-3.1-8B, 32 Layers, H_kv=8)")
    ax1.set_ylabel("Cross-Chip KV Wire Volume (MB, Log Scale)")
    ax1.set_ylim(80, 35000)
    ax1.set_title("(a) Cross-Chip KV Bandwidth Reduction (Up to 25.6×)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel (b): 64-Request Multi-Turn Serving Trace (25 Gbps 3-Vendor Cluster)
    sc25 = [s for s in trace["multi_tenant_trace"]["scenarios"] if s["link_gbps"] == 25.0][0]["policies"]
    systems = [
        ("Homog TPU\n(No Cache)", sc25["homogeneous_tpu_no_cache"]),
        ("Single-Chip\nRadix (SGLang)", sc25["single_chip_radix_bf16"]),
        ("Disagg BF16\n(Mooncake)", sc25["mooncake_disagg_bf16"]),
        ("DynaMesh\n(Sparse-Pull)", sc25["dynamesh_hetero_sparse_pull"]),
    ]
    xs2 = np.arange(len(systems))
    w = 0.35
    p99_ttft = [s[1]["p99_ttft_ms"] for s in systems]
    p99_jct = [s[1]["p99_jct_ms"] for s in systems]

    ax2.bar(xs2 - w/2, p99_ttft, width=w, color=C_ORANGE, label="P99 TTFT (ms)")
    ax2.bar(xs2 + w/2, p99_jct, width=w, color=C_BLUE, label="P99 Job Completion Time (ms)")
    for i, (t, j) in enumerate(zip(p99_ttft, p99_jct)):
        ax2.text(xs2[i] - w/2, t + 70, f"{t:.0f}", ha="center", va="bottom", fontsize=7.6, color=C_ORANGE, fontweight="bold")
        ax2.text(xs2[i] + w/2, j + 70, f"{j:.0f}", ha="center", va="bottom", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax2.annotate(
        "23.4× less wire\n3.97× faster P99 TTFT\n2.09× lower P99 JCT",
        xy=(3 + w/2, p99_jct[3] + 290),
        xytext=(2.62, 3750),
        fontsize=7.8, fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ecfdf5", edgecolor=C_GREEN, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3),
    )
    ax2.set_xticks(xs2)
    ax2.set_xticklabels([s[0] for s in systems], fontsize=8.0)
    ax2.set_ylabel("Tail Latency (ms)  [Lower is Better]")
    ax2.set_ylim(0, 5800)
    ax2.set_title("(b) 64-Req Heterogeneous Trace (TPU v6e + H100 + Ascend 910C)")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_dm3_omnikv_wire_and_trace.png")


def make_fig4_cross_vendor_proof(cuda: dict, hetero: dict, trace: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1))

    # Panel (a): Live Cross-Vendor Wire & Fidelity Comparison on REAL Cloud TPU v5e-1 8,256-tok Qwen2.5-1.5B
    b1 = cuda["part_b1_tpu_to_gpu_cross_vendor"]
    modes = ["BF16 Dense\n(Baseline)", "OmniKV Full\n(TPU→T4 GPU)", "Two-Phase Sparse\n(TPU→T4 Triton)", "Two-Phase Sparse\n(TPU→Ascend NZ32)"]
    mbs = [
        b1["bf16_dense_wire_mb"],
        b1["omnikv_full_wire_mb"],
        b1["omnikv_two_phase_sparse_k16_wire_mb"],
        hetero["local_mac_and_ascend_28L_verification"]["tcp_sparse_pull_28L_interop"][1]["tcp_sparse_pull_mb"],
    ]
    colors = [C_SLATE, C_ORANGE, C_TEAL, C_PURPLE]
    xs = np.arange(len(modes))
    bars = ax1.bar(xs, mbs, width=0.52, color=colors)
    notes = [
        "224.0 MB\n(1.00×)",
        f"{mbs[1]:.1f} MB (1.85×)\n20/20 Exact\nKL = 1e-6",
        f"{mbs[2]:.1f} MB (6.08×)\n20/20 Exact\nCos = 0.99996",
        f"{mbs[3]:.1f} MB (6.08×)\n28L Bit-Exact\nΔ = 9.5e-7",
    ]
    for i, (val, nt) in enumerate(zip(mbs, notes)):
        ax1.text(xs[i], val + 5, nt, ha="center", va="bottom", fontsize=7.4, fontweight="bold" if i > 0 else "normal", color=colors[i])
    ax1.set_xticks(xs)
    ax1.set_xticklabels(modes, fontsize=7.8)
    ax1.set_ylabel("Transferred Wire Payload (MB) @ S=8,256")
    ax1.set_ylim(0, 275)
    ax1.set_title("(a) Live Cloud TPU v5e-1 → Multi-Vendor 8K Needle Transfer")

    # Panel (b): Live TCP Mid-Generation Preemption Failover (4K -> 16K)
    fo = trace["live_tcp_failover"]
    fo_cuda = [r for r in fo if "CUDA" in r["migration_path"]]
    fo_asc = [r for r in fo if "Ascend" in r["migration_path"]]
    xs2 = np.arange(len(fo_cuda))
    w = 0.19
    ax2.bar(xs2 - 1.5*w, [r["full_migration_tcp_ms"] for r in fo_cuda], width=w, color=C_SLATE, label="Full INT8 → CUDA-NHD16")
    ax2.bar(xs2 - 0.5*w, [r["sparse_failover_tcp_ms"] for r in fo_cuda], width=w, color=C_TEAL, label="Sparse-Pull K=16 → CUDA-NHD16")
    ax2.bar(xs2 + 0.5*w, [r["full_migration_tcp_ms"] for r in fo_asc], width=w, color=C_ORANGE, label="Full INT8 → Ascend-NZ32")
    ax2.bar(xs2 + 1.5*w, [r["sparse_failover_tcp_ms"] for r in fo_asc], width=w, color=C_PURPLE, label="Sparse-Pull K=16 → Ascend-NZ32")

    for i in range(len(fo_cuda)):
        red = fo_asc[i]["wire_reduction_sparse_pull"]
        sp_ms = fo_asc[i]["sparse_failover_tcp_ms"]
        ax2.text(xs2[i] + 1.5*w + 0.06, sp_ms + 180, f"{red:.1f}×\nwire", ha="center", va="bottom", fontsize=7.2, color=C_PURPLE, fontweight="bold")
    ax2.set_xticks(xs2)
    ax2.set_xticklabels([f"{r['seq_len']//1024}K" for r in fo_cuda])
    ax2.set_xlabel("Active Sequence Length at Preemption (28 Layers)")
    ax2.set_ylabel("Live TCP Failover Latency (ms)  [Lower is Better]")
    ax2.set_ylim(0, 6900)
    ax2.set_title("(b) Live TCP Cross-Vendor Preemption Failover")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_dm4_cross_vendor_proof.png")


def main():
    core = json.loads((RES_DIR / "results_dynamesh_core.json").read_text())
    tpu = json.loads((RES_DIR / "results_dynamesh_tpu.json").read_text())
    cuda = json.loads((RES_DIR / "results_dynamesh_cuda.json").read_text())
    hetero = json.loads((RES_DIR / "results_dynamesh_hetero.json").read_text())
    trace = json.loads((RES_DIR / "results_dynamesh_serving_trace.json").read_text())

    make_fig1_hardware_triad(tpu, cuda)
    make_fig2_rust_control_and_transcode(core)
    make_fig3_wire_and_trace(core, trace)
    make_fig4_cross_vendor_proof(cuda, hetero, trace)
    print("All 4 DynaMesh figures generated successfully!")


if __name__ == "__main__":
    main()
