"""Generate publication-grade 300-DPI figures for the DynaSplash paper from raw TPU v5e-1 JSON dumps."""
from __future__ import annotations

import json
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(ROOT, "paper", "figures")
ARTIFACT_DIR = os.environ.get("DYNASPLASH_ARTIFACT_DIR")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic styling (OSDI/MLSys/NeurIPS aesthetic)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_RED = "#d62728"
C_GREEN = "#2ca02c"
C_PURPLE = "#7f3c8d"
C_TEAL = "#17becf"
C_GRAY = "#6c757d"
C_DARK = "#222222"


def load_json(name: str):
    path = os.path.join(RES_DIR, name)
    with open(path) as f:
        return json.load(f)


def save_fig(fig, filename: str):
    out_repo = os.path.join(FIG_DIR, filename)
    fig.savefig(out_repo, dpi=300, bbox_inches="tight")
    if ARTIFACT_DIR and os.path.isdir(ARTIFACT_DIR):
        shutil.copy2(out_repo, os.path.join(ARTIFACT_DIR, filename))
    plt.close(fig)
    print(f"Saved {out_repo}")


def fig1_hw_walls():
    """Figure 1: Three TPU v5e-1 Microarchitectural Walls (Empirical Roofline, Systolic Collapse, Mask Compilation)."""
    sched = load_json("results_scheduler_cpp.json")
    sc = load_json("results_prefill_scaling.json")
    sc64 = sc[-1]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.3))

    # Panel A: Empirical TPU v5e-1 MXU Precision & VPU Trap
    ax = axes[0]
    labels = ["XLA\nBF16", "XLA\nINT8", "XLA\nINT4", "Google\nSplash", "Dyna\nDense-I8", "Dyna-V3\n64K Eq."]
    vals = [
        175.7, 347.1, 348.7,
        sc64["splash_tflops"], sc64["dense_v2_i8_tflops"], sc64["dyna_vmem_i8_equiv_tflops"],
    ]
    colors = [C_GRAY, C_BLUE, C_TEAL, C_ORANGE, C_GREEN, C_RED]
    bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor=C_DARK, linewidth=0.7, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(50, max(3500, sc64["dyna_vmem_i8_equiv_tflops"] * 2.2))
    ax.axhline(197, color=C_GRAY, linestyle=":", linewidth=1.2, label="BF16 Spec (197 TF)")
    ax.axhline(394, color=C_BLUE, linestyle=":", linewidth=1.2, label="INT8 Spec (394 TOPS)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Throughput (TFLOPS / TOPS, log)")
    ax.set_title("(a) TPU v5e-1 Empirical Compute Roofline")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.0f}" if v >= 200 else f"{v:.1f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)

    # Panel B: Wall 2 — Fine-Grained Systolic Collapse (128x128 -> 512x512, D=128)
    ax = axes[1]
    tiles = ["128x128", "128x256", "256x256", "512x256", "256x512", "512x512"]
    bf16_tops = [7.4, 14.9, 28.1, 47.7, 50.1, 77.2]
    int8_tops = [7.1, 18.2, 34.0, 60.5, 72.8, 103.0]
    x = np.arange(len(tiles))
    w = 0.36
    ax.bar(x - w / 2, bf16_tops, width=w, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.7, label="BF16 MXU")
    ax.bar(x + w / 2, int8_tops, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7, label="INT8 MXU")
    ax.set_xticks(x)
    ax.set_xticklabels(tiles, fontsize=8.5, rotation=18)
    ax.set_ylabel("In-VMEM Tile Throughput (TOPS)")
    ax.set_title("(b) Wall 2: Fine-Grained Systolic Collapse")
    ax.annotate("10.4x MFU Collapse!\n(3.8% peak)", xy=(0, 8), xytext=(0.45, 58),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
                fontsize=8.8, fontweight="bold", color=C_RED)
    ax.annotate("INT8 +45% faster\non 256x512", xy=(4 + w / 2, 73), xytext=(2.5, 92),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
                fontsize=8.3, fontweight="bold", color=C_BLUE)
    ax.set_ylim(0, 118)
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel C: Wall 1 — Static CPU Mask Compilation vs C++20/AVX2 & On-TPU Router
    ax = axes[2]
    seq_s = [r["S"] for r in sched]
    x = np.arange(len(seq_s))
    google_ms = [r["google_process_mask_ms"] if r["google_process_mask_ms"] is not None else np.nan for r in sched]
    numpy_ms = [r["numpy_block_ms"] for r in sched]
    cpp_ms = [r["cpp_compact_ms"] for r in sched]
    # On-TPU VMEM-fused Pallas router latency loaded directly from results_prefill_scaling.json (4K..64K)
    router_ms = [r["router_ms"] for r in sc]

    ax.plot(x[:3], google_ms[:3], "o-", color=C_RED, lw=2.2, ms=7, label="Google Splash process_mask (CPU)")
    ax.plot(x, numpy_ms, "s--", color=C_ORANGE, lw=1.8, ms=6, label="NumPy Block Compiler (CPU)")
    ax.plot(x, router_ms, "^-", color=C_PURPLE, lw=2.0, ms=7, label="DynaSplash Fused Pallas Router (0 Sync)")
    ax.plot(x, cpp_ms, "D-", color=C_GREEN, lw=2.2, ms=6.5, label="DynaSplash C++20/AVX2 (CPU)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s//1024}K" for s in seq_s])
    ax.set_xlabel("Sequence Length (S)")
    ax.set_ylabel("Schedule Latency (ms, log scale)")
    ax.set_title("(c) Wall 1: Mask Schedule Compilation Wall")
    ax.annotate("11,605 ms\n(546,106x slower!)", xy=(2, 11605), xytext=(2.15, 2200),
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.4),
                fontsize=8.3, fontweight="bold", color=C_RED)
    ax.annotate("0.021 ms\n(C++20/AVX2)", xy=(2, 0.021), xytext=(0.45, 0.045),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2),
                fontsize=8.2, fontweight="bold", color=C_GREEN)
    ax.set_ylim(0.005, 50000)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig1_hw_walls_roofline.png")


def fig2_ablation_staircase():
    """Figure 2: Systematic 6-Stage Ablation Staircase at S=16K and S=32K."""
    abl = load_json("results_ablations.json")["ablation"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.7))

    short_names = [
        "S0: XLA\nGather", "S1: Naive\n128x128", "S2: +GQA\nPack",
        "S3a: +KV\nCoal C=4", "S3b: +KV\nCoal C=8", "S4: +VMEM\nResident",
        "S5: +Asym\nINT8/BF16", "S6: Full\nE2E (+Rtr)",
    ]
    bar_colors = [C_GRAY, C_RED, C_ORANGE, "#f0ad4e", C_TEAL, C_BLUE, C_GREEN, C_PURPLE]

    for ax, S_target, splash_ms in [(axes[0], 16384, 19.96), (axes[1], 32768, 75.87)]:
        rows = [r for r in abl if r["S"] == S_target]
        ms_vals = [r["ms"] if r["ms"] is not None else 0.0 for r in rows]
        tf_vals = [r.get("active_tflops", 0.0) if r["ms"] is not None else np.nan for r in rows]
        x = np.arange(len(rows))
        bars = ax.bar(x, ms_vals, color=bar_colors[:len(rows)], edgecolor=C_DARK, linewidth=0.7, width=0.62, zorder=3)
        ax.axhline(splash_ms, color=C_RED, linestyle="--", linewidth=1.6, label=f"Google Splash Dense ({splash_ms:.1f} ms)", zorder=4)

        for idx, (b, r) in enumerate(zip(bars, rows)):
            if r["ms"] is None:
                ax.text(b.get_x() + b.get_width() / 2, splash_ms * 0.45, "OOM\n(>16GB)",
                        ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_RED,
                        bbox=dict(boxstyle="round,pad=0.25", fc="#ffe5e5", ec=C_RED))
            else:
                y_off = splash_ms * (0.075 if idx == 2 else 0.025)
                ax.text(b.get_x() + b.get_width() / 2, r["ms"] + y_off,
                        f"{r['ms']:.1f}ms\n({r['speedup_vs_splash']:.2f}x)",
                        ha="center", va="bottom", fontsize=7.7, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78), zorder=6)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(x, tf_vals, "o-", color=C_DARK, lw=2.0, ms=6, label="Active Compute TFLOPS", zorder=5)
        ax2.set_ylabel("Active Tile Throughput (TFLOPS)", color=C_DARK)
        ax2.set_ylim(0, 130)

        ax.set_xticks(x)
        ax.set_xticklabels(short_names[:len(rows)], fontsize=8.3)
        ax.set_ylabel("Latency (ms, lower is better)")
        ax.set_ylim(0, max(max(ms_vals), splash_ms) * 1.24)
        ax.set_title(f"6-Stage Ablation at S={S_target//1024}K (K=16, H_q=32, H_kv=8)")

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, "fig2_ablation_staircase.png")


def fig3_prefill_scaling_and_sparsity():
    """Figure 3: Sequence Length Scaling (4K-64K) + Sparsity Sweep (32K) + GQA Packing Gain."""
    sc = load_json("results_prefill_scaling.json")
    abl_data = load_json("results_ablations.json")
    sp_sweep = abl_data["sparsity_sweep"]
    gqa_sweep = abl_data["gqa_sweep"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4))

    # Panel A: Sequence Length Scaling (4K .. 64K)
    ax = axes[0]
    S_vals = [r["S"] for r in sc]
    x = np.arange(len(S_vals))
    ax.plot(x, [r["flash_ms"] for r in sc], "s--", color=C_GRAY, lw=1.8, ms=6, label="Google FlashAttn (512)")
    ax.plot(x, [r["splash_ms"] for r in sc], "o-", color=C_RED, lw=2.2, ms=6.5, label="Google SplashAttn (static)")
    ax.plot(x, [r["dense_v2_i8_ms"] for r in sc], "^-", color=C_ORANGE, lw=2.0, ms=6.5, label="DynaSplash Dense-I8 (0% sp)")
    ax.plot(x, [r["dyna_dma_i8_ms"] for r in sc], "v--", color=C_TEAL, lw=1.8, ms=6, label="DynaSplash DMA-I8 (K=16)")
    ax.plot(x, [r["dyna_vmem_i8_ms"] for r in sc], "D-", color=C_GREEN, lw=2.5, ms=7, label="DynaSplash VMEM-I8 (K=16)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s//1024}K" for s in S_vals])
    ax.set_xlabel("Sequence Length (S)")
    ax.set_ylabel("E2E Latency (ms, log scale)")
    ax.set_title("(a) Prefill Scaling (GQA 32/8, D=128)")
    for i, r in enumerate(sc):
        if i >= 1:
            ax.annotate(f"{r['speedup_dyna_i8_vs_splash']:.1f}x",
                        xy=(i, r["dyna_vmem_i8_ms"]), xytext=(i, r["dyna_vmem_i8_ms"] * 0.58),
                        ha="center", fontsize=8.5, fontweight="bold", color=C_GREEN)
    ax.annotate("1.28x Dense!\n(152 TF)", xy=(4, sc[-1]["dense_v2_i8_ms"]), xytext=(2.8, 170),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
                fontsize=8.2, fontweight="bold", color=C_ORANGE)
    ax.set_ylim(0.8, 520)
    ax.legend(loc="upper left", fontsize=7.6)

    # Panel B: Sparsity Sweep at S=32K (showing BF16 vs Asym-INT8 crossover!)
    ax = axes[1]
    sc32 = [r for r in sc if r["S"] == 32768][0]
    # Order left-to-right from Dense (0% sparsity) -> Sparse (93.9% sparsity)
    sp_pct = [0.0] + [r["sparsity_pct"] for r in reversed(sp_sweep)]
    bf_ms = [sc32["dense_v2_bf16_ms"]] + [r["dyna_bf16_ms"] for r in reversed(sp_sweep)]
    i8_ms = [sc32["dense_v2_i8_ms"]] + [r["dyna_i8_ms"] for r in reversed(sp_sweep)]
    splash32 = sp_sweep[0]["splash_ms"]

    ax.axhline(splash32, color=C_RED, linestyle="--", lw=1.8, label=f"Google Splash Dense ({splash32:.1f} ms)")
    ax.plot(sp_pct, bf_ms, "o-", color=C_BLUE, lw=2.2, ms=6.5, label="DynaSplash E2E (BF16)")
    ax.plot(sp_pct, i8_ms, "D-", color=C_GREEN, lw=2.2, ms=6.5, label="DynaSplash E2E (Asym-INT8)")
    ax.set_xlim(-4, 100)
    ax.set_xlabel("Causal Block Sparsity (%)  [Left=Dense, Right=Sparse]")
    ax.set_ylabel("E2E Latency at S=32K (ms)")
    ax.set_title("(b) Sparsity Sweep & INT8 Crossover (32K)")
    ax.annotate("INT8 beats BF16\nat >=23% density!", xy=(25.1, 47.23), xytext=(2.0, 22.0),
                arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3),
                fontsize=8.3, fontweight="bold", color=C_GREEN)
    ax.annotate("11.6x!\n(6.5 ms)", xy=(93.9, 6.54), xytext=(69, 24),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
                fontsize=8.5, fontweight="bold", color=C_BLUE)
    ax.set_ylim(0, 92)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), fontsize=7.9)

    # Panel C: GQA Ratio Packing Sweep (G=1, 4, 8, 16)
    ax = axes[2]
    g_labels = [f"G={r['G']}\n(bq={r['bq']})" for r in gqa_sweep]
    x = np.arange(len(g_labels))
    w = 0.36
    unp = [r["unpacked_ms"] for r in gqa_sweep]
    pkd = [r["packed_ms"] for r in gqa_sweep]
    ax.bar(x - w / 2, unp, width=w, color=C_GRAY, edgecolor=C_DARK, lw=0.7, label="Unpacked (g_pack=1)")
    ax.bar(x + w / 2, pkd, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.7, label="GQA-Packed (M=512)")
    for i, r in enumerate(gqa_sweep):
        ax.text(i + w / 2, r["packed_ms"] + 0.25, f"{r['pack_speedup']:.2f}x",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels, fontsize=8.8)
    ax.set_ylabel("E2E Latency at S=16K (ms)")
    ax.set_title("(c) GQA Row-Packing Gain (Fine bq=64/128)")
    ax.set_ylim(0, 11.8)
    ax.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig3_prefill_scaling_and_sparsity.png")


def fig4_decode_and_training():
    """Figure 4: Long-Context Sparse Decode (16K-64K) + Trainable Fwd+Bwd (custom_vjp)."""
    dec = load_json("results_decode.json")
    trn = load_json("results_training_bwd.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.5))

    # Panel A: Long-Context Decode
    ax = axes[0]
    labels = [f"B={r['B']}\n{r['S_kv']//1024}K" for r in dec]
    x = np.arange(len(labels))
    w = 0.26
    ax.bar(x - w, [r["dense_xla_ms"] for r in dec], width=w, color=C_RED, edgecolor=C_DARK, lw=0.7, label="Dense BF16 Decode (XLA)")
    ax.bar(x, [r["dynasplash_bf16_ms"] for r in dec], width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.7, label="DynaSplash-Decode BF16")
    ax.bar(x + w, [r["dynasplash_i8_ms"] for r in dec], width=w, color=C_GREEN, edgecolor=C_DARK, lw=0.7, label="DynaSplash-Decode INT8-KV (2x mem)")
    for i, r in enumerate(dec):
        ax.text(i + w, r["dynasplash_i8_ms"] + 0.08, f"{r['speedup_i8']:.1f}x",
                ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Per-Layer Decode Latency (ms)")
    ax.set_title("(a) Long-Context Dynamic Sparse Decode (K=16, 2x KV Comp.)")
    ax.set_ylim(0, 3.65)
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel B: Trainable Forward + Backward (custom_vjp)
    ax = axes[1]
    t_labels = [f"S={r['S']//1024}K" for r in trn]
    x = np.arange(len(t_labels))
    w = 0.26
    ax.bar(x - w, [r["flash_fwdbwd_ms"] for r in trn], width=w, color=C_GRAY, edgecolor=C_DARK, lw=0.7, label="Google FlashAttn Fwd+Bwd")
    ax.bar(x, [r["splash_fwdbwd_ms"] for r in trn], width=w, color=C_ORANGE, edgecolor=C_DARK, lw=0.7, label="Google SplashAttn Fwd+Bwd")
    ax.bar(x + w, [r["dynasplash_fwdbwd_ms"] for r in trn], width=w, color=C_PURPLE, edgecolor=C_DARK, lw=0.7, label="DynaSplash Trainable (0 Atomics)")
    for i, r in enumerate(trn):
        ax.text(i + w, r["dynasplash_fwdbwd_ms"] + 2.0, f"{r['speedup_vs_splash']:.2f}x\n({r['speedup_vs_flash']:.2f}x FA)",
                ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_PURPLE)
    ax.set_xticks(x)
    ax.set_xticklabels(t_labels, fontsize=9.5)
    ax.set_ylabel("Full Fwd + Bwd Training Step (ms)")
    ax.set_title("(b) Trainable Dynamic Sparse Fwd+Bwd (Grad CosSim=0.999998)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    save_fig(fig, "fig4_decode_and_training.png")


def fig5_llm_qwen25():
    """Figure 5: Real Pretrained Qwen2.5-1.5B-Instruct (28 Layers, S=8192) Perplexity & 5-Depth NIAH."""
    llm = load_json("results_llm_qwen25.json")
    ppl_rows = llm["perplexity_8k"]
    niah_rows = llm["niah_8k"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))

    # Panel A: Perplexity & KL Divergence across real Qwen2.5-1.5B 28-layer configs
    ax = axes[0]
    names = [r["config"].replace(" (Exact Reference)", "\n(Ref)").replace(" (", "\n(") for r in ppl_rows]
    ppls = [r["ppl"] for r in ppl_rows]
    kls = [r["kl_div"] for r in ppl_rows]
    x = np.arange(len(names))
    colors = [C_DARK, C_RED, C_GREEN, C_ORANGE, C_BLUE, C_TEAL, C_PURPLE, "#8c564b"][:len(names)]
    bars = ax.bar(x, ppls, color=colors, edgecolor=C_DARK, lw=0.7, width=0.62)
    ax.axhline(ppls[0], color=C_DARK, linestyle=":", lw=1.3)
    for b, p, kl in zip(bars, ppls, kls):
        ax.text(b.get_x() + b.get_width() / 2, p + 0.018, f"{p:.2f}\n(KL={kl:.3f})",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.3, rotation=20, ha="right")
    ax.set_ylabel("8K WikiText-2 Perplexity (lower is better)")
    ax.set_title("(a) Qwen2.5-1.5B (28 Layers) Real 8K Perplexity & KL")
    ax.set_ylim(9.35, 10.12)

    # Panel B: 5-Depth Needle-in-a-Haystack Retrieval Heatmap
    ax = axes[1]
    mat = np.array([[d["exact_hit"] for d in r["depths"]] for r in niah_rows], dtype=float)
    prob_mat = np.array([[d["tok0_prob"] for d in r["depths"]] for r in niah_rows], dtype=float)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.grid(False)
    for y_sep in np.arange(-0.5, mat.shape[0], 1.0):
        ax.axhline(y_sep, color="white", lw=1.6)
    for x_sep in np.arange(-0.5, mat.shape[1], 1.0):
        ax.axvline(x_sep, color="white", lw=1.6)
    ax.set_yticks(range(len(niah_rows)))
    ax.set_yticklabels([f"{r['config']} ({r['exact_acc_pct']:.0f}%)" for r in niah_rows], fontsize=8.3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["10%", "30%", "50%", "70%", "90%"], fontsize=9.5)
    ax.set_xlabel("Needle Insertion Depth in 8,192-Token WikiText-2 Context")
    ax.set_title("(b) Qwen2.5-1.5B 8K 6-Digit Passkey NIAH Retrieval")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            txt = f"{'PASS' if mat[i, j] > 0.5 else 'MISS'}\n(p={prob_mat[i, j]:.2f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8.3, fontweight="bold",
                    color="white")

    fig.tight_layout()
    save_fig(fig, "fig5_llm_qwen25_pareto.png")


if __name__ == "__main__":
    fig1_hw_walls()
    fig2_ablation_staircase()
    fig3_prefill_scaling_and_sparsity()
    fig4_decode_and_training()
    fig5_llm_qwen25()
    print("All 5 publication-grade figures generated successfully!")
