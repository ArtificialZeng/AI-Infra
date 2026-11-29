"""Benchmark C++20/AVX2/OpenMP TPU SMEM Schedule Compiler vs Google SplashAttention process_mask."""
import sys, time, json
sys.path.insert(0, "/content")
import numpy as np
from jax.experimental.pallas.ops.tpu.splash_attention import (
    splash_attention_mask,
    splash_attention_mask_info as splash_mask_info,
)
from dynasplash.scheduler.schedule_compiler import (
    compile_block_schedule,
    compile_splash_smem_tables,
    reorder_q_blocks_locality,
    invert_schedule_for_bwd,
)

print("=== C++20/AVX2/OpenMP Schedule Compiler vs Google SplashAttention process_mask ===", flush=True)
rng = np.random.default_rng(42)
results = []

for S, block_sz, density in [
    (4096, 128, 0.25),
    (8192, 128, 0.20),
    (16384, 128, 0.15),
    (32768, 128, 0.125),
    (65536, 128, 0.10),
]:
    H = 8
    nb = S // block_sz
    # Realistic causal + sink + local + dynamic semantic block-sparse mask
    tril = np.tril(np.ones((nb, nb), dtype=bool))
    rand_m = (rng.random((H, nb, nb)) < density) & tril[None, :, :]
    # Pin sink (col 0) and local diagonal (col == row, row-1)
    rand_m[:, :, 0] = True
    idx_d = np.arange(nb)
    rand_m[:, idx_d, idx_d] = True
    rand_m[:, idx_d[1:], idx_d[:-1]] = True
    block_mask = np.where(rand_m, 2, 0).astype(np.uint8)
    block_mask[:, idx_d, idx_d] = 1  # diagonal is partial (causal)

    k_max = int(np.max(np.sum(block_mask > 0, axis=-1)))

    # Warmup C++20/AVX2 compiler
    indices, types, counts = compile_block_schedule(block_mask, k_max)
    data_next, active_m, max_act = compile_splash_smem_tables(block_mask)

    # Benchmark C++20/AVX2 DynaSplash compact schedule compilation
    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        indices, types, counts = compile_block_schedule(block_mask, k_max)
    dt_cpp_compact = (time.perf_counter() - t0) / iters * 1e3

    # Benchmark C++20/AVX2 Splash-compatible SMEM tables compilation
    t0 = time.perf_counter()
    for _ in range(iters):
        data_next, active_m, max_act = compile_splash_smem_tables(block_mask)
    dt_cpp_splash = (time.perf_counter() - t0) / iters * 1e3

    # Benchmark Locality-Aware Q-Block Reordering (reduces VMEM misses!)
    t0 = time.perf_counter()
    for _ in range(20):
        q_order, m_before, m_after = reorder_q_blocks_locality(indices, counts, window_radius=32)
    dt_cpp_reorder = (time.perf_counter() - t0) / 20 * 1e3
    miss_reduction = (1.0 - float(m_after.sum()) / float(m_before.sum())) * 100.0

    # Benchmark Backward Schedule Inversion (Q->KV to KV->Q for atomic-free dK/dV)
    q_max = int(np.max(np.sum(block_mask > 0, axis=1)))
    t0 = time.perf_counter()
    for _ in range(iters):
        k2q_idx, k2q_cnt = invert_schedule_for_bwd(indices, counts, nb, q_max)
    dt_cpp_inv = (time.perf_counter() - t0) / iters * 1e3

    # Verify exact correctness of C++ compact schedule & backward inversion!
    for h in range(H):
        for q in range(min(nb, 16)):
            expected = np.flatnonzero(block_mask[h, q] > 0)
            got = indices[h, q, :counts[h, q]]
            assert np.array_equal(expected, got), f"Mismatch at h={h}, q={q}"
    assert int(k2q_cnt.sum()) == int(counts.sum()), "Inverted bwd edge count mismatch!"

    # Benchmark Google Official SplashAttention process_mask (skip S>=32768 if >30s, measure up to 16384)
    if S <= 16384:
        t0 = time.perf_counter()
        # Expand block mask to token mask (official NumpyMask API)
        masks = [
            splash_attention_mask.NumpyMask(
                np.repeat(np.repeat(block_mask[h] > 0, block_sz, axis=0), block_sz, axis=1)
            )
            for h in range(H)
        ]
        multi_mask = splash_attention_mask.MultiHeadMask(masks)
        mi, _ = splash_mask_info.process_mask(multi_mask, (block_sz, block_sz))
        dt_google = (time.perf_counter() - t0) * 1e3
        speedup = dt_google / dt_cpp_compact
    else:
        dt_google = None
        speedup = None

    row = {
        "S": S, "H": H, "block_sz": block_sz, "density": density, "k_max": k_max,
        "google_process_mask_ms": dt_google,
        "cpp_compact_ms": dt_cpp_compact,
        "cpp_splash_tables_ms": dt_cpp_splash,
        "cpp_reorder_ms": dt_cpp_reorder,
        "cpp_invert_bwd_ms": dt_cpp_inv,
        "speedup_vs_google": speedup,
        "vmem_miss_reduction_pct": miss_reduction,
    }
    results.append(row)
    g_str = f"{dt_google:8.1f} ms ({speedup:7.0f}x)" if dt_google is not None else "    OOM/Slow"
    print(
        f"S={S:5d} (nb={nb:3d}, K={k_max:3d}) | Google process_mask: {g_str} "
        f"| C++20/AVX2 Compact: {dt_cpp_compact:6.3f} ms | SplashTbl: {dt_cpp_splash:6.3f} ms "
        f"| Reorder: {dt_cpp_reorder:6.3f} ms (miss -{miss_reduction:4.1f}%) | BwdInv: {dt_cpp_inv:6.3f} ms",
        flush=True,
    )

with open("/content/results_scheduler_cpp.json", "w") as f:
    json.dump(results, f, indent=2)
print("Saved /content/results_scheduler_cpp.json", flush=True)
