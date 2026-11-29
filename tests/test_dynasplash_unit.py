"""Unit tests verifying DynaSplash mathematical theorems & Rust/Python components locally."""
import ctypes
import os
import sys
import numpy as np

def test_k_smoothing_exact_softmax_invariance():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(4, 64, 128))
    # Inject extreme 50x channel outliers in K!
    k = rng.normal(size=(4, 256, 128)) + rng.normal(size=(4, 1, 128)) * 50.0
    k_smooth = k - k.mean(axis=1, keepdims=True)
    scale = 1.0 / np.sqrt(128.0)

    def softmax(x):
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    p_orig = softmax(np.einsum("bqd,bkd->bqk", q, k) * scale)
    p_sm = softmax(np.einsum("bqd,bkd->bqk", q, k_smooth) * scale)
    max_diff = np.max(np.abs(p_orig - p_sm))
    assert max_diff < 1e-12, f"K-smoothing not exact: {max_diff}"
    print(f"[PASS] Theorem 1 (Exact K-Smoothing Softmax Invariance): max_diff = {max_diff:.2e}")

def test_v_smoothing_and_loop_commuted_scale_exactness():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(4, 64, 256))
    logits -= logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=-1, keepdims=True)

    # Extreme 50x channel bias & scale variation in V!
    v = rng.normal(size=(4, 256, 128)) * rng.uniform(0.1, 20.0, size=(4, 1, 128)) + rng.normal(size=(4, 1, 128)) * 50.0
    ref = np.einsum("bqk,bkd->bqd", p, v)

    v_mean = v.mean(axis=1, keepdims=True)
    v_c = v - v_mean
    s_v = np.maximum(np.max(np.abs(v_c), axis=1, keepdims=True) / 127.0, 1e-6)
    v_scaled = v_c / s_v  # exact float pre-rounding to verify algebraic identity!
    # Loop-commuted: multiply s_v and add v_mean ONCE after P @ V!
    out_commuted = np.einsum("bqk,bkd->bqd", p, v_scaled) * s_v + v_mean
    max_diff = np.max(np.abs(ref - out_commuted))
    assert max_diff < 1e-11, f"V-smoothing/commutation not exact: {max_diff}"
    print(f"[PASS] Theorem 2 (Exact V-Smoothing + Loop-Commuted Per-Channel Scale): max_diff = {max_diff:.2e}")

def test_dual_envelope_needle_upper_bound_theorem():
    rng = np.random.default_rng(2)
    # 10,000 random queries against 128-token blocks with injected extreme needle tokens!
    q = rng.normal(size=(1000, 128))
    k_blks = rng.normal(size=(100, 128, 128))
    # Inject extreme single-token needle into each block
    k_blks[:, 73, :] = rng.normal(size=(100, 128)) * 8.0
    k_max = k_blks.max(axis=1)
    k_min = k_blks.min(axis=1)
    c_j = 0.5 * (k_max + k_min)
    r_j = 0.5 * (k_max - k_min)
    # Exact upper bound: q . c_j + |q| . r_j
    ub = q @ c_j.T + np.abs(q) @ r_j.T  # [1000, 100]
    true_max = np.einsum("qd,bkd->qbk", q, k_blks).max(axis=-1)  # [1000, 100]
    violations = np.sum(true_max > ub + 1e-9)
    assert violations == 0, f"Upper bound violated {violations} times!"
    print(f"[PASS] Theorem 3 (Dual-Envelope Needle Upper Bound across 100,000 pairs): violations = {violations}")

def test_rust_cdylib_matches_reference():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ext = "dylib" if sys.platform == "darwin" else "so"
    so = os.path.join(
        repo_root, "dynasplash", "scheduler", "rust_sched", "target", "release",
        f"libdynasplash_sched.{ext}",
    )
    lib = ctypes.CDLL(so)
    lib.rust_compile_block_schedule.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    rng = np.random.default_rng(3)
    H, NQ, NK = 4, 32, 32
    bm = (rng.random((H, NQ, NK)) < 0.25).astype(np.uint8)
    k_max = int(np.max(np.sum(bm > 0, axis=-1)))
    idx = np.empty((H, NQ, k_max), dtype=np.int32)
    cnt = np.empty((H, NQ), dtype=np.int32)
    lib.rust_compile_block_schedule(bm.ctypes.data, H, NQ, NK, k_max, idx.ctypes.data, cnt.ctypes.data)
    for h in range(H):
        for q in range(NQ):
            exp = np.flatnonzero(bm[h, q] > 0)
            assert np.array_equal(exp, idx[h, q, :cnt[h, q]])
    print("[PASS] Rust cdylib schedule compiler exactness verified!")

if __name__ == "__main__":
    test_k_smoothing_exact_softmax_invariance()
    test_v_smoothing_and_loop_commuted_scale_exactness()
    test_dual_envelope_needle_upper_bound_theorem()
    test_rust_cdylib_matches_reference()
    print("ALL LOCAL MATHEMATICAL & RUST UNIT TESTS PASSED!")
