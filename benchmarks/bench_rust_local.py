"""Local benchmark verifying Rust cdylib SMEM Schedule Compiler & Backward Inverter."""
import ctypes, os, sys, time
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXT = "dylib" if sys.platform == "darwin" else "so"
SO_PATH = os.path.join(
    _ROOT, "dynasplash", "scheduler", "rust_sched", "target", "release",
    f"libdynasplash_sched.{_EXT}",
)
lib = ctypes.CDLL(SO_PATH)
lib.rust_compile_block_schedule.argtypes = [
    ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p,
]
lib.rust_invert_schedule_for_bwd.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p,
]

rng = np.random.default_rng(42)
for S, dens in [(4096, 0.25), (16384, 0.15), (65536, 0.10)]:
    H, nb = 8, S // 128
    tril = np.tril(np.ones((nb, nb), dtype=bool))
    bm = np.where((rng.random((H, nb, nb)) < dens) & tril[None, :, :], 2, 0).astype(np.uint8)
    bm[:, :, 0] = 2
    d = np.arange(nb)
    bm[:, d, d] = 1
    k_max = int(np.max(np.sum(bm > 0, axis=-1)))
    q_max = int(np.max(np.sum(bm > 0, axis=1)))
    idx = np.empty((H, nb, k_max), dtype=np.int32)
    cnt = np.empty((H, nb), dtype=np.int32)
    k2q_i = np.empty((H, nb, q_max), dtype=np.int32)
    k2q_c = np.empty((H, nb), dtype=np.int32)

    # Warmup + time
    lib.rust_compile_block_schedule(bm.ctypes.data, H, nb, nb, k_max, idx.ctypes.data, cnt.ctypes.data)
    t0 = time.perf_counter()
    for _ in range(50):
        lib.rust_compile_block_schedule(bm.ctypes.data, H, nb, nb, k_max, idx.ctypes.data, cnt.ctypes.data)
    dt_c = (time.perf_counter() - t0) / 50 * 1e3

    lib.rust_invert_schedule_for_bwd(idx.ctypes.data, cnt.ctypes.data, H, nb, nb, k_max, q_max, k2q_i.ctypes.data, k2q_c.ctypes.data)
    t0 = time.perf_counter()
    for _ in range(50):
        lib.rust_invert_schedule_for_bwd(idx.ctypes.data, cnt.ctypes.data, H, nb, nb, k_max, q_max, k2q_i.ctypes.data, k2q_c.ctypes.data)
    dt_i = (time.perf_counter() - t0) / 50 * 1e3
    assert int(cnt.sum()) == int(k2q_c.sum())
    print(f"Rust cdylib S={S:5d} (nb={nb:3d}, K={k_max:2d}) | Compile: {dt_c:6.3f} ms | BwdInv: {dt_i:6.3f} ms")
