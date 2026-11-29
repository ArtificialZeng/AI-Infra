"""Command-Line Interface for DynaSplash (vLLM / SGLang-style TPU tool).

Subcommands:
  dynasplash doctor  — Inspect JAX/TPU hardware, VMEM/SMEM roofline plan, and C++/Rust schedulers
  dynasplash bench   — Run quick attention & router latency/throughput benchmark on current device
  dynasplash serve   — Launch OpenAI-compatible HTTP server (/v1/chat/completions, /v1/completions)
  dynasplash chat    — Interactive terminal chat with live TTFT, TPOT, and KV-compression stats
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _cmd_doctor(_args: argparse.Namespace) -> int:
    import jax
    from dynasplash.api import plan_attention_config

    backend = jax.default_backend()
    devices = jax.devices()
    print("=== DynaSplash Environment Doctor ===")
    print(f"  JAX version      : {jax.__version__}")
    print(f"  Default backend  : {backend}")
    print(f"  Devices ({len(devices)})     : {[str(d) for d in devices]}")

    # Check compiled C++20/AVX2 & Rust scheduler shared libraries
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    cpp_so = os.path.join(pkg_dir, "scheduler", "libschedule_compiler.so")
    rust_dir = os.path.join(pkg_dir, "scheduler", "rust_sched", "target", "release")
    rust_libs = [
        os.path.join(rust_dir, fn)
        for fn in ("libdynasplash_sched.dylib", "libdynasplash_sched.so")
        if os.path.exists(os.path.join(rust_dir, fn))
    ]
    print(f"  C++20/AVX2 lib   : {'FOUND (' + cpp_so + ')' if os.path.exists(cpp_so) else 'not built (auto-builds on import)'}")
    print(f"  Rust cdylib      : {'FOUND (' + rust_libs[0] + ')' if rust_libs else 'not built (optional: cargo build --release)'}")

    print("\n=== TPU v5e-1 Analytical Roofline Tile Recommendations (GQA 32/8, D=128, K=16) ===")
    for S in (4096, 16384, 32768, 65536, 131072):
        p = plan_attention_config(1, 32, 8, S, S, 128, k_sel=16, is_tpu=True)
        print(
            f"  S={S:6d} | backend={p.backend:16s} | prec={p.precision:9s} | staging={p.staging:9s} "
            f"| g_pack={p.g_pack} C={p.coalesce} | VMEM={p.estimated_vmem_mb:5.1f} MiB | SMEM={p.estimated_smem_kb:5.1f} KiB"
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import jax
    import jax.numpy as jnp
    from dynasplash.api import attention, plan_attention_config
    from dynasplash.router import route_dynamic_blocks

    B, H_q, H_kv, S, D = args.batch, args.heads, args.kv_heads, args.seq_len, args.head_dim
    print(
        f"=== DynaSplash Benchmark | backend={jax.default_backend()} "
        f"| B={B} H_q={H_q} H_kv={H_kv} S={S} D={D} K={args.sparse_k} ==="
    )
    plan = plan_attention_config(B, H_q, H_kv, S, S, D, mode=args.mode, precision=args.precision, k_sel=args.sparse_k)
    print(f"  Selected Plan: {plan}")

    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    q = jax.random.normal(k1, (B, H_q, S, D), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (B, H_kv, S, D), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (B, H_kv, S, D), dtype=jnp.bfloat16)

    def run_bench(name, fn):
        out = fn()
        jax.block_until_ready(out)
        for _ in range(args.warmup):
            out = fn()
            jax.block_until_ready(out)
        t0 = time.perf_counter()
        for _ in range(args.iters):
            out = fn()
            jax.block_until_ready(out)
        dt = (time.perf_counter() - t0) / args.iters
        flops = 2 * B * H_q * S * S * D
        print(f"  {name:34s} | {dt*1e3:8.2f} ms | {flops/dt/1e12:7.2f} Equiv-TFLOPS")

    if args.mode in ("auto", "sparse"):
        run_bench("VMEM-Fused Dual-Envelope Router", lambda: route_dynamic_blocks(q, k, k_sel=args.sparse_k))
    run_bench(
        f"DynaSplash ({args.mode}, {args.precision})",
        lambda: attention(q, k, v, causal=True, mode=args.mode, precision=args.precision, k_sel=args.sparse_k),
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from dynasplash.serve import DynaSplashEngine, serve_openai

    if args.dummy:
        engine = DynaSplashEngine.from_dummy_config(
            max_seq_len=args.max_seq_len, mode=args.mode,
            precision=args.precision, kv_quant=args.kv_quant, sparse_k=args.sparse_k,
        )
    else:
        print(f"[dynasplash] Loading {args.model} onto {__import__('jax').default_backend()}...", flush=True)
        engine = DynaSplashEngine.from_pretrained(
            args.model,
            mode=args.mode,
            precision=args.precision,
            kv_quant=args.kv_quant,
            sparse_k=args.sparse_k,
            max_seq_len=args.max_seq_len,
        )
    serve_openai(engine, host=args.host, port=args.port)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    from dynasplash.serve import DynaSplashEngine, SamplingParams

    print(f"[dynasplash] Loading {args.model}...", flush=True)
    engine = DynaSplashEngine.from_pretrained(
        args.model,
        mode=args.mode,
        precision=args.precision,
        kv_quant=args.kv_quant,
        sparse_k=args.sparse_k,
        max_seq_len=args.max_seq_len,
    )
    print("Ready! Type your prompt (or 'exit' to quit).")
    while True:
        try:
            prompt = input("\nUser> ").strip()
        except EOFError:
            break
        if not prompt or prompt.lower() in ("exit", "quit"):
            break
        res = engine.generate(prompt, SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature))
        m = res.metrics
        print(f"\nAssistant> {res.text}")
        print(
            f"  [TTFT={m.ttft_ms:.1f}ms | TPOT={m.tpot_ms:.1f}ms/tok ({m.decode_tok_per_sec:.1f} tok/s) "
            f"| KV={m.kv_cache_mb:.1f}MB ({m.kv_compression_ratio:.2f}x comp)]"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dynasplash",
        description="DynaSplash: Hardware-Aligned Dynamic Sparse & Quantized TPU Attention & Serving Engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect TPU hardware, schedulers, and roofline plans")
    p_doc.set_defaults(func=_cmd_doctor)

    p_bench = sub.add_parser("bench", help="Benchmark DynaSplash attention & fused router")
    p_bench.add_argument("--batch", type=int, default=1)
    p_bench.add_argument("--heads", type=int, default=32)
    p_bench.add_argument("--kv-heads", type=int, default=8)
    p_bench.add_argument("--seq-len", type=int, default=4096)
    p_bench.add_argument("--head-dim", type=int, default=128)
    p_bench.add_argument("--sparse-k", type=int, default=16)
    p_bench.add_argument("--mode", choices=("auto", "dense", "sparse"), default="auto")
    p_bench.add_argument("--precision", choices=("auto", "bf16", "asym_int8"), default="auto")
    p_bench.add_argument("--warmup", type=int, default=2)
    p_bench.add_argument("--iters", type=int, default=5)
    p_bench.set_defaults(func=_cmd_bench)

    for cmd_name, help_txt, fn in (
        ("serve", "Launch OpenAI-compatible TPU LLM HTTP server", _cmd_serve),
        ("chat", "Interactive CLI chat with live TTFT/TPOT/KV telemetry", _cmd_chat),
    ):
        p = sub.add_parser(cmd_name, help=help_txt)
        p.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
        p.add_argument("--mode", choices=("auto", "dense", "sparse"), default="sparse")
        p.add_argument("--precision", choices=("auto", "bf16", "asym_int8"), default="asym_int8")
        p.add_argument("--kv-quant", choices=("int8", "bf16"), default="int8")
        p.add_argument("--sparse-k", type=int, default=16)
        p.add_argument("--max-seq-len", type=int, default=8192)
        if cmd_name == "serve":
            p.add_argument("--host", type=str, default="0.0.0.0")
            p.add_argument("--port", type=int, default=8000)
            p.add_argument("--dummy", action="store_true", help="Serve lightweight dummy model for testing")
        else:
            p.add_argument("--max-tokens", type=int, default=128)
            p.add_argument("--temperature", type=float, default=0.0)
        p.set_defaults(func=fn)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
