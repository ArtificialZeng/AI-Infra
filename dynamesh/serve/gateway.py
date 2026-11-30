"""Zero-Dependency OpenAI-Compatible Heterogeneous Serving Gateway for DynaMesh.

Endpoints:
  - GET  /health               -> Liveness + Rust core status
  - GET  /metrics              -> Prometheus scrape metrics (Radix hits, wire MB saved, migrations)
  - GET  /v1/models            -> Active models
  - GET  /v1/mesh/topology     -> Live heterogeneous accelerator topology (TPU/CUDA/Ascend/Metal)
  - GET  /v1/mesh/radix        -> Live Rust SparseRadixTree prefix-cache statistics
  - POST /v1/mesh/plan         -> Sub-2µs Rust HeteroRooflineScheduler P/D placement & OmniKV wire budget
  - POST /v1/chat/completions  -> OpenAI-compatible chat completion (supports `stream: true` SSE!)
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from dynamesh.core_ffi import RouteRequestSpec, has_rust_core
from dynamesh.mesh.cluster import DynaMeshCluster


def create_gateway_server(
    cluster: DynaMeshCluster,
    *,
    engine: Any = None,
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    host: str = "0.0.0.0",
    port: int = 8080,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP gateway serving OpenAI (including SSE) + Prometheus + DynaMesh API."""

    class _GatewayHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, code: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_text(self, code: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "framework": "DynaMesh",
                    "rust_core_loaded": has_rust_core(),
                    "workers": len(cluster.workers),
                })
            elif self.path == "/metrics":
                m = cluster.metrics()
                lines = [
                    "# HELP dynamesh_workers_online Number of heterogeneous workers registered in the mesh.",
                    "# TYPE dynamesh_workers_online gauge",
                    f"dynamesh_workers_online {m['workers']}",
                    "# HELP dynamesh_requests_total Total requests routed through DynaMesh.",
                    "# TYPE dynamesh_requests_total counter",
                    f"dynamesh_requests_total {m['total_requests']}",
                    "# HELP dynamesh_migrations_total Total live cross-vendor KV migrations completed.",
                    "# TYPE dynamesh_migrations_total counter",
                    f"dynamesh_migrations_total {m['total_migrations']}",
                    "# HELP dynamesh_wire_mb_saved_total Cumulative KV interconnect megabytes saved vs BF16.",
                    "# TYPE dynamesh_wire_mb_saved_total counter",
                    f"dynamesh_wire_mb_saved_total {m['total_wire_mb_saved']}",
                    "# HELP dynamesh_radix_cached_tokens Current tokens cached in Rust SparseRadixTree.",
                    "# TYPE dynamesh_radix_cached_tokens gauge",
                    f"dynamesh_radix_cached_tokens {m['radix_cached_tokens']}",
                    "# HELP dynamesh_radix_hit_tokens_total Cumulative prefix tokens served from Radix cache.",
                    "# TYPE dynamesh_radix_hit_tokens_total counter",
                    f"dynamesh_radix_hit_tokens_total {m['radix_hit_tokens']}",
                ]
                self._send_text(200, "\n".join(lines) + "\n", "text/plain; version=0.0.4; charset=utf-8")
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_name, "object": "model", "owned_by": "dynamesh"}],
                })
            elif self.path == "/v1/mesh/topology":
                self._send_json(200, {"workers": cluster.topology_summary()})
            elif self.path == "/v1/mesh/radix":
                self._send_json(200, cluster.metrics())
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self):
            if self.path == "/v1/mesh/plan":
                try:
                    body = self._read_json()
                    req = RouteRequestSpec(
                        prompt_tokens=int(body.get("prompt_tokens", 16384)),
                        expected_decode_tokens=int(body.get("expected_decode_tokens", 256)),
                        num_layers=int(body.get("num_layers", 28)),
                        h_q=int(body.get("h_q", 12)),
                        h_kv=int(body.get("h_kv", 2)),
                        head_dim=int(body.get("head_dim", 128)),
                        hidden_size=int(body.get("hidden_size", 1536)),
                        sparse_k=int(body.get("sparse_k", 16)),
                        link_bw_gbps=float(body.get("link_bw_gbps", 25.0)),
                    )
                    t0 = time.perf_counter()
                    dec = cluster.plan_request(req)
                    plan_us = (time.perf_counter() - t0) * 1e6
                    res = asdict(dec)
                    res["plan_latency_us"] = round(plan_us, 2)
                    res["prefill_worker_name"] = cluster.workers[dec.prefill_worker_id].spec.name
                    res["decode_worker_name"] = cluster.workers[dec.decode_worker_id].spec.name
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": str(e)})
            elif self.path == "/v1/chat/completions":
                try:
                    body = self._read_json()
                    messages = body.get("messages", [])
                    max_tokens = int(body.get("max_tokens", 64))
                    temp = float(body.get("temperature", 0.0))
                    stream = bool(body.get("stream", False))
                    req_model = body.get("model", model_name)
                    prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
                    est_prompt_toks = max(128, len(prompt) // 4)
                    dec = cluster.plan_request(RouteRequestSpec(prompt_tokens=est_prompt_toks, expected_decode_tokens=max_tokens))

                    comp_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                    created = int(time.time())

                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        if engine is not None:
                            from dynasplash.serve.engine import SamplingParams
                            chunks = engine.stream_generate(prompt, SamplingParams(max_tokens=max_tokens, temperature=temp))
                        else:
                            pw = cluster.workers[dec.prefill_worker_id].spec
                            dw = cluster.workers[dec.decode_worker_id].spec
                            chunks = [
                                f"[DynaMesh SSE] ",
                                f"prefill={pw.name}({pw.layout.name}) -> ",
                                f"decode={dw.name}({dw.layout.name}) ",
                                f"via {dec.wire_mode}.",
                            ]
                        for delta in chunks:
                            ev = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req_model,
                                "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        done_ev = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        self.wfile.write(f"data: {json.dumps(done_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                        return

                    if engine is not None:
                        from dynasplash.serve.engine import SamplingParams
                        res = engine.generate(prompt, SamplingParams(max_tokens=max_tokens, temperature=temp))
                        reply_text = res.text
                        ptoks = res.metrics.prompt_tokens
                        ctoks = res.metrics.generated_tokens
                    else:
                        pw = cluster.workers[dec.prefill_worker_id].spec
                        dw = cluster.workers[dec.decode_worker_id].spec
                        reply_text = (
                            f"[DynaMesh Dry-Run] Planned route: prefill={pw.name} ({pw.layout.name}) -> "
                            f"decode={dw.name} ({dw.layout.name}) via {dec.wire_mode} "
                            f"({dec.wire_reduction_vs_bf16:.1f}x wire reduction vs BF16)."
                        )
                        ptoks = est_prompt_toks
                        ctoks = len(reply_text.split())

                    self._send_json(200, {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": req_model,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": reply_text},
                            "finish_reason": "stop",
                        }],
                        "usage": {
                            "prompt_tokens": ptoks,
                            "completion_tokens": ctoks,
                            "total_tokens": ptoks + ctoks,
                        },
                        "dynamesh_route": asdict(dec),
                    })
                except Exception as e:
                    self._send_json(500, {"error": str(e)})
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    return ThreadingHTTPServer((host, port), _GatewayHandler)
