"""OpenAI-Compatible HTTP Serving Server for DynaSplash (vLLM / SGLang-style).

Zero extra web framework dependencies (uses Python stdlib ThreadingHTTPServer) and exposes:
  - GET  /health
  - GET  /v1/models
  - GET  /metrics
  - POST /v1/completions
  - POST /v1/chat/completions  (supports both non-streaming JSON & SSE `stream: true`)
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from dynasplash.serve.engine import DynaSplashEngine, SamplingParams


def _format_chat_prompt(messages: list[dict[str, Any]], tokenizer=None) -> str:
    """Format OpenAI chat messages using tokenizer chat template when available."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            pass
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        parts.append(f"<|{role}|>\n{content}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


def make_openai_server(
    engine: DynaSplashEngine,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Construct a ThreadingHTTPServer serving OpenAI-compatible endpoints backed by `engine`."""
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Structured concise server log
            print(f"[dynasplash-serve] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "model": engine.config.model_id,
                    "mode": engine.mode,
                    "kv_quant": engine.kv_quant,
                    "sparse_k": engine.sparse_k,
                })
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": engine.config.model_id,
                        "object": "model",
                        "owned_by": "dynasplash",
                        "max_model_len": engine.max_seq_len,
                    }],
                })
            elif self.path == "/metrics":
                lm = engine.last_metrics
                self._send_json(200, {
                    "model": engine.config.model_id,
                    "total_requests": engine.total_requests,
                    "total_prompt_tokens": engine.total_prompt_tokens,
                    "total_generated_tokens": engine.total_generated_tokens,
                    "last_ttft_ms": lm.ttft_ms if lm else None,
                    "last_tpot_ms": lm.tpot_ms if lm else None,
                    "last_decode_tok_per_sec": lm.decode_tok_per_sec if lm else None,
                    "last_kv_cache_mb": lm.kv_cache_mb if lm else None,
                    "last_kv_compression_ratio": lm.kv_compression_ratio if lm else None,
                })
            else:
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            try:
                req = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
                return

            is_chat = self.path == "/v1/chat/completions"
            if is_chat:
                messages = req.get("messages", [])
                prompt = _format_chat_prompt(messages, engine.tokenizer)
            else:
                prompt = req.get("prompt", "")

            params = SamplingParams(
                max_tokens=int(req.get("max_tokens", 128)),
                temperature=float(req.get("temperature", 0.0)),
                top_p=float(req.get("top_p", 1.0)),
            )
            stream = bool(req.get("stream", False))
            req_id = f"cmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if stream and engine.tokenizer is not None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with lock:
                    for chunk in engine.stream_generate(prompt, params):
                        ev = {
                            "id": req_id,
                            "object": "chat.completion.chunk" if is_chat else "text_completion",
                            "created": created,
                            "model": engine.config.model_id,
                            "choices": [{
                                "index": 0,
                                "delta": {"content": chunk} if is_chat else {},
                                **({} if is_chat else {"text": chunk}),
                                "finish_reason": None,
                            }],
                        }
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            with lock:
                if engine.tokenizer is not None:
                    res = engine.generate(prompt, params)
                    text_out = res.text
                    m = res.metrics
                else:
                    # Tokenizer-free deterministic fallback (e.g., dummy test engine)
                    toks_in = [[1 + (ord(c) % (engine.config.vocab_size - 2)) for c in (prompt or "hi")]]
                    gen_ids, m = engine.generate_ids_batch(toks_in, params, ignore_eos=True)
                    text_out = " ".join(str(t) for t in gen_ids[0])

            usage = {
                "prompt_tokens": m.prompt_tokens,
                "completion_tokens": m.generated_tokens,
                "total_tokens": m.prompt_tokens + m.generated_tokens,
            }
            perf = {
                "ttft_ms": round(m.ttft_ms, 2),
                "tpot_ms": round(m.tpot_ms, 2),
                "decode_tok_per_sec": round(m.decode_tok_per_sec, 1),
                "kv_cache_mb": round(m.kv_cache_mb, 2),
                "kv_compression_ratio": round(m.kv_compression_ratio, 2),
            }
            if is_chat:
                payload = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": engine.config.model_id,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": text_out},
                        "finish_reason": "stop",
                    }],
                    "usage": usage,
                    "dynasplash_metrics": perf,
                }
            else:
                payload = {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": engine.config.model_id,
                    "choices": [{
                        "index": 0,
                        "text": text_out,
                        "finish_reason": "stop",
                    }],
                    "usage": usage,
                    "dynasplash_metrics": perf,
                }
            self._send_json(200, payload)

    return ThreadingHTTPServer((host, port), Handler)


def serve_openai(
    engine: DynaSplashEngine,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> None:
    """Start blocking OpenAI-compatible DynaSplash HTTP server."""
    srv = make_openai_server(engine, host=host, port=port)
    print(
        f"[dynasplash-serve] Listening on http://{host}:{port} | model={engine.config.model_id} "
        f"| mode={engine.mode} | kv_quant={engine.kv_quant} | sparse_k={engine.sparse_k} "
        f"| max_seq_len={engine.max_seq_len}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[dynasplash-serve] Shutting down cleanly.", flush=True)
    finally:
        srv.server_close()
