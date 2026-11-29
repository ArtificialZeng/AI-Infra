"""Real Binary TCP Transport for OmniKV Cross-Accelerator Transfer & Two-Phase Sparse-Pull.

Implements zero-copy length-prefixed framing over TCP sockets (extendable to RDMA/UCX/NVLink/HCCS):
  - OP_GET_FULL (1)          : Pull full Dual-Smoothed INT8 KV transcoded to requester's native `KvLayout`.
  - OP_GET_LANDMARKS (2)     : Phase 1 of Two-Phase Sparse-Pull (~6% compact landmarks + active tail).
  - OP_PULL_SPARSE_PAGES (3) : Phase 2 of Two-Phase Sparse-Pull — fetch ONLY router-selected Top-K INT8 pages
                               Rust-SIMD-transcoded directly to requester's native `KvLayout`!
"""
from __future__ import annotations

import socket
import socketserver
import struct
import threading
import time
from dataclasses import dataclass

import numpy as np

from dynamesh.core_ffi import KvLayout
from dynamesh.omnikv_wire import (
    OmniKVLandmarksPacket,
    OmniKVPacket,
    OmniKVSparsePagesPacket,
    decode_omnikv_frame,
    encode_omnikv_frame,
)

OP_GET_FULL = 1
OP_GET_LANDMARKS = 2
OP_PULL_SPARSE_PAGES = 3

MSG_HDR_FMT = "<BQ"  # 1-byte op/status + 8-byte payload length
MSG_HDR_SIZE = struct.calcsize(MSG_HDR_FMT)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(mv[got:])
        if chunk == 0:
            raise ConnectionError(f"Socket closed after {got}/{n} bytes")
        got += chunk
    return bytes(buf)


def _send_msg(sock: socket.socket, code: int, payload: bytes) -> None:
    sock.sendall(struct.pack(MSG_HDR_FMT, code, len(payload)) + payload)


def _recv_msg(sock: socket.socket) -> tuple[int, bytes]:
    hdr = _recv_exact(sock, MSG_HDR_SIZE)
    code, length = struct.unpack(MSG_HDR_FMT, hdr)
    payload = _recv_exact(sock, length) if length > 0 else b""
    return code, payload


@dataclass
class WireTransferStats:
    mode: str
    total_wire_bytes: int
    phase1_bytes: int
    phase2_bytes: int
    total_latency_ms: float
    effective_gbps: float


class OmniKVStoreServer:
    """Threaded TCP OmniKV store run on Prefill workers to serve heterogeneous Decode workers."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self._store: dict[int, OmniKVPacket] = {}
        self._lock = threading.RLock()
        self._server = _ThreadedTCPServer((host, port), self._make_handler())
        self.host, self.port = self._server.server_address
        self._thread: threading.Thread | None = None

    def register_packet(self, pkt: OmniKVPacket) -> None:
        with self._lock:
            self._store[pkt.request_id] = pkt

    def unregister_packet(self, request_id: int) -> None:
        with self._lock:
            self._store.pop(request_id, None)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _make_handler(self):
        parent = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while True:
                    try:
                        op, payload = _recv_msg(self.request)
                    except ConnectionError:
                        break
                    try:
                        if op == OP_GET_FULL:
                            req_id, dst_lay = struct.unpack("<II", payload)
                            with parent._lock:
                                pkt = parent._store[req_id]
                            t_pkt = pkt.transcode_to(KvLayout(dst_lay))
                            _send_msg(self.request, 0, encode_omnikv_frame(t_pkt))
                        elif op == OP_GET_LANDMARKS:
                            (req_id,) = struct.unpack("<I", payload)
                            with parent._lock:
                                pkt = parent._store[req_id]
                            lm = pkt.extract_phase1_landmarks()
                            _send_msg(self.request, 0, encode_omnikv_frame(lm))
                        elif op == OP_PULL_SPARSE_PAGES:
                            req_id, dst_lay, L, H_kv, K = struct.unpack("<IIIII", payload[:20])
                            idx = np.frombuffer(payload[20:], dtype=np.int32).reshape(L, H_kv, K)
                            with parent._lock:
                                pkt = parent._store[req_id]
                            sp = pkt.extract_phase2_sparse_pages(idx, dst_layout=KvLayout(dst_lay))
                            _send_msg(self.request, 0, encode_omnikv_frame(sp))
                        else:
                            _send_msg(self.request, 255, f"Unknown op {op}".encode())
                    except Exception as e:
                        _send_msg(self.request, 255, str(e).encode())

        return _Handler


class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class OmniKVStoreClient:
    """Persistent TCP client used by Decode workers to pull OmniKV Full or Two-Phase Sparse Pages."""

    def __init__(self, host: str, port: int, timeout: float = 30.0):
        self.host = host
        self.port = port
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    def __enter__(self) -> "OmniKVStoreClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def fetch_full(self, request_id: int, dst_layout: KvLayout) -> tuple[OmniKVPacket, WireTransferStats]:
        t0 = time.perf_counter()
        req = struct.pack("<II", request_id, int(dst_layout))
        _send_msg(self._sock, OP_GET_FULL, req)
        status, raw = _recv_msg(self._sock)
        if status != 0:
            raise RuntimeError(f"OmniKV GET_FULL error: {raw.decode(errors='replace')}")
        pkt = decode_omnikv_frame(raw, verify_crc=True)
        ms = (time.perf_counter() - t0) * 1e3
        gbps = (len(raw) / 1e9) / max(ms / 1e3, 1e-9)
        return pkt, WireTransferStats("omnikv_full_i8", len(raw), len(raw), 0, ms, gbps)

    def fetch_landmarks(self, request_id: int) -> tuple[OmniKVLandmarksPacket, int, float]:
        t0 = time.perf_counter()
        _send_msg(self._sock, OP_GET_LANDMARKS, struct.pack("<I", request_id))
        status, raw = _recv_msg(self._sock)
        if status != 0:
            raise RuntimeError(f"OmniKV GET_LANDMARKS error: {raw.decode(errors='replace')}")
        lm = decode_omnikv_frame(raw, verify_crc=True)
        ms = (time.perf_counter() - t0) * 1e3
        return lm, len(raw), ms

    def pull_sparse_pages(
        self,
        request_id: int,
        selected_pages: np.ndarray,  # [L, H_kv, K] int32
        dst_layout: KvLayout,
    ) -> tuple[OmniKVSparsePagesPacket, int, float]:
        t0 = time.perf_counter()
        sel = np.ascontiguousarray(selected_pages, dtype=np.int32)
        L, H_kv, K = sel.shape
        req = struct.pack("<IIIII", request_id, int(dst_layout), L, H_kv, K) + sel.tobytes()
        _send_msg(self._sock, OP_PULL_SPARSE_PAGES, req)
        status, raw = _recv_msg(self._sock)
        if status != 0:
            raise RuntimeError(f"OmniKV PULL_SPARSE_PAGES error: {raw.decode(errors='replace')}")
        sp = decode_omnikv_frame(raw, verify_crc=True)
        ms = (time.perf_counter() - t0) * 1e3
        return sp, len(raw) + len(req), ms
