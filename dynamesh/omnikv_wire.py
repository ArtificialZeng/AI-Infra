"""OmniKV Universal Cross-Accelerator Wire Protocol (v1).

Provides zero-copy binary framing (`OMNK` header + Rust IEEE CRC32) for lossless Dual-Smoothed
INT8 KV transfer across heterogeneous accelerators (TPU v5e/v6e <-> CUDA GPU <-> Huawei Ascend
910B/910C Fractal-NZ <-> Apple Silicon / CPU) in three modes:
  1. FULL_KV       : Full Dual-Smoothed INT8 K/V pages + sub-block landmarks + active BF16 tail (2x smaller than BF16)
  2. LANDMARK_ONLY : Phase 1 of Two-Phase Sparse-Pull — sends ONLY 6% landmarks + active tail + channel stats!
  3. SPARSE_PAGES  : Phase 2 of Two-Phase Sparse-Pull — sends ONLY the router-selected Top-K INT8 pages!
"""
from __future__ import annotations

import enum
import struct
from dataclasses import dataclass

import numpy as np

from dynamesh.core_ffi import KvLayout, crc32_ieee, transcode_kv_i8

OMNK_MAGIC = b"OMNK"
OMNK_VERSION = 1
HEADER_FMT = "<4sHHIIIIIIIIIIII"  # 4 + 2 + 2 + 12*4 = 56 bytes (full 32-bit tail_len & next_token_id)
HEADER_SIZE = struct.calcsize(HEADER_FMT)


class OmniKVFlags(enum.IntEnum):
    FULL_KV = 1
    LANDMARK_ONLY = 2
    SPARSE_PAGES = 3


@dataclass
class OmniKVPacket:
    """Complete self-describing cross-accelerator KV state for 1 sequence across L layers.

    Universal canonical precision:
      - Historical full blocks (P * 128 tokens): Dual-Smoothed INT8 (`k_i8`, `v_i8`)
      - Per-block K scale (`sk_blk`: float32 [L, H_kv, P]), per-channel V scale (`sv`: float32 [L, H_kv, D])
      - Per-head channel means (`k_mean`, `v_mean`: float32 [L, H_kv, D]) — guarantees exact softmax invariance
        and exact epilogue bias restoration on ANY receiving chip (TPU / CUDA / Ascend / Metal)!
      - Compact Sub-Block Landmarks (`k_lm_mu`, `k_lm_rad`: float16 [L, H_kv, P, sub_k, D])
      - Active unaligned tail (< 128 tokens) in float16 (`k_tail`, `v_tail`: float16 [L, H_kv, tail_len, D])
    """
    request_id: int
    seq_len: int
    num_layers: int
    h_kv: int
    num_pages: int
    page_tokens: int
    head_dim: int
    sub_k: int
    layout: KvLayout
    k_i8: np.ndarray        # [L, ...] int8 in `layout`
    v_i8: np.ndarray        # [L, ...] int8 in `layout`
    sk_blk: np.ndarray      # [L, H_kv, P] float32
    sv: np.ndarray          # [L, H_kv, D] float32
    k_mean: np.ndarray      # [L, H_kv, D] float32
    v_mean: np.ndarray      # [L, H_kv, D] float32
    k_lm_mu: np.ndarray     # [L, H_kv, P, sub_k, D] float16
    k_lm_rad: np.ndarray    # [L, H_kv, P, sub_k, D] float16
    k_tail: np.ndarray      # [L, H_kv, tail_len, D] float16
    v_tail: np.ndarray      # [L, H_kv, tail_len, D] float16
    next_token_id: int = 0

    def transcode_to(self, dst_layout: KvLayout, use_rust: bool = True) -> "OmniKVPacket":
        """Transcode all L layers of INT8 K and V directly into `dst_layout` via Rust SIMD."""
        if self.layout == dst_layout:
            return self
        k_layers = []
        v_layers = []
        for li in range(self.num_layers):
            k_layers.append(transcode_kv_i8(
                self.k_i8[li], self.layout, dst_layout,
                h_kv=self.h_kv, num_pages=self.num_pages, page_tokens=self.page_tokens, head_dim=self.head_dim,
                use_rust=use_rust,
            ))
            v_layers.append(transcode_kv_i8(
                self.v_i8[li], self.layout, dst_layout,
                h_kv=self.h_kv, num_pages=self.num_pages, page_tokens=self.page_tokens, head_dim=self.head_dim,
                use_rust=use_rust,
            ))
        return OmniKVPacket(
            request_id=self.request_id, seq_len=self.seq_len, num_layers=self.num_layers,
            h_kv=self.h_kv, num_pages=self.num_pages, page_tokens=self.page_tokens,
            head_dim=self.head_dim, sub_k=self.sub_k, layout=dst_layout,
            k_i8=np.stack(k_layers, axis=0), v_i8=np.stack(v_layers, axis=0),
            sk_blk=self.sk_blk, sv=self.sv, k_mean=self.k_mean, v_mean=self.v_mean,
            k_lm_mu=self.k_lm_mu, k_lm_rad=self.k_lm_rad,
            k_tail=self.k_tail, v_tail=self.v_tail, next_token_id=self.next_token_id,
        )

    def extract_phase1_landmarks(self) -> "OmniKVLandmarksPacket":
        """Extract ONLY the ~6% sub-block landmarks + channel stats + active tail for Phase 1 Sparse-Pull!"""
        return OmniKVLandmarksPacket(
            request_id=self.request_id, seq_len=self.seq_len, num_layers=self.num_layers,
            h_kv=self.h_kv, num_pages=self.num_pages, page_tokens=self.page_tokens,
            head_dim=self.head_dim, sub_k=self.sub_k,
            sk_blk=self.sk_blk, sv=self.sv, k_mean=self.k_mean, v_mean=self.v_mean,
            k_lm_mu=self.k_lm_mu, k_lm_rad=self.k_lm_rad,
            k_tail=self.k_tail, v_tail=self.v_tail, next_token_id=self.next_token_id,
        )

    def extract_phase2_sparse_pages(self, selected_pages: np.ndarray, dst_layout: KvLayout | None = None) -> "OmniKVSparsePagesPacket":
        """Slice ONLY router-selected `selected_pages` ([L, H_kv, K] int32) for Phase 2 Sparse-Pull!

        Canonicalizes to `TPU_PALLAS_128` before indexing if needed, then optionally transcodes
        only the tiny K active pages into `dst_layout`!
        """
        sel = np.asarray(selected_pages, dtype=np.int32)
        L, H_kv, K = sel.shape
        assert L == self.num_layers and H_kv == self.h_kv
        src = self.transcode_to(KvLayout.TPU_PALLAS_128) if self.layout != KvLayout.TPU_PALLAS_128 else self
        # Gather [L, H_kv, K, page_tokens, D]
        k_sel = np.empty((L, H_kv, K, self.page_tokens, self.head_dim), dtype=np.int8)
        v_sel = np.empty((L, H_kv, K, self.page_tokens, self.head_dim), dtype=np.int8)
        sk_sel = np.empty((L, H_kv, K), dtype=np.float32)
        for li in range(L):
            for h in range(H_kv):
                ids = sel[li, h]
                k_sel[li, h] = src.k_i8[li, h, ids]
                v_sel[li, h] = src.v_i8[li, h, ids]
                sk_sel[li, h] = src.sk_blk[li, h, ids]

        out_layout = dst_layout if dst_layout is not None else KvLayout.TPU_PALLAS_128
        if out_layout != KvLayout.TPU_PALLAS_128:
            k_out = np.stack([
                transcode_kv_i8(k_sel[li], KvLayout.TPU_PALLAS_128, out_layout,
                                h_kv=H_kv, num_pages=K, page_tokens=self.page_tokens, head_dim=self.head_dim)
                for li in range(L)
            ], axis=0)
            v_out = np.stack([
                transcode_kv_i8(v_sel[li], KvLayout.TPU_PALLAS_128, out_layout,
                                h_kv=H_kv, num_pages=K, page_tokens=self.page_tokens, head_dim=self.head_dim)
                for li in range(L)
            ], axis=0)
        else:
            k_out, v_out = k_sel, v_sel

        return OmniKVSparsePagesPacket(
            request_id=self.request_id, num_layers=L, h_kv=H_kv, k_pages=K,
            page_tokens=self.page_tokens, head_dim=self.head_dim, layout=out_layout,
            page_indices=sel, k_i8=k_out, v_i8=v_out, sk_blk=sk_sel,
        )


@dataclass
class OmniKVLandmarksPacket:
    """Phase 1 of Two-Phase Sparse-Pull (~6% of BF16 Dense KV size)."""
    request_id: int
    seq_len: int
    num_layers: int
    h_kv: int
    num_pages: int
    page_tokens: int
    head_dim: int
    sub_k: int
    sk_blk: np.ndarray      # [L, H_kv, P] float32
    sv: np.ndarray          # [L, H_kv, D] float32
    k_mean: np.ndarray      # [L, H_kv, D] float32
    v_mean: np.ndarray      # [L, H_kv, D] float32
    k_lm_mu: np.ndarray     # [L, H_kv, P, sub_k, D] float16
    k_lm_rad: np.ndarray    # [L, H_kv, P, sub_k, D] float16
    k_tail: np.ndarray      # [L, H_kv, tail_len, D] float16
    v_tail: np.ndarray      # [L, H_kv, tail_len, D] float16
    next_token_id: int = 0


@dataclass
class OmniKVSparsePagesPacket:
    """Phase 2 of Two-Phase Sparse-Pull (ONLY Top-K router-selected INT8 pages!)."""
    request_id: int
    num_layers: int
    h_kv: int
    k_pages: int
    page_tokens: int
    head_dim: int
    layout: KvLayout
    page_indices: np.ndarray  # [L, H_kv, K] int32
    k_i8: np.ndarray          # [L, ...] int8 in `layout`
    v_i8: np.ndarray          # [L, ...] int8 in `layout`
    sk_blk: np.ndarray        # [L, H_kv, K] float32


def encode_omnikv_frame(pkt: OmniKVPacket | OmniKVLandmarksPacket | OmniKVSparsePagesPacket) -> bytes:
    """Serialize any OmniKV packet into a zero-overhead binary wire frame with Rust IEEE CRC32."""
    parts: list[bytes] = []
    if isinstance(pkt, OmniKVPacket):
        flag = OmniKVFlags.FULL_KV
        tail_len = int(pkt.k_tail.shape[2])
        for a in (pkt.k_i8, pkt.v_i8, pkt.sk_blk, pkt.sv, pkt.k_mean, pkt.v_mean, pkt.k_lm_mu, pkt.k_lm_rad, pkt.k_tail, pkt.v_tail):
            parts.append(np.ascontiguousarray(a).tobytes())
        payload = b"".join(parts)
        crc = crc32_ieee(payload)
        hdr = struct.pack(
            HEADER_FMT, OMNK_MAGIC, OMNK_VERSION, int(flag),
            pkt.request_id, pkt.seq_len, pkt.num_layers, pkt.h_kv, pkt.num_pages,
            pkt.page_tokens, pkt.head_dim, pkt.sub_k, int(pkt.layout),
            tail_len, int(pkt.next_token_id), crc,
        )
        return hdr + payload

    if isinstance(pkt, OmniKVLandmarksPacket):
        flag = OmniKVFlags.LANDMARK_ONLY
        tail_len = int(pkt.k_tail.shape[2])
        for a in (pkt.sk_blk, pkt.sv, pkt.k_mean, pkt.v_mean, pkt.k_lm_mu, pkt.k_lm_rad, pkt.k_tail, pkt.v_tail):
            parts.append(np.ascontiguousarray(a).tobytes())
        payload = b"".join(parts)
        crc = crc32_ieee(payload)
        hdr = struct.pack(
            HEADER_FMT, OMNK_MAGIC, OMNK_VERSION, int(flag),
            pkt.request_id, pkt.seq_len, pkt.num_layers, pkt.h_kv, pkt.num_pages,
            pkt.page_tokens, pkt.head_dim, pkt.sub_k, int(KvLayout.TPU_PALLAS_128),
            tail_len, int(pkt.next_token_id), crc,
        )
        return hdr + payload

    if isinstance(pkt, OmniKVSparsePagesPacket):
        flag = OmniKVFlags.SPARSE_PAGES
        for a in (pkt.page_indices, pkt.k_i8, pkt.v_i8, pkt.sk_blk):
            parts.append(np.ascontiguousarray(a).tobytes())
        payload = b"".join(parts)
        crc = crc32_ieee(payload)
        hdr = struct.pack(
            HEADER_FMT, OMNK_MAGIC, OMNK_VERSION, int(flag),
            pkt.request_id, 0, pkt.num_layers, pkt.h_kv, pkt.k_pages,
            pkt.page_tokens, pkt.head_dim, 0, int(pkt.layout), 0, 0, crc,
        )
        return hdr + payload

    raise TypeError(f"Unsupported packet type: {type(pkt)}")


def decode_omnikv_frame(raw: bytes | memoryview, verify_crc: bool = True):
    """Deserialize and CRC32-verify an OmniKV binary wire frame."""
    mv = memoryview(raw)
    magic, ver, flag, req_id, seq_len, L, H_kv, P, pt, D, sub_k, lay_i, tail_len, next_tok, crc_exp = struct.unpack(
        HEADER_FMT, mv[:HEADER_SIZE]
    )
    if magic != OMNK_MAGIC or ver != OMNK_VERSION:
        raise ValueError(f"Invalid OmniKV frame header: magic={magic!r}, ver={ver}")
    payload = mv[HEADER_SIZE:]
    if verify_crc:
        crc_got = crc32_ieee(payload)
        if crc_got != crc_exp:
            raise ValueError(f"OmniKV CRC32 mismatch: expected {crc_exp:#x}, got {crc_got:#x}")

    layout = KvLayout(lay_i)
    from dynamesh.core_ffi import _layout_shape
    kv_layer_shape = _layout_shape(layout, H_kv, P, pt, D)
    off = 0

    def take(shape, dtype):
        nonlocal off
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        arr = np.frombuffer(payload[off : off + nbytes], dtype=dtype).reshape(shape).copy()
        off += nbytes
        return arr

    if flag == OmniKVFlags.FULL_KV:
        k_i8 = take((L, *kv_layer_shape), np.int8)
        v_i8 = take((L, *kv_layer_shape), np.int8)
        sk_blk = take((L, H_kv, P), np.float32)
        sv = take((L, H_kv, D), np.float32)
        k_mean = take((L, H_kv, D), np.float32)
        v_mean = take((L, H_kv, D), np.float32)
        k_lm_mu = take((L, H_kv, P, sub_k, D), np.float16)
        k_lm_rad = take((L, H_kv, P, sub_k, D), np.float16)
        k_tail = take((L, H_kv, tail_len, D), np.float16)
        v_tail = take((L, H_kv, tail_len, D), np.float16)
        return OmniKVPacket(
            req_id, seq_len, L, H_kv, P, pt, D, sub_k, layout,
            k_i8, v_i8, sk_blk, sv, k_mean, v_mean, k_lm_mu, k_lm_rad, k_tail, v_tail, next_tok,
        )

    if flag == OmniKVFlags.LANDMARK_ONLY:
        sk_blk = take((L, H_kv, P), np.float32)
        sv = take((L, H_kv, D), np.float32)
        k_mean = take((L, H_kv, D), np.float32)
        v_mean = take((L, H_kv, D), np.float32)
        k_lm_mu = take((L, H_kv, P, sub_k, D), np.float16)
        k_lm_rad = take((L, H_kv, P, sub_k, D), np.float16)
        k_tail = take((L, H_kv, tail_len, D), np.float16)
        v_tail = take((L, H_kv, tail_len, D), np.float16)
        return OmniKVLandmarksPacket(
            req_id, seq_len, L, H_kv, P, pt, D, sub_k,
            sk_blk, sv, k_mean, v_mean, k_lm_mu, k_lm_rad, k_tail, v_tail, next_tok,
        )

    if flag == OmniKVFlags.SPARSE_PAGES:
        p_idx = take((L, H_kv, P), np.int32)
        k_i8 = take((L, *kv_layer_shape), np.int8)
        v_i8 = take((L, *kv_layer_shape), np.int8)
        sk_blk = take((L, H_kv, P), np.float32)
        return OmniKVSparsePagesPacket(req_id, L, H_kv, P, pt, D, layout, p_idx, k_i8, v_i8, sk_blk)

    raise ValueError(f"Unknown OmniKV flag: {flag}")
