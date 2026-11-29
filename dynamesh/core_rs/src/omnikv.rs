//! OmniKV Wire Protocol & Multi-Core Cache-Blocked SIMD Multi-Vendor Hardware Layout Transcoder.
//!
//! Translates Dual-Smoothed INT8 KV caches bit-exactly across incompatible accelerator layouts:
//!   - Layout 0: `TpuPallas128`      -> [H_kv, P, 128, D]                 (Cloud TPU v5e/v6e MXU 8x128)
//!   - Layout 1: `CudaNhd16`         -> [P*8, 16, H_kv, D]                (NVIDIA vLLM/SGLang/FlashInfer)
//!   - Layout 2: `AscendFractalNz16` -> [P, H_kv, D/16, 128, 16]          (Huawei Ascend 910B/910C NZ-16)
//!   - Layout 3: `AscendFractalNz32` -> [P, H_kv, D/32, 128, 32]          (Huawei Ascend INT8 Cube NZ-32)
//!   - Layout 4: `LinearBhsd`        -> [H_kv, P*128, D]                  (Apple Silicon / CPU contiguous)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum KvLayout {
    TpuPallas128 = 0,
    CudaNhd16 = 1,
    AscendFractalNz16 = 2,
    AscendFractalNz32 = 3,
    LinearBhsd = 4,
}

impl KvLayout {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::TpuPallas128),
            1 => Some(Self::CudaNhd16),
            2 => Some(Self::AscendFractalNz16),
            3 => Some(Self::AscendFractalNz32),
            4 => Some(Self::LinearBhsd),
            _ => None,
        }
    }
}

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32_TABLE: [u32; 256] = make_crc32_table();

/// Table-driven IEEE CRC32 for high-throughput OmniKV wire-packet integrity verification.
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ (b as u32)) & 0xFF) as usize];
    }
    !crc
}

#[inline(always)]
fn par_threads(work_bytes: usize, items: usize) -> usize {
    if work_bytes < 512 * 1024 || items < 2 {
        return 1;
    }
    let avail = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    avail.min(8).min(items)
}

#[inline(always)]
fn elem_offset(
    layout: KvLayout,
    h: usize,
    p: usize,
    t: usize,
    d: usize,
    h_kv: usize,
    num_pages: usize,
    page_tokens: usize,
    head_dim: usize,
) -> usize {
    match layout {
        KvLayout::TpuPallas128 => ((h * num_pages + p) * page_tokens + t) * head_dim + d,
        KvLayout::CudaNhd16 => {
            let sub_pages_per_blk = page_tokens >> 4;
            let sp = p * sub_pages_per_blk + (t >> 4);
            let st = t & 15;
            (((sp * 16 + st) * h_kv) + h) * head_dim + d
        }
        KvLayout::AscendFractalNz16 => {
            let c1_dim = head_dim >> 4;
            let c1 = d >> 4;
            let c0 = d & 15;
            ((((p * h_kv + h) * c1_dim + c1) * page_tokens + t) << 4) + c0
        }
        KvLayout::AscendFractalNz32 => {
            let c1_dim = head_dim >> 5;
            let c1 = d >> 5;
            let c0 = d & 31;
            ((((p * h_kv + h) * c1_dim + c1) * page_tokens + t) << 5) + c0
        }
        KvLayout::LinearBhsd => (h * (num_pages * page_tokens) + p * page_tokens + t) * head_dim + d,
    }
}

/// Bit-exact, sequential-write, multi-core SIMD INT8 KV layout transcoder across ALL 5 layouts.
pub fn transcode_kv_i8(
    src: &[i8],
    dst: &mut [i8],
    src_layout: KvLayout,
    dst_layout: KvLayout,
    h_kv: usize,
    num_pages: usize,
    page_tokens: usize,
    head_dim: usize,
) {
    let total = h_kv * num_pages * page_tokens * head_dim;
    assert_eq!(src.len(), total, "src length mismatch");
    assert_eq!(dst.len(), total, "dst length mismatch");
    if total == 0 {
        return;
    }
    assert_eq!(page_tokens % 16, 0, "page_tokens must be a multiple of 16");
    assert_eq!(head_dim % 32, 0, "head_dim must be a multiple of 32");

    if src_layout == dst_layout
        || matches!(
            (src_layout, dst_layout),
            (KvLayout::TpuPallas128, KvLayout::LinearBhsd) | (KvLayout::LinearBhsd, KvLayout::TpuPallas128)
        )
    {
        dst.copy_from_slice(src);
        return;
    }

    let page_elems_1h = page_tokens * head_dim;
    let page_elems_allh = h_kv * page_elems_1h;

    // Fast Path 1: TPU/Linear -> CUDA NHD-16 (100% SEQUENTIAL writes to dst, multi-core over pages!)
    // Notice `sp * 16 + st == p * page_tokens + t`, so CUDA_NHD_16 is simply `[P, T, H_kv, D]`!
    if matches!(src_layout, KvLayout::TpuPallas128 | KvLayout::LinearBhsd) && dst_layout == KvLayout::CudaNhd16 {
        let nt = par_threads(total, num_pages);
        let pages_per_chunk = (num_pages + nt - 1) / nt;
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(pages_per_chunk * page_elems_allh).enumerate() {
                let p_start = ci * pages_per_chunk;
                let p_count = dst_chunk.len() / page_elems_allh;
                scope.spawn(move || {
                    for lp in 0..p_count {
                        let p = p_start + lp;
                        let d_page_base = lp * page_elems_allh;
                        for t in 0..page_tokens {
                            let d_row_base = d_page_base + t * h_kv * head_dim;
                            for h in 0..h_kv {
                                let s_off = ((h * num_pages + p) * page_tokens + t) * head_dim;
                                let d_off = d_row_base + h * head_dim;
                                dst_chunk[d_off..d_off + head_dim]
                                    .copy_from_slice(&src[s_off..s_off + head_dim]);
                            }
                        }
                    }
                });
            }
        });
        return;
    }

    // Fast Path 2: CUDA NHD-16 -> TPU/Linear (100% SEQUENTIAL writes to dst, multi-core over (h, p)!)
    if src_layout == KvLayout::CudaNhd16 && matches!(dst_layout, KvLayout::TpuPallas128 | KvLayout::LinearBhsd) {
        let total_hp = h_kv * num_pages;
        let nt = par_threads(total, total_hp);
        let hp_per_chunk = (total_hp + nt - 1) / nt;
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(hp_per_chunk * page_elems_1h).enumerate() {
                let hp_start = ci * hp_per_chunk;
                let hp_count = dst_chunk.len() / page_elems_1h;
                scope.spawn(move || {
                    for lhp in 0..hp_count {
                        let hp = hp_start + lhp;
                        let h = hp / num_pages;
                        let p = hp % num_pages;
                        let d_blk = lhp * page_elems_1h;
                        let s_page_base = p * page_elems_allh + h * head_dim;
                        for t in 0..page_tokens {
                            let s_off = s_page_base + t * h_kv * head_dim;
                            let d_off = d_blk + t * head_dim;
                            dst_chunk[d_off..d_off + head_dim]
                                .copy_from_slice(&src[s_off..s_off + head_dim]);
                        }
                    }
                });
            }
        });
        return;
    }

    // Fast Path 3: TPU/Linear -> Ascend Fractal NZ-16 / NZ-32 (multi-core sequential writes per page!)
    if matches!(src_layout, KvLayout::TpuPallas128 | KvLayout::LinearBhsd)
        && matches!(dst_layout, KvLayout::AscendFractalNz16 | KvLayout::AscendFractalNz32)
    {
        let c0 = if dst_layout == KvLayout::AscendFractalNz32 { 32 } else { 16 };
        let c1_dim = head_dim / c0;
        let nt = par_threads(total, num_pages);
        let pages_per_chunk = (num_pages + nt - 1) / nt;
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(pages_per_chunk * page_elems_allh).enumerate() {
                let p_start = ci * pages_per_chunk;
                let p_count = dst_chunk.len() / page_elems_allh;
                scope.spawn(move || {
                    for lp in 0..p_count {
                        let p = p_start + lp;
                        for h in 0..h_kv {
                            let s_blk = (h * num_pages + p) * page_elems_1h;
                            let d_blk = (lp * h_kv + h) * page_elems_1h;
                            for c1 in 0..c1_dim {
                                let d_c1_base = d_blk + c1 * page_tokens * c0;
                                let s_c1_off = c1 * c0;
                                for t in 0..page_tokens {
                                    let s_off = s_blk + t * head_dim + s_c1_off;
                                    let d_off = d_c1_base + t * c0;
                                    dst_chunk[d_off..d_off + c0].copy_from_slice(&src[s_off..s_off + c0]);
                                }
                            }
                        }
                    }
                });
            }
        });
        return;
    }

    // Fast Path 4: Ascend Fractal NZ-16 / NZ-32 -> TPU/Linear (multi-core over (h, p)!)
    if matches!(src_layout, KvLayout::AscendFractalNz16 | KvLayout::AscendFractalNz32)
        && matches!(dst_layout, KvLayout::TpuPallas128 | KvLayout::LinearBhsd)
    {
        let c0 = if src_layout == KvLayout::AscendFractalNz32 { 32 } else { 16 };
        let c1_dim = head_dim / c0;
        let total_hp = h_kv * num_pages;
        let nt = par_threads(total, total_hp);
        let hp_per_chunk = (total_hp + nt - 1) / nt;
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(hp_per_chunk * page_elems_1h).enumerate() {
                let hp_start = ci * hp_per_chunk;
                let hp_count = dst_chunk.len() / page_elems_1h;
                scope.spawn(move || {
                    for lhp in 0..hp_count {
                        let hp = hp_start + lhp;
                        let h = hp / num_pages;
                        let p = hp % num_pages;
                        let s_blk = (p * h_kv + h) * page_elems_1h;
                        let d_blk = lhp * page_elems_1h;
                        for t in 0..page_tokens {
                            let d_row = d_blk + t * head_dim;
                            for c1 in 0..c1_dim {
                                let s_off = s_blk + (c1 * page_tokens + t) * c0;
                                let d_off = d_row + c1 * c0;
                                dst_chunk[d_off..d_off + c0].copy_from_slice(&src[s_off..s_off + c0]);
                            }
                        }
                    }
                });
            }
        });
        return;
    }

    // Fast Path 5: CUDA NHD-16 -> Ascend Fractal NZ-16 / NZ-32 (direct 1-pass multi-core!)
    if src_layout == KvLayout::CudaNhd16
        && matches!(dst_layout, KvLayout::AscendFractalNz16 | KvLayout::AscendFractalNz32)
    {
        let c0 = if dst_layout == KvLayout::AscendFractalNz32 { 32 } else { 16 };
        let c1_dim = head_dim / c0;
        let nt = par_threads(total, num_pages);
        let pages_per_chunk = (num_pages + nt - 1) / nt;
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(pages_per_chunk * page_elems_allh).enumerate() {
                let p_start = ci * pages_per_chunk;
                let p_count = dst_chunk.len() / page_elems_allh;
                scope.spawn(move || {
                    for lp in 0..p_count {
                        let p = p_start + lp;
                        let s_page = p * page_elems_allh;
                        for h in 0..h_kv {
                            let d_blk = (lp * h_kv + h) * page_elems_1h;
                            let s_h_off = s_page + h * head_dim;
                            for c1 in 0..c1_dim {
                                let d_c1_base = d_blk + c1 * page_tokens * c0;
                                let s_c1 = s_h_off + c1 * c0;
                                for t in 0..page_tokens {
                                    let s_off = s_c1 + t * h_kv * head_dim;
                                    let d_off = d_c1_base + t * c0;
                                    dst_chunk[d_off..d_off + c0].copy_from_slice(&src[s_off..s_off + c0]);
                                }
                            }
                        }
                    }
                });
            }
        });
        return;
    }

    // Fast Path 6: Ascend Fractal NZ-16 / NZ-32 -> CUDA NHD-16 (direct 1-pass multi-core!)
    if matches!(src_layout, KvLayout::AscendFractalNz16 | KvLayout::AscendFractalNz32)
        && dst_layout == KvLayout::CudaNhd16
    {
        let c0 = if src_layout == KvLayout::AscendFractalNz32 { 32 } else { 16 };
        let c1_dim = head_dim / c0;
        let nt = par_threads(total, num_pages);
        let pages_per_chunk = (num_pages + nt - 1) / nt;
        std::thread::scope(|scope| {
            for (ci, dst_chunk) in dst.chunks_mut(pages_per_chunk * page_elems_allh).enumerate() {
                let p_start = ci * pages_per_chunk;
                let p_count = dst_chunk.len() / page_elems_allh;
                scope.spawn(move || {
                    for lp in 0..p_count {
                        let p = p_start + lp;
                        let d_page = lp * page_elems_allh;
                        for t in 0..page_tokens {
                            let d_row = d_page + t * h_kv * head_dim;
                            for h in 0..h_kv {
                                let s_blk = (p * h_kv + h) * page_elems_1h;
                                let d_h = d_row + h * head_dim;
                                for c1 in 0..c1_dim {
                                    let s_off = s_blk + (c1 * page_tokens + t) * c0;
                                    let d_off = d_h + c1 * c0;
                                    dst_chunk[d_off..d_off + c0].copy_from_slice(&src[s_off..s_off + c0]);
                                }
                            }
                        }
                    }
                });
            }
        });
        return;
    }

    // General path (e.g. Ascend NZ-16 <-> Ascend NZ-32): 16-byte SIMD vector copies
    let c16 = head_dim >> 4;
    for p in 0..num_pages {
        for h in 0..h_kv {
            for t in 0..page_tokens {
                for g in 0..c16 {
                    let d0 = g << 4;
                    let so = elem_offset(src_layout, h, p, t, d0, h_kv, num_pages, page_tokens, head_dim);
                    let do_ = elem_offset(dst_layout, h, p, t, d0, h_kv, num_pages, page_tokens, head_dim);
                    dst[do_..do_ + 16].copy_from_slice(&src[so..so + 16]);
                }
            }
        }
    }
}

/// Wire byte comparison for a single request across `num_layers`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct WireBudgetReport {
    pub bf16_dense_bytes: u64,
    pub omnikv_full_i8_bytes: u64,
    pub omnikv_landmarks_bytes: u64,
    pub omnikv_sparse_pull_bytes: u64,
    pub reduction_full_i8: f64,
    pub reduction_sparse_pull: f64,
}

pub fn compute_wire_budget(
    num_layers: usize,
    h_kv: usize,
    num_pages: usize,
    page_tokens: usize,
    head_dim: usize,
    sparse_k: usize,
    sub_k: usize,
) -> WireBudgetReport {
    let l = num_layers as u64;
    let h = h_kv as u64;
    let p = num_pages as u64;
    let pt = page_tokens as u64;
    let d = head_dim as u64;
    let k_eff = (sparse_k.min(num_pages)) as u64;
    let sk = sub_k as u64;

    let bf16_dense = l * 2 * h * p * pt * d * 2;
    let meta_per_layer = h * (3 * d * 4 + p * 4);
    let landmarks = l * (h * p * sk * 2 * d * 2 + meta_per_layer);
    let full_i8 = l * (2 * h * p * pt * d) + landmarks;
    let sparse_pull = landmarks + l * (2 * h * k_eff * pt * d);

    WireBudgetReport {
        bf16_dense_bytes: bf16_dense,
        omnikv_full_i8_bytes: full_i8,
        omnikv_landmarks_bytes: landmarks,
        omnikv_sparse_pull_bytes: sparse_pull,
        reduction_full_i8: bf16_dense as f64 / full_i8.max(1) as f64,
        reduction_sparse_pull: bf16_dense as f64 / sparse_pull.max(1) as f64,
    }
}
