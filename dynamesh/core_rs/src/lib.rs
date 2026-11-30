//! DynaMesh Core: Lock-Free Rust Heterogeneous Sparse-Radix Control Plane,
//! OmniKV SIMD Layout Transcoder (TPU / CUDA / Ascend Fractal-NZ / Metal),
//! and Roofline Disaggregation Scheduler with zero-copy C-ABI bindings.

pub mod omnikv;
pub mod radix;
pub mod scheduler;

use std::slice;

use omnikv::{compute_wire_budget, crc32_ieee, transcode_kv_i8, KvLayout, WireBudgetReport};
use radix::{RadixStats, SparseRadixTree};
use scheduler::{plan_heterogeneous_route, RouteDecision, RouteRequestSpec, WorkerHardwareSpec};

// ============================================================================
// C-ABI Exports for Zero-Overhead Python Integration
// ============================================================================

#[no_mangle]
pub extern "C" fn dynamesh_radix_new(page_tokens: u32) -> *mut SparseRadixTree {
    Box::into_raw(Box::new(SparseRadixTree::new(page_tokens as usize)))
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_radix_free(ptr: *mut SparseRadixTree) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_radix_insert(
    ptr: *mut SparseRadixTree,
    tokens_ptr: *const i32,
    num_tokens: u32,
    pages_ptr: *const u32,
    num_pages: u32,
    worker_id: u32,
    has_landmarks: u32,
) -> u32 {
    let tree = &mut *ptr;
    let tokens = slice::from_raw_parts(tokens_ptr, num_tokens as usize);
    let pages = slice::from_raw_parts(pages_ptr, num_pages as usize);
    let (matched, _) = tree.insert(tokens, pages, worker_id, has_landmarks != 0);
    matched as u32
}

#[repr(C)]
pub struct CPrefixMatchResult {
    pub matched_tokens: u32,
    pub local_tokens: u32,
    pub remote_tokens: u32,
    pub num_pages: u32,
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_radix_match(
    ptr: *mut SparseRadixTree,
    tokens_ptr: *const i32,
    num_tokens: u32,
    preferred_worker: u32,
    out_pages: *mut u32,
    out_owners: *mut u32,
    out_has_lm: *mut u8,
    max_pages: u32,
) -> CPrefixMatchResult {
    let tree = &mut *ptr;
    let tokens = slice::from_raw_parts(tokens_ptr, num_tokens as usize);
    let cap = max_pages as usize;
    let (matched_tokens, local_tokens, remote_tokens, written) = if !out_pages.is_null() && !out_owners.is_null() && !out_has_lm.is_null() && cap > 0 {
        let op = slice::from_raw_parts_mut(out_pages, cap);
        let oo = slice::from_raw_parts_mut(out_owners, cap);
        let ol = slice::from_raw_parts_mut(out_has_lm, cap);
        tree.match_prefix_into(tokens, preferred_worker, op, oo, ol)
    } else {
        tree.match_prefix_into(tokens, preferred_worker, &mut [], &mut [], &mut [])
    };
    CPrefixMatchResult {
        matched_tokens: matched_tokens as u32,
        local_tokens: local_tokens as u32,
        remote_tokens: remote_tokens as u32,
        num_pages: written as u32,
    }
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_radix_evict(
    ptr: *mut SparseRadixTree,
    worker_id: u32,
    target_pages: u32,
    out_evicted: *mut u32,
    max_out: u32,
) -> u32 {
    let tree = &mut *ptr;
    let ev = tree.evict_lru_for_worker(worker_id, target_pages as usize);
    let n = ev.len().min(max_out as usize);
    if !out_evicted.is_null() && n > 0 {
        let dst = slice::from_raw_parts_mut(out_evicted, n);
        dst.copy_from_slice(&ev[..n]);
    }
    n as u32
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_radix_stats(ptr: *const SparseRadixTree) -> RadixStats {
    (&*ptr).stats()
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_transcode_kv_i8(
    src_ptr: *const i8,
    dst_ptr: *mut i8,
    src_layout: u32,
    dst_layout: u32,
    h_kv: u32,
    num_pages: u32,
    page_tokens: u32,
    head_dim: u32,
) -> i32 {
    let sl = match KvLayout::from_u32(src_layout) {
        Some(x) => x,
        None => return -1,
    };
    let dl = match KvLayout::from_u32(dst_layout) {
        Some(x) => x,
        None => return -2,
    };
    let total = (h_kv as usize) * (num_pages as usize) * (page_tokens as usize) * (head_dim as usize);
    let src = slice::from_raw_parts(src_ptr, total);
    let dst = slice::from_raw_parts_mut(dst_ptr, total);
    transcode_kv_i8(
        src,
        dst,
        sl,
        dl,
        h_kv as usize,
        num_pages as usize,
        page_tokens as usize,
        head_dim as usize,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_crc32(data_ptr: *const u8, len: u64) -> u32 {
    let data = slice::from_raw_parts(data_ptr, len as usize);
    crc32_ieee(data)
}

#[no_mangle]
pub extern "C" fn dynamesh_wire_budget(
    num_layers: u32,
    h_kv: u32,
    num_pages: u32,
    page_tokens: u32,
    head_dim: u32,
    sparse_k: u32,
    sub_k: u32,
) -> WireBudgetReport {
    compute_wire_budget(
        num_layers as usize,
        h_kv as usize,
        num_pages as usize,
        page_tokens as usize,
        head_dim as usize,
        sparse_k as usize,
        sub_k as usize,
    )
}

#[no_mangle]
pub unsafe extern "C" fn dynamesh_plan_route(
    workers_ptr: *const WorkerHardwareSpec,
    num_workers: u32,
    req_ptr: *const RouteRequestSpec,
) -> RouteDecision {
    let workers = slice::from_raw_parts(workers_ptr, num_workers as usize);
    let req = &*req_ptr;
    plan_heterogeneous_route(workers, req)
}

// ============================================================================
// Comprehensive Rust Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use scheduler::preset_worker_spec;

    #[test]
    fn test_all_25_heterogeneous_kv_layout_transcodes_bit_exact() {
        let h_kv = 4usize;
        let num_pages = 3usize;
        let page_tokens = 128usize;
        let head_dim = 128usize;
        let total = h_kv * num_pages * page_tokens * head_dim;

        let mut original = vec![0i8; total];
        for i in 0..total {
            original[i] = ((i.wrapping_mul(37).wrapping_add(13)) % 251) as i8;
        }

        let layouts = [
            KvLayout::TpuPallas128,
            KvLayout::CudaNhd16,
            KvLayout::AscendFractalNz16,
            KvLayout::AscendFractalNz32,
            KvLayout::LinearBhsd,
        ];

        // Verify EVERY directed pair (A -> B -> A) AND 5-hop full heterogeneous ring:
        // TPU -> CUDA -> Ascend-NZ16 -> Ascend-NZ32 -> Apple/Linear -> TPU is 100% BIT-EXACT!
        let mut buf_a = vec![0i8; total];
        let mut buf_b = vec![0i8; total];
        for &src_l in &layouts {
            for &dst_l in &layouts {
                transcode_kv_i8(&original, &mut buf_a, src_l, dst_l, h_kv, num_pages, page_tokens, head_dim);
                transcode_kv_i8(&buf_a, &mut buf_b, dst_l, src_l, h_kv, num_pages, page_tokens, head_dim);
                assert_eq!(original, buf_b, "Roundtrip mismatch for {:?} <-> {:?}", src_l, dst_l);
            }
        }

        // 5-hop cross-vendor ring test!
        let mut cur = original.clone();
        let mut nxt = vec![0i8; total];
        let ring = [
            (KvLayout::TpuPallas128, KvLayout::CudaNhd16),
            (KvLayout::CudaNhd16, KvLayout::AscendFractalNz16),
            (KvLayout::AscendFractalNz16, KvLayout::AscendFractalNz32),
            (KvLayout::AscendFractalNz32, KvLayout::LinearBhsd),
            (KvLayout::LinearBhsd, KvLayout::TpuPallas128),
        ];
        for (a, b) in ring {
            transcode_kv_i8(&cur, &mut nxt, a, b, h_kv, num_pages, page_tokens, head_dim);
            std::mem::swap(&mut cur, &mut nxt);
        }
        assert_eq!(original, cur, "5-hop cross-vendor TPU->CUDA->AscendNZ16->AscendNZ32->Metal->TPU failed!");
    }

    #[test]
    fn test_sparse_radix_tree_multi_worker_match_split_and_lru_evict() {
        let mut tree = SparseRadixTree::new(128);
        // Shared 512-token system prompt + 256-token turn 1 on Worker 0 (TPU v5e)
        let seq1: Vec<i32> = (0..768).collect();
        let pages1: Vec<u32> = vec![10, 11, 12, 13, 14, 15];
        let (m0, _) = tree.insert(&seq1, &pages1, 0, true);
        assert_eq!(m0, 0);

        // Request 2 shares 512-token prefix and diverges for 256 tokens on Worker 1 (NVIDIA GPU)
        let mut seq2: Vec<i32> = (0..512).collect();
        seq2.extend((1000..1256).map(|x| x as i32));
        let pages2: Vec<u32> = vec![20, 21, 22, 23, 24, 25];
        let (m1, _) = tree.insert(&seq2, &pages2, 1, true);
        assert_eq!(m1, 512);

        // Worker 1 queries seq1: first 512 tokens are LOCAL on Worker 1, last 256 are REMOTE on Worker 0!
        let q = tree.match_prefix(&seq1, 1);
        assert_eq!(q.matched_tokens, 768);
        assert_eq!(q.local_tokens, 512);
        assert_eq!(q.remote_tokens, 256);
        assert_eq!(&q.page_owners[..4], &[1, 1, 1, 1]);
        assert_eq!(&q.page_owners[4..6], &[0, 0]);

        // Evict 2 pages from Worker 0 -> drops Worker 0's unique leaf [14, 15] first!
        let ev = tree.evict_lru_for_worker(0, 2);
        assert_eq!(ev, vec![14, 15]);
        let q_after = tree.match_prefix(&seq1, 1);
        assert_eq!(q_after.matched_tokens, 512);
    }

    #[test]
    fn test_hetero_roofline_scheduler_disaggregates_tpu_prefill_to_h100_or_ascend_decode() {
        // Worker 0: Cloud TPU v5e-1 (high compute, lower 633 GB/s BW)
        // Worker 1: NVIDIA H100 (ultra-high 3350 GB/s HBM BW, temporarily busy with prefill queue!)
        let mut tpu = preset_worker_spec(0, 0);
        tpu.cached_prefix_toks = 16384; // Hot Radix prefix cached on TPU!
        let mut h100 = preset_worker_spec(3, 1);
        h100.active_queue_ms = 250.0; // H100 prefill queue busy, decode fast!

        let req = RouteRequestSpec {
            prompt_tokens: 32768,
            expected_decode_tokens: 512,
            num_layers: 28,
            h_q: 12,
            h_kv: 2,
            head_dim: 128,
            hidden_size: 1536,
            sparse_k: 16,
            link_bw_gbps: 25.0, // 200 Gbps RoCE / ICI
            ttft_weight: 1.0,
            tpot_weight: 1.0,
        };
        let dec = plan_heterogeneous_route(&[tpu, h100], &req);
        assert_eq!(dec.prefill_worker_id, 0, "Should route prefill to TPU with 16K Radix hit");
        assert_eq!(dec.decode_worker_id, 1, "Should disaggregate 512-tok decode to high-BW H100");
        assert_eq!(dec.disaggregated, 1);
        assert_eq!(dec.wire_mode, 2, "Should select OmniKV Two-Phase Sparse-Pull");
        assert!(dec.wire_reduction_vs_bf16 > 8.0, "Expected >8x wire reduction, got {}", dec.wire_reduction_vs_bf16);
    }

    #[test]
    fn test_omnikv_wire_budget_exceeds_10x_at_32k() {
        // Qwen2.5-1.5B at 32K (256 pages), K=16
        let wb = compute_wire_budget(28, 2, 256, 128, 128, 16, 4);
        assert!(wb.reduction_full_i8 > 1.75);
        assert!(wb.reduction_sparse_pull > 10.0, "got {:.2}x", wb.reduction_sparse_pull);
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
    }
}
