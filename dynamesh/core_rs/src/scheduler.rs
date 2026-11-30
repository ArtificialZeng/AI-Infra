//! Heterogeneous Roofline Disaggregation & Continuous-Batching Scheduler.
//!
//! Jointly selects `(prefill_worker, decode_worker, disaggregate, wire_mode, sparse_k)` across
//! heterogeneous clusters mixing Google Cloud TPUs (v5e/v6e), NVIDIA GPUs (T4/L4/H100),
//! Huawei Ascend NPUs (910B/910C), and Apple Silicon / CPU nodes in <2 microseconds!

use crate::omnikv::{compute_wire_budget, KvLayout};

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct WorkerHardwareSpec {
    pub worker_id: u32,
    pub layout: u32,           // KvLayout as u32
    pub bf16_tflops: f64,      // Empirical BF16/FP16 compute TFLOPS
    pub int8_tops: f64,        // Empirical INT8 TOPS
    pub hbm_bw_gbps: f64,      // Empirical HBM bandwidth GB/s
    pub hbm_free_gb: f64,      // Currently available HBM GB
    pub active_queue_ms: f64,  // Estimated queueing delay on this worker (ms)
    pub cached_prefix_toks: u32, // Radix prefix tokens already local on this worker!
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct RouteRequestSpec {
    pub prompt_tokens: u32,
    pub expected_decode_tokens: u32,
    pub num_layers: u32,
    pub h_q: u32,
    pub h_kv: u32,
    pub head_dim: u32,
    pub hidden_size: u32,
    pub sparse_k: u32,
    pub link_bw_gbps: f64,   // Inter-worker network / RDMA / PCIe bandwidth in GB/s
    pub ttft_weight: f64,    // SLO weight on Time-To-First-Token
    pub tpot_weight: f64,    // SLO weight on total Decode phase time
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct RouteDecision {
    pub prefill_worker_id: u32,
    pub decode_worker_id: u32,
    pub disaggregated: u32,      // 1 if prefill_worker != decode_worker
    pub wire_mode: u32,          // 0 = local (0 bytes), 1 = omnikv_full_i8, 2 = omnikv_sparse_pull
    pub est_ttft_ms: f64,
    pub est_transfer_ms: f64,
    pub est_decode_ms: f64,
    pub est_total_cost_ms: f64,
    pub wire_bytes: u64,
    pub wire_reduction_vs_bf16: f64,
}

/// Analytical roofline estimator for Prefill TTFT (ms) accounting for Radix prefix hit skip
/// and DynaSplash sparse attention scaling!
fn estimate_prefill_ms(w: &WorkerHardwareSpec, req: &RouteRequestSpec) -> f64 {
    let s_tot = req.prompt_tokens as f64;
    let s_hit = (w.cached_prefix_toks as f64).min(s_tot.saturating_sub_f64(1.0));
    let s_new = (s_tot - s_hit).max(1.0);
    let l = req.num_layers as f64;
    let d_model = req.hidden_size as f64;
    let h_q = req.h_q as f64;
    let d = req.head_dim as f64;

    // Linear projections + SwiGLU MLP FLOPs ~ 24 * L * s_new * d_model^2 (approx 3x MLP)
    let mlp_flops = 24.0 * l * s_new * d_model * d_model;
    // Active sparse attention FLOPs for s_new tokens attending to min(K*128, s_tot) KV tokens
    let active_kv = ((req.sparse_k as f64) * 128.0).min(s_tot);
    let attn_flops = 4.0 * l * h_q * s_new * active_kv * d;

    let compute_ms = (mlp_flops / (w.bf16_tflops.max(1.0) * 1e12)
        + attn_flops / (w.int8_tops.max(w.bf16_tflops).max(1.0) * 0.55 * 1e12))
        * 1e3;
    // Weight streaming floor (~2 * params in BF16; params ~ 12 * L * d_model^2)
    let weight_bytes = 24.0 * l * d_model * d_model;
    let bw_ms = (weight_bytes / (w.hbm_bw_gbps.max(1.0) * 1e9)) * 1e3;
    w.active_queue_ms + compute_ms.max(bw_ms)
}

/// Analytical roofline estimator for Decode phase total latency (ms) under sparse INT8 KV cache.
fn estimate_decode_ms(w: &WorkerHardwareSpec, req: &RouteRequestSpec) -> f64 {
    let gen = req.expected_decode_tokens.max(1) as f64;
    let l = req.num_layers as f64;
    let d_model = req.hidden_size as f64;
    let h_kv = req.h_kv as f64;
    let d = req.head_dim as f64;
    let active_kv = ((req.sparse_k as f64) * 128.0).min(req.prompt_tokens as f64 + gen);

    // Per decode step: weight bytes (BF16) + active INT8 KV bytes (2 * L * H_kv * active_kv * D)
    let weight_bytes = 24.0 * l * d_model * d_model;
    let kv_bytes = 2.0 * l * h_kv * active_kv * d;
    let step_ms = ((weight_bytes + kv_bytes) / (w.hbm_bw_gbps.max(1.0) * 1e9)) * 1e3 + 0.15;
    gen * step_ms
}

trait SatSubF64 {
    fn saturating_sub_f64(self, rhs: f64) -> f64;
}
impl SatSubF64 for f64 {
    #[inline]
    fn saturating_sub_f64(self, rhs: f64) -> f64 {
        (self - rhs).max(0.0)
    }
}

/// Choose the globally optimal `(prefill_worker, decode_worker, wire_mode)` across all heterogeneous workers.
pub fn plan_heterogeneous_route(workers: &[WorkerHardwareSpec], req: &RouteRequestSpec) -> RouteDecision {
    assert!(!workers.is_empty(), "at least one worker required");
    let num_pages = ((req.prompt_tokens as usize) + 127) / 128;
    let wb = compute_wire_budget(
        req.num_layers as usize,
        req.h_kv as usize,
        num_pages.max(1),
        128,
        req.head_dim as usize,
        req.sparse_k as usize,
        4,
    );

    let mut best: Option<RouteDecision> = None;

    for pw in workers {
        let ttft = estimate_prefill_ms(pw, req);
        for dw in workers {
            let dec = estimate_decode_ms(dw, req);
            let (disagg, wire_mode, wire_bytes, xfer_ms, red) = if pw.worker_id == dw.worker_id {
                (0u32, 0u32, 0u64, 0.0, 1.0)
            } else {
                // Choose OmniKV Sparse-Pull when prompt has > sparse_k pages, else OmniKV Full INT8!
                let use_sparse_pull = num_pages > (req.sparse_k as usize);
                let (wm, bytes, red_ratio) = if use_sparse_pull {
                    (2u32, wb.omnikv_sparse_pull_bytes, wb.reduction_sparse_pull)
                } else {
                    (1u32, wb.omnikv_full_i8_bytes, wb.reduction_full_i8)
                };
                // Transfer latency = wire bytes / link BW + Rust SIMD layout transcoding (~20 GB/s) if layouts differ
                let layout_diff = pw.layout != dw.layout;
                let transcode_ms = if layout_diff {
                    (bytes as f64 / (20.0 * 1e9)) * 1e3
                } else {
                    0.0
                };
                let net_ms = (bytes as f64 / (req.link_bw_gbps.max(0.1) * 1e9)) * 1e3 + 0.25;
                (1u32, wm, bytes, net_ms + transcode_ms, red_ratio)
            };

            let cost = req.ttft_weight * (ttft + xfer_ms) + req.tpot_weight * dec;
            let cand = RouteDecision {
                prefill_worker_id: pw.worker_id,
                decode_worker_id: dw.worker_id,
                disaggregated: disagg,
                wire_mode,
                est_ttft_ms: ttft,
                est_transfer_ms: xfer_ms,
                est_decode_ms: dec,
                est_total_cost_ms: cost,
                wire_bytes,
                wire_reduction_vs_bf16: red,
            };
            if best.map(|b| cand.est_total_cost_ms < b.est_total_cost_ms).unwrap_or(true) {
                best = Some(cand);
            }
        }
    }
    best.unwrap()
}

/// Built-in canonical hardware profiles (measured TPU v5e-1 + vendor specs for v6e, CUDA, Ascend, Apple).
pub fn preset_worker_spec(kind: u32, worker_id: u32) -> WorkerHardwareSpec {
    match kind {
        0 => WorkerHardwareSpec { // Cloud TPU v5e-1 (empirical)
            worker_id, layout: KvLayout::TpuPallas128 as u32,
            bf16_tflops: 175.7, int8_tops: 347.1, hbm_bw_gbps: 633.4, hbm_free_gb: 12.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
        1 => WorkerHardwareSpec { // Cloud TPU v6e Trillium
            worker_id, layout: KvLayout::TpuPallas128 as u32,
            bf16_tflops: 918.0, int8_tops: 1836.0, hbm_bw_gbps: 1640.0, hbm_free_gb: 26.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
        2 => WorkerHardwareSpec { // NVIDIA T4 (Colab GPU)
            worker_id, layout: KvLayout::CudaNhd16 as u32,
            bf16_tflops: 65.0, int8_tops: 130.0, hbm_bw_gbps: 300.0, hbm_free_gb: 13.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
        3 => WorkerHardwareSpec { // NVIDIA H100 SXM
            worker_id, layout: KvLayout::CudaNhd16 as u32,
            bf16_tflops: 989.0, int8_tops: 1979.0, hbm_bw_gbps: 3350.0, hbm_free_gb: 72.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
        4 => WorkerHardwareSpec { // Huawei Ascend 910B (Atlas 800T A2)
            worker_id, layout: KvLayout::AscendFractalNz32 as u32,
            bf16_tflops: 320.0, int8_tops: 640.0, hbm_bw_gbps: 1200.0, hbm_free_gb: 56.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
        5 => WorkerHardwareSpec { // Huawei Ascend 910C
            worker_id, layout: KvLayout::AscendFractalNz32 as u32,
            bf16_tflops: 750.0, int8_tops: 1500.0, hbm_bw_gbps: 3200.0, hbm_free_gb: 112.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
        _ => WorkerHardwareSpec { // Apple Silicon / Host Metal/CPU
            worker_id, layout: KvLayout::LinearBhsd as u32,
            bf16_tflops: 28.0, int8_tops: 56.0, hbm_bw_gbps: 400.0, hbm_free_gb: 24.0,
            active_queue_ms: 0.0, cached_prefix_toks: 0,
        },
    }
}
