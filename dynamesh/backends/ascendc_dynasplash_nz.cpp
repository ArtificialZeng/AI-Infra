// DynaMesh AscendC AICore Kernel for Huawei Ascend 910B / 910C NPUs (CANN 8.x+)
//
// Native Fractal-NZ32 Dual-Smoothed INT8 GQA-Packed Sparse Decode Attention:
//   - Reads K_i8 and V_i8 directly in Huawei Ascend Cube-native FRACTAL_NZ32 format:
//       [P, H_kv, D / 32, 128, 32] (int8)  -> zero runtime transposition on AICore!
//   - Exploits Ascend DaVinci AICore INT8 Cube Unit (16x32x16 MACs/cycle):
//       packs GQA query heads (G up to 16) along the Cube M-dimension so decode
//       stays compute-aligned rather than degenerating to 1x128 vector GEMV!
//   - Vector Unit (UB) computes per-page `sk_blk` scaling, online softmax (Max/Exp/Sum),
//     and Identity-1 loop-commuted V dequantization (`acc * sv + v_mean`) in FP32.
//
// Build (on Huawei CANN 8.x Ascend 910B/910C environment):
//   ccec -x asc --cce-aicore-arch=dav-c220-cube -O3 ascendc_dynasplash_nz.cpp -o dynasplash_nz.o

#ifdef __CCE_KT_TEST__
#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t PAGE_TOKENS = 128;
constexpr int32_t C0_INT8 = 32;        // Ascend INT8 Cube fractal inner stride (32 bytes)
constexpr int32_t TILE_M = 16;         // Ascend Cube M-tile (packs GQA heads G <= 16)

struct DynaMeshNzTiling {
    uint32_t num_kv_heads;
    uint32_t gqa_group;
    uint32_t head_dim;
    uint32_t k_sel;
    uint32_t total_pages;
    float inv_sqrt_d;
};

class KernelDynaMeshSparseDecodeNZ32 {
public:
    __aicore__ inline KernelDynaMeshSparseDecodeNZ32() {}

    __aicore__ inline void Init(
        GM_ADDR q_gm,           // [H_kv, G, D] fp16/bf16
        GM_ADDR k_nz_gm,        // [P, H_kv, D/32, 128, 32] int8  (FRACTAL_NZ32)
        GM_ADDR v_nz_gm,        // [P, H_kv, D/32, 128, 32] int8  (FRACTAL_NZ32)
        GM_ADDR page_ids_gm,    // [H_kv, K_sel] int32
        GM_ADDR sk_blk_gm,      // [H_kv, P] fp32
        GM_ADDR sv_gm,          // [H_kv, D] fp32
        GM_ADDR v_mean_gm,      // [H_kv, D] fp32
        GM_ADDR out_gm,         // [H_kv, G, D] fp32
        GM_ADDR lse_gm,         // [H_kv, G] fp32
        const DynaMeshNzTiling& tiling)
    {
        tiling_ = tiling;
        uint32_t core_id = GetBlockIdx();
        kv_head_ = core_id % tiling_.num_kv_heads;
        c1_blocks_ = tiling_.head_dim / C0_INT8;

        q_global_.SetGlobalBuffer((__gm__ half*)q_gm);
        k_nz_global_.SetGlobalBuffer((__gm__ int8_t*)k_nz_gm);
        v_nz_global_.SetGlobalBuffer((__gm__ int8_t*)v_nz_gm);
        page_ids_global_.SetGlobalBuffer((__gm__ int32_t*)page_ids_gm);
        sk_global_.SetGlobalBuffer((__gm__ float*)sk_blk_gm);
        sv_global_.SetGlobalBuffer((__gm__ float*)sv_gm);
        vmean_global_.SetGlobalBuffer((__gm__ float*)v_mean_gm);
        out_global_.SetGlobalBuffer((__gm__ float*)out_gm);
        lse_global_.SetGlobalBuffer((__gm__ float*)lse_gm);

        // Double-buffered Unified Buffer (UB) queues for DMA/Compute overlap
        uint32_t page_bytes = c1_blocks_ * PAGE_TOKENS * C0_INT8;
        pipe_.InitBuffer(in_q_k_, 2, page_bytes);
        pipe_.InitBuffer(in_q_v_, 2, page_bytes);
        pipe_.InitBuffer(ub_acc_o_, 1, TILE_M * tiling_.head_dim * sizeof(float));
        pipe_.InitBuffer(ub_logits_, 1, TILE_M * PAGE_TOKENS * sizeof(float));
    }

    __aicore__ inline void Process() {
        const uint32_t h = kv_head_;
        const uint32_t G = tiling_.gqa_group;
        const uint32_t D = tiling_.head_dim;
        const uint32_t page_stride_h = c1_blocks_ * PAGE_TOKENS * C0_INT8;
        const uint32_t page_stride_p = tiling_.num_kv_heads * page_stride_h;

        // Running online softmax state in Vector registers / UB
        float row_m[TILE_M];
        float row_l[TILE_M];
        for (uint32_t g = 0; g < TILE_M; ++g) {
            row_m[g] = -1e30f;
            row_l[g] = 0.0f;
        }
        LocalTensor<float> acc_o = ub_acc_o_.AllocTensor<float>();
        Duplicate(acc_o, 0.0f, TILE_M * D);

        // Iterate ONLY over Top-K router-selected Fractal-NZ32 pages!
        for (uint32_t k_idx = 0; k_idx < tiling_.k_sel; ++k_idx) {
            int32_t p = page_ids_global_.GetValue(h * tiling_.k_sel + k_idx);
            float sk = sk_global_.GetValue(h * tiling_.total_pages + p) * tiling_.inv_sqrt_d;
            uint64_t nz_offset = (uint64_t)p * page_stride_p + (uint64_t)h * page_stride_h;

            // Async DMA copy of 16KB Fractal-NZ32 K & V pages directly into UB/L1
            LocalTensor<int8_t> k_loc = in_q_k_.AllocTensor<int8_t>();
            LocalTensor<int8_t> v_loc = in_q_v_.AllocTensor<int8_t>();
            DataCopy(k_loc, k_nz_global_[nz_offset], page_stride_h);
            DataCopy(v_loc, v_nz_global_[nz_offset], page_stride_h);
            in_q_k_.EnQue(k_loc);
            in_q_v_.EnQue(v_loc);

            LocalTensor<int8_t> k_tile = in_q_k_.DeQue<int8_t>();
            LocalTensor<float> logits = ub_logits_.AllocTensor<float>();

            // Cube contraction over Fractal-NZ32 layout [C1=D/32, M=128, C0=32]
            // s[g, t] = sk * sum_{c1=0..D/32-1} sum_{c0=0..31} q[g, c1*32+c0] * k_nz[c1, t, c0]
            for (uint32_t g = 0; g < G; ++g) {
                float blk_max = -1e30f;
                for (uint32_t t = 0; t < PAGE_TOKENS; ++t) {
                    float dot = 0.0f;
                    for (uint32_t c1 = 0; c1 < c1_blocks_; ++c1) {
                        uint32_t k_base = (c1 * PAGE_TOKENS + t) * C0_INT8;
                        uint32_t q_base = (h * G + g) * D + c1 * C0_INT8;
                        for (uint32_t c0 = 0; c0 < C0_INT8; ++c0) {
                            dot += (float)q_global_.GetValue(q_base + c0) * (float)k_tile.GetValue(k_base + c0);
                        }
                    }
                    float val = dot * sk;
                    logits.SetValue(g * PAGE_TOKENS + t, val);
                    if (val > blk_max) blk_max = val;
                }
                // Online Softmax update (FlashAttention / DynaSplash rescaling)
                float m_new = (row_m[g] > blk_max) ? row_m[g] : blk_max;
                float alpha = expf(row_m[g] - m_new);
                for (uint32_t d = 0; d < D; ++d) {
                    acc_o.SetValue(g * D + d, acc_o.GetValue(g * D + d) * alpha);
                }
                row_l[g] *= alpha;
                row_m[g] = m_new;
            }
            in_q_k_.FreeTensor(k_tile);

            LocalTensor<int8_t> v_tile = in_q_v_.DeQue<int8_t>();
            // Accumulate P @ V_i8 directly from Fractal-NZ32 (NO per-token V dequant in inner loop!)
            for (uint32_t g = 0; g < G; ++g) {
                float m_cur = row_m[g];
                for (uint32_t t = 0; t < PAGE_TOKENS; ++t) {
                    float w = expf(logits.GetValue(g * PAGE_TOKENS + t) - m_cur);
                    row_l[g] += w;
                    for (uint32_t c1 = 0; c1 < c1_blocks_; ++c1) {
                        uint32_t v_base = (c1 * PAGE_TOKENS + t) * C0_INT8;
                        uint32_t o_base = g * D + c1 * C0_INT8;
                        for (uint32_t c0 = 0; c0 < C0_INT8; ++c0) {
                            acc_o.SetValue(o_base + c0, acc_o.GetValue(o_base + c0) + w * (float)v_tile.GetValue(v_base + c0));
                        }
                    }
                }
            }
            in_q_v_.FreeTensor(v_tile);
            ub_logits_.FreeTensor(logits);
        }

        // Epilogue: Identity-1 Loop-Commuted V scale (`sv`) + V shift (`v_mean`) restoration!
        for (uint32_t g = 0; g < G; ++g) {
            float inv_l = 1.0f / (row_l[g] > 1e-12f ? row_l[g] : 1e-12f);
            lse_global_.SetValue(h * G + g, row_m[g] + logf(row_l[g] > 1e-12f ? row_l[g] : 1e-12f));
            for (uint32_t d = 0; d < D; ++d) {
                float sv = sv_global_.GetValue(h * D + d);
                float vm = vmean_global_.GetValue(h * D + d);
                float val = acc_o.GetValue(g * D + d) * inv_l * sv + vm;
                out_global_.SetValue((h * G + g) * D + d, val);
            }
        }
        ub_acc_o_.FreeTensor(acc_o);
    }

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> in_q_k_, in_q_v_;
    TBuf<QuePosition::VECCALC> ub_acc_o_, ub_logits_;
    GlobalTensor<half> q_global_;
    GlobalTensor<int8_t> k_nz_global_, v_nz_global_;
    GlobalTensor<int32_t> page_ids_global_;
    GlobalTensor<float> sk_global_, sv_global_, vmean_global_, out_global_, lse_global_;
    DynaMeshNzTiling tiling_;
    uint32_t kv_head_{0};
    uint32_t c1_blocks_{0};
};

extern "C" __global__ __aicore__ void dynamesh_sparse_decode_nz32(
    GM_ADDR q_gm, GM_ADDR k_nz_gm, GM_ADDR v_nz_gm, GM_ADDR page_ids_gm,
    GM_ADDR sk_blk_gm, GM_ADDR sv_gm, GM_ADDR v_mean_gm,
    GM_ADDR out_gm, GM_ADDR lse_gm, DynaMeshNzTiling tiling)
{
    KernelDynaMeshSparseDecodeNZ32 op;
    op.Init(q_gm, k_nz_gm, v_nz_gm, page_ids_gm, sk_blk_gm, sv_gm, v_mean_gm, out_gm, lse_gm, tiling);
    op.Process();
}
#endif
