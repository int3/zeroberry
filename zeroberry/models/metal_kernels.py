"""Fused Apple Silicon Metal kernels (via `torch.mps.compile_shader`) for Zeroberry.

Accelerates memory-bandwidth-bound MPS ops that otherwise launch dozens of small
elementwise/indexing Metal kernels per batch:
  - `coarse_q_score_8_32`: fuses `CoarseQHead.forward` (`n_lv=8, d_h=32`) from raw CSR
    uint8/int16 move arrays directly to FP32 scores (~30x faster than PyTorch MPS FP16,
    and closer to CPU FP32 reference because accumulation stays in FP32).
  - `as_sq_pcs_feats`: fuses `ZeroberryASNet` 27-bit cross-set unpacking + `playable_cs`
    per-square feature extraction into one contiguous `[N, 225, 63|129]` FP16 buffer.
  - `q_sq_feats`: fuses `ZeroberryQNet` 27-bit cross-set unpacking into `[B, 225, 62]`
    FP16 (bit-exact with PyTorch).

Gracefully returns `None` on non-macOS / non-MPS hosts, when PyTorch lacks
`torch.mps.compile_shader`, or when `ZEROBERRY_NO_METAL_KERNELS=1` is set.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from typing import Any

import torch

_LOCK = threading.Lock()
_COMPILED_LIB: Any | None = None
_COMPILE_ATTEMPTED = False

_METAL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline float exact_gelu(float x) {
    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7), matching F.gelu(approximate='none').
    float z = x * 0.7071067811865475f;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float erf_a = 1.0f - poly * exp(-az * az);
    float erf_z = (z >= 0.0f) ? erf_a : -erf_a;
    return 0.5f * x * (1.0f + erf_z);
}

// Register-packed fused CoarseQHead kernel for standard n_lv=8, d_h=32 (d_in=20).
kernel void coarse_q_score_8_32(
    device const half2* lut       [[buffer(0)]],   // [B*225*54] half2
    device const half4* w_lv      [[buffer(1)]],   // [B*27*2] half4
    device const half4* cls_b     [[buffer(2)]],   // [B*8] half4
    constant float4* fc1_w        [[buffer(3)]],   // [32*5] float4
    constant float4* fc1_b        [[buffer(4)]],   // [8] float4
    constant float4* fc2_w        [[buffer(5)]],   // [8] float4
    constant float* fc2_b         [[buffer(6)]],   // [1]
    device const int* env_idx     [[buffer(7)]],
    device const uchar* move_type [[buffer(8)]],
    device const uchar* row_arr   [[buffer(9)]],
    device const uchar* col_arr   [[buffer(10)]],
    device const uchar* dir_arr   [[buffer(11)]],
    device const uchar* tlen_arr  [[buffer(12)]],
    device const uchar* tplay_arr [[buffer(13)]],
    device const uchar* tiles     [[buffer(14)]],  // [T, 15]
    device const uchar* tblanks   [[buffer(15)]],  // [T, 15]
    device const int* score_arr   [[buffer(16)]],
    device const uchar* leave_arr [[buffer(17)]],  // [T, 27]
    device const uchar* bingo_arr [[buffer(18)]],
    device float* out_scores      [[buffer(19)]],  // [T]
    constant int* params          [[buffer(20)]],  // [T, win_len]
    uint tid [[thread_position_in_grid]]
) {
    int T = params[0];
    if ((int)tid >= T) return;
    int win_len = params[1];

    int bi = env_idx[tid];
    int mt = (int)move_type[tid];
    int is_place = (mt == 0) ? 1 : 0;
    int is_exch  = (mt == 1) ? 1 : 0;
    int is_pass  = (mt == 2) ? 1 : 0;
    int r0 = (int)row_arr[tid];
    int c0 = (int)col_arr[tid];
    int d0 = (int)dir_arr[tid];
    int tlen = (int)tlen_arr[tid];
    int tplay = (int)tplay_arr[tid];

    float sq_sum = 0.0f;
    float sq_max = -1e4f;
    int v_cnt = 0;
    int blanks = 0;

    int base_t = (int)tid * 15;
    int lut_b_off = bi * (225 * 54);
    if (is_place) {
        for (int k = 0; k < win_len; k++) {
            int tl = (int)tiles[base_t + k];
            if (tl > 0) {
                int tb = (int)tblanks[base_t + k];
                int rr = clamp(r0 + k * d0, 0, 14);
                int cc = clamp(c0 + k * (1 - d0), 0, 14);
                int sq = rr * 15 + cc;
                half2 v = lut[lut_b_off + sq * 54 + tl * 2 + tb];
                sq_sum += (float)v.x;
                sq_max = max(sq_max, (float)v.y);
                v_cnt++;
                if (tb > 0) blanks++;
            }
        }
    } else if (is_exch) {
        int limit = (tlen < win_len) ? tlen : win_len;
        for (int k = 0; k < limit; k++) {
            if ((int)tblanks[base_t + k] > 0) blanks++;
        }
    }

    float sq_mean = (v_cnt > 0) ? (sq_sum / (float)v_cnt) : 0.0f;
    float sq_max_out = (v_cnt > 0) ? sq_max : 0.0f;

    float4 lv0 = float4(0.0f);
    float4 lv1 = float4(0.0f);
    int lv_base = (int)tid * 27;
    int wlv_base = bi * 54;
    for (int t = 0; t < 27; t++) {
        uchar lc = leave_arr[lv_base + t];
        if (lc != 0) {
            float lcf = (float)lc;
            lv0 = fma(float4(w_lv[wlv_base + t * 2 + 0]), lcf, lv0);
            lv1 = fma(float4(w_lv[wlv_base + t * 2 + 1]), lcf, lv1);
        }
    }

    float4 f0 = float4(sq_sum * (1.0f / 7.0f), sq_mean, sq_max_out, lv0.x);
    float4 f1 = float4(lv0.y, lv0.z, lv0.w, lv1.x);
    float4 f2 = float4(lv1.y, lv1.z, lv1.w, (float)score_arr[tid] * (1.0f / 50.0f));
    float4 f3 = float4((float)tplay * (1.0f / 7.0f), (float)tlen * (1.0f / 15.0f), (float)is_place, (float)is_exch);
    float4 f4 = float4((float)is_pass, (float)bingo_arr[tid], (float)blanks * 0.5f, (is_place && d0 == 1) ? 1.0f : 0.0f);

    int cls_off = bi * 8;
    float acc = fc2_b[0];
    for (int g = 0; g < 8; g++) {
        float4 cb = float4(cls_b[cls_off + g]) + fc1_b[g];
        float4 w2 = fc2_w[g];
        int j0 = g * 4;
        float h0 = cb.x + dot(fc1_w[(j0 + 0) * 5 + 0], f0) + dot(fc1_w[(j0 + 0) * 5 + 1], f1)
                 + dot(fc1_w[(j0 + 0) * 5 + 2], f2) + dot(fc1_w[(j0 + 0) * 5 + 3], f3)
                 + dot(fc1_w[(j0 + 0) * 5 + 4], f4);
        float h1 = cb.y + dot(fc1_w[(j0 + 1) * 5 + 0], f0) + dot(fc1_w[(j0 + 1) * 5 + 1], f1)
                 + dot(fc1_w[(j0 + 1) * 5 + 2], f2) + dot(fc1_w[(j0 + 1) * 5 + 3], f3)
                 + dot(fc1_w[(j0 + 1) * 5 + 4], f4);
        float h2 = cb.z + dot(fc1_w[(j0 + 2) * 5 + 0], f0) + dot(fc1_w[(j0 + 2) * 5 + 1], f1)
                 + dot(fc1_w[(j0 + 2) * 5 + 2], f2) + dot(fc1_w[(j0 + 2) * 5 + 3], f3)
                 + dot(fc1_w[(j0 + 2) * 5 + 4], f4);
        float h3 = cb.w + dot(fc1_w[(j0 + 3) * 5 + 0], f0) + dot(fc1_w[(j0 + 3) * 5 + 1], f1)
                 + dot(fc1_w[(j0 + 3) * 5 + 2], f2) + dot(fc1_w[(j0 + 3) * 5 + 3], f3)
                 + dot(fc1_w[(j0 + 3) * 5 + 4], f4);
        acc += w2.x * exact_gelu(h0) + w2.y * exact_gelu(h1) + w2.z * exact_gelu(h2) + w2.w * exact_gelu(h3);
    }
    out_scores[tid] = acc;
}

// Fuses ZeroberryASNet per-square cross-set unpacking (+ optional playable_cs features) into [N, 225, 63|129] FP16.
kernel void as_sq_pcs_feats(
    device const uchar* bt       [[buffer(0)]],
    device const uchar* bb       [[buffer(1)]],
    device const uchar* np_m     [[buffer(2)]],
    device const int* cs         [[buffer(3)]],
    device const short* csc      [[buffer(4)]],
    device const uchar* anc      [[buffer(5)]],
    device const uchar* lv       [[buffer(6)]],
    device const uchar* un       [[buffer(7)]],
    constant float* t_scores     [[buffer(8)]],
    device half* out_feats       [[buffer(9)]],
    constant int* params         [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    int N = params[0];
    int total = N * 225;
    if ((int)tid >= total) return;
    int has_pcs = params[1];
    int stride = has_pcs ? 129 : 63;

    int n = (int)tid / 225;
    int sq_off = (int)tid;
    int out_base = sq_off * stride;

    uchar tile = bt[sq_off];
    int occupied = (tile > 0) ? 1 : 0;
    int empty = 1 - occupied;

    uint cs0 = (uint)cs[sq_off * 2 + 0];
    uint cs1 = (uint)cs[sq_off * 2 + 1];

    out_feats[out_base + 0] = (half)bb[sq_off];
    out_feats[out_base + 1] = (half)occupied;
    out_feats[out_base + 2] = (half)np_m[sq_off];
    out_feats[out_base + 3] = (half)anc[sq_off * 2 + 0];
    out_feats[out_base + 4] = (half)anc[sq_off * 2 + 1];
    out_feats[out_base + 5] = (half)((float)csc[sq_off * 2 + 0] * (1.0f / 30.0f));
    out_feats[out_base + 6] = (half)((float)csc[sq_off * 2 + 1] * (1.0f / 30.0f));

    int pop0 = popcount(cs0 & 0x07FFFFFEu);
    int pop1 = popcount(cs1 & 0x07FFFFFEu);
    for (int b = 0; b < 27; b++) {
        out_feats[out_base + 7 + b]      = (half)((cs0 >> b) & 1u);
        out_feats[out_base + 7 + 27 + b] = (half)((cs1 >> b) & 1u);
    }
    out_feats[out_base + 61] = (half)((float)pop0 * (1.0f / 26.0f));
    out_feats[out_base + 62] = (half)((float)pop1 * (1.0f / 26.0f));

    if (!has_pcs) return;

    int pbase = out_base + 63;
    int rbase = n * 27;
    uint un0 = (uint)un[rbase + 0];
    uint lv0 = (uint)lv[rbase + 0];
    float un_sum = (float)un0;
    float lv_sum = (float)lv0;

    float opp_fit0 = 0.0f, opp_fit1 = 0.0f;
    float my_fit0 = 0.0f, my_fit1 = 0.0f;
    float opp_max0 = 0.0f, opp_max1 = 0.0f;
    float my_max0 = 0.0f, my_max1 = 0.0f;

    uint e_cs0 = empty ? cs0 : 0u;
    uint e_cs1 = empty ? cs1 : 0u;

    for (int t = 1; t < 27; t++) {
        uint uc = (uint)un[rbase + t];
        uint lc = (uint)lv[rbase + t];
        un_sum += (float)uc;
        lv_sum += (float)lc;

        uint b0 = (e_cs0 >> t) & 1u;
        uint b1 = (e_cs1 >> t) & 1u;
        uint opp_av = (uc > 0u || un0 > 0u) ? 1u : 0u;
        out_feats[pbase + (t - 1)]      = (half)(b0 & opp_av);
        out_feats[pbase + 26 + (t - 1)] = (half)(b1 & opp_av);

        float ts = t_scores[t];
        if (b0) {
            opp_fit0 += (float)uc;
            my_fit0 += (float)lc;
            if (uc > 0u && ts > opp_max0) opp_max0 = ts;
            if (lc > 0u && ts > my_max0) my_max0 = ts;
        }
        if (b1) {
            opp_fit1 += (float)uc;
            my_fit1 += (float)lc;
            if (uc > 0u && ts > opp_max1) opp_max1 = ts;
            if (lc > 0u && ts > my_max1) my_max1 = ts;
        }
    }

    int any0 = (empty && pop0 > 0) ? 1 : 0;
    int any1 = (empty && pop1 > 0) ? 1 : 0;
    if (any0) { opp_fit0 += (float)un0; my_fit0 += (float)lv0; }
    if (any1) { opp_fit1 += (float)un0; my_fit1 += (float)lv0; }

    float inv_un = 1.0f / max(un_sum, 1.0f);
    float inv_lv = 1.0f / max(lv_sum, 1.0f);

    out_feats[pbase + 52] = (half)(opp_fit0 * inv_un);
    out_feats[pbase + 53] = (half)(opp_fit1 * inv_un);
    out_feats[pbase + 54] = (half)(opp_fit0 * (1.0f / 20.0f));
    out_feats[pbase + 55] = (half)(opp_fit1 * (1.0f / 20.0f));
    out_feats[pbase + 56] = (half)((any0 && opp_fit0 <= 0.5f) ? 1.0f : 0.0f);
    out_feats[pbase + 57] = (half)((any1 && opp_fit1 <= 0.5f) ? 1.0f : 0.0f);
    out_feats[pbase + 58] = (half)opp_max0;
    out_feats[pbase + 59] = (half)opp_max1;
    out_feats[pbase + 60] = (half)(my_fit0 * inv_lv);
    out_feats[pbase + 61] = (half)(my_fit1 * inv_lv);
    out_feats[pbase + 62] = (half)((my_fit0 > 0.5f) ? 1.0f : 0.0f);
    out_feats[pbase + 63] = (half)((my_fit1 > 0.5f) ? 1.0f : 0.0f);
    out_feats[pbase + 64] = (half)my_max0;
    out_feats[pbase + 65] = (half)my_max1;
}

// Fuses ZeroberryQNet per-square cross-set unpacking into [B, 225, 62] FP16 (bit-exact with PyTorch).
kernel void q_sq_feats(
    device const uchar* bt       [[buffer(0)]],
    device const uchar* bb       [[buffer(1)]],
    device const int* cs         [[buffer(2)]],
    device const int* csc        [[buffer(3)]],
    device const uchar* anc      [[buffer(4)]],
    device half* out_feats       [[buffer(5)]],
    constant int* params         [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    int B = params[0];
    int total = B * 225;
    if ((int)tid >= total) return;
    int sq_off = (int)tid;
    int out_base = sq_off * 62;
    uchar tile = bt[sq_off];
    uint cs0 = (uint)cs[sq_off * 2 + 0];
    uint cs1 = (uint)cs[sq_off * 2 + 1];

    out_feats[out_base + 0] = (half)bb[sq_off];
    out_feats[out_base + 1] = (half)((tile > 0) ? 1 : 0);
    out_feats[out_base + 2] = (half)anc[sq_off * 2 + 0];
    out_feats[out_base + 3] = (half)anc[sq_off * 2 + 1];
    out_feats[out_base + 4] = (half)((float)csc[sq_off * 2 + 0] * (1.0f / 30.0f));
    out_feats[out_base + 5] = (half)((float)csc[sq_off * 2 + 1] * (1.0f / 30.0f));
    int pop0 = popcount(cs0 & 0x07FFFFFEu);
    int pop1 = popcount(cs1 & 0x07FFFFFEu);
    for (int b = 0; b < 27; b++) {
        out_feats[out_base + 6 + b]      = (half)((cs0 >> b) & 1u);
        out_feats[out_base + 6 + 27 + b] = (half)((cs1 >> b) & 1u);
    }
    out_feats[out_base + 60] = (half)((float)pop0 * (1.0f / 26.0f));
    out_feats[out_base + 61] = (half)((float)pop1 * (1.0f / 26.0f));
}

// Fuses ZeroberryEG0Net per-square cross-set unpacking + symmetric mover/opp playable_cs
// into [N, 225, 187] FP16: sq_feats[63] | pcs_feats[66] | wait_pcs_feats[58].
kernel void eg0_sq_pcs_feats(
    device const uchar* bt       [[buffer(0)]],
    device const uchar* bb       [[buffer(1)]],
    device const int* cs         [[buffer(2)]],
    device const short* csc      [[buffer(3)]],
    device const uchar* anc      [[buffer(4)]],
    device const uchar* mover    [[buffer(5)]],
    device const uchar* opp      [[buffer(6)]],
    constant float* t_scores     [[buffer(7)]],
    device half* out_feats       [[buffer(8)]],
    constant int* params         [[buffer(9)]],
    uint tid [[thread_position_in_grid]]
) {
    int N = params[0];
    int total = N * 225;
    if ((int)tid >= total) return;

    int n = (int)tid / 225;
    int sq_off = (int)tid;
    int out_base = sq_off * 187;

    uchar tile = bt[sq_off];
    int occupied = (tile > 0) ? 1 : 0;
    int empty = 1 - occupied;

    uint cs0 = (uint)cs[sq_off * 2 + 0];
    uint cs1 = (uint)cs[sq_off * 2 + 1];

    // 1) sq_feats [63]
    out_feats[out_base + 0] = (half)bb[sq_off];
    out_feats[out_base + 1] = (half)occupied;
    out_feats[out_base + 2] = (half)0.0h;
    out_feats[out_base + 3] = (half)anc[sq_off * 2 + 0];
    out_feats[out_base + 4] = (half)anc[sq_off * 2 + 1];
    out_feats[out_base + 5] = (half)((float)csc[sq_off * 2 + 0] * (1.0f / 30.0f));
    out_feats[out_base + 6] = (half)((float)csc[sq_off * 2 + 1] * (1.0f / 30.0f));

    int pop0 = popcount(cs0 & 0x07FFFFFEu);
    int pop1 = popcount(cs1 & 0x07FFFFFEu);
    for (int b = 0; b < 27; b++) {
        out_feats[out_base + 7 + b]      = (half)((cs0 >> b) & 1u);
        out_feats[out_base + 7 + 27 + b] = (half)((cs1 >> b) & 1u);
    }
    out_feats[out_base + 61] = (half)((float)pop0 * (1.0f / 26.0f));
    out_feats[out_base + 62] = (half)((float)pop1 * (1.0f / 26.0f));

    // 2) pcs_feats [66] (offset 63) + wait_pcs_feats [58] (offset 129)
    int pbase = out_base + 63;
    int wbase = out_base + 129;
    int rbase = n * 27;
    uint mv0 = (uint)mover[rbase + 0];
    uint op0 = (uint)opp[rbase + 0];
    float mv_sum = (float)mv0;
    float op_sum = (float)op0;

    float mv_fit0 = 0.0f, mv_fit1 = 0.0f;
    float op_fit0 = 0.0f, op_fit1 = 0.0f;
    float mv_max0 = 0.0f, mv_max1 = 0.0f;
    float op_max0 = 0.0f, op_max1 = 0.0f;

    uint e_cs0 = empty ? cs0 : 0u;
    uint e_cs1 = empty ? cs1 : 0u;

    for (int t = 1; t < 27; t++) {
        uint mc = (uint)mover[rbase + t];
        uint oc = (uint)opp[rbase + t];
        mv_sum += (float)mc;
        op_sum += (float)oc;

        uint b0 = (e_cs0 >> t) & 1u;
        uint b1 = (e_cs1 >> t) & 1u;
        uint mv_av = (mc > 0u || mv0 > 0u) ? 1u : 0u;
        uint op_av = (oc > 0u || op0 > 0u) ? 1u : 0u;
        out_feats[pbase + (t - 1)]      = (half)(b0 & mv_av);
        out_feats[pbase + 26 + (t - 1)] = (half)(b1 & mv_av);
        out_feats[wbase + (t - 1)]      = (half)(b0 & op_av);
        out_feats[wbase + 26 + (t - 1)] = (half)(b1 & op_av);

        float ts = t_scores[t];
        if (b0) {
            mv_fit0 += (float)mc;
            op_fit0 += (float)oc;
            if (mc > 0u && ts > mv_max0) mv_max0 = ts;
            if (oc > 0u && ts > op_max0) op_max0 = ts;
        }
        if (b1) {
            mv_fit1 += (float)mc;
            op_fit1 += (float)oc;
            if (mc > 0u && ts > mv_max1) mv_max1 = ts;
            if (oc > 0u && ts > op_max1) op_max1 = ts;
        }
    }

    int any0 = (empty && pop0 > 0) ? 1 : 0;
    int any1 = (empty && pop1 > 0) ? 1 : 0;
    if (any0) { mv_fit0 += (float)mv0; op_fit0 += (float)op0; }
    if (any1) { mv_fit1 += (float)mv0; op_fit1 += (float)op0; }

    float inv_mv = 1.0f / max(mv_sum, 1.0f);
    float inv_op = 1.0f / max(op_sum, 1.0f);

    half op_ff0 = (half)(op_fit0 * inv_op);
    half op_ff1 = (half)(op_fit1 * inv_op);
    half op_hf0 = (half)((op_fit0 > 0.5f) ? 1.0f : 0.0f);
    half op_hf1 = (half)((op_fit1 > 0.5f) ? 1.0f : 0.0f);
    half op_mx0 = (half)op_max0;
    half op_mx1 = (half)op_max1;

    out_feats[pbase + 52] = (half)(mv_fit0 * inv_mv);
    out_feats[pbase + 53] = (half)(mv_fit1 * inv_mv);
    out_feats[pbase + 54] = (half)(mv_fit0 * (1.0f / 20.0f));
    out_feats[pbase + 55] = (half)(mv_fit1 * (1.0f / 20.0f));
    out_feats[pbase + 56] = (half)((any0 && mv_fit0 <= 0.5f) ? 1.0f : 0.0f);
    out_feats[pbase + 57] = (half)((any1 && mv_fit1 <= 0.5f) ? 1.0f : 0.0f);
    out_feats[pbase + 58] = (half)mv_max0;
    out_feats[pbase + 59] = (half)mv_max1;
    out_feats[pbase + 60] = op_ff0;
    out_feats[pbase + 61] = op_ff1;
    out_feats[pbase + 62] = op_hf0;
    out_feats[pbase + 63] = op_hf1;
    out_feats[pbase + 64] = op_mx0;
    out_feats[pbase + 65] = op_mx1;

    out_feats[wbase + 52] = op_ff0;
    out_feats[wbase + 53] = op_ff1;
    out_feats[wbase + 54] = op_hf0;
    out_feats[wbase + 55] = op_hf1;
    out_feats[wbase + 56] = op_mx0;
    out_feats[wbase + 57] = op_mx1;
}
"""


def get_metal_kernels() -> Any | None:
    """Return compiled Metal shader library on macOS MPS, or `None` if unavailable."""
    global _COMPILED_LIB, _COMPILE_ATTEMPTED
    if _COMPILE_ATTEMPTED:
        return _COMPILED_LIB
    if sys.platform != "darwin":
        _COMPILE_ATTEMPTED = True
        return None
    if os.environ.get("ZEROBERRY_NO_METAL_KERNELS", "").strip().lower() in ("1", "true", "yes"):
        _COMPILE_ATTEMPTED = True
        return None
    if not (hasattr(torch, "mps") and torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        _COMPILE_ATTEMPTED = True
        return None
    with _LOCK:
        if _COMPILE_ATTEMPTED:
            return _COMPILED_LIB
        try:
            _COMPILED_LIB = torch.mps.compile_shader(_METAL_SOURCE)
        except Exception as exc:
            warnings.warn(f"Failed to compile Zeroberry Metal kernels; falling back to PyTorch MPS: {exc}", RuntimeWarning)
            _COMPILED_LIB = None
        _COMPILE_ATTEMPTED = True
        return _COMPILED_LIB
