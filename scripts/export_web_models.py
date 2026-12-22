#!/usr/bin/env python3
"""Export Zeroberry-Q and Zeroberry-AS PyTorch checkpoints to self-contained browser ONNX models.

Design contract (zero frontend changes when upgrading Rung 5 -> Rung 6):
- Both ONNX graphs consume raw MAGPIE integer arrays (int32) directly.
- All derived feature math (27-bit cross_sets unpacking via WebGPU-safe int32 arithmetic,
  playable_cs if enabled, global scalar normalization, residual spread skip, etc.) lives
  inside the ONNX graph itself.
- Weights >= 1024 elements are stored in FP16 inside the ONNX file (~3.6 MB for Q, ~9.0 MB
  for AS) and cast to FP32 for universal WebGPU + WASM SIMD execution with < 1e-3 parity.
- Emits web/public/assets/manifest.json advertising model metadata and capabilities.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.belief import (
    HIST_FEAT_DIM,
    MAX_RACK_K,
    SCALAR_DIM,
    BeliefModelConfig,
    ZeroBerryBeliefNet,
)
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, default_bonus_types
from zeroberry.models.vleaf import CachedVLeafConfig, ZeroBerryCachedVLeaf


def _unpack_cross_sets_int32(cs: torch.Tensor, pow2: torch.Tensor) -> torch.Tensor:
    """Unpack 27 bits from int32 cross_sets without BitShift/BitwiseAnd (WebGPU-safe).

    Args:
        cs:   [..., 2] int32 bitmask (non-negative, bits 0..26).
        pow2: [27] int32 powers of two [1, 2, 4, ..., 2^26].
    Returns:
        [..., 2, 27] float32 in {0.0, 1.0}.
    """
    q = torch.div(cs.unsqueeze(-1), pow2, rounding_mode="trunc")
    half_q = torch.div(q, 2, rounding_mode="trunc")
    bits = q - half_q * 2
    return bits.to(torch.float32)


def _transformer_block_forward(
    blk: nn.Module, x: torch.Tensor, return_tile_to_board_attn: bool = False
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Explicit attention forward (avoids fused SDPA op & optionally returns tile->board attn)."""
    b, s, d = x.shape
    n_heads = blk.n_heads
    head_dim = blk.head_dim

    h = blk.ln1(x)
    qkv = blk.qkv(h).reshape(b, s, 3, n_heads, head_dim)
    q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3)  # [B, H, S, Dh]
    k = qkv[:, :, 1, :, :].permute(0, 2, 3, 1)  # [B, H, Dh, S]
    v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3)  # [B, H, S, Dh]

    scale = 1.0 / math.sqrt(head_dim)
    attn_scores = torch.matmul(q, k) * scale  # [B, H, S, S]
    attn_probs = F.softmax(attn_scores, dim=-1)
    attn_out = torch.matmul(attn_probs, v)  # [B, H, S, Dh]
    attn_out = attn_out.permute(0, 2, 1, 3).reshape(b, s, d)
    x = x + blk.proj(attn_out)

    h2 = blk.ln2(x)
    x = x + blk.fc2(F.gelu(blk.fc1(h2)))

    tile_to_board: torch.Tensor | None = None
    if return_tile_to_board_attn:
        # Tokens: [0]=CLS, [1:226]=225 board squares, [226:253]=27 tile types
        # Average attention over heads: [B, 27, 225]
        tile_to_board = attn_probs[:, :, 1 + BOARD_SQUARES :, 1 : 1 + BOARD_SQUARES].mean(dim=1)
    return x, tile_to_board


class ZeroberryQWebWrapper(nn.Module):
    """ONNX-exportable wrapper around ZeroBerryQNet for dynamic B boards & T CSR moves."""

    def __init__(self, model: ZeroBerryQNet) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "pow2",
            torch.tensor([1 << i for i in range(ALPHABET_SIZE)], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "move_k_i32",
            torch.arange(15, dtype=torch.int32),
            persistent=False,
        )

    def forward(
        self,
        board_tiles: torch.Tensor,      # [B, 225] int32
        board_is_blank: torch.Tensor,   # [B, 225] int32
        cross_sets: torch.Tensor,       # [B, 225, 2] int32
        cross_scores: torch.Tensor,     # [B, 225, 2] int32
        anchors: torch.Tensor,          # [B, 225, 2] int32
        my_rack: torch.Tensor,          # [B, 27] int32
        unseen_counts: torch.Tensor,    # [B, 27] int32
        scalars: torch.Tensor,          # [B, 6] int32
        move_env_idx: torch.Tensor,     # [T] int32 in 0..B-1
        move_type: torch.Tensor,        # [T] int32
        row: torch.Tensor,              # [T] int32
        col: torch.Tensor,              # [T] int32
        dir_: torch.Tensor,             # [T] int32
        tiles_length: torch.Tensor,     # [T] int32
        tiles_played: torch.Tensor,     # [T] int32
        tiles: torch.Tensor,            # [T, 15] int32
        tile_is_blank: torch.Tensor,    # [T, 15] int32
        score: torch.Tensor,            # [T] int32
        leave_counts: torch.Tensor,     # [T, 27] int32
        is_bingo: torch.Tensor,         # [T] int32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        b = board_tiles.shape[0]
        bt = board_tiles.reshape(b, BOARD_SQUARES)
        bb = board_is_blank.reshape(b, BOARD_SQUARES).to(torch.float32)
        cs = cross_sets.reshape(b, BOARD_SQUARES, 2)
        csc = cross_scores.reshape(b, BOARD_SQUARES, 2).to(torch.float32) / 30.0
        anc = anchors.reshape(b, BOARD_SQUARES, 2).to(torch.float32)
        rack_f = my_rack.reshape(b, ALPHABET_SIZE).to(torch.float32)
        unseen_f = unseen_counts.reshape(b, ALPHABET_SIZE).to(torch.float32)
        sc = scalars[:, :6].to(torch.float32)

        # 1) CLS / global scalar token [B, 1, d]
        my_score = sc[:, 0]
        opp_score = sc[:, 1]
        cur_lead = my_score - opp_score  # [B]
        bag_size = sc[:, 2]
        opp_rack_size = sc[:, 3]
        consec_zero = sc[:, 4]
        turn_num = sc[:, 5]
        my_rack_total = rack_f.sum(dim=-1)

        global_feats = torch.stack(
            [
                my_score / 400.0,
                opp_score / 400.0,
                cur_lead / 100.0,
                bag_size / 86.0,
                (bag_size == 0.0).to(torch.float32),
                (bag_size >= 7.0).to(torch.float32),
                opp_rack_size / 7.0,
                my_rack_total / 7.0,
                consec_zero / 6.0,
                turn_num / 30.0,
            ],
            dim=-1,
        )  # [B, 10]
        cls_tok = m.cls_base.expand(b, -1, -1) + m.scalar_proj(global_feats).unsqueeze(1)

        # 2) Board tokens [B, 225, d]
        cs_bits = _unpack_cross_sets_int32(cs, self.pow2)  # [B, 225, 2, 27]
        cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0  # [B, 225, 2]
        cs_bits_flat = cs_bits.reshape(b, BOARD_SQUARES, 54)
        occupied = (bt > 0).to(torch.float32)
        sq_feats = torch.cat(
            [
                bb.unsqueeze(-1),
                occupied.unsqueeze(-1),
                anc,
                csc,
                cs_bits_flat,
                cs_pop,
            ],
            dim=-1,
        )  # [B, 225, 62]
        board_tok = (
            m.board_tile_emb(bt)
            + m.bonus_emb(m.bonus_types).unsqueeze(0)
            + m.row_emb(m.sq_rows).unsqueeze(0)
            + m.col_emb(m.sq_cols).unsqueeze(0)
            + m.sq_pos_emb.expand(b, -1, -1)
            + m.sq_feat_proj(sq_feats)
        )

        # 3) Tile-type tokens [B, 27, d]
        init_c = m.tile_init_counts.unsqueeze(0).expand(b, -1)
        t_score = m.tile_scores_norm.unsqueeze(0).expand(b, -1)
        tile_stats = torch.stack(
            [
                rack_f / 7.0,
                (rack_f > 0.0).to(torch.float32),
                (rack_f >= 2.0).to(torch.float32),
                unseen_f / init_c.clamp(min=1.0),
                unseen_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )  # [B, 27, 7]
        tile_tok = m.tile_token_emb.expand(b, -1, -1) + m.tile_stat_proj(tile_stats)

        x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)  # [B, 253, d]
        n_layers = len(m.blocks)
        tile_to_board_attn = None
        for idx, blk in enumerate(m.blocks):
            x, t2b = _transformer_block_forward(
                blk, x, return_tile_to_board_attn=(idx == n_layers - 1)
            )
            if t2b is not None:
                tile_to_board_attn = t2b  # [B, 27, 225]
        x = m.trunk_ln(x)

        sq_tok = x[:, 1 : 1 + BOARD_SQUARES, :]  # [B, 225, d]
        cls_h = m.q_cls_fc1(x[:, 0, :])  # [B, d_q_hidden]
        sq_q = m.sq_q_proj(sq_tok)  # [B, 225, d_sq_proj]
        tile_ctx = m.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])  # [B, 27, d_leave_ctx]

        # Spatial aux probs [B, 225, 4]
        if m.spatial_aux_head is not None:
            spatial_probs = torch.sigmoid(m.spatial_aux_head(sq_tok))
        else:
            spatial_probs = torch.zeros((b, BOARD_SQUARES, 4), dtype=torch.float32, device=x.device)

        # --- Per-move Q(s, a) head for B envs, T CSR moves ---
        is_place = move_type == 0
        is_exch = move_type == 1
        is_pass = move_type == 2

        k = self.move_k_i32.unsqueeze(0)  # [1, 15]
        rr = (row.unsqueeze(1) + k * dir_.unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        cc = (col.unsqueeze(1) + k * (1 - dir_).unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        sq_idx = rr * BOARD_DIM + cc  # [T, 15] int32
        flat_sq_idx = move_env_idx.unsqueeze(1) * BOARD_SQUARES + sq_idx  # [T, 15]

        valid = is_place.unsqueeze(1) & (tiles > 0)  # [T, 15]
        valid_f = valid.to(torch.float32).unsqueeze(-1)  # [T, 15, 1]

        sq_q_flat = sq_q.reshape(b * BOARD_SQUARES, m.config.d_sq_proj)
        gathered = F.embedding(flat_sq_idx, sq_q_flat)  # [T, 15, d_sq_proj]
        tile_h = m.placed_tile_emb(tiles)
        blank_h = m.placed_blank_emb(tile_is_blank)
        sq_comb = gathered + tile_h + blank_h
        if m.config.use_sq_tile_interaction:
            assert (
                m.sq_inter_proj is not None
                and m.tile_inter_proj is not None
                and m.sq_inter_out is not None
            )
            inter = m.sq_inter_proj(gathered) * m.tile_inter_proj(tile_h + blank_h)
            sq_comb = sq_comb + m.sq_inter_out(inter)

        denom = valid_f.sum(dim=1).clamp(min=1.0)
        sq_mean = (sq_comb * valid_f).sum(dim=1) / denom

        has_any = (valid_f.sum(dim=1) > 0.5).to(torch.float32)  # [T, 1]
        neg_val = torch.tensor(-1e4, dtype=torch.float32, device=x.device)
        sq_masked = torch.where(valid.unsqueeze(-1), sq_comb, neg_val)
        sq_max = sq_masked.max(dim=1).values * has_any

        perim_feats: list[torch.Tensor] = []
        if m.config.use_move_perimeter:
            assert m.sq_perim_proj is not None and m.perim_tile_emb is not None
            sq_perim_flat = m.sq_perim_proj(sq_tok).reshape(b * BOARD_SQUARES, m.config.d_sq_proj)
            board_empty_flat = (bt == 0).to(torch.float32).reshape(b * BOARD_SQUARES, 1)
            rr_raw = row.unsqueeze(1) + k * dir_.unsqueeze(1)
            cc_raw = col.unsqueeze(1) + k * (1 - dir_).unsqueeze(1)
            perp_r = (1 - dir_).unsqueeze(1)
            perp_c = dir_.unsqueeze(1)
            r_a, c_a = rr_raw - perp_r, cc_raw - perp_c
            r_b, c_b = rr_raw + perp_r, cc_raw + perp_c
            in_a = valid & (r_a >= 0) & (r_a < BOARD_DIM) & (c_a >= 0) & (c_a < BOARD_DIM)
            in_b = valid & (r_b >= 0) & (r_b < BOARD_DIM) & (c_b >= 0) & (c_b < BOARD_DIM)
            idx_a = r_a.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_a.clamp(0, BOARD_DIM - 1)
            idx_b = r_b.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_b.clamp(0, BOARD_DIM - 1)
            r_fc, c_fc = row - dir_, col - (1 - dir_)
            r_bc, c_bc = row + tiles_length * dir_, col + tiles_length * (1 - dir_)
            in_fc = is_place & (r_fc >= 0) & (r_fc < BOARD_DIM) & (c_fc >= 0) & (c_fc < BOARD_DIM)
            in_bc = is_place & (r_bc >= 0) & (r_bc < BOARD_DIM) & (c_bc >= 0) & (c_bc < BOARD_DIM)
            idx_fc = r_fc.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_fc.clamp(0, BOARD_DIM - 1)
            idx_bc = r_bc.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_bc.clamp(0, BOARD_DIM - 1)
            p_idx = torch.cat([idx_a, idx_b, idx_fc.unsqueeze(1), idx_bc.unsqueeze(1)], dim=1)
            flat_p_idx = move_env_idx.unsqueeze(1) * BOARD_SQUARES + p_idx
            p_in = torch.cat([in_a, in_b, in_fc.unsqueeze(1), in_bc.unsqueeze(1)], dim=1)
            p_empty = F.embedding(flat_p_idx, board_empty_flat).squeeze(-1) > 0.5
            p_valid = p_in & p_empty
            zeros_cap = torch.zeros((move_type.shape[0], 2), dtype=torch.int32, device=x.device)
            p_tiles = torch.cat([tiles, tiles, zeros_cap], dim=1)
            p_comb = F.embedding(flat_p_idx, sq_perim_flat) + m.perim_tile_emb(p_tiles)
            p_valid_f = p_valid.to(torch.float32).unsqueeze(-1)
            p_mean = (p_comb * p_valid_f).sum(dim=1) / p_valid_f.sum(dim=1).clamp(min=1.0)
            p_has_any = (p_valid_f.sum(dim=1) > 0.5).to(torch.float32)
            p_max = torch.where(p_valid.unsqueeze(-1), p_comb, neg_val).max(dim=1).values * p_has_any
            perim_feats = [p_mean, p_max]

        leave_f = leave_counts.to(torch.float32) / 7.0
        leave_static = m.leave_static_proj(leave_f)
        tc_flat = tile_ctx.reshape(b, ALPHABET_SIZE * m.config.d_leave_ctx)
        tc_per_move = F.embedding(move_env_idx, tc_flat).reshape(-1, ALPHABET_SIZE, m.config.d_leave_ctx)
        leave_ctx = torch.bmm(leave_f.unsqueeze(1), tc_per_move).squeeze(1)

        blanks_used = (
            (tile_is_blank > 0)
            & (valid | (is_exch.unsqueeze(1) & (k < tiles_length.unsqueeze(1))))
        ).to(torch.float32).sum(dim=1) / 2.0

        score_f = score.to(torch.float32)
        move_scalars = torch.stack(
            [
                score_f / 50.0,
                tiles_played.to(torch.float32) / 7.0,
                tiles_length.to(torch.float32) / 15.0,
                is_place.to(torch.float32),
                is_exch.to(torch.float32),
                is_pass.to(torch.float32),
                is_bingo.to(torch.float32),
                blanks_used,
                (is_place & (dir_ == 1)).to(torch.float32),
            ],
            dim=-1,
        )

        move_feat = torch.cat(
            [sq_mean, sq_max, *perim_feats, leave_static, leave_ctx, move_scalars],
            dim=-1,
        )
        cls_per_move = F.embedding(move_env_idx, cls_h)
        h = F.gelu(m.q_ln1(cls_per_move + m.q_move_fc1(move_feat)))
        h = F.gelu(m.q_ln2(m.q_fc2(h)))

        wdl_logits = m.wdl_head(h)
        wdl_probs = F.softmax(wdl_logits, dim=-1)  # [T, 3]
        spread_raw_norm = m.spread_head(h).squeeze(-1)  # [T]
        cur_lead_per_move = F.embedding(move_env_idx, cur_lead.unsqueeze(-1)).squeeze(-1)
        lead_after_pts = cur_lead_per_move + score_f  # [T]
        if m.config.residual_spread:
            spread_pred = spread_raw_norm * 100.0 + lead_after_pts
            delta_spread = spread_raw_norm * 100.0
        else:
            spread_pred = spread_raw_norm * 100.0
            delta_spread = spread_pred - lead_after_pts

        if m.opp_reply_score_head is not None:
            opp_reply_score = m.opp_reply_score_head(h).squeeze(-1) * 50.0
        else:
            opp_reply_score = torch.zeros_like(spread_pred)

        assert tile_to_board_attn is not None
        return (
            wdl_probs,
            spread_pred,
            delta_spread,
            opp_reply_score,
            spatial_probs,
            tile_to_board_attn,
        )


class ZeroberryASWebWrapper(nn.Module):
    """ONNX-exportable wrapper around ZeroBerryASNet for batched K after-states."""

    def __init__(self, model: ZeroBerryASNet, include_vleaf_outputs: bool = False) -> None:
        super().__init__()
        self.model = model
        self.include_vleaf_outputs = bool(include_vleaf_outputs)
        self.register_buffer(
            "pow2",
            torch.tensor([1 << i for i in range(ALPHABET_SIZE)], dtype=torch.int32),
            persistent=False,
        )

    def forward(
        self,
        board_tiles: torch.Tensor,      # [K, 225] int32
        board_is_blank: torch.Tensor,   # [K, 225] int32
        cross_sets: torch.Tensor,       # [K, 225, 2] int32
        cross_scores: torch.Tensor,     # [K, 225, 2] int32
        anchors: torch.Tensor,          # [K, 225, 2] int32
        newly_placed: torch.Tensor,     # [K, 225] int32
        leave_counts: torch.Tensor,     # [K, 27] int32
        unseen_counts: torch.Tensor,    # [K, 27] int32
        pre_scalars: torch.Tensor,      # [K, 6] int32
        move_type: torch.Tensor,        # [K] int32
        move_score: torch.Tensor,       # [K] int32
        tiles_played: torch.Tensor,     # [K] int32
        is_bingo: torch.Tensor,         # [K] int32
    ) -> tuple[torch.Tensor, ...]:
        m = self.model
        n = board_tiles.shape[0]

        bt = board_tiles.reshape(n, BOARD_SQUARES)
        bb = board_is_blank.reshape(n, BOARD_SQUARES).to(torch.float32)
        np_mask = newly_placed.reshape(n, BOARD_SQUARES).to(torch.float32)
        cs = cross_sets.reshape(n, BOARD_SQUARES, 2)
        csc = cross_scores.reshape(n, BOARD_SQUARES, 2).to(torch.float32) / 30.0
        anc = anchors.reshape(n, BOARD_SQUARES, 2).to(torch.float32)
        leave_f = leave_counts.reshape(n, ALPHABET_SIZE).to(torch.float32)
        unseen_f = unseen_counts.reshape(n, ALPHABET_SIZE).to(torch.float32)

        sc = pre_scalars[:, :6].to(torch.float32)
        my_sc_pre = sc[:, 0]
        opp_sc_pre = sc[:, 1]
        bag_pre = sc[:, 2]
        opp_rack_sz = sc[:, 3]
        consec_pre = sc[:, 4]
        turn_pre = sc[:, 5]

        is_place = move_type == 0
        is_exch = move_type == 1
        is_pass = move_type == 2
        m_score = move_score.to(torch.float32)
        t_played = tiles_played.to(torch.float32)
        bingo_f = is_bingo.to(torch.float32)

        my_sc_after = my_sc_pre + m_score
        lead_after = my_sc_after - opp_sc_pre
        zeros_n = torch.zeros_like(t_played)
        tiles_drawn = torch.where(
            is_place,
            torch.minimum(bag_pre, t_played),
            torch.where(is_exch, t_played, zeros_n),
        )
        bag_after = torch.where(is_place, (bag_pre - tiles_drawn).clamp(min=0.0), bag_pre)
        leave_total = leave_f.sum(dim=-1)
        is_going_out = (is_place & (bag_pre <= 0.5) & (leave_total <= 0.5)).to(torch.float32)
        consec_after = torch.where(is_place, zeros_n, consec_pre + 1.0)
        is_6_zeros = (consec_after >= 6.0).to(torch.float32)
        unseen_pts_bag0 = torch.where(
            bag_pre <= 0.5,
            (unseen_f * m.tile_scores_raw.unsqueeze(0)).sum(dim=-1) / 50.0,
            zeros_n,
        )

        global_feats = torch.stack(
            [
                my_sc_after / 400.0,
                opp_sc_pre / 400.0,
                lead_after / 100.0,
                m_score / 50.0,
                bag_pre / 86.0,
                bag_after / 86.0,
                (bag_after <= 0.5).to(torch.float32),
                (bag_after >= 7.0).to(torch.float32),
                tiles_drawn / 7.0,
                opp_rack_sz / 7.0,
                leave_total / 7.0,
                consec_after / 6.0,
                is_going_out,
                is_6_zeros,
                is_exch.to(torch.float32),
                is_pass.to(torch.float32),
                bingo_f,
                unseen_pts_bag0,
                (turn_pre + 1.0) / 30.0,
            ],
            dim=-1,
        )  # [K, 19]
        cls_tok = m.cls_base.expand(n, -1, -1) + m.scalar_proj(global_feats).unsqueeze(1)

        # 2) Post-move board tokens [K, 225, d]
        cs_bits = _unpack_cross_sets_int32(cs, self.pow2)  # [K, 225, 2, 27]
        cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0
        cs_bits_flat = cs_bits.reshape(n, BOARD_SQUARES, 54)
        occupied = (bt > 0).to(torch.float32)
        sq_feats = torch.cat(
            [
                bb.unsqueeze(-1),
                occupied.unsqueeze(-1),
                np_mask.unsqueeze(-1),
                anc,
                csc,
                cs_bits_flat,
                cs_pop,
            ],
            dim=-1,
        )  # [K, 225, 63]
        board_tok = (
            m.board_tile_emb(bt)
            + m.bonus_emb(m.bonus_types).unsqueeze(0)
            + m.row_emb(m.sq_rows).unsqueeze(0)
            + m.col_emb(m.sq_cols).unsqueeze(0)
            + m.sq_pos_emb
            + m.sq_feat_proj(sq_feats)
        )

        # Future-proof: support Rung 6 playable_cs_proj automatically if enabled in checkpoint
        cs_letters: torch.Tensor | None = None
        if m.playable_cs_proj is not None or self.include_vleaf_outputs:
            empty_sq = (bt == 0).to(torch.float32).reshape(n, BOARD_SQUARES, 1, 1)
            cs_letters = cs_bits[:, :, :, 1:] * empty_sq
        if m.playable_cs_proj is not None:
            assert cs_letters is not None
            cs_any = (cs_letters.sum(dim=-1) > 0.5).to(torch.float32)
            tile_sc_26 = m.tile_scores_norm[1:].reshape(1, 1, 1, 26)

            opp_has_bl = (unseen_f[:, 0:1] > 0.5).to(torch.float32)
            opp_let_av = (unseen_f[:, 1:] > 0.5).to(torch.float32)
            opp_av_26 = torch.maximum(opp_let_av, opp_has_bl).reshape(n, 1, 1, 26)
            opp_play_cs = (cs_letters * opp_av_26).reshape(n, BOARD_SQUARES, 52)
            opp_fit_cnt = (
                (cs_letters * unseen_f[:, 1:].reshape(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * unseen_f[:, 0].reshape(n, 1, 1)
            )
            opp_fit_frac = opp_fit_cnt / unseen_f.sum(dim=-1).clamp(min=1.0).reshape(n, 1, 1)
            opp_fit_norm = opp_fit_cnt / 20.0
            opp_hook_dead = ((cs_any > 0.5) & (opp_fit_cnt <= 0.5)).to(torch.float32)
            opp_max_sc = (cs_letters * opp_let_av.reshape(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)

            my_let_av = (leave_f[:, 1:] > 0.5).to(torch.float32)
            my_fit_cnt = (
                (cs_letters * leave_f[:, 1:].reshape(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * leave_f[:, 0].reshape(n, 1, 1)
            )
            my_fit_frac = my_fit_cnt / leave_f.sum(dim=-1).clamp(min=1.0).reshape(n, 1, 1)
            my_has_fit = (my_fit_cnt > 0.5).to(torch.float32)
            my_max_sc = (cs_letters * my_let_av.reshape(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)

            pcs_feats = torch.cat(
                [
                    opp_play_cs,
                    opp_fit_frac,
                    opp_fit_norm,
                    opp_hook_dead,
                    opp_max_sc,
                    my_fit_frac,
                    my_has_fit,
                    my_max_sc,
                ],
                dim=-1,
            )
            board_tok = board_tok + m.playable_cs_proj(pcs_feats)

        # 3) Leave + unseen tile-type tokens [K, 27, d]
        init_c = m.tile_init_counts.unsqueeze(0).expand(n, -1)
        t_score = m.tile_scores_norm.unsqueeze(0).expand(n, -1)
        tile_stats = torch.stack(
            [
                leave_f / 7.0,
                (leave_f > 0.0).to(torch.float32),
                (leave_f >= 2.0).to(torch.float32),
                unseen_f / init_c.clamp(min=1.0),
                unseen_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )
        tile_tok = m.tile_token_emb.expand(n, -1, -1) + m.tile_stat_proj(tile_stats)

        x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)  # [K, 253, d]
        n_layers = len(m.blocks)
        tile_to_board_attn = None
        for idx, blk in enumerate(m.blocks):
            x, t2b = _transformer_block_forward(
                blk, x, return_tile_to_board_attn=(idx == n_layers - 1)
            )
            if t2b is not None:
                tile_to_board_attn = t2b  # [K, 27, 225]
        x = m.trunk_ln(x)

        cls_out = x[:, 0, :]
        sq_out = x[:, 1 : 1 + BOARD_SQUARES, :]
        tile_out = x[:, 1 + BOARD_SQUARES :, :]

        leave_denom = leave_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        leave_pool = torch.bmm(leave_f.unsqueeze(1), tile_out).squeeze(1) / leave_denom

        np_denom = np_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        np_pool = torch.bmm(np_mask.unsqueeze(1), sq_out).squeeze(1) / np_denom

        h = torch.cat([cls_out, leave_pool, np_pool], dim=-1)
        h = F.gelu(m.head_ln1(m.head_fc1(h)))
        h = F.gelu(m.head_ln2(m.head_fc2(h)))

        wdl_logits = m.wdl_head(h)
        wdl_probs = F.softmax(wdl_logits, dim=-1)
        spread_raw_norm = m.spread_head(h).squeeze(-1)
        if m.config.residual_spread:
            spread_pred = spread_raw_norm * 100.0 + lead_after
            delta_spread = spread_raw_norm * 100.0
        else:
            spread_pred = spread_raw_norm * 100.0
            delta_spread = spread_pred - lead_after

        if m.opp_reply_score_head is not None:
            opp_reply_score = m.opp_reply_score_head(h).squeeze(-1) * 50.0
        else:
            opp_reply_score = torch.zeros_like(spread_pred)

        assert tile_to_board_attn is not None
        if self.include_vleaf_outputs:
            assert cs_letters is not None
            cs_any_hv = (cs_letters.sum(dim=-1) > 0.5).to(torch.float32).amax(dim=-1, keepdim=True)
            cs_let_hv = cs_letters.amax(dim=-2)
            sq_tile_fit = torch.cat([cs_any_hv, cs_let_hv], dim=-1)  # [K, 225, 27]
            return (
                wdl_probs,
                spread_pred,
                delta_spread,
                opp_reply_score,
                tile_to_board_attn,
                x,
                sq_tile_fit,
                wdl_logits,
                bag_after,
            )
        return wdl_probs, spread_pred, delta_spread, opp_reply_score, tile_to_board_attn


def _vleaf_cross_attn_block_forward(
    blk: nn.Module,
    q_tok: torch.Tensor,  # [M, R, 4, d_leaf]
    k_mem: torch.Tensor,  # [M, H, 253, Dh]
    v_mem: torch.Tensor,  # [M, H, 253, Dh]
) -> torch.Tensor:
    """Explicit 4D matmul+softmax cross-attention block (WebGPU-safe, zero fused SDPA)."""
    m = q_tok.shape[0]
    r = q_tok.shape[1]
    q_len = 4
    d = blk.d_leaf
    n_heads = blk.n_heads
    head_dim = blk.head_dim
    scale = 1.0 / math.sqrt(head_dim)

    # 1. Self-attention over the Q=4 world query tokens [M*R, H, 4, Dh]
    h = blk.ln_self(q_tok).reshape(-1, q_len, d)
    sqkv = blk.self_qkv(h).reshape(-1, q_len, 3, n_heads, head_dim)
    sq = sqkv[:, :, 0, :, :].permute(0, 2, 1, 3)  # [M*R, H, 4, Dh]
    sk = sqkv[:, :, 1, :, :].permute(0, 2, 3, 1)  # [M*R, H, Dh, 4]
    sv = sqkv[:, :, 2, :, :].permute(0, 2, 1, 3)  # [M*R, H, 4, Dh]
    s_attn = F.softmax(torch.matmul(sq, sk) * scale, dim=-1)
    s_out = torch.matmul(s_attn, sv).permute(0, 2, 1, 3).reshape(m, r, q_len, d)
    q_tok = q_tok + blk.self_proj(s_out)

    # 2. Cross-attention: pack all R worlds' Q tokens along sequence dim [M, H, R*4, Dh]
    qh = blk.q_proj(blk.ln_q(q_tok)).reshape(m, r * q_len, n_heads, head_dim).permute(0, 2, 1, 3)
    k_mem_t = k_mem.permute(0, 1, 3, 2)  # [M, H, Dh, 253]
    c_attn = F.softmax(torch.matmul(qh, k_mem_t) * scale, dim=-1)  # [M, H, R*4, 253]
    c_out = torch.matmul(c_attn, v_mem).permute(0, 2, 1, 3).reshape(m, r, q_len, d)
    q_tok = q_tok + blk.cross_proj(c_out)

    # 3. FFN
    q_tok = q_tok + blk.fc2(F.gelu(blk.fc1(blk.ln_ff(q_tok))))
    return q_tok


class ZeroberryCachedVLeafWebWrapper(nn.Module):
    """ONNX-exportable wrapper combining ZeroBerryCachedVLeaf.encode_cache + score_worlds.

    Consumes AS-a trunk outputs (`tokens`, `sq_tile_fit`, `base_wdl_logits`, `base_spread_pred` in points,
    `bag_after`) plus `[M, R, 27]` world racks, keeping the projected KV cache tensors on-GPU inside one graph.
    """

    def __init__(self, model: ZeroBerryCachedVLeaf) -> None:
        super().__init__()
        self.model = model

    def _encode_rack_feats(
        self,
        rc: torch.Tensor,         # [M, R, 27] float32
        tile_leaf: torch.Tensor,  # [M, 27, dl] float32
        hook_leaf: torch.Tensor,  # [M, 27, dl] float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sz = rc.sum(dim=-1, keepdim=True)  # [M, R, 1]
        denom = sz.clamp(min=1.0)
        t_pool = torch.bmm(rc, tile_leaf) / denom  # [M, R, dl]
        h_pool = torch.bmm(rc, hook_leaf) / denom  # [M, R, dl]
        pts = (rc * self.model.tile_scores_norm.reshape(1, 1, ALPHABET_SIZE)).sum(dim=-1, keepdim=True) / 3.0
        feats = torch.cat(
            [
                rc / 7.0,
                (rc > 0.5).to(torch.float32),
                (rc >= 1.5).to(torch.float32),
                t_pool,
                h_pool,
                pts,
                sz / 7.0,
            ],
            dim=-1,
        )
        return feats, pts

    def forward(
        self,
        tokens: torch.Tensor,            # [M, 253, d_trunk] float32
        sq_tile_fit: torch.Tensor,       # [M, 225, 27] float32
        base_wdl_logits: torch.Tensor,   # [M, 3] float32
        base_spread_pred: torch.Tensor,  # [M] float32 (points; delta_sp * 100 added directly)
        bag_after: torch.Tensor,         # [M] float32
        unseen_after: torch.Tensor,      # [M, 27] int32
        leave_counts: torch.Tensor,      # [M, 27] int32
        opp_rack: torch.Tensor,          # [M, R, 27] int32
        my_rack_after: torch.Tensor,     # [M, R, 27] int32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vm = self.model
        m = tokens.shape[0]
        r = opp_rack.shape[1]

        # 1. Candidate-level cache projections (computed ONCE per M candidate)
        cls_out = tokens[:, 0, :]                                # [M, d_trunk]
        sq_out = tokens[:, 1 : 1 + BOARD_SQUARES, :]             # [M, 225, d_trunk]
        tile_out = tokens[:, 1 + BOARD_SQUARES :, :]             # [M, 27, d_trunk]

        mem_leaf = vm.mem_ln(vm.mem_proj(tokens))                # [M, 253, dl]
        kv_k: list[torch.Tensor] = []
        kv_v: list[torch.Tensor] = []
        for blk in vm.blocks:
            kv = blk.kv_proj(mem_leaf).reshape(m, 253, 2, blk.n_heads, blk.head_dim)
            k_m = kv[:, :, 0, :, :].permute(0, 2, 1, 3)          # [M, H, 253, Dh]
            v_m = kv[:, :, 1, :, :].permute(0, 2, 1, 3)          # [M, H, 253, Dh]
            kv_k.append(k_m)
            kv_v.append(v_m)

        cls_leaf = vm.cls_proj(cls_out)                          # [M, dl]
        tile_leaf = vm.tile_proj(tile_out)                       # [M, 27, dl]
        sq_hook = vm.sq_hook_proj(sq_out)                        # [M, 225, dl]
        fit_denom = sq_tile_fit.sum(dim=1).clamp(min=1.0).unsqueeze(-1)  # [M, 27, 1]
        hook_leaf = torch.bmm(sq_tile_fit.transpose(1, 2), sq_hook) / fit_denom  # [M, 27, dl]

        # 2. World-level scoring across [M, R] CRN worlds
        or_f = opp_rack.to(torch.float32)                        # [M, R, 27]
        mr_f = my_rack_after.to(torch.float32)                   # [M, R, 27]
        lv_f = leave_counts.to(torch.float32).unsqueeze(1)       # [M, 1, 27]
        un_f = unseen_after.to(torch.float32).unsqueeze(1)       # [M, 1, 27]

        drawn_f = (mr_f - lv_f).clamp(min=0.0)
        has_my = (mr_f.sum(dim=-1, keepdim=True) > 0.5).to(torch.float32)
        has_opp = (or_f.sum(dim=-1, keepdim=True) > 0.5).to(torch.float32)

        opp_feats, opp_pts = self._encode_rack_feats(or_f, tile_leaf, hook_leaf)
        my_feats, my_pts = self._encode_rack_feats(mr_f, tile_leaf, hook_leaf)
        dr_feats, dr_pts = self._encode_rack_feats(drawn_f, tile_leaf, hook_leaf)

        q_opp = vm.opp_rack_enc(opp_feats)                       # [M, R, dl]
        q_my = vm.my_rack_enc(my_feats)                          # [M, R, dl]
        q_dr = vm.my_drawn_enc(dr_feats)                         # [M, R, dl]

        bag_rem = (un_f - or_f - drawn_f).clamp(min=0.0)         # [M, R, 27]
        init_c = vm.tile_init_counts.reshape(1, 1, ALPHABET_SIZE).clamp(min=1.0)
        zeros_mr1 = torch.zeros_like(has_opp)                    # [M, R, 1]
        bag_after_f = (bag_after / 86.0).reshape(m, 1, 1) + zeros_mr1  # [M, R, 1]
        cls_exp = cls_leaf.unsqueeze(1) + torch.zeros_like(q_opp)      # [M, R, dl]
        ctx_in = torch.cat(
            [cls_exp, bag_rem / init_c, bag_after_f, opp_pts, my_pts, dr_pts, has_opp, has_my],
            dim=-1,
        )
        q_ctx = vm.world_ctx_enc(ctx_in)                         # [M, R, dl]

        q_tok = torch.stack([q_ctx, q_opp, q_my, q_dr], dim=2)   # [M, R, 4, dl]
        for blk, k_m, v_m in zip(vm.blocks, kv_k, kv_v):
            q_tok = _vleaf_cross_attn_block_forward(blk, q_tok, k_m, v_m)
        q_tok = vm.out_ln(q_tok)

        flat_q = q_tok.reshape(m, r, 4 * vm.config.d_leaf)
        h = F.gelu(vm.head_ln(vm.head_fc(flat_q)))

        delta_wdl = vm.delta_wdl_head(h)                         # [M, R, 3]
        delta_sp = vm.delta_spread_head(h).squeeze(-1)           # [M, R] (norm /100)

        wdl_logits = base_wdl_logits.unsqueeze(1) + delta_wdl
        wdl_probs = F.softmax(wdl_logits, dim=-1)                # [M, R, 3]
        spread_pred = base_spread_pred.unsqueeze(1) + delta_sp * 100.0  # [M, R] (points)
        return wdl_probs, spread_pred


def _group_norm_explicit(gn: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """Explicit GroupNorm via Reshape+ReduceMean+Sqrt (avoids opset/WebGPU GroupNorm quirks)."""
    b, c, h, w = x.shape
    g = gn.num_groups
    xg = x.reshape(b, g, c // g, h * w)
    mean = xg.mean(dim=(2, 3), keepdim=True)
    diff = xg - mean
    var = (diff * diff).mean(dim=(2, 3), keepdim=True)
    xn = (diff / torch.sqrt(var + gn.eps)).reshape(b, c, h, w)
    return xn * gn.weight.reshape(1, c, 1, 1) + gn.bias.reshape(1, c, 1, 1)


def _torch_encoder_layer_forward(layer: nn.TransformerEncoderLayer, x: torch.Tensor) -> torch.Tensor:
    """Explicit Pre-LN TransformerEncoderLayer forward (avoids fused SDPA in ONNX opset 17)."""
    b, s, d = x.shape
    n_heads = layer.self_attn.num_heads
    head_dim = d // n_heads

    h = layer.norm1(x)
    qkv = F.linear(h, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
    qkv = qkv.reshape(b, s, 3, n_heads, head_dim)
    q = qkv[:, :, 0, :, :].permute(0, 2, 1, 3)  # [B, H, S, Dh]
    k = qkv[:, :, 1, :, :].permute(0, 2, 3, 1)  # [B, H, Dh, S]
    v = qkv[:, :, 2, :, :].permute(0, 2, 1, 3)  # [B, H, S, Dh]

    scale = 1.0 / math.sqrt(head_dim)
    attn_probs = F.softmax(torch.matmul(q, k) * scale, dim=-1)
    attn_out = torch.matmul(attn_probs, v).permute(0, 2, 1, 3).reshape(b, s, d)
    attn_out = F.linear(attn_out, layer.self_attn.out_proj.weight, layer.self_attn.out_proj.bias)
    x = x + attn_out

    h2 = layer.norm2(x)
    x = x + layer.linear2(F.gelu(layer.linear1(h2)))
    return x


class ZeroberryBeliefWebWrapper(nn.Module):
    """ONNX-exportable wrapper around ZeroBerryBeliefNet (B=1, WebGPU-safe ops)."""

    def __init__(self, model: ZeroBerryBeliefNet) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "tile_ids",
            torch.arange(ALPHABET_SIZE, dtype=torch.int32),
            persistent=False,
        )

    def forward(
        self,
        board_tiles: torch.Tensor,      # [1, 225] int32
        board_is_blank: torch.Tensor,   # [1, 225] int32
        last_placed_mask: torch.Tensor, # [1, 225] int32
        unseen: torch.Tensor,           # [1, 27] int32
        my_rack: torch.Tensor,          # [1, 27] int32
        scalars: torch.Tensor,          # [1, 12] float32
        hist: torch.Tensor,             # [1, H, 36] float32
        cf_feats: torch.Tensor,         # [1, 27, cf_dim] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = self.model
        bt = board_tiles.reshape(1, BOARD_DIM, BOARD_DIM)
        tb_e = m.tile_board_emb(bt).permute(0, 3, 1, 2)  # [1, 24, 15, 15]
        bn_e = m.bonus_emb(m.bonus_types).permute(2, 0, 1).unsqueeze(0)  # [1, 8, 15, 15]
        blk = board_is_blank.to(torch.float32).reshape(1, 1, BOARD_DIM, BOARD_DIM)
        lpm = last_placed_mask.to(torch.float32).reshape(1, 1, BOARD_DIM, BOARD_DIM)

        x = torch.cat([tb_e, bn_e, blk, lpm], dim=1)  # [1, 34, 15, 15]
        # board_stem: Conv2d -> GroupNorm -> SiLU
        x = m.board_stem[0](x)
        x = _group_norm_explicit(m.board_stem[1], x)
        x = x * torch.sigmoid(x)
        for blk_mod in m.board_blocks:
            h = blk_mod.conv1(x)
            h = _group_norm_explicit(blk_mod.gn1, h)
            h = h * torch.sigmoid(h)
            h = blk_mod.conv2(h)
            h = _group_norm_explicit(blk_mod.gn2, h)
            s = x + h
            x = s * torch.sigmoid(s)

        b_mean = x.mean(dim=(2, 3))
        b_max = x.amax(dim=(2, 3))

        # History encoder
        h = m.hist_proj[0](hist)
        h = h * torch.sigmoid(h)
        h = m.hist_proj[2](h) + m.hist_pos
        for layer in m.hist_enc.layers:
            h = _torch_encoder_layer_forward(layer, h)
        h0 = h[:, 0, :]
        h_mean = h.mean(dim=1)

        # Global context fusion
        g = m.glob_proj[0](torch.cat([b_mean, b_max, h0, h_mean, scalars], dim=-1))
        g = m.glob_proj[1](g)
        g = g * torch.sigmoid(g)
        glob = m.glob_proj[3](g)  # [1, d_tile]

        # 27 tile tokens
        u_f = unseen.to(torch.float32)
        u_tot = u_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        u_frac = u_f / u_tot
        mr_f = my_rack.to(torch.float32) / 7.0
        last_p = hist[:, 0, 9:]
        hist_p = hist[:, :, 9:].sum(dim=1).clamp(max=1.0)
        cf = cf_feats if m.config.use_cf else torch.zeros_like(cf_feats)

        t_emb = m.tile_id_emb(self.tile_ids).unsqueeze(0)  # [1, 27, 32]
        t_scalar = torch.stack([u_f / 12.0, u_frac, mr_f, last_p, hist_p], dim=-1)  # [1, 27, 5]
        glob_exp = glob.unsqueeze(1).expand(1, ALPHABET_SIZE, -1)

        tok = m.tile_stem[0](torch.cat([t_emb, t_scalar, cf, glob_exp], dim=-1))
        tok = m.tile_stem[1](tok)
        tok = tok * torch.sigmoid(tok)
        for layer in m.tile_enc.layers:
            tok = _torch_encoder_layer_forward(layer, tok)
        tok = m.tile_norm(tok)  # [1, 27, d_tile]

        M = m.config.n_mix
        pi_logits = m.pi_head(tok.mean(dim=1) + glob)  # [1, M or M+1]
        f_keep = m.keep_head(tok).reshape(1, ALPHABET_SIZE, M, MAX_RACK_K + 1).permute(0, 2, 1, 3)
        f_exch = m.exch_head(tok).reshape(1, ALPHABET_SIZE, M, MAX_RACK_K + 1).permute(0, 2, 1, 3)
        f_keep = f_keep - f_keep[:, :, :, :1]
        f_exch = f_exch - f_exch[:, :, :, :1]
        if m.config.use_unif_component:
            zeros_comp = torch.zeros(
                (1, 1, ALPHABET_SIZE, MAX_RACK_K + 1), dtype=torch.float32, device=tok.device
            )
            f_keep = torch.cat([zeros_comp, f_keep], dim=1)
            f_exch = torch.cat([zeros_comp, f_exch], dim=1)
        aux_pres_probs = torch.sigmoid(m.aux_pres_head(tok).squeeze(-1))  # [1, 27]
        return pi_logits, f_keep, f_exch, aux_pres_probs


class ZeroberryQBatchedWebWrapper(nn.Module):
    """Batched B-env (shared board) CSR wrapper around ZeroBerryQNet for Belief v2 Observer Q."""

    def __init__(self, model: ZeroBerryQNet) -> None:
        super().__init__()
        if model.config.use_move_perimeter:
            raise NotImplementedError(
                "ZeroberryQBatchedWebWrapper does not implement use_move_perimeter=True"
            )
        self.model = model
        self.register_buffer(
            "pow2",
            torch.tensor([1 << i for i in range(ALPHABET_SIZE)], dtype=torch.int32),
            persistent=False,
        )
        self.register_buffer(
            "move_k_i32",
            torch.arange(15, dtype=torch.int32),
            persistent=False,
        )

    def forward(
        self,
        board_tiles: torch.Tensor,      # [1, 225] int32 (shared pre-move board)
        board_is_blank: torch.Tensor,   # [1, 225] int32
        cross_sets: torch.Tensor,       # [1, 225, 2] int32
        cross_scores: torch.Tensor,     # [1, 225, 2] int32
        anchors: torch.Tensor,          # [1, 225, 2] int32
        my_rack: torch.Tensor,          # [B, 27] int32
        unseen_counts: torch.Tensor,    # [B, 27] int32
        scalars: torch.Tensor,          # [B, 6] int32
        move_env_idx: torch.Tensor,     # [T] int32 in 0..B-1
        move_type: torch.Tensor,        # [T] int32
        row: torch.Tensor,              # [T] int32
        col: torch.Tensor,              # [T] int32
        dir_: torch.Tensor,             # [T] int32
        tiles_length: torch.Tensor,     # [T] int32
        tiles_played: torch.Tensor,     # [T] int32
        tiles: torch.Tensor,            # [T, 15] int32
        tile_is_blank: torch.Tensor,    # [T, 15] int32
        score: torch.Tensor,            # [T] int32
        leave_counts: torch.Tensor,     # [T, 27] int32
        is_bingo: torch.Tensor,         # [T] int32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        b = my_rack.shape[0]

        bt1 = board_tiles.reshape(1, BOARD_SQUARES)
        bb1 = board_is_blank.reshape(1, BOARD_SQUARES).to(torch.float32)
        cs1 = cross_sets.reshape(1, BOARD_SQUARES, 2)
        csc1 = cross_scores.reshape(1, BOARD_SQUARES, 2).to(torch.float32) / 30.0
        anc1 = anchors.reshape(1, BOARD_SQUARES, 2).to(torch.float32)

        rack_f = my_rack.reshape(b, ALPHABET_SIZE).to(torch.float32)
        unseen_f = unseen_counts.reshape(b, ALPHABET_SIZE).to(torch.float32)
        sc = scalars[:, :6].to(torch.float32)

        my_score = sc[:, 0]
        opp_score = sc[:, 1]
        cur_lead = my_score - opp_score  # [B]
        bag_size = sc[:, 2]
        opp_rack_size = sc[:, 3]
        consec_zero = sc[:, 4]
        turn_num = sc[:, 5]
        my_rack_total = rack_f.sum(dim=-1)

        global_feats = torch.stack(
            [
                my_score / 400.0,
                opp_score / 400.0,
                cur_lead / 100.0,
                bag_size / 86.0,
                (bag_size == 0.0).to(torch.float32),
                (bag_size >= 7.0).to(torch.float32),
                opp_rack_size / 7.0,
                my_rack_total / 7.0,
                consec_zero / 6.0,
                turn_num / 30.0,
            ],
            dim=-1,
        )  # [B, 10]
        cls_tok = m.cls_base.expand(b, -1, -1) + m.scalar_proj(global_feats).unsqueeze(1)

        # Compute board token embeddings ONCE and expand across B counterfactual racks
        cs_bits = _unpack_cross_sets_int32(cs1, self.pow2)
        cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0
        cs_bits_flat = cs_bits.reshape(1, BOARD_SQUARES, 54)
        occupied = (bt1 > 0).to(torch.float32)
        sq_feats = torch.cat(
            [bb1.unsqueeze(-1), occupied.unsqueeze(-1), anc1, csc1, cs_bits_flat, cs_pop],
            dim=-1,
        )
        board_tok_1 = (
            m.board_tile_emb(bt1)
            + m.bonus_emb(m.bonus_types).unsqueeze(0)
            + m.row_emb(m.sq_rows).unsqueeze(0)
            + m.col_emb(m.sq_cols).unsqueeze(0)
            + m.sq_pos_emb
            + m.sq_feat_proj(sq_feats)
        )
        board_tok = board_tok_1.expand(b, -1, -1)

        init_c = m.tile_init_counts.unsqueeze(0).expand(b, -1)
        t_score = m.tile_scores_norm.unsqueeze(0).expand(b, -1)
        tile_stats = torch.stack(
            [
                rack_f / 7.0,
                (rack_f > 0.0).to(torch.float32),
                (rack_f >= 2.0).to(torch.float32),
                unseen_f / init_c.clamp(min=1.0),
                unseen_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )
        tile_tok = m.tile_token_emb.expand(b, -1, -1) + m.tile_stat_proj(tile_stats)

        x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)  # [B, 253, d]
        for blk in m.blocks:
            x, _ = _transformer_block_forward(blk, x, return_tile_to_board_attn=False)
        x = m.trunk_ln(x)

        cls_h = m.q_cls_fc1(x[:, 0, :])  # [B, d_q_hidden]
        sq_q = m.sq_q_proj(x[:, 1 : 1 + BOARD_SQUARES, :])  # [B, 225, d_sq_proj]
        tile_ctx = m.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])  # [B, 27, d_leave_ctx]

        # CSR move head across all B envs
        is_place = move_type == 0
        is_exch = move_type == 1
        is_pass = move_type == 2

        k = self.move_k_i32.unsqueeze(0)
        rr = (row.unsqueeze(1) + k * dir_.unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        cc = (col.unsqueeze(1) + k * (1 - dir_).unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        sq_idx = rr * BOARD_DIM + cc  # [T, 15]
        flat_sq_idx = move_env_idx.unsqueeze(1) * BOARD_SQUARES + sq_idx  # [T, 15]

        valid = is_place.unsqueeze(1) & (tiles > 0)
        valid_f = valid.to(torch.float32).unsqueeze(-1)

        sq_q_flat = sq_q.reshape(b * BOARD_SQUARES, m.config.d_sq_proj)
        gathered = F.embedding(flat_sq_idx, sq_q_flat)  # [T, 15, d_sq_proj]
        tile_h = m.placed_tile_emb(tiles)
        blank_h = m.placed_blank_emb(tile_is_blank)
        sq_comb = gathered + tile_h + blank_h
        if m.config.use_sq_tile_interaction:
            assert (
                m.sq_inter_proj is not None
                and m.tile_inter_proj is not None
                and m.sq_inter_out is not None
            )
            inter = m.sq_inter_proj(gathered) * m.tile_inter_proj(tile_h + blank_h)
            sq_comb = sq_comb + m.sq_inter_out(inter)

        denom = valid_f.sum(dim=1).clamp(min=1.0)
        sq_mean = (sq_comb * valid_f).sum(dim=1) / denom

        has_any = (valid_f.sum(dim=1) > 0.5).to(torch.float32)
        neg_val = torch.tensor(-1e4, dtype=torch.float32, device=x.device)
        sq_max = torch.where(valid.unsqueeze(-1), sq_comb, neg_val).max(dim=1).values * has_any

        leave_f = leave_counts.to(torch.float32) / 7.0
        leave_static = m.leave_static_proj(leave_f)
        tc_flat = tile_ctx.reshape(b, ALPHABET_SIZE * m.config.d_leave_ctx)
        tc_per_move = F.embedding(move_env_idx, tc_flat).reshape(-1, ALPHABET_SIZE, m.config.d_leave_ctx)
        leave_ctx = torch.bmm(leave_f.unsqueeze(1), tc_per_move).squeeze(1)

        blanks_used = (
            (tile_is_blank > 0)
            & (valid | (is_exch.unsqueeze(1) & (k < tiles_length.unsqueeze(1))))
        ).to(torch.float32).sum(dim=1) / 2.0

        score_f = score.to(torch.float32)
        move_scalars = torch.stack(
            [
                score_f / 50.0,
                tiles_played.to(torch.float32) / 7.0,
                tiles_length.to(torch.float32) / 15.0,
                is_place.to(torch.float32),
                is_exch.to(torch.float32),
                is_pass.to(torch.float32),
                is_bingo.to(torch.float32),
                blanks_used,
                (is_place & (dir_ == 1)).to(torch.float32),
            ],
            dim=-1,
        )

        move_feat = torch.cat([sq_mean, sq_max, leave_static, leave_ctx, move_scalars], dim=-1)
        cls_per_move = F.embedding(move_env_idx, cls_h)
        h = F.gelu(m.q_ln1(cls_per_move + m.q_move_fc1(move_feat)))
        h = F.gelu(m.q_ln2(m.q_fc2(h)))

        wdl_probs = F.softmax(m.wdl_head(h), dim=-1)
        wp = wdl_probs[:, 2] + 0.5 * wdl_probs[:, 1]
        spread_raw_norm = m.spread_head(h).squeeze(-1)
        lead_per_move = F.embedding(move_env_idx, cur_lead.unsqueeze(-1)).squeeze(-1)
        if m.config.residual_spread:
            spread_pred = spread_raw_norm * 100.0 + (lead_per_move + score_f)
        else:
            spread_pred = spread_raw_norm * 100.0
        return wp, spread_pred


def compress_weights_fp16(model_proto: onnx.ModelProto, min_elems: int = 1024) -> onnx.ModelProto:
    """Store large FP32 weight initializers in FP16 and insert Cast(FP16 -> FP32) nodes.

    This cuts ONNX download size by ~2x (~3.6 MB for Q, ~9.0 MB for AS) while keeping
    all runtime compute in FP32 for universal WebGPU + WASM SIMD compatibility and <1e-3 parity.
    """
    graph = model_proto.graph
    converted: dict[str, str] = {}
    new_inits = []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elems and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) < 60000.0:
                fp16_name = init.name + "__fp16"
                arr16 = arr.astype(np.float16)
                new_init = numpy_helper.from_array(arr16, name=fp16_name)
                new_inits.append(new_init)
                converted[init.name] = fp16_name
                continue
        new_inits.append(init)

    if not converted:
        return model_proto

    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    cast_nodes = [
        helper.make_node(
            "Cast",
            inputs=[fp16_name],
            outputs=[orig_name],
            to=TensorProto.FLOAT,
            name=f"cast_w_{i}",
        )
        for i, (orig_name, fp16_name) in enumerate(converted.items())
    ]
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)
    onnx.checker.check_model(model_proto)
    return model_proto


def _make_sample_q_inputs(T: int = 12, B: int = 1, seed: int = 123) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    board_tiles = np.zeros((B, BOARD_SQUARES), dtype=np.int32)
    board_is_blank = np.zeros((B, BOARD_SQUARES), dtype=np.int32)
    # Place realistic words across center (varied per env when B > 1)
    for b_i in range(B):
        for i, ch in enumerate([17, 21, 1, 18, 20, 26]):  # QUARTZ
            board_tiles[b_i, 7 * 15 + 5 + i] = ch
        board_is_blank[b_i, 7 * 15 + 10] = 1  # blank Z
        if b_i > 0:
            board_tiles[b_i, (8 + (b_i % 3)) * 15 + 7] = int(rng.integers(1, 27))
    cross_sets = rng.integers(0, (1 << 27), size=(B, BOARD_SQUARES, 2), dtype=np.int32)
    cross_sets[board_tiles > 0] = 0
    cross_scores = rng.integers(0, 25, size=(B, BOARD_SQUARES, 2), dtype=np.int32)
    cross_scores[board_tiles > 0] = 0
    anchors = rng.integers(0, 2, size=(B, BOARD_SQUARES, 2), dtype=np.int32)
    my_rack = np.zeros((B, ALPHABET_SIZE), dtype=np.int32)
    for b_i in range(B):
        my_rack[b_i, 0] = 1  # blank
        my_rack[b_i, 1] = 1  # A
        my_rack[b_i, 5] = 2  # E E
        my_rack[b_i, 18] = 1  # R
        my_rack[b_i, 19] = 1  # S
        my_rack[b_i, 20] = 1  # T
    unseen = np.tile(
        np.array(
            [[1, 7, 2, 2, 4, 10, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 0, 4, 5, 4, 3, 2, 2, 1, 2, 0]],
            dtype=np.int32,
        ),
        (B, 1),
    )
    scalars = np.tile(np.array([[142, 128, 62, 7, 0, 11]], dtype=np.int32), (B, 1))
    for b_i in range(B):
        scalars[b_i, 0] += b_i * 7
        scalars[b_i, 1] -= b_i * 3

    move_env_idx = (np.arange(T, dtype=np.int32) % B).astype(np.int32)
    move_type = np.zeros((T,), dtype=np.int32)
    row = rng.integers(0, 11, size=(T,), dtype=np.int32)
    col = rng.integers(0, 11, size=(T,), dtype=np.int32)
    dir_ = rng.integers(0, 2, size=(T,), dtype=np.int32)
    tiles_length = rng.integers(2, 7, size=(T,), dtype=np.int32)
    tiles_played = np.minimum(tiles_length, 5).astype(np.int32)
    tiles = np.zeros((T, 15), dtype=np.int32)
    tile_is_blank = np.zeros((T, 15), dtype=np.int32)
    score = rng.integers(8, 75, size=(T,), dtype=np.int32)
    leave_counts = np.zeros((T, ALPHABET_SIZE), dtype=np.int32)
    is_bingo = np.zeros((T,), dtype=np.int32)

    for i in range(T):
        eb = int(move_env_idx[i])
        if T >= 3 and i == T - 1:
            # Pass move
            move_type[i] = 2
            row[i] = col[i] = dir_[i] = tiles_length[i] = tiles_played[i] = score[i] = 0
            leave_counts[i] = my_rack[eb]
        elif T >= 3 and i == T - 2:
            # Exchange including blank
            move_type[i] = 1
            row[i] = col[i] = dir_[i] = score[i] = 0
            tiles_length[i] = 3
            tiles_played[i] = 3
            tiles[i, :3] = [0, 1, 5]
            tile_is_blank[i, 0] = 1
            leave_counts[i] = my_rack[eb]
            leave_counts[i, 0] -= 1
            leave_counts[i, 1] -= 1
            leave_counts[i, 5] -= 1
        else:
            ln = int(tiles_length[i])
            tiles[i, :ln] = rng.integers(0, 27, size=(ln,), dtype=np.int32)
            tiles[i, 0] = rng.integers(1, 27, dtype=np.int32)
            if i % 3 == 0:
                tile_is_blank[i, 0] = 1
            if i == 0:
                tiles_played[i] = 7
                is_bingo[i] = 1
            leave_counts[i, 5] = 1
            leave_counts[i, 19] = 1

    return {
        "board_tiles": board_tiles,
        "board_is_blank": board_is_blank,
        "cross_sets": cross_sets,
        "cross_scores": cross_scores,
        "anchors": anchors,
        "my_rack": my_rack,
        "unseen_counts": unseen,
        "scalars": scalars,
        "move_env_idx": move_env_idx,
        "move_type": move_type,
        "row": row,
        "col": col,
        "dir": dir_,
        "tiles_length": tiles_length,
        "tiles_played": tiles_played,
        "tiles": tiles,
        "tile_is_blank": tile_is_blank,
        "score": score,
        "leave_counts": leave_counts,
        "is_bingo": is_bingo,
    }


def _make_sample_as_inputs(K: int = 8, seed: int = 456) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    board_tiles = np.zeros((K, BOARD_SQUARES), dtype=np.int32)
    board_is_blank = np.zeros((K, BOARD_SQUARES), dtype=np.int32)
    newly_placed = np.zeros((K, BOARD_SQUARES), dtype=np.int32)
    for k in range(K):
        for j, ch in enumerate([17, 21, 1, 18, 20, 26]):
            board_tiles[k, 7 * 15 + 5 + j] = ch
        board_is_blank[k, 7 * 15 + 10] = 1
        if k < K - 2:
            for j in range(3):
                sq = (8 + j) * 15 + 7
                board_tiles[k, sq] = int(rng.integers(1, 27))
                newly_placed[k, sq] = 1
    cross_sets = rng.integers(0, (1 << 27), size=(K, BOARD_SQUARES, 2), dtype=np.int32)
    cross_sets[board_tiles > 0] = 0
    cross_scores = rng.integers(0, 25, size=(K, BOARD_SQUARES, 2), dtype=np.int32)
    cross_scores[board_tiles > 0] = 0
    anchors = rng.integers(0, 2, size=(K, BOARD_SQUARES, 2), dtype=np.int32)

    leave_counts = np.zeros((K, ALPHABET_SIZE), dtype=np.int32)
    leave_counts[:, 5] = 2
    leave_counts[:, 19] = 1
    if K >= 2:
        leave_counts[0, 0] = 1  # blank in leave
        leave_counts[-1, :] = 0  # empty leave (going out)
    unseen_counts = rng.integers(0, 6, size=(K, ALPHABET_SIZE), dtype=np.int32)
    if K >= 3:
        unseen_counts[1, 0] = 0  # no unseen blanks
        unseen_counts[1, 17] = 0  # Q unseen == 0 -> test opp_hook_dead
        cross_sets[1, 0, 0] = 1 << 17  # only Q legal on sq 0 -> dead hook!
        unseen_counts[2, 0] = 2  # both blanks unseen
    pre_scalars = np.tile(np.array([[142, 128, 24, 7, 0, 15]], dtype=np.int32), (K, 1))
    pre_scalars[-1, 2] = 0  # bag == 0 test case

    move_type = np.zeros((K,), dtype=np.int32)
    move_score = rng.integers(10, 80, size=(K,), dtype=np.int32)
    tiles_played = np.full((K,), 3, dtype=np.int32)
    tiles_played[0] = 7
    is_bingo = np.zeros((K,), dtype=np.int32)
    is_bingo[0] = 1
    if K >= 2:
        move_type[-1] = 2  # pass
        move_score[-1] = 0
        tiles_played[-1] = 0
    if K >= 3:
        move_type[-2] = 1  # exchange
        move_score[-2] = 0

    return {
        "board_tiles": board_tiles,
        "board_is_blank": board_is_blank,
        "cross_sets": cross_sets,
        "cross_scores": cross_scores,
        "anchors": anchors,
        "newly_placed": newly_placed,
        "leave_counts": leave_counts,
        "unseen_counts": unseen_counts,
        "pre_scalars": pre_scalars,
        "move_type": move_type,
        "move_score": move_score,
        "tiles_played": tiles_played,
        "is_bingo": is_bingo,
    }


def export_q_model(ckpt_path: Path, out_path: Path, fp16_weights: bool = True) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = ZeroBerryQNet(config=cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = ZeroberryQWebWrapper(model).eval()
    sample = _make_sample_q_inputs(T=12, B=2, seed=101)
    input_names = list(sample.keys())
    output_names = [
        "wdl_probs",
        "spread_pred",
        "delta_spread",
        "opp_reply_score",
        "spatial_probs",
        "tile_to_board_attn",
    ]
    sample_tensors = tuple(torch.from_numpy(sample[k]) for k in input_names)

    dynamic_axes = {
        "board_tiles": {0: "batch"},
        "board_is_blank": {0: "batch"},
        "cross_sets": {0: "batch"},
        "cross_scores": {0: "batch"},
        "anchors": {0: "batch"},
        "my_rack": {0: "batch"},
        "unseen_counts": {0: "batch"},
        "scalars": {0: "batch"},
        "move_env_idx": {0: "num_moves"},
        "move_type": {0: "num_moves"},
        "row": {0: "num_moves"},
        "col": {0: "num_moves"},
        "dir": {0: "num_moves"},
        "tiles_length": {0: "num_moves"},
        "tiles_played": {0: "num_moves"},
        "tiles": {0: "num_moves"},
        "tile_is_blank": {0: "num_moves"},
        "score": {0: "num_moves"},
        "leave_counts": {0: "num_moves"},
        "is_bingo": {0: "num_moves"},
        "wdl_probs": {0: "num_moves"},
        "spread_pred": {0: "num_moves"},
        "delta_spread": {0: "num_moves"},
        "opp_reply_score": {0: "num_moves"},
        "spatial_probs": {0: "batch"},
        "tile_to_board_attn": {0: "batch"},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample_tensors,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    if fp16_weights:
        proto = compress_weights_fp16(proto)
        onnx.save(proto, str(out_path))

    # Verify parity against native ZeroBerryQNet across both B=1 and multi-board B>1 CSR batches
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diffs: dict[str, float] = {k: 0.0 for k in output_names}

    for B, T, seed in [(1, 1, 1), (1, 12, 101), (1, 37, 202), (4, 64, 303), (8, 185, 404)]:
        inp = _make_sample_q_inputs(T=T, B=B, seed=seed)
        t_inp = {k: torch.from_numpy(v) for k, v in inp.items()}
        with torch.inference_mode():
            # Native ZeroBerryQNet reference
            x_trunk = model.encode_trunk(
                board_tiles=t_inp["board_tiles"],
                board_is_blank=t_inp["board_is_blank"],
                cross_sets=t_inp["cross_sets"],
                cross_scores=t_inp["cross_scores"],
                anchors=t_inp["anchors"],
                my_rack=t_inp["my_rack"],
                unseen_counts=t_inp["unseen_counts"],
                scalars=t_inp["scalars"],
            )
            sq_tok = x_trunk[:, 1 : 1 + BOARD_SQUARES, :]
            cls_h = model.q_cls_fc1(x_trunk[:, 0, :])
            sq_q = model.sq_q_proj(sq_tok)
            tile_ctx = model.tile_ctx_proj(x_trunk[:, 1 + BOARD_SQUARES :, :])
            sq_perim = model.sq_perim_proj(sq_tok) if model.sq_perim_proj is not None else None
            board_empty = (
                (t_inp["board_tiles"].reshape(B, BOARD_SQUARES) == 0)
                if model.sq_perim_proj is not None
                else None
            )
            env_idx = t_inp["move_env_idx"].long()
            cur_lead = t_inp["scalars"][:, 0].float() - t_inp["scalars"][:, 1].float()
            wdl_l, sp_norm, h32 = model._score_moves_chunk_with_h32(
                cls_out=cls_h,
                sq_q=sq_q,
                tile_ctx=tile_ctx,
                move_env_idx=env_idx,
                move_type=t_inp["move_type"],
                row=t_inp["row"],
                col=t_inp["col"],
                dir_=t_inp["dir"],
                tiles_length=t_inp["tiles_length"],
                tiles_played=t_inp["tiles_played"],
                tiles=t_inp["tiles"],
                tile_is_blank=t_inp["tile_is_blank"],
                score=t_inp["score"],
                leave_counts=t_inp["leave_counts"],
                is_bingo=t_inp["is_bingo"],
                cur_lead=cur_lead,
                sq_perim=sq_perim,
                board_empty=board_empty,
            )
            ref_wdl = F.softmax(wdl_l, dim=-1).numpy()
            ref_sp = (sp_norm * 100.0).numpy()
            ref_dsp = ref_sp - (cur_lead[env_idx].numpy() + inp["score"].astype(np.float32))
            ref_opp = (
                (model.opp_reply_score_head(h32).squeeze(-1) * 50.0).numpy()
                if model.opp_reply_score_head is not None
                else np.zeros_like(ref_sp)
            )
            ref_spat = (
                torch.sigmoid(model.spatial_aux_logits(x_trunk)).numpy()
                if model.spatial_aux_head is not None
                else np.zeros((B, BOARD_SQUARES, 4), dtype=np.float32)
            )
            w_out = wrapper(*(t_inp[k] for k in input_names))
            ref_attn = w_out[5].numpy()

        ort_outs = sess.run(output_names, inp)
        refs = [ref_wdl, ref_sp, ref_dsp, ref_opp, ref_spat, ref_attn]
        for name, ref_arr, got_arr in zip(output_names, refs, ort_outs):
            diff = float(np.max(np.abs(ref_arr - got_arr)))
            max_diffs[name] = max(max_diffs[name], diff)

    return {
        "run_id": ckpt.get("run_id", ckpt_path.parent.name),
        "step": int(ckpt.get("step", 0)),
        "git_sha": ckpt.get("git_sha", ""),
        "num_parameters": int(model.num_parameters),
        "model_config": cfg.to_dict(),
        "size_bytes": out_path.stat().st_size,
        "max_abs_diff": max_diffs,
    }


def export_as_model(
    ckpt_path: Path,
    out_path: Path,
    fp16_weights: bool = True,
    include_vleaf_outputs: bool = False,
) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = AfterstateModelConfig.from_dict(ckpt["model_config"])
    model = ZeroBerryASNet(config=cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = ZeroberryASWebWrapper(model, include_vleaf_outputs=include_vleaf_outputs).eval()
    sample = _make_sample_as_inputs(K=8, seed=404)
    input_names = list(sample.keys())
    output_names = [
        "wdl_probs",
        "spread_pred",
        "delta_spread",
        "opp_reply_score",
        "tile_to_board_attn",
    ]
    if include_vleaf_outputs:
        output_names.extend(["tokens", "sq_tile_fit", "wdl_logits", "bag_after"])
    sample_tensors = tuple(torch.from_numpy(sample[k]) for k in input_names)

    dynamic_axes = {name: {0: "batch_k"} for name in input_names + output_names}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample_tensors,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    if fp16_weights:
        proto = compress_weights_fp16(proto)
        onnx.save(proto, str(out_path))

    # Verify parity against native ZeroBerryASNet across multiple K sizes (including K=24)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diffs: dict[str, float] = {k: 0.0 for k in output_names}

    for K, seed in [(1, 11), (8, 404), (16, 505), (24, 606)]:
        inp = _make_sample_as_inputs(K=K, seed=seed)
        t_inp = {k: torch.from_numpy(v) for k, v in inp.items()}
        with torch.inference_mode():
            wdl_l, sp_norm, opp_norm = model(
                t_inp["board_tiles"],
                t_inp["board_is_blank"],
                t_inp["cross_sets"],
                t_inp["cross_scores"],
                t_inp["anchors"],
                t_inp["newly_placed"],
                t_inp["leave_counts"],
                t_inp["unseen_counts"],
                t_inp["pre_scalars"],
                t_inp["move_type"],
                t_inp["move_score"],
                t_inp["tiles_played"],
                t_inp["is_bingo"],
            )
            ref_wdl = F.softmax(wdl_l, dim=-1).numpy()
            ref_sp = (sp_norm * 100.0).numpy()
            lead_after = (
                inp["pre_scalars"][:, 0].astype(np.float32)
                + inp["move_score"].astype(np.float32)
                - inp["pre_scalars"][:, 1].astype(np.float32)
            )
            ref_dsp = ref_sp - lead_after
            ref_opp = (
                (opp_norm * 50.0).numpy() if opp_norm is not None else np.zeros_like(ref_sp)
            )
            w_out = wrapper(*(t_inp[k] for k in input_names))
            ref_attn = w_out[4].numpy()
            refs = [ref_wdl, ref_sp, ref_dsp, ref_opp, ref_attn]
            if include_vleaf_outputs:
                tout = model.forward_with_tokens(
                    t_inp["board_tiles"],
                    t_inp["board_is_blank"],
                    t_inp["cross_sets"],
                    t_inp["cross_scores"],
                    t_inp["anchors"],
                    t_inp["newly_placed"],
                    t_inp["leave_counts"],
                    t_inp["unseen_counts"],
                    t_inp["pre_scalars"],
                    t_inp["move_type"],
                    t_inp["move_score"],
                    t_inp["tiles_played"],
                    t_inp["is_bingo"],
                )
                refs.extend(
                    [
                        tout["tokens"].numpy(),
                        tout["sq_tile_fit"].numpy(),
                        tout["base_wdl_logits"].numpy(),
                        tout["bag_after"].numpy(),
                    ]
                )

        ort_outs = sess.run(output_names, inp)
        for name, ref_arr, got_arr in zip(output_names, refs, ort_outs):
            diff = float(np.max(np.abs(ref_arr - got_arr)))
            max_diffs[name] = max(max_diffs[name], diff)

    return {
        "run_id": ckpt.get("run_id", ckpt_path.parent.name),
        "step": int(ckpt.get("step", 0)),
        "git_sha": ckpt.get("git_sha", ""),
        "num_parameters": int(model.num_parameters),
        "model_config": cfg.to_dict(),
        "size_bytes": out_path.stat().st_size,
        "max_abs_diff": max_diffs,
        "has_vleaf_outputs": include_vleaf_outputs,
    }


def _make_sample_vleaf_world_racks(
    leave_counts: np.ndarray,
    unseen_after: np.ndarray,
    R: int,
    seed: int = 909,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate valid random `[M, R, 27]` int32 `(opp_rack, my_rack_after)` worlds for CachedVLeaf export/parity."""
    rng = np.random.default_rng(seed)
    M = int(leave_counts.shape[0])
    opp_rack = np.zeros((M, R, ALPHABET_SIZE), dtype=np.int32)
    my_rack_after = np.zeros((M, R, ALPHABET_SIZE), dtype=np.int32)
    for m in range(M):
        u = np.maximum(unseen_after[m].astype(np.int32), 0)
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), u)
        lv = np.maximum(leave_counts[m].astype(np.int32), 0)
        n_draw = max(0, min(7 - int(lv.sum()), max(0, int(pool.size) - 7)))
        for r in range(R):
            perm = pool.copy()
            rng.shuffle(perm)
            n_opp = min(7, perm.size)
            if n_opp > 0:
                np.add.at(opp_rack[m, r], perm[:n_opp], 1)
            my_rack_after[m, r] = lv
            if n_draw > 0 and n_opp < perm.size:
                drawn = perm[n_opp : min(perm.size, n_opp + n_draw)]
                np.add.at(my_rack_after[m, r], drawn, 1)
    return opp_rack, my_rack_after


def export_cached_vleaf_model(
    vleaf_ckpt: Path,
    base_as_ckpt: Path,
    as_onnx_path: Path,
    out_path: Path,
    fp16_weights: bool = True,
) -> dict[str, Any]:
    v_ckpt = torch.load(str(vleaf_ckpt), map_location="cpu", weights_only=False)
    v_cfg = CachedVLeafConfig.from_dict(v_ckpt["vleaf_config"])
    v_model = ZeroBerryCachedVLeaf(config=v_cfg)
    v_model.load_state_dict(v_ckpt["vleaf_state_dict"], strict=True)
    v_model.eval()

    as_ckpt_pl = torch.load(str(base_as_ckpt), map_location="cpu", weights_only=False)
    as_cfg = AfterstateModelConfig.from_dict(as_ckpt_pl["model_config"])
    as_model = ZeroBerryASNet(config=as_cfg)
    as_model.load_state_dict(as_ckpt_pl["model_state_dict"], strict=True)
    as_model.eval()

    wrapper = ZeroberryCachedVLeafWebWrapper(v_model).eval()

    # Trace with representative (M=4, R=8) and dynamic axes for both M and R
    as_sample = _make_sample_as_inputs(K=4, seed=911)
    t_as = {k: torch.from_numpy(v) for k, v in as_sample.items()}
    with torch.inference_mode():
        tout = as_model.forward_with_tokens(
            t_as["board_tiles"],
            t_as["board_is_blank"],
            t_as["cross_sets"],
            t_as["cross_scores"],
            t_as["anchors"],
            t_as["newly_placed"],
            t_as["leave_counts"],
            t_as["unseen_counts"],
            t_as["pre_scalars"],
            t_as["move_type"],
            t_as["move_score"],
            t_as["tiles_played"],
            t_as["is_bingo"],
        )
    opp_s, my_s = _make_sample_vleaf_world_racks(
        as_sample["leave_counts"], as_sample["unseen_counts"], R=8, seed=911
    )
    sample_inputs = {
        "tokens": tout["tokens"].numpy().astype(np.float32),
        "sq_tile_fit": tout["sq_tile_fit"].numpy().astype(np.float32),
        "base_wdl_logits": tout["base_wdl_logits"].numpy().astype(np.float32),
        "base_spread_pred": (tout["base_spread_pred"].numpy() * 100.0).astype(np.float32),
        "bag_after": tout["bag_after"].numpy().astype(np.float32),
        "unseen_after": as_sample["unseen_counts"].astype(np.int32),
        "leave_counts": as_sample["leave_counts"].astype(np.int32),
        "opp_rack": opp_s,
        "my_rack_after": my_s,
    }
    input_names = list(sample_inputs.keys())
    output_names = ["wdl_probs", "spread_pred"]
    sample_tensors = tuple(torch.from_numpy(sample_inputs[k]) for k in input_names)
    dynamic_axes = {
        "tokens": {0: "batch_m"},
        "sq_tile_fit": {0: "batch_m"},
        "base_wdl_logits": {0: "batch_m"},
        "base_spread_pred": {0: "batch_m"},
        "bag_after": {0: "batch_m"},
        "unseen_after": {0: "batch_m"},
        "leave_counts": {0: "batch_m"},
        "opp_rack": {0: "batch_m", 1: "num_worlds"},
        "my_rack_after": {0: "batch_m", 1: "num_worlds"},
        "wdl_probs": {0: "batch_m", 1: "num_worlds"},
        "spread_pred": {0: "batch_m", 1: "num_worlds"},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample_tensors,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    if fp16_weights:
        proto = compress_weights_fp16(proto)
        onnx.save(proto, str(out_path))

    # End-to-end parity: AS-a ONNX -> CachedVLeaf ONNX vs native PyTorch AS-a -> CachedVLeaf
    as_sess = ort.InferenceSession(str(as_onnx_path), providers=["CPUExecutionProvider"])
    vl_sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diffs: dict[str, float] = {k: 0.0 for k in output_names}

    for M_sz, R_sz, seed in [(1, 1, 901), (3, 16, 902), (9, 64, 903), (18, 256, 904)]:
        as_inp = _make_sample_as_inputs(K=M_sz, seed=seed)
        opp_mr, my_mr = _make_sample_vleaf_world_racks(
            as_inp["leave_counts"], as_inp["unseen_counts"], R=R_sz, seed=seed + 100
        )
        t_inp = {k: torch.from_numpy(v) for k, v in as_inp.items()}
        with torch.inference_mode():
            ref_tout = as_model.forward_with_tokens(
                t_inp["board_tiles"],
                t_inp["board_is_blank"],
                t_inp["cross_sets"],
                t_inp["cross_scores"],
                t_inp["anchors"],
                t_inp["newly_placed"],
                t_inp["leave_counts"],
                t_inp["unseen_counts"],
                t_inp["pre_scalars"],
                t_inp["move_type"],
                t_inp["move_score"],
                t_inp["tiles_played"],
                t_inp["is_bingo"],
            )
            ref_cache = v_model.encode_cache(ref_tout)
            ref_wlog, ref_sp_norm, _ = v_model.score_worlds(
                ref_cache, torch.from_numpy(opp_mr), torch.from_numpy(my_mr)
            )
            ref_wdl = F.softmax(ref_wlog, dim=-1).numpy()
            ref_sp = (ref_sp_norm * 100.0).numpy()

        as_outs = as_sess.run(
            ["tokens", "sq_tile_fit", "wdl_logits", "spread_pred", "bag_after"], as_inp
        )
        vl_inp = {
            "tokens": as_outs[0],
            "sq_tile_fit": as_outs[1],
            "base_wdl_logits": as_outs[2],
            "base_spread_pred": as_outs[3],
            "bag_after": as_outs[4],
            "unseen_after": as_inp["unseen_counts"].astype(np.int32),
            "leave_counts": as_inp["leave_counts"].astype(np.int32),
            "opp_rack": opp_mr,
            "my_rack_after": my_mr,
        }
        got_wdl, got_sp = vl_sess.run(output_names, vl_inp)
        max_diffs["wdl_probs"] = max(max_diffs["wdl_probs"], float(np.max(np.abs(ref_wdl - got_wdl))))
        max_diffs["spread_pred"] = max(
            max_diffs["spread_pred"], float(np.max(np.abs(ref_sp - got_sp)))
        )

    return {
        "run_id": v_ckpt.get("run_id", vleaf_ckpt.stem),
        "step": int(v_ckpt.get("step", 0)),
        "num_parameters": int(v_model.num_parameters),
        "vleaf_config": v_cfg.to_dict(),
        "size_bytes": out_path.stat().st_size,
        "max_abs_diff": max_diffs,
    }


def _make_sample_belief_inputs(hist_len: int = 12, cf_dim: int = 6, seed: int = 707) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    board_tiles = np.zeros((1, BOARD_SQUARES), dtype=np.int32)
    board_is_blank = np.zeros((1, BOARD_SQUARES), dtype=np.int32)
    last_placed_mask = np.zeros((1, BOARD_SQUARES), dtype=np.int32)
    for i, ch in enumerate([17, 21, 1, 18, 20, 26]):
        board_tiles[0, 7 * 15 + 5 + i] = ch
    board_is_blank[0, 7 * 15 + 10] = 1
    for i, ch in enumerate([20, 1, 22]):
        sq = (10 + i) * 15 + 4
        board_tiles[0, sq] = ch
        last_placed_mask[0, sq] = 1
    unseen = np.array(
        [[1, 6, 2, 2, 3, 9, 2, 3, 2, 7, 1, 1, 4, 2, 5, 7, 2, 0, 4, 4, 4, 3, 1, 2, 1, 2, 0]],
        dtype=np.int32,
    )
    my_rack = np.zeros((1, ALPHABET_SIZE), dtype=np.int32)
    my_rack[0, 1] = 2
    my_rack[0, 5] = 2
    my_rack[0, 18] = 1
    my_rack[0, 19] = 1
    my_rack[0, 20] = 1
    scalars = rng.uniform(-0.5, 1.0, size=(1, SCALAR_DIM)).astype(np.float32)
    hist = np.zeros((1, hist_len, HIST_FEAT_DIM), dtype=np.float32)
    hist[0, :4, 0] = 1.0
    hist[0, :4, 3:9] = rng.uniform(0.0, 1.0, size=(4, 6)).astype(np.float32)
    hist[0, :4, 8] = 1.0
    hist[0, :4, 9:] = rng.uniform(0.0, 0.3, size=(4, ALPHABET_SIZE)).astype(np.float32)
    cf_feats = rng.uniform(0.0, 0.8, size=(1, ALPHABET_SIZE, cf_dim)).astype(np.float32)
    return {
        "board_tiles": board_tiles,
        "board_is_blank": board_is_blank,
        "last_placed_mask": last_placed_mask,
        "unseen": unseen,
        "my_rack": my_rack,
        "scalars": scalars,
        "hist": hist,
        "cf_feats": cf_feats,
    }


def _make_sample_batched_q_inputs(B: int = 6, moves_per_env: int = 5, seed: int = 808) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = _make_sample_q_inputs(T=B * moves_per_env, seed=seed)
    T = B * moves_per_env
    my_rack = np.zeros((B, ALPHABET_SIZE), dtype=np.int32)
    unseen = np.tile(base["unseen_counts"], (B, 1))
    scalars = np.tile(base["scalars"], (B, 1))
    for b in range(B):
        my_rack[b, 1] = 1
        my_rack[b, 5] = 2
        my_rack[b, (b % 26) + 1] += 1
        unseen[b, (b % 26) + 1] = max(0, int(unseen[b, (b % 26) + 1]) - 1)
        scalars[b, 2] = max(0, int(scalars[b, 2]) + 3)
    move_env_idx = np.repeat(np.arange(B, dtype=np.int32), moves_per_env)
    return {
        "board_tiles": base["board_tiles"],
        "board_is_blank": base["board_is_blank"],
        "cross_sets": base["cross_sets"],
        "cross_scores": base["cross_scores"],
        "anchors": base["anchors"],
        "my_rack": my_rack,
        "unseen_counts": unseen,
        "scalars": scalars,
        "move_env_idx": move_env_idx,
        "move_type": base["move_type"],
        "row": base["row"],
        "col": base["col"],
        "dir": base["dir"],
        "tiles_length": base["tiles_length"],
        "tiles_played": base["tiles_played"],
        "tiles": base["tiles"],
        "tile_is_blank": base["tile_is_blank"],
        "score": base["score"],
        "leave_counts": base["leave_counts"],
        "is_bingo": base["is_bingo"],
    }


def export_belief_model(ckpt_path: Path, out_path: Path, fp16_weights: bool = True) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = BeliefModelConfig.from_dict(ckpt["model_config"])
    model = ZeroBerryBeliefNet(cfg, bonus_types=default_bonus_types())
    sd = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    model.eval()

    wrapper = ZeroberryBeliefWebWrapper(model).eval()
    sample = _make_sample_belief_inputs(hist_len=cfg.hist_len, cf_dim=cfg.cf_dim, seed=707)
    input_names = list(sample.keys())
    output_names = ["pi_logits", "f_keep", "f_exch", "aux_pres_probs"]
    sample_tensors = tuple(torch.from_numpy(sample[k]) for k in input_names)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample_tensors,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    if fp16_weights:
        proto = compress_weights_fp16(proto)
        onnx.save(proto, str(out_path))

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diffs: dict[str, float] = {k: 0.0 for k in output_names}

    for seed in [707, 708, 709]:
        inp = _make_sample_belief_inputs(hist_len=cfg.hist_len, cf_dim=cfg.cf_dim, seed=seed)
        t_inp = {k: torch.from_numpy(v) for k, v in inp.items()}
        with torch.inference_mode():
            ref = model(
                t_inp["board_tiles"],
                t_inp["board_is_blank"],
                t_inp["last_placed_mask"],
                t_inp["unseen"],
                t_inp["my_rack"],
                t_inp["scalars"],
                t_inp["hist"],
                t_inp["cf_feats"],
            )
            refs = [
                ref["pi_logits"].numpy(),
                ref["f_keep"].numpy(),
                ref["f_exch"].numpy(),
                torch.sigmoid(ref["aux_pres_logits"]).numpy(),
            ]
        ort_outs = sess.run(output_names, inp)
        for name, ref_arr, got_arr in zip(output_names, refs, ort_outs):
            max_diffs[name] = max(max_diffs[name], float(np.max(np.abs(ref_arr - got_arr))))

    num_params = sum(p.numel() for p in model.parameters())
    return {
        "run_id": ckpt.get("run_id", ckpt_path.stem),
        "step": int(ckpt.get("step", 0)),
        "git_sha": ckpt.get("git_sha", ""),
        "num_parameters": int(num_params),
        "model_config": cfg.to_dict(),
        "size_bytes": out_path.stat().st_size,
        "max_abs_diff": max_diffs,
    }


def export_belief_observer_q_model(
    ckpt_path: Path, out_path: Path, fp16_weights: bool = True
) -> dict[str, Any]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = ZeroBerryQNet(config=cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    wrapper = ZeroberryQBatchedWebWrapper(model).eval()
    sample = _make_sample_batched_q_inputs(B=6, moves_per_env=5, seed=808)
    input_names = list(sample.keys())
    output_names = ["wp", "spread_pred"]
    sample_tensors = tuple(torch.from_numpy(sample[k]) for k in input_names)

    dynamic_axes = {
        "my_rack": {0: "batch_b"},
        "unseen_counts": {0: "batch_b"},
        "scalars": {0: "batch_b"},
        "move_env_idx": {0: "num_moves"},
        "move_type": {0: "num_moves"},
        "row": {0: "num_moves"},
        "col": {0: "num_moves"},
        "dir": {0: "num_moves"},
        "tiles_length": {0: "num_moves"},
        "tiles_played": {0: "num_moves"},
        "tiles": {0: "num_moves"},
        "tile_is_blank": {0: "num_moves"},
        "score": {0: "num_moves"},
        "leave_counts": {0: "num_moves"},
        "is_bingo": {0: "num_moves"},
        "wp": {0: "num_moves"},
        "spread_pred": {0: "num_moves"},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        sample_tensors,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    proto = onnx.load(str(out_path))
    onnx.checker.check_model(proto)
    if fp16_weights:
        proto = compress_weights_fp16(proto)
        onnx.save(proto, str(out_path))

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_diffs: dict[str, float] = {k: 0.0 for k in output_names}

    for B, mpe, seed in [(1, 4, 801), (6, 5, 808), (19, 12, 819)]:
        inp = _make_sample_batched_q_inputs(B=B, moves_per_env=mpe, seed=seed)
        t_inp = {k: torch.from_numpy(v) for k, v in inp.items()}
        with torch.inference_mode():
            x_trunk = model.encode_trunk(
                board_tiles=t_inp["board_tiles"].expand(B, -1),
                board_is_blank=t_inp["board_is_blank"].expand(B, -1),
                cross_sets=t_inp["cross_sets"].expand(B, -1, -1),
                cross_scores=t_inp["cross_scores"].expand(B, -1, -1),
                anchors=t_inp["anchors"].expand(B, -1, -1),
                my_rack=t_inp["my_rack"],
                unseen_counts=t_inp["unseen_counts"],
                scalars=t_inp["scalars"],
            )
            sq_tok = x_trunk[:, 1 : 1 + BOARD_SQUARES, :]
            cur_lead = t_inp["scalars"][:, 0].float() - t_inp["scalars"][:, 1].float()
            wdl_l, sp_norm, _ = model._score_moves_chunk_with_h32(
                cls_out=model.q_cls_fc1(x_trunk[:, 0, :]),
                sq_q=model.sq_q_proj(sq_tok),
                tile_ctx=model.tile_ctx_proj(x_trunk[:, 1 + BOARD_SQUARES :, :]),
                move_env_idx=t_inp["move_env_idx"].long(),
                move_type=t_inp["move_type"],
                row=t_inp["row"],
                col=t_inp["col"],
                dir_=t_inp["dir"],
                tiles_length=t_inp["tiles_length"],
                tiles_played=t_inp["tiles_played"],
                tiles=t_inp["tiles"],
                tile_is_blank=t_inp["tile_is_blank"],
                score=t_inp["score"],
                leave_counts=t_inp["leave_counts"],
                is_bingo=t_inp["is_bingo"],
                cur_lead=cur_lead,
            )
            wdl_p = F.softmax(wdl_l, dim=-1)
            ref_wp = (wdl_p[:, 2] + 0.5 * wdl_p[:, 1]).numpy()
            ref_sp = (sp_norm * 100.0).numpy()
        ort_outs = sess.run(output_names, inp)
        max_diffs["wp"] = max(max_diffs["wp"], float(np.max(np.abs(ref_wp - ort_outs[0]))))
        max_diffs["spread_pred"] = max(
            max_diffs["spread_pred"], float(np.max(np.abs(ref_sp - ort_outs[1])))
        )

    return {
        "run_id": ckpt.get("run_id", ckpt_path.stem),
        "step": int(ckpt.get("step", 0)),
        "git_sha": ckpt.get("git_sha", ""),
        "num_parameters": int(model.num_parameters),
        "model_config": cfg.to_dict(),
        "size_bytes": out_path.stat().st_size,
        "max_abs_diff": max_diffs,
    }


def _resolve_weights_dir(
    weights_dir: Path,
) -> tuple[
    Path,
    Path,
    list[tuple[str, Path]],
    Path | None,
    Path | None,
    Path | None,
    Path | None,
    dict[str, Any],
]:
    """Resolve Q, AS, extra AS ensemble, Belief + Observer Q, rollout_as (4L160), and cached_vleaf from HF manifest."""
    manifest_path = weights_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Weights manifest not found: {manifest_path}")
    wm = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_role = {c["role"]: c for c in wm.get("checkpoints", [])}
    if "proposal_q" not in by_role or "afterstate_primary" not in by_role:
        raise SystemExit(
            f"Weights manifest {manifest_path} missing proposal_q or afterstate_primary roles"
        )
    q_path = weights_dir / by_role["proposal_q"]["filename"]
    as_path = weights_dir / by_role["afterstate_primary"]["filename"]
    extra_roles = sorted(
        (r for r in by_role if r.startswith("afterstate_extra_")),
        key=lambda r: (int(r.split("_")[-1]) if r.split("_")[-1].isdigit() else 999, r),
    )
    extra_as_specs: list[tuple[str, Path]] = []
    for pos, r in enumerate(extra_roles):
        tail = r.split("_")[-1]
        role_num = int(tail) if tail.isdigit() and int(tail) >= 1 else (pos + 1)
        suffix = chr(ord("a") + role_num)
        extra_as_specs.append((suffix, weights_dir / by_role[r]["filename"]))
    belief_path = (
        weights_dir / by_role["belief"]["filename"] if "belief" in by_role else None
    )
    obs_q_path = (
        weights_dir / by_role["belief_observer_q"]["filename"]
        if "belief_observer_q" in by_role
        else None
    )
    rollout_as_path = (
        weights_dir / by_role["rollout_as"]["filename"]
        if "rollout_as" in by_role
        else None
    )
    vleaf_path = (
        weights_dir / by_role["cached_vleaf"]["filename"]
        if "cached_vleaf" in by_role
        else None
    )
    return q_path, as_path, extra_as_specs, belief_path, obs_q_path, rollout_as_path, vleaf_path, wm


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Zeroberry-Q, Zeroberry-AS & Zeroberry-Belief v2 to Web ONNX"
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Path to downloaded HF weights dir (e.g. artifacts/weights/v1.2/nwl23) containing manifest.json",
    )
    parser.add_argument("--q-ckpt", type=Path, default=None, help="Override proposal Q checkpoint")
    parser.add_argument("--as-ckpt", type=Path, default=None, help="Override primary AS checkpoint")
    parser.add_argument(
        "--extra-as-ckpt",
        type=Path,
        action="append",
        default=None,
        help="Explicit extra AS ensemble checkpoint(s) (repeatable; overrides manifest extras)",
    )
    parser.add_argument("--belief-ckpt", type=Path, default=None, help="Override Belief v2 checkpoint")
    parser.add_argument(
        "--belief-observer-q-ckpt",
        type=Path,
        default=None,
        help="Override paired Belief v2 observer Q checkpoint",
    )
    parser.add_argument(
        "--rollout-as-ckpt",
        type=Path,
        default=None,
        help="Override compact inner rollout AS checkpoint (4L160)",
    )
    parser.add_argument(
        "--cached-vleaf-ckpt",
        type=Path,
        default=None,
        help="Override board-cached Stage-1 VLeaf checkpoint",
    )
    parser.add_argument("--skip-belief", action="store_true", help="Skip exporting Belief v2 models")
    parser.add_argument("--skip-extra-as", action="store_true", help="Skip exporting extra AS ensemble models (AS-b, AS-c)")
    parser.add_argument("--skip-v11-search", action="store_true", help="Skip exporting v1.1 rollout_as (4L160) & cached_vleaf models")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT_DIR / "web/public/assets",
    )
    parser.add_argument("--version", type=str, default=None, help="Release version string for web manifest")
    parser.add_argument("--as-top-k", type=int, default=16)
    parser.add_argument("--rank-mode", type=str, default="wp", choices=["wp", "spread", "hybrid"])
    parser.add_argument("--no-fp16", action="store_true", help="Keep weights in FP32")
    parser.add_argument(
        "--tol-prob",
        type=float,
        default=1e-3,
        help="Max allowed abs diff for probability / logit outputs",
    )
    parser.add_argument(
        "--tol-pts",
        type=float,
        default=1e-1,
        help="Max allowed abs diff for point-scale outputs (spread/opp_reply; 0.1 pt = 1e-3 norm)",
    )
    args = parser.parse_args()

    weights_meta: dict[str, Any] = {}
    default_extra_as: list[tuple[str, Path]] = []
    default_belief: Path | None = None
    default_obs_q: Path | None = None
    default_rollout_as: Path | None = None
    default_vleaf: Path | None = None
    if args.weights_dir is not None:
        (
            default_q,
            default_as,
            default_extra_as,
            default_belief,
            default_obs_q,
            default_rollout_as,
            default_vleaf,
            weights_meta,
        ) = _resolve_weights_dir(args.weights_dir)
    else:
        default_q = ROOT_DIR / "artifacts/weights/v1.2/nwl23/zeroberry-q-1.8m.pt"
        default_as = ROOT_DIR / "artifacts/weights/v1.2/nwl23/zeroberry-as-7.2m-a.pt"
        if not default_q.is_file():
            default_q = ROOT_DIR / "artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt"
            default_as = ROOT_DIR / "artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt"
        if not default_q.is_file():
            default_q = ROOT_DIR / "artifacts/checkpoints/h100-r5-q-outcome-asdistill/ckpt_best.pt"
            default_as = ROOT_DIR / "artifacts/checkpoints/h100-r5-gen6-as-6L256-warm/ckpt_best.pt"
        else:
            (
                default_q,
                default_as,
                default_extra_as,
                default_belief,
                default_obs_q,
                default_rollout_as,
                default_vleaf,
                weights_meta,
            ) = _resolve_weights_dir(default_q.parent)

    q_ckpt = args.q_ckpt or default_q
    as_ckpt = args.as_ckpt or default_as
    if args.skip_extra_as:
        extra_as_specs: list[tuple[str, Path]] = []
    elif args.extra_as_ckpt:
        extra_as_specs = [(chr(ord("b") + i), p) for i, p in enumerate(args.extra_as_ckpt)]
    elif args.as_ckpt is not None:
        # Don't mix an overridden primary --as-ckpt with unrelated default manifest extras
        extra_as_specs = []
    else:
        extra_as_specs = default_extra_as
    for suffix, extra_p in extra_as_specs:
        if not extra_p.is_file():
            raise SystemExit(
                f"Expected extra AS-{suffix} checkpoint not found: {extra_p} (pass --skip-extra-as to omit)"
            )
    belief_ckpt = None if args.skip_belief else (args.belief_ckpt or default_belief)
    obs_q_ckpt = None if args.skip_belief else (args.belief_observer_q_ckpt or default_obs_q)
    rollout_as_ckpt = None if args.skip_v11_search else (args.rollout_as_ckpt or default_rollout_as)
    vleaf_ckpt = None if args.skip_v11_search else (args.cached_vleaf_ckpt or default_vleaf)
    if args.as_ckpt is not None and args.cached_vleaf_ckpt is None:
        # CachedVLeaf is bound to the exact frozen AS-a trunk it was trained on
        vleaf_ckpt = None
    if rollout_as_ckpt is not None and not rollout_as_ckpt.is_file():
        raise SystemExit(
            f"Expected rollout_as checkpoint not found: {rollout_as_ckpt} (pass --skip-v11-search to omit)"
        )
    if vleaf_ckpt is not None and not vleaf_ckpt.is_file():
        raise SystemExit(
            f"Expected cached_vleaf checkpoint not found: {vleaf_ckpt} (pass --skip-v11-search to omit)"
        )
    version_str = args.version or weights_meta.get("release") or "v1.2"
    lexicon_str = weights_meta.get("lexicon") or "NWL23"

    fp16 = not args.no_fp16
    q_path = args.out_dir / "zeroberry_q.onnx"
    as_path = args.out_dir / "zeroberry_as.onnx"
    want_vleaf = vleaf_ckpt is not None and vleaf_ckpt.is_file()

    print(f"Exporting Zeroberry-Q from {q_ckpt} -> {q_path} (fp16_weights={fp16})...")
    q_info = export_q_model(q_ckpt, q_path, fp16_weights=fp16)
    print(
        f"  Q exported: {q_info['size_bytes'] / (1024 * 1024):.2f} MB, "
        f"params={q_info['num_parameters']:,}"
    )
    for k, v in q_info["max_abs_diff"].items():
        print(f"    max_abs_diff[{k}] = {v:.6f}")

    print(
        f"Exporting Zeroberry-AS from {as_ckpt} -> {as_path} "
        f"(fp16_weights={fp16}, vleaf_outputs={want_vleaf})..."
    )
    as_info = export_as_model(
        as_ckpt, as_path, fp16_weights=fp16, include_vleaf_outputs=want_vleaf
    )
    print(
        f"  AS exported: {as_info['size_bytes'] / (1024 * 1024):.2f} MB, "
        f"params={as_info['num_parameters']:,}, "
        f"layers={as_info['model_config'].get('n_layers')}L d={as_info['model_config'].get('d_model')}, "
        f"playable_cs={as_info['model_config'].get('use_playable_cs', False)}"
    )
    for k, v in as_info["max_abs_diff"].items():
        print(f"    max_abs_diff[{k}] = {v:.6f}")

    extra_as_exports: list[tuple[str, str, dict[str, Any]]] = []
    for suffix, extra_ckpt in extra_as_specs:
        extra_filename = f"zeroberry_as_{suffix}.onnx"
        extra_path = args.out_dir / extra_filename
        print(
            f"Exporting Zeroberry-AS-{suffix} from {extra_ckpt} -> {extra_path} (fp16_weights={fp16})..."
        )
        extra_info = export_as_model(extra_ckpt, extra_path, fp16_weights=fp16)
        print(
            f"  AS-{suffix} exported: {extra_info['size_bytes'] / (1024 * 1024):.2f} MB, "
            f"params={extra_info['num_parameters']:,}, "
            f"layers={extra_info['model_config'].get('n_layers')}L d={extra_info['model_config'].get('d_model')}, "
            f"playable_cs={extra_info['model_config'].get('use_playable_cs', False)}"
        )
        for k, v in extra_info["max_abs_diff"].items():
            print(f"    max_abs_diff[{k}] = {v:.6f}")
        extra_as_exports.append((suffix, extra_filename, extra_info))

    rollout_as_info: dict[str, Any] | None = None
    if rollout_as_ckpt is not None and rollout_as_ckpt.is_file():
        rollout_as_path = args.out_dir / "zeroberry_as_4l160.onnx"
        print(
            f"Exporting Zeroberry-AS-4L160 (rollout_as) from {rollout_as_ckpt} -> "
            f"{rollout_as_path} (fp16_weights={fp16})..."
        )
        rollout_as_info = export_as_model(rollout_as_ckpt, rollout_as_path, fp16_weights=fp16)
        print(
            f"  AS-4L160 exported: {rollout_as_info['size_bytes'] / (1024 * 1024):.2f} MB, "
            f"params={rollout_as_info['num_parameters']:,}, "
            f"layers={rollout_as_info['model_config'].get('n_layers')}L "
            f"d={rollout_as_info['model_config'].get('d_model')}, "
            f"playable_cs={rollout_as_info['model_config'].get('use_playable_cs', False)}"
        )
        for k, v in rollout_as_info["max_abs_diff"].items():
            print(f"    max_abs_diff[{k}] = {v:.6f}")

    vleaf_info: dict[str, Any] | None = None
    if want_vleaf and vleaf_ckpt is not None:
        vleaf_out_path = args.out_dir / "zeroberry_cached_vleaf.onnx"
        print(
            f"Exporting Zeroberry-CachedVLeaf from {vleaf_ckpt} -> "
            f"{vleaf_out_path} (fp16_weights={fp16})..."
        )
        vleaf_info = export_cached_vleaf_model(
            vleaf_ckpt, as_ckpt, as_path, vleaf_out_path, fp16_weights=fp16
        )
        print(
            f"  CachedVLeaf exported: {vleaf_info['size_bytes'] / (1024 * 1024):.2f} MB, "
            f"params={vleaf_info['num_parameters']:,}, "
            f"layers={vleaf_info['vleaf_config'].get('n_layers')}L "
            f"d={vleaf_info['vleaf_config'].get('d_leaf')}"
        )
        for k, v in vleaf_info["max_abs_diff"].items():
            print(f"    max_abs_diff[{k}] = {v:.6f}")

    belief_info: dict[str, Any] | None = None
    obs_q_info: dict[str, Any] | None = None
    if belief_ckpt is not None and belief_ckpt.is_file():
        belief_path = args.out_dir / "zeroberry_belief.onnx"
        print(f"Exporting Zeroberry-Belief v2 from {belief_ckpt} -> {belief_path} (fp16_weights={fp16})...")
        belief_info = export_belief_model(belief_ckpt, belief_path, fp16_weights=fp16)
        print(
            f"  Belief exported: {belief_info['size_bytes'] / (1024 * 1024):.2f} MB, "
            f"params={belief_info['num_parameters']:,}, "
            f"hist_len={belief_info['model_config']['hist_len']}, cf_dim={belief_info['model_config']['cf_dim']}"
        )
        for k, v in belief_info["max_abs_diff"].items():
            print(f"    max_abs_diff[{k}] = {v:.6f}")

        if obs_q_ckpt is not None and obs_q_ckpt.is_file():
            obs_q_path = args.out_dir / "zeroberry_belief_observer_q.onnx"
            print(
                f"Exporting Belief Observer-Q from {obs_q_ckpt} -> {obs_q_path} (fp16_weights={fp16})..."
            )
            obs_q_info = export_belief_observer_q_model(obs_q_ckpt, obs_q_path, fp16_weights=fp16)
            print(
                f"  Observer-Q exported: {obs_q_info['size_bytes'] / (1024 * 1024):.2f} MB, "
                f"params={obs_q_info['num_parameters']:,}"
            )
            for k, v in obs_q_info["max_abs_diff"].items():
                print(f"    max_abs_diff[{k}] = {v:.6f}")

    # Enforce parity tolerances
    checks: list[tuple[str, dict[str, Any]]] = [("Q", q_info), ("AS", as_info)]
    for suffix, _, extra_info in extra_as_exports:
        checks.append((f"AS-{suffix}", extra_info))
    if rollout_as_info is not None:
        checks.append(("AS-4L160", rollout_as_info))
    if vleaf_info is not None:
        checks.append(("CachedVLeaf", vleaf_info))
    if belief_info is not None:
        checks.append(("Belief", belief_info))
    if obs_q_info is not None:
        checks.append(("BeliefObserverQ", obs_q_info))
    for label, info in checks:
        for k, v in info["max_abs_diff"].items():
            if k in ("spread_pred", "delta_spread", "opp_reply_score"):
                limit = args.tol_pts
            elif k in ("pi_logits", "f_keep", "f_exch", "wdl_logits", "tokens"):
                # Log-potentials, logits & post-LN hidden states (typically [-6, +6]): require < 5e-3
                # (end-to-end CachedVLeaf wdl_probs still strictly gated at < tol_prob = 1e-3).
                limit = max(args.tol_prob, 5e-3)
            else:
                limit = args.tol_prob
            if v > limit:
                raise SystemExit(
                    f"PARITY FAILURE in {label}.{k}: max_abs_diff={v:.6f} > limit={limit}"
                )

    has_belief = belief_info is not None
    search_cfg = weights_meta.get("search_config", {})
    assets_dict: dict[str, Any] = {
        "kwg": f"{lexicon_str}.kwg",
        "wasm_js": "zeroberry_wasm.mjs",
        "wasm_bin": "zeroberry_wasm.wasm",
        "q_model": "zeroberry_q.onnx",
        "as_model": "zeroberry_as.onnx",
    }
    if extra_as_exports:
        assets_dict["extra_as_models"] = [fname for _, fname, _ in extra_as_exports]
    if rollout_as_info is not None:
        assets_dict["rollout_as_model"] = "zeroberry_as_4l160.onnx"
    if vleaf_info is not None:
        assets_dict["cached_vleaf_model"] = "zeroberry_cached_vleaf.onnx"
    models_dict: dict[str, Any] = {
        "q": {
            "run_id": q_info["run_id"],
            "step": q_info["step"],
            "git_sha": q_info["git_sha"],
            "num_parameters": q_info["num_parameters"],
            "n_layers": q_info["model_config"].get("n_layers"),
            "d_model": q_info["model_config"].get("d_model"),
            "size_bytes": q_info["size_bytes"],
            "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
        },
        "as": {
            "run_id": as_info["run_id"],
            "step": as_info["step"],
            "git_sha": as_info["git_sha"],
            "num_parameters": as_info["num_parameters"],
            "n_layers": as_info["model_config"].get("n_layers"),
            "d_model": as_info["model_config"].get("d_model"),
            "use_playable_cs": bool(as_info["model_config"].get("use_playable_cs", False)),
            "has_vleaf_outputs": bool(as_info.get("has_vleaf_outputs", False)),
            "size_bytes": as_info["size_bytes"],
            "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
        },
    }
    if extra_as_exports:
        models_dict["extra_as"] = [
            {
                "id": f"as_{suffix}",
                "filename": fname,
                "run_id": info["run_id"],
                "step": info["step"],
                "git_sha": info["git_sha"],
                "num_parameters": info["num_parameters"],
                "n_layers": info["model_config"].get("n_layers"),
                "d_model": info["model_config"].get("d_model"),
                "use_playable_cs": bool(info["model_config"].get("use_playable_cs", False)),
                "size_bytes": info["size_bytes"],
                "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
            }
            for suffix, fname, info in extra_as_exports
        ]
    if rollout_as_info is not None:
        models_dict["rollout_as"] = {
            "filename": "zeroberry_as_4l160.onnx",
            "run_id": rollout_as_info["run_id"],
            "step": rollout_as_info["step"],
            "git_sha": rollout_as_info["git_sha"],
            "num_parameters": rollout_as_info["num_parameters"],
            "n_layers": rollout_as_info["model_config"].get("n_layers"),
            "d_model": rollout_as_info["model_config"].get("d_model"),
            "use_playable_cs": bool(rollout_as_info["model_config"].get("use_playable_cs", False)),
            "size_bytes": rollout_as_info["size_bytes"],
            "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
        }
    if vleaf_info is not None:
        models_dict["cached_vleaf"] = {
            "filename": "zeroberry_cached_vleaf.onnx",
            "run_id": vleaf_info["run_id"],
            "step": vleaf_info["step"],
            "num_parameters": vleaf_info["num_parameters"],
            "n_layers": vleaf_info["vleaf_config"].get("n_layers"),
            "d_leaf": vleaf_info["vleaf_config"].get("d_leaf"),
            "size_bytes": vleaf_info["size_bytes"],
            "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
        }
    if belief_info is not None:
        assets_dict["belief_model"] = "zeroberry_belief.onnx"
        models_dict["belief"] = {
            "run_id": belief_info["run_id"],
            "step": belief_info["step"],
            "num_parameters": belief_info["num_parameters"],
            "hist_len": belief_info["model_config"]["hist_len"],
            "cf_dim": belief_info["model_config"]["cf_dim"],
            "n_mix": belief_info["model_config"]["n_mix"],
            "use_unif_component": belief_info["model_config"]["use_unif_component"],
            "size_bytes": belief_info["size_bytes"],
            "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
        }
    if obs_q_info is not None:
        assets_dict["belief_observer_q_model"] = "zeroberry_belief_observer_q.onnx"
        models_dict["belief_observer_q"] = {
            "run_id": obs_q_info["run_id"],
            "step": obs_q_info["step"],
            "git_sha": obs_q_info["git_sha"],
            "num_parameters": obs_q_info["num_parameters"],
            "size_bytes": obs_q_info["size_bytes"],
            "precision": "fp16_weights_fp32_compute" if fp16 else "fp32",
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "version": version_str,
        "lexicon": lexicon_str,
        "as_top_k": args.as_top_k,
        "rank_mode": args.rank_mode,
        "blowout_saturation_threshold": 0.94,
        "assets": assets_dict,
        "models": models_dict,
        "capabilities": {
            "spatial_aux": bool(q_info["model_config"].get("use_spatial_aux", False)),
            "opp_reply_score": bool(
                as_info["model_config"].get("use_opp_reply_aux", False)
                or q_info["model_config"].get("use_opp_reply_aux", False)
            ),
            "tile_attention": True,
            "playable_cs": bool(as_info["model_config"].get("use_playable_cs", False)),
            "as_ensemble": len(extra_as_exports) > 0,
            "rollout_as": rollout_as_info is not None,
            "cached_vleaf": vleaf_info is not None,
            "rack_belief": has_belief,
            "batched_q": True,
        },
        "search_config": {
            "calibrated_tau": [
                float(x)
                for x in search_cfg.get(
                    "search_calibrated_tau",
                    weights_meta.get("tau_calibration", {}).get(
                        "values", [0.0098, 0.0176, 0.0341, 0.0861]
                    ),
                )
            ],
            "hybrid_bag_threshold": int(search_cfg.get("search_hybrid_bag", 0)),
            "late_bag_thresh": int(search_cfg.get("search_late_bag", 14)),
            "prior_tau_wp": float(search_cfg.get("search_tau_wp", 0.045)),
            "stage1_leaf_mode": str(search_cfg.get("search_stage1_leaf_mode", "")),
            "adaptive_halve_z": float(search_cfg.get("search_adaptive_halve_z", 0.0)),
            "leaf_fast_single": bool(search_cfg.get("search_leaf_fast_single", False)),
            "opp_as_k": int(search_cfg.get("search_opp_as_k", 4)),
            "rollout_as_min_bag": int(search_cfg.get("search_rollout_as_min_bag", 0)),
            "worlds_r1": int(search_cfg.get("search_r1", 128)),
            "worlds_r2": int(search_cfg.get("search_r2", 256)),
            "worlds_r3": int(search_cfg.get("search_r3", 384)),
        },
    }
    if belief_info is not None:
        manifest["belief_config"] = {
            "hist_len": int(belief_info["model_config"]["hist_len"]),
            "cf_dim": int(belief_info["model_config"]["cf_dim"]),
            "n_mix": int(belief_info["model_config"]["n_mix"]),
            "use_unif_component": bool(belief_info["model_config"]["use_unif_component"]),
            "defensive_eps": float(search_cfg.get("belief_eps", 0.15)),
            "logit_scale": float(search_cfg.get("belief_scale", 1.0)),
            "min_bag": int(search_cfg.get("belief_min_bag", 1)),
            "max_bag": int(search_cfg.get("belief_max_bag", 86)),
        }

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote manifest to {manifest_path}")
    print("ONNX export and parity verification PASSED!")


if __name__ == "__main__":
    main()
