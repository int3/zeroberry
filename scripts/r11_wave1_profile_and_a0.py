#!/usr/bin/env python3
"""Rung 11 Wave 0+1: H100 Stage-by-Stage Profile + A0 Exact Q Algebra + A2 Coarse->Fine Break-Even Spike.

Measures on H100 (disjoint TRAIN seeds >= 1_600_000):
  1. Exact per-component wall-time breakdown of v1.1 + R10 MovegenBudget full search across real games.
  2. A0 exact algebraic optimizations of ZeroBerry-Q._score_moves_chunk (CUDA sparse valid-tile gather,
     fused leave_static, and avoiding [T, 27, 48] tile_ctx expansion) with exact FP32 parity verification.
  3. A2 coarse->fine 2-stage CSR pre-filter timing break-even across K in {8, 16, 24, 32, 48, 64}.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _bench_a0_and_a2(as_pol: AfterStateRerankerPolicy, ctx: GameContext, device: torch.device) -> dict[str, Any]:
    """Capture real midgame inner-search CSR batches (B=256 envs, ~70k-120k moves) and benchmark:
    - Current CUDA `_score_moves_chunk` (dense [T, win_len] gather + sq_inter_out + tile_ctx.index_select)
    - A0: Sparse valid-tile gather on CUDA + fused leave_static + contiguous per-env leave_ctx
    - A2 prototype: 1-matmul coarse linear pre-filter -> segmented top-K -> gather -> full Q head
    """
    q_pol = as_pol.proposal_policy
    q_mod = q_pol.model
    B = 256
    with VecGameEnv(ctx, batch_size=B, num_threads=4, include_diagnostics=False) as vec:
        seeds = np.arange(1_600_100, 1_600_100 + B, dtype=np.uint64)
        vec.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        # Advance 10 plies into midgame (~300 moves/board -> ~75k-100k CSR moves)
        for _ in range(10):
            live = obs.game_over == 0
            acts = q_pol(obs, csr, live)
            obs, csr = vec.step_obs_gen_csr(acts, auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False)

        live_idx = np.flatnonzero(obs.game_over == 0)
        b_cnt = int(live_idx.size)
        # Build contiguous CSR tensors matching NeuralQPolicy._score_active_envs
        b_tiles = torch.from_numpy(obs.board_tiles[live_idx]).to(device)
        b_blank = torch.from_numpy(obs.board_is_blank[live_idx]).to(device)
        b_cs = torch.from_numpy(obs.cross_sets[live_idx].astype(np.int32, copy=False)).to(device)
        b_csc = torch.from_numpy(obs.cross_scores[live_idx]).to(device)
        b_anc = torch.from_numpy(obs.anchors[live_idx]).to(device)
        rack_t = torch.from_numpy(obs.my_rack[live_idx]).to(device)
        unseen_t = torch.from_numpy(obs.unseen_counts[live_idx]).to(device)
        sc_t = torch.from_numpy(obs.scalars[live_idx]).to(device)
        lead_t = (obs.my_score[live_idx].astype(np.float32) - obs.opp_score[live_idx].astype(np.float32))
        lead_dev = torch.from_numpy(lead_t).to(device)

        offs = csr.move_offsets
        counts = np.array([int(offs[i + 1] - offs[i]) for i in live_idx], dtype=np.int32)
        total_moves = int(counts.sum())
        ei_np = np.repeat(np.arange(b_cnt, dtype=np.int32), counts)
        flat_parts = [np.arange(int(offs[i]), int(offs[i + 1]), dtype=np.int64) for i in live_idx]
        flat_sel = np.concatenate(flat_parts)

        ei = torch.from_numpy(ei_np).to(device)
        mt = torch.from_numpy(csr.move_type[flat_sel]).to(device)
        m_row = torch.from_numpy(csr.row[flat_sel]).to(device)
        m_col = torch.from_numpy(csr.col[flat_sel]).to(device)
        m_dir = torch.from_numpy(csr.dir[flat_sel]).to(device)
        tl = torch.from_numpy(csr.tiles_length[flat_sel]).to(device)
        tp = torch.from_numpy(csr.tiles_played[flat_sel]).to(device)
        ti = torch.from_numpy(csr.tiles[flat_sel]).to(device)
        tb = torch.from_numpy(csr.tile_is_blank[flat_sel]).to(device)
        sc = torch.from_numpy(csr.score[flat_sel]).to(device)
        lv = torch.from_numpy(csr.leave_counts[flat_sel]).to(device)
        bg = torch.from_numpy(csr.is_bingo[flat_sel]).to(device)
        max_ml = max(1, min(15, int(csr.tiles_length[flat_sel].max())))

        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            # Time board encoding
            _sync(); t0 = time.perf_counter()
            for _ in range(20):
                cls_out, sq_q, tile_ctx, _, _ = q_mod.encode_board_with_perim(
                    b_tiles, b_blank, b_cs, b_csc, b_anc, rack_t, unseen_t, sc_t
                )
            _sync()
            enc_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

            sq_if, tb_b, tb_i = q_mod.precompute_move_tables(sq_q)

            # Baseline: current score_moves_csr (chunk_size=16384)
            def _run_base():
                return q_mod.score_moves_csr(
                    cls_out, sq_q, tile_ctx, ei, mt, m_row, m_col, m_dir, tl, tp, ti, tb, sc, lv, bg,
                    cur_lead=lead_dev, chunk_size=16384,
                )

            w_ref, s_ref = _run_base()
            _sync(); t0 = time.perf_counter()
            for _ in range(20):
                _run_base()
            _sync()
            base_csr_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

            # Test A0-1: larger chunk size (single chunk / 65536) + max_move_len trimming
            def _run_chunk64k():
                ws, ss = [], []
                for s in range(0, total_moves, 65536):
                    e = min(s + 65536, total_moves)
                    wc, scc = q_mod._score_moves_chunk(
                        cls_out, sq_q, tile_ctx,
                        ei[s:e], mt[s:e], m_row[s:e], m_col[s:e], m_dir[s:e],
                        tl[s:e], tp[s:e], ti[s:e], tb[s:e], sc[s:e], lv[s:e], bg[s:e],
                        cur_lead=lead_dev, sq_inter_flat=sq_if, tb_base_lut=tb_b, tb_inter_lut=tb_i,
                        max_move_len=max_ml,
                    )
                    ws.append(wc); ss.append(scc)
                return torch.cat(ws), torch.cat(ss)

            w_c64, s_c64 = _run_chunk64k()
            _sync(); t0 = time.perf_counter()
            for _ in range(20):
                _run_chunk64k()
            _sync()
            c64_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

            # Test A0-2: Exact Algebraic Optimization:
            # (a) Sparse valid-tile gather on CUDA (skip ~73% padded slots in gather & sq_inter_out!)
            # (b) Fused leave_static_proj + q_move_fc1[:, leave_static] (eliminates [T, 48] intermediate)
            # (c) Fused per-board tile_ctx @ W_lc.T -> eliminates [T, 27, 48] copy! Wait: check [T,27]@[B,27,256] vs [T,27]@[B,27,48]
            #     Actually: split leave_f by env? No, for B=256 envs, padded [B, max_M, 27] @ [B, 27, 48] is ONE cuBLAS bmm!!
            d_sq = sq_q.shape[-1]
            d_ls = q_mod.config.d_leave_static
            d_lc = q_mod.config.d_leave_ctx
            d_h = q_mod.config.d_q_hidden
            W_fc1 = q_mod.q_move_fc1.weight  # [256, 2*d_sq + d_ls + d_lc + 9]
            b_fc1 = q_mod.q_move_fc1.bias
            o_sq = 2 * d_sq
            W_sq = W_fc1[:, :o_sq]
            W_ls = W_fc1[:, o_sq : o_sq + d_ls]
            W_lc = W_fc1[:, o_sq + d_ls : o_sq + d_ls + d_lc]
            W_sc = W_fc1[:, o_sq + d_ls + d_lc :]
            # Exact fused static-leave linear map [27 -> 256] + bias folded into b_fc1!
            W_ls_fused = (W_ls @ q_mod.leave_static_proj.weight).to(cls_out.dtype)  # [256, 27]
            b_fused = (b_fc1 + W_ls @ q_mod.leave_static_proj.bias).to(cls_out.dtype)  # [256]
            # Exact padded bmm for leave_ctx without copying [T, 27, 48]!
            max_m_env = int(counts.max())
            # Build local index within each env for padded bmm:
            env_starts = np.zeros((b_cnt,), dtype=np.int64)
            env_starts[1:] = np.cumsum(counts[:-1])
            loc_in_env = np.arange(total_moves, dtype=np.int64) - env_starts[ei_np]
            pad_flat = torch.from_numpy(ei_np.astype(np.int64) * max_m_env + loc_in_env).to(device)

            def _run_a0():
                dtype = cls_out.dtype
                t_n = total_moves
                env_idx = ei.long()
                mtype = mt.long()
                r0, c0, d0 = m_row.long(), m_col.long(), m_dir.long()
                t_long = ti[:, :max_ml].long()
                tb_long = tb[:, :max_ml].long()
                is_place = mtype == 0
                is_exch = mtype == 1
                is_pass = mtype == 2
                kk = q_mod.move_k[:max_ml].unsqueeze(0)
                rr = (r0.unsqueeze(1) + kk * d0.unsqueeze(1)).clamp(0, 14)
                cc = (c0.unsqueeze(1) + kk * (1 - d0).unsqueeze(1)).clamp(0, 14)
                sq_idx = rr * 15 + cc
                valid = is_place.unsqueeze(1) & (t_long > 0)
                flat_idx = (env_idx.unsqueeze(1) * 225 + sq_idx).reshape(-1)
                comb_idx = (t_long * 2 + tb_long).reshape(-1)
                sq_flat = sq_q.reshape(-1, d_sq)

                # Sparse valid-tile gather on CUDA!
                pos = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
                fi_v = flat_idx.index_select(0, pos)
                ci_v = comb_idx.index_select(0, pos)
                g_v = sq_flat.index_select(0, fi_v)
                t_v = tb_b.index_select(0, ci_v)
                sq_iv = sq_if.index_select(0, fi_v)
                tb_iv = tb_i.index_select(0, ci_v)
                sc_v = g_v + t_v + q_mod.sq_inter_out(sq_iv * tb_iv)
                move_id = torch.div(pos, max_ml, rounding_mode="floor")
                sm = sq_q.new_zeros((t_n, d_sq), dtype=sc_v.dtype)
                sm.index_add_(0, move_id, sc_v)
                denom = valid.sum(dim=1, keepdim=True).to(sc_v.dtype).clamp(min=1.0)
                sq_mean = (sm / denom).to(dtype)
                sx = sq_q.new_full((t_n, d_sq), -1e4, dtype=sc_v.dtype)
                sx.scatter_reduce_(0, move_id.unsqueeze(1).expand(-1, d_sq), sc_v, reduce="amax", include_self=True)
                has_any = valid.any(dim=1, keepdim=True).to(dtype)
                sq_max = sx.to(dtype) * has_any

                # Padded cuBLAS BMM for leave_ctx (zero [T, 27, 48] copy!)
                leave_f = lv.to(dtype) / 7.0
                lv_pad = torch.zeros((b_cnt * max_m_env, 27), dtype=tile_ctx.dtype, device=device)
                lv_pad.index_copy_(0, pad_flat, leave_f.to(tile_ctx.dtype))
                lc_pad = torch.bmm(lv_pad.view(b_cnt, max_m_env, 27), tile_ctx).view(-1, d_lc)
                leave_ctx = lc_pad.index_select(0, pad_flat).to(dtype)

                blanks_used = ((tb_long > 0) & (valid | (is_exch.unsqueeze(1) & (kk < tl.long().unsqueeze(1))))).sum(dim=1).to(dtype) / 2.0
                move_scalars = torch.stack([
                    sc.to(dtype) / 50.0, tp.to(dtype) / 7.0, tl.to(dtype) / 15.0,
                    is_place.to(dtype), is_exch.to(dtype), is_pass.to(dtype),
                    bg.to(dtype), blanks_used, (is_place & (d0 == 1)).to(dtype),
                ], dim=-1)

                # Factored fc1: fused leave_static + sq + lc + scalars
                h_lin = (
                    cls_out.index_select(0, env_idx)
                    + F.linear(torch.cat([sq_mean, sq_max], dim=-1), W_sq.to(dtype))
                    + F.linear(leave_f, W_ls_fused)
                    + F.linear(leave_ctx, W_lc.to(dtype))
                    + F.linear(move_scalars, W_sc.to(dtype), b_fused)
                )
                h = F.gelu(q_mod.q_ln1(h_lin))
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    h32 = F.gelu(q_mod.q_ln2(q_mod.q_fc2(h.float())))
                    wdl = q_mod.wdl_head(h32)
                    sp = q_mod.spread_head(h32).squeeze(-1) + (lead_dev.index_select(0, env_idx).float() + sc.float()) / 100.0
                return wdl, sp

            w_a0, s_a0 = _run_a0()
            max_w_diff = float((w_a0 - w_ref).abs().max().item())
            max_s_diff = float((s_a0 - s_ref).abs().max().item())
            _sync(); t0 = time.perf_counter()
            for _ in range(20):
                _run_a0()
            _sync()
            a0_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

            # Test A2 prototype timing: ultra-cheap linear pre-filter (per-board scalar LUT for sq & tile + leave + scalars)
            # Notice: a 1-scalar-per-square + 1-scalar-per-tile + 1-scalar-per-leave linear pre-filter is
            # LITERALLY sum over valid tiles of (sq_score[e, sq] + tile_score[t, blk]) + leave_f @ w_lv[e] + scalars @ w_sc!
            # ZERO d=64 gathers, ZERO sq_inter_out, ZERO q_move_fc1, ZERO q_fc2 on rejected moves!
            sq_1d = torch.randn((b_cnt * 225,), dtype=cls_out.dtype, device=device)
            tb_1d = torch.randn((54,), dtype=cls_out.dtype, device=device)
            w_lv_b = torch.randn((b_cnt, 27, 1), dtype=cls_out.dtype, device=device)
            w_sc_1 = torch.randn((9,), dtype=cls_out.dtype, device=device)

            a2_results = {}
            for K_keep in (8, 16, 24, 32, 48, 64):
                def _run_a2(k_val=K_keep):
                    dtype = cls_out.dtype
                    env_idx = ei.long()
                    mtype = mt.long()
                    r0, c0, d0 = m_row.long(), m_col.long(), m_dir.long()
                    t_long = ti[:, :max_ml].long()
                    tb_long = tb[:, :max_ml].long()
                    is_place = mtype == 0
                    kk = q_mod.move_k[:max_ml].unsqueeze(0)
                    rr = (r0.unsqueeze(1) + kk * d0.unsqueeze(1)).clamp(0, 14)
                    cc = (c0.unsqueeze(1) + kk * (1 - d0).unsqueeze(1)).clamp(0, 14)
                    sq_idx = rr * 15 + cc
                    valid = is_place.unsqueeze(1) & (t_long > 0)
                    flat_idx = (env_idx.unsqueeze(1) * 225 + sq_idx).reshape(-1)
                    comb_idx = (t_long * 2 + tb_long).reshape(-1)
                    # 1D scalar gather (64x smaller memory traffic than d=64!)
                    s_tok = (sq_1d.index_select(0, flat_idx) + tb_1d.index_select(0, comb_idx)).view(-1, max_ml)
                    s_sum = (s_tok * valid.to(dtype)).sum(dim=1)
                    leave_f = lv.to(dtype) / 7.0
                    lv_pad = torch.zeros((b_cnt * max_m_env, 27), dtype=dtype, device=device)
                    lv_pad.index_copy_(0, pad_flat, leave_f)
                    s_lv = torch.bmm(lv_pad.view(b_cnt, max_m_env, 27), w_lv_b).view(-1).index_select(0, pad_flat)
                    coarse = s_sum + s_lv + sc.to(dtype) * w_sc_1[0] + tp.to(dtype) * w_sc_1[1] + bg.to(dtype) * w_sc_1[6]
                    # Segmented top-K via padded [B, max_m_env] topk!
                    c_pad = torch.full((b_cnt * max_m_env,), -1e4, dtype=torch.float32, device=device)
                    c_pad.index_copy_(0, pad_flat, coarse.float())
                    c_2d = c_pad.view(b_cnt, max_m_env)
                    k_eff = min(k_val, max_m_env)
                    _, top_loc = torch.topk(c_2d, k=k_eff, dim=1)  # [B, k_eff]
                    # Map back to flat CSR indices (filtering valid < count[e])
                    cnt_t = torch.from_numpy(counts).to(device).unsqueeze(1)
                    keep_m = top_loc < cnt_t
                    starts_t = torch.from_numpy(env_starts).to(device).unsqueeze(1)
                    sel_flat = (starts_t + top_loc)[keep_m]
                    # Run FULL exact teacher Q head ONLY on retained moves!
                    return q_mod._score_moves_chunk(
                        cls_out, sq_q, tile_ctx,
                        ei[sel_flat], mt[sel_flat], m_row[sel_flat], m_col[sel_flat], m_dir[sel_flat],
                        tl[sel_flat], tp[sel_flat], ti[sel_flat], tb[sel_flat], sc[sel_flat], lv[sel_flat], bg[sel_flat],
                        cur_lead=lead_dev, sq_inter_flat=sq_if, tb_base_lut=tb_b, tb_inter_lut=tb_i,
                        max_move_len=max_ml,
                    )
                _run_a2()
                _sync(); t0 = time.perf_counter()
                for _ in range(20):
                    _run_a2()
                _sync()
                ms_k = (time.perf_counter() - t0) * 1000.0 / 20.0
                a2_results[str(K_keep)] = {
                    "ms": round(ms_k, 3),
                    "speedup_vs_base_csr": round(base_csr_ms / ms_k, 2),
                    "speedup_vs_total_q": round((enc_ms + base_csr_ms) / (enc_ms + ms_k), 2),
                }

    return {
        "B_live": b_cnt,
        "total_moves": total_moves,
        "mean_moves_per_env": round(total_moves / max(1, b_cnt), 1),
        "max_move_len": max_ml,
        "encode_ms": round(enc_ms, 3),
        "base_csr_ms": round(base_csr_ms, 3),
        "chunk64k_csr_ms": round(c64_ms, 3),
        "a0_csr_ms": round(a0_ms, 3),
        "a0_speedup_csr": round(base_csr_ms / a0_ms, 2),
        "a0_max_wdl_diff": max_w_diff,
        "a0_max_sp_diff": max_s_diff,
        "a2_by_K": a2_results,
    }


def _profile_h100_games(rel: dict[str, Any], n_games: int = 8) -> dict[str, Any]:
    """Profile real v1.1 + R10 MovegenBudget search games on 1 H100 (stage-by-stage wall time)."""
    device = "cuda:0"
    timers: dict[str, float] = {
        "q_total": 0.0,
        "as_10l_total": 0.0,
        "as_4l160_total": 0.0,
        "vleaf_total": 0.0,
        "belief_total": 0.0,
        "eg_solver_total": 0.0,
        "choose_move_total": 0.0,
    }
    excl_timers: dict[str, float] = {k: 0.0 for k in timers}
    counts: dict[str, int] = {k: 0 for k in timers}
    stack: list[list[float]] = []  # each frame: [child_time_accum]

    def _wrap(obj: Any, attr: str, key: str) -> None:
        orig = getattr(obj, attr)
        def wrapped(*a, **kw):
            _sync(); t0 = time.perf_counter()
            frame = [0.0]
            stack.append(frame)
            try:
                return orig(*a, **kw)
            finally:
                _sync(); dt = time.perf_counter() - t0
                stack.pop()
                timers[key] += dt
                excl_timers[key] += max(0.0, dt - frame[0])
                counts[key] += 1
                if stack:
                    stack[-1][0] += dt
        setattr(obj, attr, wrapped)

    with GameContext(lexicon="NWL23") as ctx:
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
            tta_transpose=bool(rel["tta_transpose"]),
            compile_models=False,
            num_threads=2,
        )
        rollout_as = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=rel["agent"],
            proposal_policy=as_pol.proposal_policy,
            as_ckpt=rel["rollout_as_checkpoint"],
            top_k=int(rel["as_top_k"]),
            device=device,
            use_bf16=True,
            rank_mode="wp",
            hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
            tta_transpose=False,
            compile_models=False,
            num_threads=2,
        )
        cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
            rel["cached_vleaf_checkpoint"],
            ctx=ctx,
            base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
            device=device,
            use_bf16=True,
            num_threads=2,
        )
        s_cfg = SearchConfig(
            prop_k=int(rel["as_top_k"]),
            search_m=int(rel["search_m"]),
            worlds_r1=int(rel["search_r1"]),
            halve_m2=int(rel["search_halve_m2"]),
            worlds_r2=int(rel["search_r2"]),
            halve_m3=int(rel["search_halve_m3"]),
            worlds_r3=int(rel["search_r3"]),
            leaf_mode=str(rel["search_leaf_mode"]),
            stage1_leaf_mode=str(rel["search_stage1_leaf_mode"]),
            stage3_leaf_mode=str(rel["search_stage3_leaf_mode"]),
            leaf_fast_single=bool(rel["search_leaf_fast_single"]),
            rollout_as_min_bag=int(rel["search_rollout_as_min_bag"]),
            opp_as_k=int(rel["search_opp_as_k"]),
            late_bag_thresh=int(rel["search_late_bag"]),
            late_search_m=int(rel["search_late_search_m"]),
            late_halve_m2=int(rel["search_late_halve_m2"]),
            late_worlds_cap=int(rel["search_late_worlds_cap"]),
            late_worlds_r2=int(rel["search_late_worlds_r2"]),
            late_peg_v2=True,
            late_peg_all_legal=True,
            late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
            calibrated_tau=tuple(rel["search_calibrated_tau"]),
            early_exit_wp_gap=float(rel["search_early_gap"]),
            prune_wp_gap=float(rel["search_prune_gap"]),
            adaptive_halve_z=float(rel["search_adaptive_halve_z"]),
            use_endgame_solver=True,
            eg_plies=int(rel["eg_plies"]),
            eg_movegen_budget=256_000,
            eg_close_fw_margin=int(rel["eg_close_fw_margin"]),
            eg_margin=0,
            late_eg_solve=True,
            late_eg_max_bag=14,
            late_eg_movegen_budget=8_000,
            use_exact_bag1=True,
            bag1_m=int(rel["search_bag1_m"]),
            bag1_eg_movegen_budget=32_000,
            use_exact_bag2=True,
            bag2_m=int(rel["search_bag2_m"]),
            bag2_eg_movegen_budget=32_000,
            bag12_branch_and_bound=True,
            infer_importance_weight=False,
            infer_max_bag=86,
            num_threads=2,
            seed=1_600_000,
        )
        srch = OnlineASSearchPolicy(
            ctx=ctx, as_policy=as_pol, cfg=s_cfg, cached_vleaf=cached_vleaf, rollout_as_policy=rollout_as
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            rel["belief_checkpoint"],
            ctx=ctx,
            device=device,
            observer_q_ckpt=rel["belief_observer_q"],
            compile_observer=False,
            use_bf16=True,
            num_samples=int(rel["belief_samples"]),
            defensive_eps=float(rel["belief_eps"]),
            logit_scale=float(rel["belief_scale"]),
            max_bag=int(rel["belief_max_bag"]),
            min_bag=int(rel["belief_min_bag"]),
            num_threads=2,
            q_policy=as_pol.proposal_policy,
        )

        # First run A0 + A2 microbenchmark cleanly on un-wrapped models
        a0_a2 = _bench_a0_and_a2(as_pol, ctx, torch.device(device))

        # Wrap methods for stage-by-stage wall-clock profiling (note: nested Q inside AS is tracked)
        _wrap(as_pol.proposal_policy, "_score_csr_tensors_with_probs", "q_total")
        _wrap(as_pol, "score_top_k", "as_10l_total")
        _wrap(as_pol, "score_selected_moves", "as_10l_total")
        _wrap(rollout_as, "score_top_k", "as_4l160_total")
        _wrap(cached_vleaf, "eval_worlds_for_cands", "vleaf_total")
        _wrap(belief_pol, "infer", "belief_total")
        _wrap(srch, "_solve_eg", "eg_solver_total")

        move_lat_ms: list[float] = []
        move_lat_mid: list[float] = []
        move_lat_late: list[float] = []
        live1 = np.array([True], dtype=np.bool_)
        prev_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
                for g in range(n_games):
                    seed = 1_600_000 + g
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist_by_seat = [
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                        PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)),
                    ]
                    prev_board = None
                    prev_pub = None
                    prev_sc = 0
                    has_prev = False
                    ply = 0
                    while not bool(obs.game_over[0]):
                        bag = int(obs.bag_size[0])
                        mover = int(obs.player_on_turn[0])
                        board_before = obs.board_tiles[0].copy()
                        lo = int(csr.move_offsets[0])
                        if mover == 0:
                            _sync(); t0 = time.perf_counter()
                            post = None
                            if has_prev and prev_board is not None and prev_pub is not None and 1 <= bag <= 86:
                                post = belief_pol.infer(
                                    obs, prev_vec, prev_board, prev_pub, prev_sc,
                                    hist_by_seat[1 - mover].copy_array(),
                                    np.random.default_rng(seed * 100 + ply + 1),
                                )
                            mv = srch.choose_move(vec, obs, csr, det_seed=seed * 100 + ply + 7, opp_posterior=post)
                            _sync(); dt = time.perf_counter() - t0
                            timers["choose_move_total"] += dt
                            counts["choose_move_total"] += 1
                            move_lat_ms.append(dt * 1000.0)
                            if bag >= 15:
                                move_lat_mid.append(dt * 1000.0)
                            else:
                                move_lat_late.append(dt * 1000.0)
                        else:
                            mv = int(as_pol(obs, csr, live1)[0])
                        mv_idx = lo + mv
                        prev_vec.copy_slot_from(vec, 0, 0)
                        prev_board = board_before
                        prev_pub = extract_public_opp_move(board_before, bag, csr, mv_idx)
                        prev_sc = int(csr.score[mv_idx])
                        k_keep = int(obs.my_rack[0].sum()) - int(prev_pub.tiles_played)
                        hist_by_seat[mover].push(
                            prev_pub, prev_sc, int(obs.my_score[0]) - int(obs.opp_score[0]), max(0, k_keep)
                        )
                        has_prev = True
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([mv], dtype=np.int32),
                            auto_reply_policy=Policy.NONE, sort_moves=False, sort_by_equity=False,
                        )
                        ply += 1
        finally:
            prev_vec.close(); belief_pol.close(); srch.close()
            cached_vleaf.close(); rollout_as.close(); as_pol.close()

    tot = max(timers["choose_move_total"], 1e-9)
    lat_arr = np.asarray(move_lat_ms, dtype=np.float64)
    mid_arr = np.asarray(move_lat_mid, dtype=np.float64)
    late_arr = np.asarray(move_lat_late, dtype=np.float64)
    return {
        "a0_and_a2_microbench": a0_a2,
        "h100_profile": {
            "n_games": n_games,
            "n_moves": int(lat_arr.size),
            "mean_ms": round(float(lat_arr.mean()), 1),
            "p50_ms": round(float(np.median(lat_arr)), 1),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 1),
            "mid_mean_ms": round(float(mid_arr.mean()), 1) if mid_arr.size else 0.0,
            "late_mean_ms": round(float(late_arr.mean()), 1) if late_arr.size else 0.0,
            "timers_inclusive_sec": {k: round(v, 3) for k, v in timers.items()},
            "timers_exclusive_sec": {k: round(v, 3) for k, v in excl_timers.items()},
            "pct_exclusive_of_choose_move": {k: round(100.0 * v / tot, 1) for k, v in excl_timers.items()},
            "call_counts": counts,
        },
    }


def main() -> int:
    rel = load_release_defaults("artifacts/weights/v1.1/nwl23", preset="search")
    out = _profile_h100_games(rel, n_games=6)
    p = Path("runs/r11-wave1-profile/profile_h100.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
