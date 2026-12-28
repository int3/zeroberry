#!/usr/bin/env python3
"""Rung 25 Phase 1 — Shared-Prefix Pure-Terminal + Waypoint CRN Pilot Generator.

Joint Fable + Astra 6.3 causal pilot dataset generator (strictly zero-prior, seed >= 2_500_000):
  - Plays exploratory zero-prior self-play games with AS4(k=4) across P=32 parallel games/GPU.
  - Samples natural all-phase roots (bag >= 1, no arbitrary oversampling) with K=8 top AS12-a
    candidates (from Q11 top-24) and R=8 coupled CRN worlds.
  - For every root, runs TWO matched branches over the EXACT same roots & candidates:
      Branch A (AS4(k=4) + Blood(1000) to terminal, preserve_opp_leave=True):
        * Logs intermediate AS12-a waypoints (l2, l4, l6) on the EXACT same trajectories!
        * Logs exact terminal WDL (Blood minimax at bag==0, exact terminal score otherwise)
          and exact terminal spread, plus per-world wp_term_w[K,R] and wp_l4_w[K,R] for
          within-root covariance & split-half unbiased MSE!
      Branch B (Gen-12 Control C0: Q11-S greedy 4-ply + AS12-a leaf, preserve_opp_leave=False):
        * Matched fresh-data control isolating policy & leave-preservation effects!
  - Saves game-disjoint train/val `.npz` shards compatible with InMemorySimDistillDataset.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from solvers.blood_endgame.blood_solver import BloodEndgameSolver  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, MOVE_MAX_TILES, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402

WDIR = str(ROOT / "artifacts/weights/v1.5/nwl23")
KWG_PATH = str(ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg")


def _extract_root_snapshot(
    obs: Any,
    csr: Any,
    env_i: int,
    cand_locs: np.ndarray,
    cand_wp: np.ndarray,
    cand_sp: np.ndarray,
    top_k: int,
) -> dict[str, np.ndarray]:
    lo = int(csr.move_offsets[env_i])
    nc = min(int(cand_locs.size), top_k)
    snap: dict[str, np.ndarray] = {
        "board_tiles": obs.board_tiles[env_i].reshape(BOARD_SQUARES).copy(),
        "board_is_blank": obs.board_is_blank[env_i].reshape(BOARD_SQUARES).copy(),
        "cross_sets": obs.cross_sets[env_i].reshape(BOARD_SQUARES, 2).copy(),
        "cross_scores": obs.cross_scores[env_i].reshape(BOARD_SQUARES, 2).copy(),
        "anchors": obs.anchors[env_i].reshape(BOARD_SQUARES, 2).copy(),
        "my_rack": obs.my_rack[env_i].copy(),
        "unseen_counts": obs.unseen_counts[env_i].copy(),
        "scalars": obs.scalars[env_i, :6].astype(np.int16).copy(),
        "num_cands": np.uint8(nc),
        "move_type": np.zeros(top_k, dtype=np.uint8),
        "row": np.zeros(top_k, dtype=np.uint8),
        "col": np.zeros(top_k, dtype=np.uint8),
        "dir": np.zeros(top_k, dtype=np.uint8),
        "tiles_length": np.zeros(top_k, dtype=np.uint8),
        "tiles_played": np.zeros(top_k, dtype=np.uint8),
        "tiles": np.zeros((top_k, MOVE_MAX_TILES), dtype=np.uint8),
        "tile_is_blank": np.zeros((top_k, MOVE_MAX_TILES), dtype=np.uint8),
        "score": np.zeros(top_k, dtype=np.int16),
        "leave_counts": np.zeros((top_k, ALPHABET_SIZE), dtype=np.uint8),
        "is_bingo": np.zeros(top_k, dtype=np.uint8),
        "root_as12_wp": np.zeros(top_k, dtype=np.float32),
        "root_as12_spread": np.zeros(top_k, dtype=np.float32),
    }
    for j in range(nc):
        fl = lo + int(cand_locs[j])
        snap["move_type"][j] = csr.move_type[fl]
        snap["row"][j] = csr.row[fl]
        snap["col"][j] = csr.col[fl]
        snap["dir"][j] = csr.dir[fl]
        snap["tiles_length"][j] = csr.tiles_length[fl]
        snap["tiles_played"][j] = csr.tiles_played[fl]
        snap["tiles"][j] = csr.tiles[fl]
        snap["tile_is_blank"][j] = csr.tile_is_blank[fl]
        snap["score"][j] = csr.score[fl]
        snap["leave_counts"][j] = csr.leave_counts[fl]
        snap["is_bingo"][j] = csr.is_bingo[fl]
        snap["root_as12_wp"][j] = float(cand_wp[j])
        snap["root_as12_spread"][j] = float(cand_sp[j])
    return snap


def _run_branch_a_terminal_waypoints(
    parent_vec: VecGameEnv,
    sim_vec: VecGameEnv,
    src_env_idx: np.ndarray,
    cand_move_idx: np.ndarray,
    world_seeds: np.ndarray,
    slot_mover: np.ndarray,
    n_used: int,
    as4_pol: AfterStateRerankerPolicy,
    as12_pol: AfterStateRerankerPolicy,
    blood: BloodEndgameSolver,
    nt: int,
) -> dict[str, np.ndarray]:
    """Run symmetric AS4(k=4) + Blood(1000) to terminal, logging AS12-a waypoints at plies 2, 4, 6."""
    S = sim_vec.batch_size
    obs_cur, csr_cur = sim_vec.fork_crn_csr(
        parent_vec, src_env_idx, cand_move_idx, world_seeds,
        sort_by_equity=False, sort_moves=False, preserve_opp_leave=True,
    )
    live = np.zeros(S, dtype=bool)
    live[:n_used] = obs_cur.game_over[:n_used] == 0

    term_wdl = np.zeros((S, 3), dtype=np.float32)
    term_sp = np.zeros(S, dtype=np.float32)
    has_blood_wdl = np.zeros(S, dtype=bool)
    is_term = np.zeros(S, dtype=bool)

    l_wdl = {2: np.zeros((S, 3), dtype=np.float32), 4: np.zeros((S, 3), dtype=np.float32), 6: np.zeros((S, 3), dtype=np.float32)}
    l_sp = {2: np.zeros(S, dtype=np.float32), 4: np.zeros(S, dtype=np.float32), 6: np.zeros(S, dtype=np.float32)}
    l_set = {2: np.zeros(S, dtype=bool), 4: np.zeros(S, dtype=bool), 6: np.zeros(S, dtype=bool)}

    opp_sc = np.zeros(S, dtype=np.float32)
    has_opp = np.zeros(S, dtype=np.float32)

    def _record_done(mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        idx = np.flatnonzero(mask)
        s0, s1 = sim_vec.get_scores()
        sp = np.where(slot_mover[idx] == 0, s0[idx] - s1[idx], s1[idx] - s0[idx]).astype(np.float32)
        term_sp[idx] = sp
        no_b = idx[~has_blood_wdl[idx]]
        if no_b.size > 0:
            sp_nb = term_sp[no_b]
            term_wdl[no_b, 2] = (sp_nb > 0).astype(np.float32)
            term_wdl[no_b, 1] = (sp_nb == 0).astype(np.float32)
            term_wdl[no_b, 0] = (sp_nb < 0).astype(np.float32)
        is_term[idx] = True

    done0 = (np.arange(S) < n_used) & (obs_cur.game_over == 1)
    _record_done(done0)

    for ply in range(1, 46):
        if not np.any(live):
            break

        # Exact zero-sum Blood minimax WDL on first bag==0 entry (continue stepping ~2-4 plies for exact spread)
        b0 = live & (obs_cur.bag_size == 0) & (~has_blood_wdl)
        if np.any(b0):
            b0_idx = np.flatnonzero(b0)
            opp_r = sim_vec.get_opp_racks()
            leads = (obs_cur.my_score[b0_idx] - obs_cur.opp_score[b0_idx]).astype(np.int32)
            res = blood.classify_wdl_batch(
                obs_cur.board_tiles[b0_idx].reshape(b0_idx.size, 225),
                obs_cur.board_is_blank[b0_idx].reshape(b0_idx.size, 225),
                obs_cur.my_rack[b0_idx],
                opp_r[b0_idx],
                obs_cur.consecutive_scoreless[b0_idx].astype(np.uint8),
                leads,
                movegen_budget=1000,
                tt_bits=14,
                use_line_cache=True,
                num_threads=nt,
            )
            ex = res["is_exact_wdl"]
            wdl = res["wdl_lo"]
            for k in range(int(b0_idx.size)):
                if bool(ex[k]):
                    ei = int(b0_idx[k])
                    w = int(wdl[k])  # 0=loss, 1=draw, 2=win for player_on_turn
                    same = int(obs_cur.player_on_turn[ei]) == int(slot_mover[ei])
                    w_root = w if same else (2 - w)
                    term_wdl[ei, 0] = 1.0 if w_root == 0 else 0.0
                    term_wdl[ei, 1] = 1.0 if w_root == 1 else 0.0
                    term_wdl[ei, 2] = 1.0 if w_root == 2 else 0.0
                    has_blood_wdl[ei] = True

        # Symmetric AS4(k=4) move selection on all live slots
        envs, locs, _, _, nc = as4_pol.score_top_k(
            obs_cur, csr_cur, live, top_k=4, fast_single=True, use_coarse_filter=True
        )
        acts = np.full(S, -1, dtype=np.int32)
        for ri, ei in enumerate(envs):
            acts[int(ei)] = int(locs[ri, 0]) if int(nc[ri]) > 0 else 0

        if ply == 1:
            st1 = np.flatnonzero(live)
            fl1 = csr_cur.move_offsets[st1] + acts[st1]
            opp_sc[st1] = csr_cur.score[fl1].astype(np.float32)
            has_opp[st1] = 1.0

        # Log AS12-a waypoint at even plies 2, 4, 6 (root_mover on turn!)
        if ply in (2, 4, 6):
            l_envs, wdl_w, sp_w = as12_pol.score_selected_moves(
                obs_cur, csr_cur, live, acts, fast_single=True, model_idx=0
            )
            l_wdl[ply][l_envs] = wdl_w.astype(np.float32)
            l_sp[ply][l_envs] = sp_w.astype(np.float32)
            l_set[ply][l_envs] = True

        obs_cur, csr_cur = sim_vec.step_obs_gen_csr(
            move_indices=acts,
            auto_reply_policy=Policy.NONE,
            env_mask=live.astype(np.uint8),
            sort_by_equity=False,
            sort_moves=False,
        )
        done_now = live & (obs_cur.game_over == 1)
        _record_done(done_now)
        live = live & (obs_cur.game_over == 0)

    # Fallback if any slot hit ply cap
    rem = (np.arange(S) < n_used) & (~is_term)
    _record_done(rem)

    # Slots that terminated BEFORE ply h inherit exact terminal outcome at ply h!
    for h in (2, 4, 6):
        unset = (np.arange(S) < n_used) & (~l_set[h])
        if np.any(unset):
            l_wdl[h][unset] = term_wdl[unset]
            l_sp[h][unset] = term_sp[unset]

    return {
        "term_wdl": term_wdl[:n_used],
        "term_sp": term_sp[:n_used],
        "l2_wdl": l_wdl[2][:n_used],
        "l2_sp": l_sp[2][:n_used],
        "l4_wdl": l_wdl[4][:n_used],
        "l4_sp": l_sp[4][:n_used],
        "l6_wdl": l_wdl[6][:n_used],
        "l6_sp": l_sp[6][:n_used],
        "opp_sc": opp_sc[:n_used],
        "has_opp": has_opp[:n_used],
        "has_blood_wdl": has_blood_wdl[:n_used],
    }


def _run_branch_b_q11_control(
    parent_vec: VecGameEnv,
    sim_vec: VecGameEnv,
    src_env_idx: np.ndarray,
    cand_move_idx: np.ndarray,
    world_seeds: np.ndarray,
    slot_mover: np.ndarray,
    n_used: int,
    q_pol: NeuralQPolicy,
    as12_pol: AfterStateRerankerPolicy,
) -> dict[str, np.ndarray]:
    """Matched Gen-12 control C0: Q11-S 4-ply + AS12-a leaf, preserve_opp_leave=False."""
    S = sim_vec.batch_size
    obs_cur, csr_cur = sim_vec.fork_crn_csr(
        parent_vec, src_env_idx, cand_move_idx, world_seeds,
        sort_by_equity=False, sort_moves=False, preserve_opp_leave=False,
    )
    live = np.zeros(S, dtype=bool)
    live[:n_used] = obs_cur.game_over[:n_used] == 0
    out_wdl = np.zeros((S, 3), dtype=np.float32)
    out_sp = np.zeros(S, dtype=np.float32)
    opp_sc = np.zeros(S, dtype=np.float32)
    has_opp = np.zeros(S, dtype=np.float32)

    def _rec_done(mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        idx = np.flatnonzero(mask)
        s0, s1 = sim_vec.get_scores()
        sp = np.where(slot_mover[idx] == 0, s0[idx] - s1[idx], s1[idx] - s0[idx]).astype(np.float32)
        out_sp[idx] = sp
        out_wdl[idx, 2] = (sp > 0).astype(np.float32)
        out_wdl[idx, 1] = (sp == 0).astype(np.float32)
        out_wdl[idx, 0] = (sp < 0).astype(np.float32)

    _rec_done((np.arange(S) < n_used) & (obs_cur.game_over == 1))

    for ply in range(1, 5):
        if not np.any(live):
            break
        q_acts = q_pol(obs_cur, csr_cur, live, use_coarse_filter=True)
        if ply == 1:
            st1 = np.flatnonzero(live)
            fl1 = csr_cur.move_offsets[st1] + q_acts[st1]
            opp_sc[st1] = csr_cur.score[fl1].astype(np.float32)
            has_opp[st1] = 1.0
        if ply == 4:
            l_envs, wdl_w, sp_w = as12_pol.score_selected_moves(
                obs_cur, csr_cur, live, q_acts, fast_single=True, model_idx=0
            )
            out_wdl[l_envs] = wdl_w.astype(np.float32)
            out_sp[l_envs] = sp_w.astype(np.float32)
            live[:] = False
            break
        obs_cur, csr_cur = sim_vec.step_obs_gen_csr(
            move_indices=q_acts,
            auto_reply_policy=Policy.NONE,
            env_mask=live.astype(np.uint8),
            sort_by_equity=False,
            sort_moves=False,
        )
        done_now = live & (obs_cur.game_over == 1)
        _rec_done(done_now)
        live = live & (obs_cur.game_over == 0)

    return {"q11_wdl": out_wdl[:n_used], "q11_sp": out_sp[:n_used], "q11_opp_sc": opp_sc[:n_used], "q11_has_opp": has_opp[:n_used]}


def _worker(
    worker_id: int,
    gpu_id: int,
    target_roots: int,
    out_dir: str,
    top_k: int,
    num_worlds: int,
    parent_batch: int,
    num_threads: int,
    base_seed: int,
    p_sample: float,
    out_q: mp.Queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(max(1, min(4, num_threads)))
    device = "cuda:0"
    ctx = GameContext()

    q_pol = NeuralQPolicy.from_checkpoint(
        f"{WDIR}/zeroberry-q-1.8m.pt",
        device=device,
        use_bf16=True,
        compile_model=True,
        rank_mode="wp",
        coarse_head_ckpt=f"{WDIR}/zeroberry-coarse-q-13k.pt",
        coarse_filter_k=64,
    )
    as12_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=f"{WDIR}/zeroberry-q-1.8m.pt",
        proposal_policy=q_pol,
        as_ckpt=f"{WDIR}/zeroberry-as-7.2m-a.pt",
        top_k=24,
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=True,
        num_threads=num_threads,
    )
    as4_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=f"{WDIR}/zeroberry-q-1.8m.pt",
        proposal_policy=q_pol,
        as_ckpt=f"{WDIR}/zeroberry-as-4l160-1.3m.pt",
        top_k=4,
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=True,
        num_threads=num_threads,
    )
    blood = BloodEndgameSolver(KWG_PATH)

    rng = np.random.default_rng(base_seed + worker_id * 100_003)
    parent_vec = VecGameEnv(ctx, batch_size=parent_batch, num_threads=min(8, num_threads))
    sim_batch = max(2048, 32 * top_k * num_worlds)
    sim_vec = VecGameEnv(ctx, batch_size=sim_batch, num_threads=num_threads)

    game_counter = worker_id * 1_000_000
    game_ids = np.arange(game_counter, game_counter + parent_batch, dtype=np.int64)
    game_counter += parent_batch
    seeds_init = (base_seed + game_ids).astype(np.uint64)
    starts_init = (game_ids % 2).astype(np.int32)
    parent_vec.reset_paired(seeds_init, starts_init)
    obs, csr = parent_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

    # Pre-allocate output buffers
    N = target_roots
    K = top_k
    R = num_worlds
    buf: dict[str, np.ndarray] = {
        "game_id": np.zeros(N, dtype=np.int64),
        "board_tiles": np.zeros((N, BOARD_SQUARES), dtype=np.uint8),
        "board_is_blank": np.zeros((N, BOARD_SQUARES), dtype=np.uint8),
        "cross_sets": np.zeros((N, BOARD_SQUARES, 2), dtype=np.uint32),
        "cross_scores": np.zeros((N, BOARD_SQUARES, 2), dtype=np.int16),
        "anchors": np.zeros((N, BOARD_SQUARES, 2), dtype=np.uint8),
        "my_rack": np.zeros((N, ALPHABET_SIZE), dtype=np.uint8),
        "unseen_counts": np.zeros((N, ALPHABET_SIZE), dtype=np.uint8),
        "scalars": np.zeros((N, 6), dtype=np.int16),
        "num_cands": np.zeros(N, dtype=np.uint8),
        "move_type": np.zeros((N, K), dtype=np.uint8),
        "row": np.zeros((N, K), dtype=np.uint8),
        "col": np.zeros((N, K), dtype=np.uint8),
        "dir": np.zeros((N, K), dtype=np.uint8),
        "tiles_length": np.zeros((N, K), dtype=np.uint8),
        "tiles_played": np.zeros((N, K), dtype=np.uint8),
        "tiles": np.zeros((N, K, MOVE_MAX_TILES), dtype=np.uint8),
        "tile_is_blank": np.zeros((N, K, MOVE_MAX_TILES), dtype=np.uint8),
        "score": np.zeros((N, K), dtype=np.int16),
        "leave_counts": np.zeros((N, K, ALPHABET_SIZE), dtype=np.uint8),
        "is_bingo": np.zeros((N, K), dtype=np.uint8),
        "root_as12_wp": np.zeros((N, K), dtype=np.float32),
        "root_as12_spread": np.zeros((N, K), dtype=np.float32),
        # Default sim_wdl / sim_spread hold T1 (pure terminal AS4+Blood)
        "sim_wdl": np.zeros((N, K, 3), dtype=np.float32),
        "sim_spread": np.zeros((N, K), dtype=np.float32),
        "sim_opp_reply_score": np.zeros((N, K), dtype=np.float32),
        "sim_has_opp_reply": np.zeros((N, K), dtype=np.float32),
        "sim_spread_std": np.zeros((N, K), dtype=np.float32),
        "sim_diff_se": np.zeros((N, K), dtype=np.float32),
        "sim_terminal_frac": np.ones((N, K), dtype=np.float32),
        # Shared-prefix waypoints & matched C0 control
        "sim_wdl_l2": np.zeros((N, K, 3), dtype=np.float32),
        "sim_spread_l2": np.zeros((N, K), dtype=np.float32),
        "sim_wdl_l4": np.zeros((N, K, 3), dtype=np.float32),
        "sim_spread_l4": np.zeros((N, K), dtype=np.float32),
        "sim_wdl_l6": np.zeros((N, K, 3), dtype=np.float32),
        "sim_spread_l6": np.zeros((N, K), dtype=np.float32),
        "sim_wdl_q11": np.zeros((N, K, 3), dtype=np.float32),
        "sim_spread_q11": np.zeros((N, K), dtype=np.float32),
        "sim_opp_reply_q11": np.zeros((N, K), dtype=np.float32),
        "sim_has_opp_q11": np.zeros((N, K), dtype=np.float32),
        # Per-world WPs for exact split-half unbiased MSE & within-root covariance!
        "wp_term_worlds": np.zeros((N, K, R), dtype=np.float16),
        "wp_l4_worlds": np.zeros((N, K, R), dtype=np.float16),
    }

    collected = 0
    t0 = time.perf_counter()
    max_roots_per_chunk = sim_batch // (K * R)

    while collected < N:
        # Reset finished parent games
        done_p = obs.game_over == 1
        if np.any(done_p):
            d_idx = np.flatnonzero(done_p)
            new_gids = np.arange(game_counter, game_counter + d_idx.size, dtype=np.int64)
            game_counter += int(d_idx.size)
            game_ids[d_idx] = new_gids
            r_seeds = np.zeros(parent_batch, dtype=np.uint64)
            r_starts = np.zeros(parent_batch, dtype=np.int32)
            r_seeds[d_idx] = (base_seed + new_gids).astype(np.uint64)
            r_starts[d_idx] = (new_gids % 2).astype(np.int32)
            parent_vec.reset_paired(r_seeds, r_starts, env_mask=done_p.astype(np.uint8))
            obs, csr = parent_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

        # Pick natural eligible roots (bag >= 1, >= 2 legal moves)
        n_leg = csr.move_offsets[1:] - csr.move_offsets[:-1]
        elig = (obs.game_over == 0) & (obs.bag_size >= 1) & (n_leg >= 2)
        pick_mask = elig & (rng.random(parent_batch) < p_sample)
        pick_envs = np.flatnonzero(pick_mask)
        if pick_envs.size > 0:
            # Cap by remaining needed and chunk capacity
            rem_need = N - collected
            if pick_envs.size > min(rem_need, max_roots_per_chunk):
                pick_envs = pick_envs[: min(rem_need, max_roots_per_chunk)]

            sel_mask = np.zeros(parent_batch, dtype=bool)
            sel_mask[pick_envs] = True
            p_envs, p_locs, p_wp, p_sp, p_nc = as12_pol.score_top_k(
                obs, csr, sel_mask, top_k=24, fast_single=True, model_idx=0, use_coarse_filter=True
            )

            # Pack all sampled roots into sim_vec!
            src_idx = np.full(sim_batch, -1, dtype=np.int32)
            c_idx = np.zeros(sim_batch, dtype=np.int32)
            w_seeds = np.ones(sim_batch, dtype=np.uint64)
            s_mover = np.zeros(sim_batch, dtype=np.int32)
            root_slot_ranges: list[tuple[int, int, int, int]] = []  # (out_pos, start_slot, nc, env_i)
            cursor = 0
            for ri, ei in enumerate(p_envs):
                ei_i = int(ei)
                nc = min(int(p_nc[ri]), K)
                if nc < 2 or cursor + nc * R > sim_batch or collected >= N:
                    continue
                snap = _extract_root_snapshot(obs, csr, ei_i, p_locs[ri, :nc], p_wp[ri, :nc], p_sp[ri, :nc], K)
                out_pos = collected
                collected += 1
                buf["game_id"][out_pos] = game_ids[ei_i]
                for sk, sv in snap.items():
                    buf[sk][out_pos] = sv
                rw_seeds = rng.integers(1, (1 << 62) - 1, size=R, dtype=np.uint64)
                st_cur = cursor
                mv_i = int(obs.player_on_turn[ei_i])
                for j in range(nc):
                    mv_loc = int(p_locs[ri, j])
                    src_idx[cursor : cursor + R] = ei_i
                    c_idx[cursor : cursor + R] = mv_loc
                    w_seeds[cursor : cursor + R] = rw_seeds
                    s_mover[cursor : cursor + R] = mv_i
                    cursor += R
                root_slot_ranges.append((out_pos, st_cur, nc, ei_i))

            if cursor > 0:
                res_a = _run_branch_a_terminal_waypoints(
                    parent_vec, sim_vec, src_idx, c_idx, w_seeds, s_mover, cursor,
                    as4_pol, as12_pol, blood, nt=num_threads,
                )
                res_b = _run_branch_b_q11_control(
                    parent_vec, sim_vec, src_idx, c_idx, w_seeds, s_mover, cursor,
                    q_pol, as12_pol,
                )
                for out_pos, st_cur, nc, _ in root_slot_ranges:
                    sl = slice(st_cur, st_cur + nc * R)
                    tw = res_a["term_wdl"][sl].reshape(nc, R, 3)
                    ts = res_a["term_sp"][sl].reshape(nc, R)
                    l2w = res_a["l2_wdl"][sl].reshape(nc, R, 3)
                    l2s = res_a["l2_sp"][sl].reshape(nc, R)
                    l4w = res_a["l4_wdl"][sl].reshape(nc, R, 3)
                    l4s = res_a["l4_sp"][sl].reshape(nc, R)
                    l6w = res_a["l6_wdl"][sl].reshape(nc, R, 3)
                    l6s = res_a["l6_sp"][sl].reshape(nc, R)
                    osc = res_a["opp_sc"][sl].reshape(nc, R)
                    hop = res_a["has_opp"][sl].reshape(nc, R)

                    qw = res_b["q11_wdl"][sl].reshape(nc, R, 3)
                    qs = res_b["q11_sp"][sl].reshape(nc, R)
                    qosc = res_b["q11_opp_sc"][sl].reshape(nc, R)
                    qhop = res_b["q11_has_opp"][sl].reshape(nc, R)

                    buf["sim_wdl"][out_pos, :nc] = tw.mean(axis=1)
                    buf["sim_spread"][out_pos, :nc] = ts.mean(axis=1)
                    buf["sim_spread_std"][out_pos, :nc] = ts.std(axis=1)
                    diff0 = ts - ts[0:1, :]
                    buf["sim_diff_se"][out_pos, :nc] = diff0.std(axis=1) / np.sqrt(float(R))
                    hop_sum = np.maximum(hop.sum(axis=1), 1.0)
                    buf["sim_opp_reply_score"][out_pos, :nc] = (osc * hop).sum(axis=1) / hop_sum
                    buf["sim_has_opp_reply"][out_pos, :nc] = (hop.sum(axis=1) > 0).astype(np.float32)

                    buf["sim_wdl_l2"][out_pos, :nc] = l2w.mean(axis=1)
                    buf["sim_spread_l2"][out_pos, :nc] = l2s.mean(axis=1)
                    buf["sim_wdl_l4"][out_pos, :nc] = l4w.mean(axis=1)
                    buf["sim_spread_l4"][out_pos, :nc] = l4s.mean(axis=1)
                    buf["sim_wdl_l6"][out_pos, :nc] = l6w.mean(axis=1)
                    buf["sim_spread_l6"][out_pos, :nc] = l6s.mean(axis=1)

                    buf["sim_wdl_q11"][out_pos, :nc] = qw.mean(axis=1)
                    buf["sim_spread_q11"][out_pos, :nc] = qs.mean(axis=1)
                    qhop_sum = np.maximum(qhop.sum(axis=1), 1.0)
                    buf["sim_opp_reply_q11"][out_pos, :nc] = (qosc * qhop).sum(axis=1) / qhop_sum
                    buf["sim_has_opp_q11"][out_pos, :nc] = (qhop.sum(axis=1) > 0).astype(np.float32)

                    wp_tw = tw[:, :, 2] + 0.5 * tw[:, :, 1]
                    wp_l4 = l4w[:, :, 2] + 0.5 * l4w[:, :, 1]
                    buf["wp_term_worlds"][out_pos, :nc] = wp_tw.astype(np.float16)
                    buf["wp_l4_worlds"][out_pos, :nc] = wp_l4.astype(np.float16)

            if collected > 0 and (collected % max(1, N // 8) < max_roots_per_chunk or collected == N):
                el = time.perf_counter() - t0
                rate = collected / max(el, 1e-6)
                print(
                    f"[W{worker_id} GPU{gpu_id}] {collected}/{N} roots ({rate:.1f} roots/s, "
                    f"{rate*K*R:.0f} term-branches/s, elapsed={el/60.0:.1f}m)",
                    flush=True,
                )

        # Advance parent games with mildly exploratory AS4(k=4) actor
        live_p = obs.game_over == 0
        envs_a, locs_a, _, _, nc_a = as4_pol.score_top_k(
            obs, csr, live_p, top_k=4, fast_single=True, use_coarse_filter=True
        )
        acts_p = np.full(parent_batch, -1, dtype=np.int32)
        for ri, ei in enumerate(envs_a):
            ei_i = int(ei)
            nc_i = int(nc_a[ri])
            if nc_i <= 0:
                acts_p[ei_i] = 0
                continue
            r_u = rng.random()
            if r_u < 0.02:
                nl = int(csr.move_offsets[ei_i + 1] - csr.move_offsets[ei_i])
                acts_p[ei_i] = int(rng.integers(0, max(1, nl)))
            elif r_u < 0.17 and nc_i >= 2:
                acts_p[ei_i] = int(locs_a[ri, int(rng.integers(0, min(4, nc_i)))])
            else:
                acts_p[ei_i] = int(locs_a[ri, 0])
        obs, csr = parent_vec.step_obs_gen_csr(
            move_indices=acts_p,
            auto_reply_policy=Policy.NONE,
            env_mask=live_p.astype(np.uint8),
            sort_by_equity=False,
            sort_moves=False,
        )

    out_path = Path(out_dir) / f"r25_shared_w{worker_id}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "meta_top_k": np.int32(K),
        "meta_num_worlds": np.int32(R),
        "meta_preserve_opp_leave": np.int32(1),
        "meta_rollout_as_k": np.int32(4),
        "meta_has_as_leaf": np.int32(1),
        "meta_midgame_plies": np.int32(4),
        "meta_late_terminal_bag_thresh": np.int32(100),
    }
    np.savez(out_path, **buf, **meta)
    el = time.perf_counter() - t0
    out_q.put((worker_id, str(out_path), collected, el))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots-per-worker", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--num-worlds", type=int, default=8)
    ap.add_argument("--parent-batch", type=int, default=32)
    ap.add_argument("--num-threads", type=int, default=16)
    ap.add_argument("--base-seed", type=int, default=2_500_000)
    ap.add_argument("--p-sample", type=float, default=0.35)
    ap.add_argument("--out-dir", type=str, default="artifacts/selfplay_data/r25_shared_prefix_pilot")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = args.workers
    print(
        f"=== R25 Shared-Prefix Terminal Pilot: {n_w} workers x {args.roots_per_worker} = "
        f"{n_w * args.roots_per_worker:,} roots (K={args.top_k}, R={args.num_worlds}) -> {args.out_dir} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = []
    for wid in range(n_w):
        p = ctx_mp.Process(
            target=_worker,
            args=(
                wid, wid % n_gpus, args.roots_per_worker, args.out_dir,
                args.top_k, args.num_worlds, args.parent_batch, args.num_threads,
                args.base_seed, args.p_sample, out_q,
            ),
        )
        p.start()
        procs.append(p)

    results = []
    done_w = 0
    while done_w < n_w:
        try:
            results.append(out_q.get(timeout=5.0))
            done_w += 1
        except Exception:
            for p in procs:
                if p.exitcode is not None and p.exitcode != 0:
                    for pp in procs:
                        if pp.is_alive():
                            pp.terminate()
                    raise RuntimeError(f"Worker exited with code {p.exitcode}")
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    wall = time.perf_counter() - t0
    tot_roots = sum(r[2] for r in results)
    print(f"=== DONE: {tot_roots:,} roots in {wall/60.0:.1f}m ({tot_roots/wall:.1f} roots/s) ===", flush=True)


if __name__ == "__main__":
    main()
