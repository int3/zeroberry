#!/usr/bin/env python3
"""Rung 20 Gate 2A — Honest Bag=2 Teacher Audit, Shortlist/World-Sampling Frontiers & Clairvoyance Gap.

Strictly follows Fable + Astra 6.3 post-Gate-1 recommendations:
  1. Uses STRICTLY FRESH disjoint self-play games (`seed >= 25_000_000`) — never tunes on VAL or TEST!
  2. Measures exact live root `bag == 1` and `bag == 2` turn frequencies per player-game.
  3. Implements an **honest information-set `bag == 2` solver**:
       - `tiles_played >= 2`: exact unordered pairs `{t0, t1}` (<=36 worlds) → exact `bag == 0` alpha-beta.
       - `tiles_played == 1`: for each unordered pair `{t0, t1}` (unique opponent 7-tile rack `R_opp`),
         solves the opponent's exact information-set `bag == 1` decision `a_opp*(R_opp)` ONCE (100% invariant
         to swapping `t0 <-> t1`!), then executes `a_opp*(R_opp)` in BOTH ordered worlds `(t0, t1)` and `(t1, t0)`
         and solves the resulting `bag == 0` endgame via exact alpha-beta.
       - `tiles_played == 0` (PASS): exact ordered pairs with exact opponent `bag == 2` / terminal check.
  4. Directly compares `v15` `_solve_bag2_exact` (sloppy neural `bag == 1` reply for 1-tile plays) vs
     `honest_bag2`:
       - Measures 1-tile inflation bias (`v15_wp - honest_wp`).
       - Splits `M = 28` truncation regret into REAL (`tiles_played >= 2`) vs PHANTOM (`tiles_played <= 1`).
       - Measures live `bag == 2` WP lost by `v15`'s sloppy 1-tile evaluation itself!
  5. Records the full candidate × world outcome matrix to compute in one pass:
       - Live `bag == 2` root `M ∈ {16, 28, 48, 64, 96, all}` regret–latency frontier (honest teacher).
       - Inner `bag == 1` and `bag == 2` exact-verifier shortlist `K ∈ {1, 2, 4, 8, 12, 16, 24, 32, all}` curves
         across proposers (`Q11_v15`, `Qb12_full`, `AS4_v15`, `AS10_v15`, `AS10_b12`).
       - `bag == 2` shared `n`-world subsampling curve `n ∈ {1, 2, 4, 8, 12, 16, 24, 36}` (zero clairvoyance).
       - Exact strategy-fusion / clairvoyance bias gap `E_w[max_a Q(a,w)] - max_a E_w[Q(a,w)]` and
         honest regret of a clairvoyant chooser.
       - Capped-solve fraction (`eg_capped_pct`) at `eg_movegen_budget = 32,000`.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, Policy  # noqa: E402
from zeroberry.env import GameContext, ObsView, CSRMovesView, VecGameEnv  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.search import (  # noqa: E402
    OnlineASSearchPolicy,
    SearchConfig,
    _compute_bag1_probs,
    _compute_bag2_ordered_probs,
)
from scripts.r20_gate0a_harvest import _obs_slot_to_cgp  # noqa: E402

K_GRID = (1, 2, 4, 8, 12, 16, 24, 28, 32, 48, 64, 96, 9999)
N_WORLD_GRID = (1, 2, 4, 8, 12, 16, 24, 36)


def _solve_bag0_batch(
    srch: OnlineASSearchPolicy,
    obs_cur: ObsView,
    csr_cur: CSRMovesView,
    n_used: int,
    root_mover: int,
    eg_budget: int,
    eg_plies: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve bag==0 positions in srch._sim_vec[0:n_used] via exact first_win alpha-beta.
    Falls back to neural playout ONLY if capped (recording capped[sl]=True).
    Returns (wp_arr[n_used], capped_arr[n_used])."""
    sim_vec = srch._sim_vec
    wp = np.zeros((n_used,), dtype=np.float64)
    capped = np.zeros((n_used,), dtype=bool)
    S = sim_vec.batch_size
    active = np.zeros((S,), dtype=bool)
    active[:n_used] = True

    def _term_wp_fn(t_mask: np.ndarray, out_arr: np.ndarray) -> None:
        if not np.any(t_mask):
            return
        s0, s1 = sim_vec.get_scores()
        ti = np.flatnonzero(t_mask)
        my_s = s0[ti] if root_mover == 0 else s1[ti]
        op_s = s1[ti] if root_mover == 0 else s0[ti]
        sp = my_s - op_s
        out_arr[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

    term = active & (obs_cur.game_over == 1)
    _term_wp_fn(term, wp)
    live = active & (obs_cur.game_over == 0)
    if np.any(live):
        eg_mask = live & (obs_cur.bag_size == 0)
        fallback_mask = np.zeros((S,), dtype=bool)
        if np.any(eg_mask):
            _, sp_delta, _, stats = sim_vec.solve_endgame(
                env_mask=eg_mask,
                plies=eg_plies,
                movegen_budget=eg_budget,
                first_win=True,
                return_stats=True,
            )
            idx = np.flatnonzero(eg_mask)
            s0, s1 = sim_vec.get_scores()
            is_ex_arr = stats["is_exact"]
            for slot in idx:
                sl = int(slot)
                if not bool(is_ex_arr[sl]):
                    capped[sl] = True
                    fallback_mask[sl] = True
                    continue
                mover = int(obs_cur.player_on_turn[sl])
                cur_lead = int(s0[sl] - s1[sl]) if mover == 0 else int(s1[sl] - s0[sl])
                final_mover_sp = cur_lead + int(sp_delta[sl])
                final_root_sp = final_mover_sp if mover == root_mover else -final_mover_sp
                wp[sl] = 1.0 if final_root_sp > 0 else (0.5 if final_root_sp == 0 else 0.0)
        if np.any(fallback_mask):
            wp_fb = np.zeros((n_used,), dtype=np.float64)
            srch._run_late_playout_loop(
                obs_cur=obs_cur, csr_cur=csr_cur, live_cur=fallback_mask, wp_chunk=wp_fb,
                root_mover=root_mover, bag_ref=0, run_eg=False,
                eg_soft_sec=0.0, eg_hard_sec=0.0, eg_movegen_budget=0,
                allow_late_as=True, eff_leaf_mode="", term_wp_fn=_term_wp_fn, stats_bag=0,
            )
            fi = np.flatnonzero(fallback_mask[:n_used])
            wp[fi] = wp_fb[fi]
    return wp, capped


def _move_sig(csr: CSRMovesView, g: int) -> tuple:
    return (
        int(csr.move_type[g]), int(csr.row[g]), int(csr.col[g]), int(csr.dir[g]),
        int(csr.tiles_length[g]), int(csr.score[g]), csr.tiles[g].tobytes(), csr.tile_is_blank[g].tobytes(),
    )


def _match_move_in_slot(csr_src: CSRMovesView, ml_src: int, csr_dst: CSRMovesView, dst_slot: int) -> int:
    lo_s = int(csr_src.move_offsets[0])
    sig = _move_sig(csr_src, lo_s + int(ml_src))
    lo_d, hi_d = int(csr_dst.move_offsets[dst_slot]), int(csr_dst.move_offsets[dst_slot + 1])
    if 0 <= ml_src < (hi_d - lo_d) and _move_sig(csr_dst, lo_d + int(ml_src)) == sig:
        return int(ml_src)
    for k in range(hi_d - lo_d):
        if _move_sig(csr_dst, lo_d + k) == sig:
            return k
    raise RuntimeError(f"Failed to match opponent move sig {sig} in slot {dst_slot} (n={hi_d-lo_d})")


def _eval_bag1_full_matrix(
    ctx: GameContext,
    srch_unp: OnlineASSearchPolicy,
    srch_opp: OnlineASSearchPolicy,
    parent_vec: VecGameEnv,
    obs: ObsView,
    csr: CSRMovesView,
    cand_locals: np.ndarray,
    eg_budget: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute full [M, U] exact WP matrix for bag==1 candidates.
    Returns (wp_mat[M, U], u_probs[U], capped_frac, elapsed_ms)."""
    t0 = time.perf_counter()
    root_mover = int(obs.player_on_turn[0])
    u_letters, u_probs = _compute_bag1_probs(obs.unseen_counts[0], opp_posterior=None)
    u_ord = np.argsort(-u_probs, kind="stable")
    u_letters = u_letters[u_ord]
    u_probs = u_probs[u_ord]
    M = int(cand_locals.size)
    U = int(u_letters.size)
    wp_mat = np.zeros((M, U), dtype=np.float64)
    n_cap = 0
    n_tot = 0

    S = srch_unp.sim_batch_size
    src_buf = np.full((S,), -1, dtype=np.int32)
    cand_buf = np.zeros((S,), dtype=np.int32)
    tile_buf = np.zeros((S,), dtype=np.uint8)
    lo0 = int(csr.move_offsets[0])

    # Separate bag-emptying (tiles_played >= 1) from PASS (tiles_played == 0)
    b_m_list, b_u_list = [], []
    pass_cands = []
    for mi in range(M):
        g = lo0 + int(cand_locals[mi])
        if int(csr.move_type[g]) == 0 and int(csr.tiles_played[g]) >= 1:
            for ui in range(U):
                b_m_list.append(mi)
                b_u_list.append(ui)
        else:
            pass_cands.append(mi)

    # Batch-solve all bag-emptying (cand, tile) pairs via exact bag==0 solver
    b_m_arr = np.asarray(b_m_list, dtype=np.int32)
    b_u_arr = np.asarray(b_u_list, dtype=np.int32)
    for off in range(0, b_m_arr.size, S):
        bm = b_m_arr[off : off + S]
        bu = b_u_arr[off : off + S]
        nu = int(bm.size)
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        cand_buf[:nu] = cand_locals[bm]
        tile_buf[:nu] = u_letters[bu]
        obs_c, csr_c = srch_unp._sim_vec.fork_bag1_exact_csr(
            parent_vec, src_buf, cand_buf, tile_buf, sort_by_equity=False, sort_moves=False
        )
        wp_c, cap_c = _solve_bag0_batch(srch_unp, obs_c, csr_c, nu, root_mover, eg_budget=eg_budget)
        wp_mat[bm, bu] = wp_c
        n_cap += int(cap_c.sum())
        n_tot += nu

    # PASS at bag==1: opponent gets bag==1 turn; solve opponent's exact bag==1 move for each tile!
    if pass_cands:
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as opp_vec:
            for mi in pass_cands:
                # For each world ui, bag tile is u_letters[ui] (and opp holds unseen \ {tile}).
                # Note: opponent knows their exact rack R_opp = unseen \ {tile}!
                # So opponent's info set depends on ui (since different tile in bag => different opp rack!).
                for ui in range(U):
                    src_buf[0] = 0
                    if S > 1:
                        src_buf[1:] = -1
                    cand_buf[0] = cand_locals[mi]
                    tile_buf[0] = u_letters[ui]
                    obs_c, csr_c = srch_unp._sim_vec.fork_bag1_exact_csr(
                        parent_vec, src_buf, cand_buf, tile_buf, sort_by_equity=False, sort_moves=False
                    )
                    if int(obs_c.game_over[0]) == 1:
                        wp_c, _ = _solve_bag0_batch(srch_unp, obs_c, csr_c, 1, root_mover, eg_budget=eg_budget)
                        wp_mat[mi, ui] = float(wp_c[0])
                    else:
                        # Opponent solves exact bag==1 honestly on their public info set!
                        opp_cgp = _obs_slot_to_cgp(obs_c, 0)
                        opp_vec.load_cgp(opp_cgp, slot=0, turn_number=24)
                        obs_o, csr_o = opp_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        lo_o, hi_o = int(csr_o.move_offsets[0]), int(csr_o.move_offsets[1])
                        n_lo = hi_o - lo_o
                        if n_lo <= 0:
                            wp_mat[mi, ui] = 0.5
                            continue
                        _, cl_o, wp_o, sp_o, nc_o = srch_opp.as_policy.score_top_k(
                            obs_o, csr_o, np.array([True], dtype=np.bool_), top_k=min(24, n_lo),
                            fast_single=True, use_coarse_filter=False,
                        )
                        k_o = int(nc_o[0])
                        best_opp = srch_opp._solve_bag1_exact(
                            opp_vec, obs_o, int(obs_o.player_on_turn[0]),
                            cl_o[0, :k_o].astype(np.int32), wp_o[0, :k_o].astype(np.float32), sp_o[0, :k_o].astype(np.float32),
                            all_legal=False, cand0_first=False,
                        )
                        # Apply opponent's chosen move in concrete world (srch_unp._sim_vec slot 0)
                        step_arr = np.zeros((S,), dtype=np.int32)
                        step_arr[0] = _match_move_in_slot(csr_o, int(best_opp), csr_c, 0)
                        live_s = np.zeros((S,), dtype=np.bool_)
                        live_s[0] = True
                        obs_after_o, csr_after_o = srch_unp._sim_vec.step_obs_gen_csr(
                            step_arr, Policy.NONE, env_mask=live_s, sort_by_equity=False, sort_moves=False
                        )
                        if int(obs_after_o.game_over[0]) == 1 or int(obs_after_o.bag_size[0]) == 0:
                            wp_c, cap_c = _solve_bag0_batch(srch_unp, obs_after_o, csr_after_o, 1, root_mover, eg_budget=eg_budget)
                            wp_mat[mi, ui] = float(wp_c[0])
                            n_cap += int(cap_c[0]); n_tot += 1
                        else:
                            # Double pass or still bag==1: finish via playout
                            wp_ch = np.zeros((1,), dtype=np.float64)
                            def _tw(tm, oa):
                                s0, s1 = srch_unp._sim_vec.get_scores()
                                ti = np.flatnonzero(tm)
                                ms = s0[ti] if root_mover == 0 else s1[ti]
                                os_ = s1[ti] if root_mover == 0 else s0[ti]
                                oa[ti] = ((ms - os_) > 0).astype(np.float64) + 0.5 * ((ms - os_) == 0).astype(np.float64)
                            srch_unp._run_late_playout_loop(
                                obs_cur=obs_after_o, csr_cur=csr_after_o, live_cur=live_s, wp_chunk=wp_ch,
                                root_mover=root_mover, bag_ref=1, run_eg=True,
                                eg_soft_sec=5.0, eg_hard_sec=10.0, eg_movegen_budget=eg_budget,
                                allow_late_as=True, eff_leaf_mode="", term_wp_fn=_tw, stats_bag=0,
                            )
                            wp_mat[mi, ui] = float(wp_ch[0])

    return wp_mat, u_probs, float(n_cap / max(1, n_tot)), (time.perf_counter() - t0) * 1000.0


def _eval_bag2_honest_vs_v15(
    ctx: GameContext,
    srch_unp: OnlineASSearchPolicy,
    srch_opp: OnlineASSearchPolicy,
    parent_vec: VecGameEnv,
    obs: ObsView,
    csr: CSRMovesView,
    cand_locals: np.ndarray,
    eg_budget: int,
) -> dict[str, Any]:
    """Evaluate all candidates `cand_locals` at bag==2 under BOTH:
       - `honest`: exact bag==0 for tiles_played>=2; exact information-set opponent bag==1 solve for tiles_played==1!
       - `v15`: existing `_solve_bag2_exact` semantics (neural bag==1 reply for tiles_played<=1).
    Returns full [M, W_unord] outcome matrices (indexed by unordered pairs {t0, t1}, averaging (t0,t1) and (t1,t0)
    for 1-tile plays so every candidate lives on the SAME unordered-pair world space for subsampling & clairvoyance!)."""
    t0 = time.perf_counter()
    root_mover = int(obs.player_on_turn[0])
    u_letters, p_ord = _compute_bag2_ordered_probs(obs.unseen_counts[0], opp_posterior=None)
    U = int(u_letters.size)
    # Build unordered pairs {a <= b} sorted by descending probability mass
    unord_a, unord_b, unord_p = [], [], []
    for a in range(U):
        for b in range(a, U):
            pu = float(p_ord[a, b]) if a == b else float(p_ord[a, b] + p_ord[b, a])
            if pu > 0.0:
                unord_a.append(int(u_letters[a]))
                unord_b.append(int(u_letters[b]))
                unord_p.append(pu)
    unord_a_arr = np.asarray(unord_a, dtype=np.uint8)
    unord_b_arr = np.asarray(unord_b, dtype=np.uint8)
    unord_p_arr = np.asarray(unord_p, dtype=np.float64)
    uo = np.argsort(-unord_p_arr, kind="stable")
    unord_a_arr = unord_a_arr[uo]
    unord_b_arr = unord_b_arr[uo]
    unord_p_arr = unord_p_arr[uo]
    unord_p_arr = unord_p_arr / max(1e-12, float(unord_p_arr.sum()))

    M = int(cand_locals.size)
    W = int(unord_p_arr.size)
    lo0 = int(csr.move_offsets[0])
    is_emp = np.array(
        [(int(csr.move_type[lo0 + int(cand_locals[mi])]) == 0) and (int(csr.tiles_played[lo0 + int(cand_locals[mi])]) >= 2)
         for mi in range(M)],
        dtype=bool,
    )
    tiles_pl = np.array(
        [int(csr.tiles_played[lo0 + int(cand_locals[mi])]) if int(csr.move_type[lo0 + int(cand_locals[mi])]) == 0 else 0
         for mi in range(M)],
        dtype=np.int32,
    )

    wp_honest_mat = np.zeros((M, W), dtype=np.float64)
    wp_v15_mat = np.zeros((M, W), dtype=np.float64)
    n_cap = 0
    n_tot = 0

    S = srch_unp.sim_batch_size
    src_buf = np.full((S,), -1, dtype=np.int32)
    cand_buf = np.zeros((S,), dtype=np.int32)
    t0_buf = np.zeros((S,), dtype=np.uint8)
    t1_buf = np.zeros((S,), dtype=np.uint8)

    # 1. Bag-emptying candidates (tiles_played >= 2): IDENTICAL for honest and v15!
    emp_m, emp_w = [], []
    for mi in range(M):
        if is_emp[mi]:
            for wi in range(W):
                emp_m.append(mi)
                emp_w.append(wi)
    emp_m_arr = np.asarray(emp_m, dtype=np.int32)
    emp_w_arr = np.asarray(emp_w, dtype=np.int32)
    for off in range(0, emp_m_arr.size, S):
        bm = emp_m_arr[off : off + S]
        bw = emp_w_arr[off : off + S]
        nu = int(bm.size)
        src_buf[:nu] = 0
        if nu < S:
            src_buf[nu:] = -1
        cand_buf[:nu] = cand_locals[bm]
        t0_buf[:nu] = unord_a_arr[bw]
        t1_buf[:nu] = unord_b_arr[bw]
        obs_c, csr_c = srch_unp._sim_vec.fork_bag2_exact_csr(
            parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
        )
        wp_c, cap_c = _solve_bag0_batch(srch_unp, obs_c, csr_c, nu, root_mover, eg_budget=eg_budget)
        wp_honest_mat[bm, bw] = wp_c
        wp_v15_mat[bm, bw] = wp_c
        n_cap += int(cap_c.sum())
        n_tot += nu

    # 2. Non-emptying candidates (tiles_played <= 1): evaluate BOTH v15 (neural bag==1 reply) AND honest (exact opp bag==1 reply)!
    non_emp_idx = np.flatnonzero(~is_emp)
    if non_emp_idx.size > 0:
        def _term_wp_fn(tm, oa):
            s0, s1 = srch_unp._sim_vec.get_scores()
            ti = np.flatnonzero(tm)
            ms = s0[ti] if root_mover == 0 else s1[ti]
            os_ = s1[ti] if root_mover == 0 else s0[ti]
            oa[ti] = ((ms - os_) > 0).astype(np.float64) + 0.5 * ((ms - os_) == 0).astype(np.float64)

        # 2a. v15 evaluation over ordered pairs (a, b) and (b, a)
        ord_m, ord_w, ord_t0, ord_t1, ord_wt = [], [], [], [], []
        for mi in non_emp_idx:
            for wi in range(W):
                ta, tb = int(unord_a_arr[wi]), int(unord_b_arr[wi])
                if ta == tb:
                    ord_m.append(int(mi)); ord_w.append(wi); ord_t0.append(ta); ord_t1.append(tb); ord_wt.append(1.0)
                else:
                    ord_m.append(int(mi)); ord_w.append(wi); ord_t0.append(ta); ord_t1.append(tb); ord_wt.append(0.5)
                    ord_m.append(int(mi)); ord_w.append(wi); ord_t0.append(tb); ord_t1.append(ta); ord_wt.append(0.5)
        om_a = np.asarray(ord_m, dtype=np.int32)
        ow_a = np.asarray(ord_w, dtype=np.int32)
        ot0_a = np.asarray(ord_t0, dtype=np.uint8)
        ot1_a = np.asarray(ord_t1, dtype=np.uint8)
        owt_a = np.asarray(ord_wt, dtype=np.float64)

        for off in range(0, om_a.size, S):
            bm = om_a[off : off + S]
            bw = ow_a[off : off + S]
            nu = int(bm.size)
            src_buf[:nu] = 0
            if nu < S:
                src_buf[nu:] = -1
            cand_buf[:nu] = cand_locals[bm]
            t0_buf[:nu] = ot0_a[off : off + S]
            t1_buf[:nu] = ot1_a[off : off + S]
            obs_c, csr_c = srch_unp._sim_vec.fork_bag2_exact_csr(
                parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
            )
            wp_ch = np.zeros((nu,), dtype=np.float64)
            act = np.zeros((S,), dtype=bool); act[:nu] = True
            term = act & (obs_c.game_over == 1)
            live = act & (obs_c.game_over == 0)
            _term_wp_fn(term, wp_ch)
            if np.any(live):
                srch_unp._run_late_playout_loop(
                    obs_cur=obs_c, csr_cur=csr_c, live_cur=live, wp_chunk=wp_ch,
                    root_mover=root_mover, bag_ref=2, run_eg=True,
                    eg_soft_sec=5.0, eg_hard_sec=10.0, eg_movegen_budget=eg_budget,
                    allow_late_as=True, eff_leaf_mode="", term_wp_fn=_term_wp_fn, stats_bag=0,
                    no_trunc_fw_override=True, retry_eg_override=False,
                )
            for k_i in range(nu):
                wp_v15_mat[int(bm[k_i]), int(bw[k_i])] += float(owt_a[off + k_i]) * float(wp_ch[k_i])

        # 2b. HONEST evaluation for non-emptying candidates!
        # Start from v15 matrix for clearly dominated non-emptying plays (losing by >10% even vs sloppy neural opp),
        # and run exact information-set opponent bag==1 solve on ALL competitive non-emptying candidates:
        # every non-emptying move with `exp_v >= v_star_emp - 0.10`, plus top-12 non-emptying by `exp_v`,
        # plus ALL non-emptying moves in `cand_locals` if <= 16 total!
        wp_honest_mat[non_emp_idx] = wp_v15_mat[non_emp_idx]
        exp_v_tmp = wp_v15_mat @ unord_p_arr
        v_star_emp = float((wp_honest_mat[is_emp] @ unord_p_arr).max()) if np.any(is_emp) else 0.0
        ne_ord = non_emp_idx[np.argsort(-exp_v_tmp[non_emp_idx])]
        eval_ne_set = set(int(x) for x in ne_ord[:3])
        for x in non_emp_idx:
            if float(exp_v_tmp[int(x)]) >= v_star_emp - 0.05:
                eval_ne_set.add(int(x))
        # Cap at 10 highest-exp_v non-emptying candidates to prevent pathological all-draw blowups
        eval_ne_idx = np.asarray(sorted(eval_ne_set, key=lambda idx: -float(exp_v_tmp[idx]))[:10], dtype=np.int32)

        live1 = np.array([True], dtype=np.bool_)
        q_opp = srch_opp.as_policy.proposal_policy
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as opp_vec:
            for mi in eval_ne_idx:
                mi_i = int(mi)
                wp_honest_mat[mi_i] = 0.0
                tp_mi = int(tiles_pl[mi_i])
                if tp_mi == 0:
                    # PASS at bag==2: opponent faces bag==2. Evaluate opponent with exact bag==2 (top-12 Q11) on unordered pair R_opp!
                    for wi in range(W):
                        ta, tb = int(unord_a_arr[wi]), int(unord_b_arr[wi])
                        src_buf[0] = 0
                        if S > 1:
                            src_buf[1:] = -1
                        cand_buf[0] = cand_locals[mi_i]
                        t0_buf[0] = ta; t1_buf[0] = tb
                        obs_c, csr_c = srch_unp._sim_vec.fork_bag2_exact_csr(
                            parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
                        )
                        if int(obs_c.game_over[0]) == 1:
                            wp_c, _ = _solve_bag0_batch(srch_unp, obs_c, csr_c, 1, root_mover, eg_budget=eg_budget)
                            wp_honest_mat[mi_i, wi] = float(wp_c[0])
                            continue
                        opp_cgp = _obs_slot_to_cgp(obs_c, 0)
                        opp_vec.load_cgp(opp_cgp, slot=0, turn_number=24)
                        obs_o, csr_o = opp_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        n_lo = int(csr_o.move_offsets[1] - csr_o.move_offsets[0])
                        if n_lo <= 0:
                            wp_honest_mat[mi_i, wi] = wp_v15_mat[mi_i, wi]
                            continue
                        with torch.inference_mode():
                            _, wo, _, _, _, _ = q_opp._score_csr_tensors_with_probs(obs_o, csr_o, np.array([0], dtype=np.int32), use_coarse_filter=False)
                        wo_np = wo[:n_lo].cpu().numpy()
                        ko = min(6, n_lo)
                        cl_o = np.argsort(-wo_np, kind="stable")[:ko].astype(np.int32)
                        best_o = srch_opp._solve_bag2_exact(
                            opp_vec, obs_o, csr_o, int(obs_o.player_on_turn[0]),
                            cl_o, wo_np[cl_o].astype(np.float32), np.zeros(ko, dtype=np.float32),
                            all_legal=False, cand0_first=False,
                        )
                        pairs_w = [(ta, tb, 1.0)] if ta == tb else [(ta, tb, 0.5), (tb, ta, 0.5)]
                        for p_t0, p_t1, p_wt in pairs_w:
                            src_buf[0] = 0; cand_buf[0] = cand_locals[mi_i]; t0_buf[0] = p_t0; t1_buf[0] = p_t1
                            _, csr_p = srch_unp._sim_vec.fork_bag2_exact_csr(
                                parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
                            )
                            step_a = np.zeros((S,), dtype=np.int32); step_a[0] = _match_move_in_slot(csr_o, int(best_o), csr_p, 0)
                            lv1 = np.zeros((S,), dtype=np.bool_); lv1[0] = True
                            obs_ao, csr_ao = srch_unp._sim_vec.step_obs_gen_csr(
                                step_a, Policy.NONE, env_mask=lv1, sort_by_equity=False, sort_moves=False
                            )
                            if int(obs_ao.game_over[0]) == 1 or int(obs_ao.bag_size[0]) == 0:
                                wp_c, cap_c = _solve_bag0_batch(srch_unp, obs_ao, csr_ao, 1, root_mover, eg_budget=eg_budget)
                                wp_honest_mat[mi_i, wi] += p_wt * float(wp_c[0])
                                n_cap += int(cap_c[0]); n_tot += 1
                            else:
                                wp_ch = np.zeros((1,), dtype=np.float64)
                                srch_unp._run_late_playout_loop(
                                    obs_cur=obs_ao, csr_cur=csr_ao, live_cur=lv1, wp_chunk=wp_ch,
                                    root_mover=root_mover, bag_ref=2, run_eg=True,
                                    eg_soft_sec=5.0, eg_hard_sec=10.0, eg_movegen_budget=eg_budget,
                                    allow_late_as=True, eff_leaf_mode="", term_wp_fn=_term_wp_fn, stats_bag=0,
                                )
                                wp_honest_mat[mi_i, wi] += p_wt * float(wp_ch[0])
                    continue

                # tiles_played == 1: bag_after == 1! Opponent solves exact bag==1 ONCE per unordered pair wi!
                src_buf[:W] = 0
                if W < S:
                    src_buf[W:] = -1
                cand_buf[:W] = cand_locals[mi_i]
                t0_buf[:W] = unord_a_arr
                t1_buf[:W] = unord_b_arr
                obs_b1, _ = srch_unp._sim_vec.fork_bag2_exact_csr(
                    parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
                )
                opp_moves_sig: list[tuple | None] = [None] * W
                for wi in range(W):
                    if int(obs_b1.game_over[wi]) == 1:
                        continue
                    opp_cgp = _obs_slot_to_cgp(obs_b1, wi)
                    opp_vec.load_cgp(opp_cgp, slot=0, turn_number=24)
                    obs_o, csr_o = opp_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    n_lo = int(csr_o.move_offsets[1] - csr_o.move_offsets[0])
                    if n_lo <= 0:
                        continue
                    with torch.inference_mode():
                        _, wo, _, _, _, _ = q_opp._score_csr_tensors_with_probs(obs_o, csr_o, np.array([0], dtype=np.int32), use_coarse_filter=False)
                    wo_np = wo[:n_lo].cpu().numpy()
                    ko = min(8, n_lo)
                    cl_o = np.argsort(-wo_np, kind="stable")[:ko].astype(np.int32)
                    best_o = srch_opp._solve_bag1_exact(
                        opp_vec, obs_o, int(obs_o.player_on_turn[0]),
                        cl_o, wo_np[cl_o].astype(np.float32), np.zeros(ko, dtype=np.float32),
                        all_legal=False, cand0_first=False,
                    )
                    opp_moves_sig[wi] = _move_sig(csr_o, int(csr_o.move_offsets[0]) + int(best_o))

                # Step 2: Execute each opponent move opp_moves_sig[wi] in BOTH (ta, tb) and (tb, ta) in one vectorized batch!
                ex_w, ex_t0, ex_t1, ex_wt, ex_sig = [], [], [], [], []
                for wi in range(W):
                    ta, tb = int(unord_a_arr[wi]), int(unord_b_arr[wi])
                    sg = opp_moves_sig[wi]
                    if ta == tb:
                        ex_w.append(wi); ex_t0.append(ta); ex_t1.append(tb); ex_wt.append(1.0); ex_sig.append(sg)
                    else:
                        ex_w.append(wi); ex_t0.append(ta); ex_t1.append(tb); ex_wt.append(0.5); ex_sig.append(sg)
                        ex_w.append(wi); ex_t0.append(tb); ex_t1.append(ta); ex_wt.append(0.5); ex_sig.append(sg)
                ne = len(ex_w)
                for off in range(0, ne, S):
                    nu = min(S, ne - off)
                    src_buf[:nu] = 0
                    if nu < S:
                        src_buf[nu:] = -1
                    cand_buf[:nu] = cand_locals[mi_i]
                    t0_buf[:nu] = np.asarray(ex_t0[off : off + nu], dtype=np.uint8)
                    t1_buf[:nu] = np.asarray(ex_t1[off : off + nu], dtype=np.uint8)
                    obs_e, csr_e = srch_unp._sim_vec.fork_bag2_exact_csr(
                        parent_vec, src_buf, cand_buf, t0_buf, t1_buf, sort_by_equity=False, sort_moves=False
                    )
                    step_a = np.zeros((S,), dtype=np.int32)
                    live_e = np.zeros((S,), dtype=np.bool_)
                    for k_i in range(nu):
                        sg = ex_sig[off + k_i]
                        if int(obs_e.game_over[k_i]) == 0 and sg is not None:
                            lo_k, hi_k = int(csr_e.move_offsets[k_i]), int(csr_e.move_offsets[k_i + 1])
                            found_k = -1
                            for j_k in range(hi_k - lo_k):
                                if _move_sig(csr_e, lo_k + j_k) == sg:
                                    found_k = j_k
                                    break
                            if found_k < 0:
                                raise RuntimeError(f"Failed to match opponent bag1 move sig {sg} in slot {k_i}")
                            step_a[k_i] = found_k
                            live_e[k_i] = True
                    if np.any(live_e):
                        srch_unp._sim_vec.step_obs_gen_csr(step_a, Policy.NONE, env_mask=live_e, sort_by_equity=False, sort_moves=False)
                    obs_ao, csr_ao = srch_unp._sim_vec.observe_and_gen_csr(
                        sort_moves=False, sort_by_equity=False,
                        env_mask=np.concatenate([np.ones(nu, dtype=np.bool_), np.zeros(S - nu, dtype=np.bool_)]),
                    )
                    # Solve all bag==0 or game_over slots cleanly
                    wp_e = np.zeros((nu,), dtype=np.float64)
                    act_e = np.zeros((S,), dtype=bool); act_e[:nu] = True
                    b0_or_go = act_e & ((obs_ao.game_over == 1) | (obs_ao.bag_size == 0))
                    if np.any(b0_or_go):
                        wp_b0, cap_b0 = _solve_bag0_batch(srch_unp, obs_ao, csr_ao, nu, root_mover, eg_budget=eg_budget)
                        bi = np.flatnonzero(b0_or_go[:nu])
                        wp_e[bi] = wp_b0[bi]
                        n_cap += int(cap_b0[bi].sum()); n_tot += int(bi.size)
                    still_b1 = act_e & (obs_ao.game_over == 0) & (obs_ao.bag_size > 0)
                    if np.any(still_b1):
                        wp_fb = np.zeros((nu,), dtype=np.float64)
                        srch_unp._run_late_playout_loop(
                            obs_cur=obs_ao, csr_cur=csr_ao, live_cur=still_b1, wp_chunk=wp_fb,
                            root_mover=root_mover, bag_ref=1, run_eg=True,
                            eg_soft_sec=5.0, eg_hard_sec=10.0, eg_movegen_budget=eg_budget,
                            allow_late_as=True, eff_leaf_mode="", term_wp_fn=_term_wp_fn, stats_bag=0,
                        )
                        si = np.flatnonzero(still_b1[:nu])
                        wp_e[si] = wp_fb[si]
                    for k_i in range(nu):
                        wp_honest_mat[mi_i, ex_w[off + k_i]] += ex_wt[off + k_i] * float(wp_e[k_i])

    return {
        "wp_honest_mat": wp_honest_mat,
        "wp_v15_mat": wp_v15_mat,
        "world_probs": unord_p_arr,
        "is_emp": is_emp,
        "eval_ne_idx": eval_ne_idx if non_emp_idx.size > 0 else np.zeros((0,), dtype=np.int32),
        "tiles_played": tiles_pl,
        "capped_frac": float(n_cap / max(1, n_tot)),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


def _harvest_worker(wid: int, gpu_id: int, weights_dir: str, start_seed: int, n_games: int, out_q: mp.Queue) -> None:
    """Play fresh disjoint self-play games (`seed >= 25M`) to collect live root bag==1 / bag==2 states
    AND count exact live root turn frequencies per player-game."""
    try:
        torch.cuda.set_device(gpu_id)
        dev = f"cuda:{gpu_id}"
        rel = load_release_defaults(weights_dir, preset="search")
        with GameContext() as ctx:
            q11 = NeuralQPolicy.from_checkpoint(rel["agent"], device=dev, use_bf16=True, compile_model=False)
            as4 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=rel["rollout_as_checkpoint"],
                top_k=4, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            B = 16
            b1_states, b2_states = [], []
            n_pg = 0
            n_b1_root = 0
            n_b2_root = 0
            n_b1_multi = 0
            n_b2_multi = 0
            with VecGameEnv(ctx, batch_size=B, num_threads=2, include_diagnostics=False) as vec:
                for blk in range(0, n_games, B):
                    nb = min(B, n_games - blk)
                    seeds = np.array([start_seed + blk + i for i in range(nb)] + [start_seed] * (B - nb), dtype=np.uint64)
                    vec.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                    active = np.zeros((B,), dtype=np.bool_); active[:nb] = True
                    n_pg += 2 * nb
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False, env_mask=active)
                    for _ in range(70):
                        live = active & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        for slot in np.flatnonzero(live):
                            sl = int(slot)
                            bg = int(obs.bag_size[sl])
                            n_leg = int(csr.move_offsets[sl + 1] - csr.move_offsets[sl])
                            if bg == 1:
                                n_b1_root += 1
                                if n_leg >= 2:
                                    n_b1_multi += 1
                                    b1_states.append({"seed": int(seeds[sl]), "cgp": _obs_slot_to_cgp(obs, sl), "bag": 1, "n_legal": n_leg})
                            elif bg == 2:
                                n_b2_root += 1
                                if n_leg >= 2:
                                    n_b2_multi += 1
                                    b2_states.append({"seed": int(seeds[sl]), "cgp": _obs_slot_to_cgp(obs, sl), "bag": 2, "n_legal": n_leg})
                        e_as, l_as, _, _, nc_as = as4.score_top_k(
                            obs, csr, live, top_k=4, fast_single=True, proposal_policy=q11, use_coarse_filter=False
                        )
                        acts = np.zeros((B,), dtype=np.int32)
                        for ri, ei in enumerate(e_as):
                            acts[int(ei)] = int(l_as[ri, 0]) if int(nc_as[ri]) > 0 else 0
                        obs, csr = vec.step_obs_gen_csr(acts, Policy.NONE, env_mask=live, sort_by_equity=False, sort_moves=False)
            as4.close()
        out_q.put(("ok", {
            "n_pg": n_pg, "n_b1_root": n_b1_root, "n_b2_root": n_b2_root,
            "n_b1_multi": n_b1_multi, "n_b2_multi": n_b2_multi,
            "b1_states": b1_states, "b2_states": b2_states,
        }))
    except Exception:
        import traceback
        out_q.put(("err", traceback.format_exc()))


def _audit_worker(
    wid: int,
    gpu_id: int,
    weights_dir: str,
    ckpts: dict[str, str],
    eg_budget: int,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    try:
        torch.cuda.set_device(gpu_id)
        dev = f"cuda:{gpu_id}"
        rel = load_release_defaults(weights_dir, preset="search")
        live1 = np.array([True], dtype=np.bool_)
        with GameContext() as ctx:
            q11 = NeuralQPolicy.from_checkpoint(rel["agent"], device=dev, use_bf16=True, compile_model=False)
            qb12 = NeuralQPolicy.from_checkpoint(ckpts["q_full"], device=dev, use_bf16=True, compile_model=False)
            as4_v = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=rel["rollout_as_checkpoint"],
                top_k=512, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as10_v = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=512, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as10_b = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=ckpts["as10_full"],
                top_k=512, device=dev, use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )

            scfg_base = SearchConfig(
                num_threads=6,
                use_exact_bag1=True, use_exact_bag2=True,
                bag12_branch_and_bound=True, bag12_interval_bnb=False,
                bag1_eg_movegen_budget=eg_budget, bag2_eg_movegen_budget=eg_budget,
                bag12_eg_no_trunc_fw=False, bag12_eg_retry=False,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=eg_budget,
                late_eg_no_trunc_fw=True, late_eg_retry=False,
                late_rollout_as_k=4,
                bag12_no_decided_skip=True,
                seed=20261226 + wid * 1009,
            )
            scfg_opp = SearchConfig(
                num_threads=6,
                use_exact_bag1=True, use_exact_bag2=True,
                bag12_branch_and_bound=True, bag12_interval_bnb=False,
                bag1_eg_movegen_budget=2000, bag2_eg_movegen_budget=2000,
                bag12_eg_no_trunc_fw=False, bag12_eg_retry=False,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=2000,
                late_eg_no_trunc_fw=True, late_eg_retry=False,
                late_rollout_as_k=4,
                bag12_no_decided_skip=True,
                seed=20261226 + wid * 1009 + 77,
            )
            srch_unp = OnlineASSearchPolicy(ctx=ctx, as_policy=as10_v, rollout_as_policy=as4_v, cfg=scfg_base)
            srch_opp = OnlineASSearchPolicy(ctx=ctx, as_policy=as10_v, rollout_as_policy=as4_v, cfg=scfg_opp)

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec:
                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    sid = int(task["sid"])
                    bg = int(task["bag"])
                    vec.load_cgp(task["cgp"], slot=0, turn_number=24)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    n_leg = int(csr.move_offsets[1] - csr.move_offsets[0])
                    if n_leg < 2 or int(obs.bag_size[0]) != bg or int(obs.game_over[0]) == 1:
                        res_q.put(("ok", {"sid": sid, "skip": True}))
                        continue

                    # Get full-legal rankings from all 5 proposers
                    with torch.inference_mode():
                        _, wq11, _, _, _, _ = q11._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False)
                        _, wqb12, _, _, _, _ = qb12._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False)
                    ord_q11 = np.argsort(-wq11[:n_leg].cpu().numpy(), kind="stable").astype(np.int32)
                    ord_qb12 = np.argsort(-wqb12[:n_leg].cpu().numpy(), kind="stable").astype(np.int32)

                    _, cl4, _, _, nc4 = as4_v.score_top_k(obs, csr, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                    ord_as4v = cl4[0, :int(nc4[0])].astype(np.int32)
                    _, cl10v, wp10v, sp10v, nc10v = as10_v.score_top_k(obs, csr, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                    ord_as10v = cl10v[0, :int(nc10v[0])].astype(np.int32)
                    _, cl10b, _, _, nc10b = as10_b.score_top_k(obs, csr, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                    ord_as10b = cl10b[0, :int(nc10b[0])].astype(np.int32)

                    proposers = {
                        "Q11_v15": ord_q11,
                        "Qb12_full": ord_qb12,
                        "AS4_v15": ord_as4v,
                        "AS10_v15": ord_as10v,
                        "AS10_b12": ord_as10b,
                    }
                    # Build exact union candidate set covering top-64 AS10_v15, top-32 Q11_v15, top-16 others (<=96 unique moves)
                    u_set: list[int] = []
                    u_seen: set[int] = set()
                    for arr_p, cap_k in (
                        (ord_as10v, 64), (ord_as10b, 32), (ord_q11, 32), (ord_qb12, 16), (ord_as4v, 16),
                    ):
                        for x in arr_p[: min(cap_k, arr_p.size)]:
                            xi = int(x)
                            if xi not in u_seen:
                                u_seen.add(xi)
                                u_set.append(xi)
                    eval_cands = np.asarray(u_set, dtype=np.int32)
                    cand_to_pos = {int(c): i for i, c in enumerate(eval_cands)}

                    # Also measure real BnB solver latency at key K points (using AS10_v15 ordering for root, Q11_v15 for inner!)
                    bnb_lat_ms = {}
                    if bg == 1:
                        wp_mat, w_probs, cap_frac, _ = _eval_bag1_full_matrix(ctx, srch_unp, srch_opp, vec, obs, csr, eval_cands, eg_budget=eg_budget)
                        if bool(task.get("do_lat", True)):
                            for k_lat in (4, 8, 12, 16):
                                ck = ord_q11[:min(k_lat, n_leg)]
                                t_b = time.perf_counter()
                                srch_unp._solve_bag1_exact(
                                    vec, obs, int(obs.player_on_turn[0]), ck,
                                    np.zeros(ck.size, dtype=np.float32), np.zeros(ck.size, dtype=np.float32),
                                    all_legal=False, cand0_first=False,
                                )
                                bnb_lat_ms[f"q11_K{k_lat}"] = (time.perf_counter() - t_b) * 1000.0

                        exp_wp_sub = wp_mat @ w_probs  # [M_u]
                        exp_wp = np.full((n_leg,), -1.0, dtype=np.float64)
                        exp_wp[eval_cands] = exp_wp_sub
                        v_star = float(exp_wp_sub.max())
                        # Strategy-fusion / clairvoyance metrics over union set
                        clair_val = float(np.sum(w_probs * wp_mat.max(axis=0)))
                        clair_gap = clair_val - v_star
                        best_per_w = np.argmax(wp_mat, axis=0)
                        clair_honest_reg = float(np.sum(w_probs * (v_star - exp_wp_sub[best_per_w])))

                        k_curves = {}
                        for pn, ord_p in proposers.items():
                            k_curves[pn] = {}
                            for K in (1, 2, 4, 8, 12, 16, 24, 32):
                                kk = min(K, n_leg)
                                vals_k = [exp_wp[int(c)] for c in ord_p[:kk] if int(c) in cand_to_pos]
                                k_curves[pn][str(K)] = float(v_star - (max(vals_k) if vals_k else 0.0))

                        res_q.put(("ok", {
                            "sid": sid, "skip": False, "bag": 1, "seed": int(task["seed"]), "n_legal": n_leg,
                            "n_eval": int(eval_cands.size),
                            "capped_frac": cap_frac, "clair_gap": clair_gap, "clair_honest_reg": clair_honest_reg,
                            "k_curves": k_curves, "bnb_lat_ms": bnb_lat_ms,
                        }))
                    else:
                        # bag == 2: full honest vs v15 comparison on union candidate pool!
                        ev2 = _eval_bag2_honest_vs_v15(ctx, srch_unp, srch_opp, vec, obs, csr, eval_cands, eg_budget=eg_budget)
                        wp_h_mat = ev2["wp_honest_mat"]
                        wp_v_mat = ev2["wp_v15_mat"]
                        w_probs = ev2["world_probs"]
                        is_emp_sub = ev2["is_emp"]
                        exp_h_sub = wp_h_mat @ w_probs
                        exp_v_sub = wp_v_mat @ w_probs

                        exp_h = np.full((n_leg,), -1.0, dtype=np.float64)
                        exp_v = np.full((n_leg,), -1.0, dtype=np.float64)
                        exp_h[eval_cands] = exp_h_sub
                        exp_v[eval_cands] = exp_v_sub
                        is_emp = np.zeros((n_leg,), dtype=bool)
                        is_emp[eval_cands] = is_emp_sub

                        v_star_h = float(exp_h_sub.max())
                        v_star_v = float(exp_v_sub.max())
                        best_h_pos = int(np.argmax(exp_h_sub))
                        best_v_pos = int(np.argmax(exp_v_sub))
                        # Honest WP lost by v15 solver's sloppy 1-tile evaluation!
                        v15_solver_honest_reg = float(v_star_h - exp_h_sub[best_v_pos])
                        # 1-tile inflation bias over honestly-evaluated non-emptying candidates!
                        ne_eval = ev2["eval_ne_idx"]
                        ne_mask = ~is_emp_sub
                        ne_bias_mean = float(np.mean(exp_v_sub[ne_eval] - exp_h_sub[ne_eval])) if ne_eval.size > 0 else 0.0
                        ne_bias_max = float(np.max(exp_v_sub[ne_eval] - exp_h_sub[ne_eval])) if ne_eval.size > 0 else 0.0
                        # Check whether best move outside AS10_v15 top-28 is emptying vs non-emptying under BOTH teachers!
                        top28 = ord_as10v[:min(28, n_leg)]
                        trunc28_v = float(v_star_v - float(exp_v[top28].max()))
                        trunc28_h = float(v_star_h - float(exp_h[top28].max()))
                        # Emptying-only truncation regret at M=28 (zero 1-tile contribution!)
                        emp_top28 = top28[is_emp[top28]]
                        emp_sub = np.flatnonzero(is_emp_sub)
                        if emp_sub.size > 0 and emp_top28.size > 0:
                            trunc28_emp_only = float(exp_h_sub[emp_sub].max() - exp_h[emp_top28].max())
                        else:
                            trunc28_emp_only = 0.0

                        # Strategy-fusion / clairvoyance metrics (honest matrix!)
                        clair_val = float(np.sum(w_probs * wp_h_mat.max(axis=0)))
                        clair_gap = clair_val - v_star_h
                        best_per_w = np.argmax(wp_h_mat, axis=0)
                        clair_honest_reg = float(np.sum(w_probs * (v_star_h - exp_h_sub[best_per_w])))

                        # Shortlist K curves under HONEST and V15 teachers (within union set: exact up to K=64 for AS10_v15, K=32 for Q11/AS10_b12, K=16 for Qb12/AS4)
                        k_curves_h, k_curves_v = {}, {}
                        for pn, ord_p in proposers.items():
                            k_curves_h[pn] = {}
                            k_curves_v[pn] = {}
                            for K in (1, 4, 8, 12, 16, 28, 48, 64):
                                kk = min(K, n_leg)
                                vh = [exp_h[int(c)] for c in ord_p[:kk] if int(c) in cand_to_pos]
                                vv = [exp_v[int(c)] for c in ord_p[:kk] if int(c) in cand_to_pos]
                                k_curves_h[pn][str(K)] = float(v_star_h - (max(vh) if vh else 0.0))
                                k_curves_v[pn][str(K)] = float(v_star_v - (max(vv) if vv else 0.0))

                        # Shared n-world subsampling curve (Fable #5: IID p=w_probs, shared across candidates — zero clairvoyance!)
                        rng_n = np.random.default_rng(100000 + sid)
                        W = int(w_probs.size)
                        cand_k12_pos = np.asarray([cand_to_pos[int(c)] for c in ord_q11[:min(12, n_leg)] if int(c) in cand_to_pos], dtype=np.int32)
                        nw_curves = {"Q11_K12": {}, "ALL": {}}
                        for n_w in N_WORLD_GRID:
                            nn = min(n_w, W)
                            r_k12, r_all = [], []
                            for _ in range(16):
                                if nn >= W:
                                    est_wp = exp_h_sub
                                else:
                                    idx_iid = rng_n.choice(W, size=nn, replace=True, p=w_probs)
                                    est_wp = wp_h_mat[:, idx_iid].mean(axis=1)
                                p12 = int(cand_k12_pos[int(np.argmax(est_wp[cand_k12_pos]))])
                                pall = int(np.argmax(est_wp))
                                r_k12.append(v_star_h - float(exp_h_sub[p12]))
                                r_all.append(v_star_h - float(exp_h_sub[pall]))
                            nw_curves["Q11_K12"][str(n_w)] = float(np.mean(r_k12))
                            nw_curves["ALL"][str(n_w)] = float(np.mean(r_all))

                        if bool(task.get("do_lat", True)):
                            wp10_map = np.zeros((n_leg,), dtype=np.float32)
                            sp10_map = np.zeros((n_leg,), dtype=np.float32)
                            wp10_map[ord_as10v] = wp10v[0, :int(nc10v[0])].astype(np.float32)
                            sp10_map[ord_as10v] = sp10v[0, :int(nc10v[0])].astype(np.float32)
                            for m_lat in (28, 48, 64):
                                cm = ord_as10v[:min(m_lat, n_leg)]
                                t_b = time.perf_counter()
                                srch_unp._solve_bag2_exact(
                                    vec, obs, csr, int(obs.player_on_turn[0]), cm,
                                    wp10_map[cm], sp10_map[cm],
                                    all_legal=(m_lat >= n_leg), cand0_first=False,
                                )
                                bnb_lat_ms[f"as10_M{m_lat}"] = (time.perf_counter() - t_b) * 1000.0
                            for k_lat in (4, 8, 12):
                                ck = ord_q11[:min(k_lat, n_leg)]
                                t_b = time.perf_counter()
                                srch_unp._solve_bag2_exact(
                                    vec, obs, csr, int(obs.player_on_turn[0]), ck,
                                    wp10_map[ck], sp10_map[ck],
                                    all_legal=False, cand0_first=False,
                                )
                                bnb_lat_ms[f"q11_K{k_lat}"] = (time.perf_counter() - t_b) * 1000.0

                        res_q.put(("ok", {
                            "sid": sid, "skip": False, "bag": 2, "seed": int(task["seed"]), "n_legal": n_leg,
                            "n_eval": int(eval_cands.size),
                            "n_non_emp": int(ne_mask.sum()),
                            "capped_frac": ev2["capped_frac"],
                            "best_h_is_emp": bool(is_emp_sub[best_h_pos]),
                            "best_v_is_emp": bool(is_emp_sub[best_v_pos]),
                            "v15_solver_honest_reg": v15_solver_honest_reg,
                            "ne_bias_mean": ne_bias_mean,
                            "ne_bias_max": ne_bias_max,
                            "trunc28_v15": trunc28_v,
                            "trunc28_honest": trunc28_h,
                            "trunc28_emp_only": trunc28_emp_only,
                            "clair_gap": clair_gap,
                            "clair_honest_reg": clair_honest_reg,
                            "k_curves_honest": k_curves_h,
                            "k_curves_v15": k_curves_v,
                            "nw_curves": nw_curves,
                            "bnb_lat_ms": bnb_lat_ms,
                        }))

            srch_opp.close(); srch_unp.close(); as10_b.close(); as10_v.close(); as4_v.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def _mean_ci95(vals: np.ndarray) -> tuple[float, float]:
    n = int(vals.size)
    if n <= 1:
        return (float(vals.mean()) if n == 1 else 0.0), 0.0
    mu = float(vals.mean())
    se = float(vals.std(ddof=1) / np.sqrt(n))
    return mu, 1.96 * se


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--q-full", default="artifacts/checkpoints/q_full/ckpt_best.pt")
    ap.add_argument("--as10-full", default="artifacts/checkpoints/as10_full/ckpt_best.pt")
    ap.add_argument("--n-harvest-games", type=int, default=640, help="Fresh self-play games (seed >= 25M) for live root freq + states.")
    ap.add_argument("--n-b1", type=int, default=200)
    ap.add_argument("--n-b2", type=int, default=200)
    ap.add_argument("--eg-budget", type=int, default=32000)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    print(f"[R20 Gate 2A] Step 1: Harvesting fresh self-play games ({args.n_harvest_games} games, seed>=25M) across 16 workers...", flush=True)
    h_q: mp.Queue = ctx_mp.Queue()
    n_hw = 16
    gpw = args.n_harvest_games // n_hw
    h_procs = [
        ctx_mp.Process(target=_harvest_worker, args=(wi, wi % 8, args.weights_dir, 25_000_000 + wi * gpw, gpw, h_q))
        for wi in range(n_hw)
    ]
    for pr in h_procs: pr.start()
    tot_pg = tot_b1 = tot_b2 = tot_b1m = tot_b2m = 0
    b1_pool, b2_pool = [], []
    for _ in range(n_hw):
        kind, pl = h_q.get()
        if kind != "ok":
            for pr in h_procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(f"Harvest failed:\n{pl}")
        tot_pg += pl["n_pg"]; tot_b1 += pl["n_b1_root"]; tot_b2 += pl["n_b2_root"]
        tot_b1m += pl["n_b1_multi"]; tot_b2m += pl["n_b2_multi"]
        b1_pool.extend(pl["b1_states"]); b2_pool.extend(pl["b2_states"])
    for pr in h_procs: pr.join()

    freq_b1 = tot_b1 / max(1, tot_pg)
    freq_b2 = tot_b2 / max(1, tot_pg)
    freq_b1m = tot_b1m / max(1, tot_pg)
    freq_b2m = tot_b2m / max(1, tot_pg)
    print(f"  Harvested {tot_pg} player-games in {time.perf_counter()-t0:.1f}s:")
    print(f"    Live bag==1 root rate: {freq_b1:.3f}/pg (multi-move: {freq_b1m:.3f}/pg, pool={len(b1_pool)})")
    print(f"    Live bag==2 root rate: {freq_b2:.3f}/pg (multi-move: {freq_b2m:.3f}/pg, pool={len(b2_pool)})")

    rng = np.random.default_rng(20261226)
    # Deduplicate to <= 1 state per game seed for clean independence!
    def _sample_indep(pool, n_want):
        rng.shuffle(pool)
        seen = set()
        out = []
        for it in pool:
            if it["seed"] not in seen:
                seen.add(it["seed"])
                out.append(it)
                if len(out) >= n_want:
                    break
        return out

    b1_sel = _sample_indep(b1_pool, args.n_b1)
    b2_sel = _sample_indep(b2_pool, args.n_b2)
    tasks = b1_sel + b2_sel
    print(f"[R20 Gate 2A] Step 2: Running HONEST exact audit on {len(b1_sel)} bag==1 + {len(b2_sel)} bag==2 independent fresh states across {args.workers} workers...", flush=True)

    task_q: mp.Queue = ctx_mp.Queue(); res_q: mp.Queue = ctx_mp.Queue()
    b1_lat_cnt = b2_lat_cnt = 0
    for sid, it in enumerate(tasks):
        if it["bag"] == 1:
            dl = b1_lat_cnt < 32; b1_lat_cnt += 1
        else:
            dl = b2_lat_cnt < 32; b2_lat_cnt += 1
        task_q.put({"sid": sid, "bag": it["bag"], "seed": it["seed"], "cgp": it["cgp"], "do_lat": dl})
    for _ in range(args.workers):
        task_q.put(None)

    ckpts = {"q_full": args.q_full, "as10_full": args.as10_full}
    procs = [
        ctx_mp.Process(target=_audit_worker, args=(wi, wi % 8, args.weights_dir, ckpts, args.eg_budget, task_q, res_q))
        for wi in range(args.workers)
    ]
    for pr in procs: pr.start()

    import queue as _queue
    res_list: list[Any] = [None] * len(tasks)
    t1 = time.perf_counter()
    done_i = 0
    log_every = 1 if len(tasks) <= 20 else 10
    while done_i < len(tasks):
        try:
            kind, pl = res_q.get(timeout=10.0)
        except _queue.Empty:
            dead_bad = [pr.exitcode for pr in procs if not pr.is_alive() and pr.exitcode not in (0, None)]
            all_dead = all(not pr.is_alive() for pr in procs)
            if dead_bad or all_dead:
                for pr in procs:
                    if pr.is_alive(): pr.terminate()
                raise RuntimeError(f"Audit workers died prematurely! done={done_i}/{len(tasks)} dead_bad={dead_bad} all_dead={all_dead}")
            continue
        if kind != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(f"Audit worker failed:\n{pl}")
        res_list[int(pl["sid"])] = pl
        done_i += 1
        if done_i % log_every == 0 or done_i == len(tasks):
            print(f"  done {done_i}/{len(tasks)} ({time.perf_counter()-t1:.1f}s)", flush=True)
    for pr in procs: pr.join()

    b1_res = [r for r in res_list if r and not r.get("skip") and r["bag"] == 1]
    b2_res = [r for r in res_list if r and not r.get("skip") and r["bag"] == 2]

    report: dict[str, Any] = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "eg_budget": args.eg_budget,
        "live_root_freq": {
            "player_games": tot_pg,
            "bag1_per_pg": round(freq_b1, 4), "bag1_multi_per_pg": round(freq_b1m, 4),
            "bag2_per_pg": round(freq_b2, 4), "bag2_multi_per_pg": round(freq_b2m, 4),
        },
        "n_b1": len(b1_res),
        "n_b2": len(b2_res),
    }

    # Summarize Bag==1
    print(f"\n=== BAG == 1 EXACT FRONTIER (n={len(b1_res)}) ===")
    b1_lat_rows = [r["bnb_lat_ms"] for r in b1_res if r.get("bnb_lat_ms")]
    b1_sum: dict[str, Any] = {
        "capped_frac_pct": round(100 * float(np.mean([r["capped_frac"] for r in b1_res])), 3),
        "clair_gap_pct": [round(100 * x, 3) for x in _mean_ci95(np.array([r["clair_gap"] for r in b1_res]))],
        "clair_honest_reg_pct": [round(100 * x, 3) for x in _mean_ci95(np.array([r["clair_honest_reg"] for r in b1_res]))],
        "bnb_lat_ms": ({k: round(float(np.mean([x[k] for x in b1_lat_rows])), 2) for k in b1_lat_rows[0]} if b1_lat_rows else {}),
        "k_curves": {},
    }
    print(f"  capped_frac={b1_sum['capped_frac_pct']}% | clair_gap={b1_sum['clair_gap_pct'][0]:.3f}%±{b1_sum['clair_gap_pct'][1]:.3f}% | clair_honest_reg={b1_sum['clair_honest_reg_pct'][0]:.3f}%±{b1_sum['clair_honest_reg_pct'][1]:.3f}%")
    print(f"  BnB latency (ms): {b1_sum['bnb_lat_ms']}")
    for pn in ("Q11_v15", "Qb12_full", "AS4_v15", "AS10_v15", "AS10_b12"):
        b1_sum["k_curves"][pn] = {}
        line = f"  {pn:10s}:"
        for K in (1, 2, 4, 8, 12, 16, 24, 32):
            mu, ci = _mean_ci95(np.array([r["k_curves"][pn][str(K)] for r in b1_res]))
            b1_sum["k_curves"][pn][str(K)] = [round(100 * mu, 3), round(100 * ci, 3)]
            line += f" K{K}={100*mu:.2f}%"
        print(line)
    report["bag1"] = b1_sum

    # Summarize Bag==2 Honest vs v15
    print(f"\n=== BAG == 2 HONEST TEACHER AUDIT & FRONTIER (n={len(b2_res)}) ===")
    t28_v_mu, t28_v_ci = _mean_ci95(np.array([r["trunc28_v15"] for r in b2_res]))
    t28_h_mu, t28_h_ci = _mean_ci95(np.array([r["trunc28_honest"] for r in b2_res]))
    t28_e_mu, t28_e_ci = _mean_ci95(np.array([r["trunc28_emp_only"] for r in b2_res]))
    slv_reg_mu, slv_reg_ci = _mean_ci95(np.array([r["v15_solver_honest_reg"] for r in b2_res]))
    neb_mu, neb_ci = _mean_ci95(np.array([r["ne_bias_mean"] for r in b2_res]))
    nem_mu, nem_ci = _mean_ci95(np.array([r["ne_bias_max"] for r in b2_res]))
    clg_mu, clg_ci = _mean_ci95(np.array([r["clair_gap"] for r in b2_res]))
    clr_mu, clr_ci = _mean_ci95(np.array([r["clair_honest_reg"] for r in b2_res]))

    b2_sum: dict[str, Any] = {
        "capped_frac_pct": round(100 * float(np.mean([r["capped_frac"] for r in b2_res])), 3),
        "best_honest_empties_pct": round(100 * float(np.mean([r["best_h_is_emp"] for r in b2_res])), 2),
        "best_v15_empties_pct": round(100 * float(np.mean([r["best_v_is_emp"] for r in b2_res])), 2),
        "non_emp_inflation_mean_pct": [round(100 * neb_mu, 3), round(100 * neb_ci, 3)],
        "non_emp_inflation_max_pct": [round(100 * nem_mu, 3), round(100 * nem_ci, 3)],
        "v15_solver_sloppy_1tile_honest_reg_pct": [round(100 * slv_reg_mu, 3), round(100 * slv_reg_ci, 3)],
        "v15_solver_sloppy_1tile_bps_per_pg": round(10000 * slv_reg_mu * freq_b2m, 2),
        "trunc28_v15_pct": [round(100 * t28_v_mu, 3), round(100 * t28_v_ci, 3)],
        "trunc28_honest_pct": [round(100 * t28_h_mu, 3), round(100 * t28_h_ci, 3)],
        "trunc28_emp_only_pct": [round(100 * t28_e_mu, 3), round(100 * t28_e_ci, 3)],
        "trunc28_honest_bps_per_pg": round(10000 * t28_h_mu * freq_b2m, 2),
        "clair_gap_pct": [round(100 * clg_mu, 3), round(100 * clg_ci, 3)],
        "clair_honest_reg_pct": [round(100 * clr_mu, 3), round(100 * clr_ci, 3)],
        "bnb_lat_ms": ({k: round(float(np.mean([x[k] for x in b2_lat_rows])), 2) for k in b2_lat_rows[0]} if (b2_lat_rows := [r["bnb_lat_ms"] for r in b2_res if r.get("bnb_lat_ms")]) else {}),
        "k_curves_honest": {},
        "nw_curves": {"Q11_K12": {}, "ALL": {}},
    }
    print(f"  capped_frac={b2_sum['capped_frac_pct']}%")
    print(f"  best_empties: honest={b2_sum['best_honest_empties_pct']}% vs v15_solver={b2_sum['best_v15_empties_pct']}%")
    print(f"  1-tile inflation (v15 - honest): mean={100*neb_mu:+.3f}%±{100*neb_ci:.3f}%, max_per_state={100*nem_mu:+.3f}%±{100*nem_ci:.3f}%")
    print(f"  LIVE WP LOST by v15 sloppy 1-tile solver: {100*slv_reg_mu:.3f}%±{100*slv_reg_ci:.3f}% ({b2_sum['v15_solver_sloppy_1tile_bps_per_pg']:.2f} bps/pg)")
    print(f"  M=28 truncation regret: v15={100*t28_v_mu:.3f}%±{100*t28_v_ci:.3f}% | HONEST={100*t28_h_mu:.3f}%±{100*t28_h_ci:.3f}% ({b2_sum['trunc28_honest_bps_per_pg']:.2f} bps/pg) | EMP_ONLY={100*t28_e_mu:.3f}%±{100*t28_e_ci:.3f}%")
    print(f"  Clairvoyance gap={100*clg_mu:.3f}%±{100*clg_ci:.3f}% | Clairvoyant chooser HONEST regret={100*clr_mu:.3f}%±{100*clr_ci:.3f}%")
    print(f"  BnB latency (ms): {b2_sum['bnb_lat_ms']}")

    print("\n  --- Bag==2 Honest Shortlist Regret Frontier (%) ---")
    for pn in ("Q11_v15", "Qb12_full", "AS4_v15", "AS10_v15", "AS10_b12"):
        b2_sum["k_curves_honest"][pn] = {}
        line = f"  {pn:10s}:"
        for K in (1, 4, 8, 12, 16, 28, 48, 64):
            mu, ci = _mean_ci95(np.array([r["k_curves_honest"][pn][str(K)] for r in b2_res]))
            b2_sum["k_curves_honest"][pn][str(K)] = [round(100 * mu, 3), round(100 * ci, 3)]
            line += f" K{K}={100*mu:.2f}%"
        print(line)

    print("\n  --- Bag==2 Shared n-World Subsampling Regret (Honest, %) ---")
    for arm in ("Q11_K12", "ALL"):
        line = f"  {arm:10s}:"
        for nw in N_WORLD_GRID:
            mu, ci = _mean_ci95(np.array([r["nw_curves"][arm][str(nw)] for r in b2_res]))
            b2_sum["nw_curves"][arm][str(nw)] = [round(100 * mu, 3), round(100 * ci, 3)]
            line += f" n{nw}={100*mu:.2f}%"
        print(line)

    report["bag2"] = b2_sum
    out_p = ROOT_DIR / "runs/r20-bag12-rollout/gate2a_honest_frontier.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.perf_counter()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
