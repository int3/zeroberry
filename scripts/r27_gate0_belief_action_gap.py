#!/usr/bin/env python3
"""Rung 27 Gate 0 (R27.0) — Belief-to-Action-Gap Diagnostic (Fable + Astra 6.3).

Measures the complete chain from kept-leave bits -> post-draw rack bits -> centered action-value
advantage MSE (debiased split-half) -> candidate-gap MSE & covariance -> cross-half internal regret,
factoring particle count (`N=128` vs `N=2048`, 16 nested 128-particle blocks) x posterior family
(`Uniform`, `NML2`, `BMA_unclip_qsp`, calibrated Reveal Ladder `j=1..k-1`, `Exact Leave`).

Strictly firewalled to frozen v1.6 dense leaves (`artifacts/weights/v1.6/nwl23`), fresh disjoint
VAL_SEED + 510_000 games against uncapped MacondoZig `bestbot-infer (inferbudget=200)`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r16_gate_b_zeroprior as gb  # noqa: E402
from r16_crab2_prior_lik_diag import _lse  # noqa: E402
from scripts.r25_gate0_midgame_autopsy import _run_hasty_to_end  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.macondo_bridge import (  # noqa: E402
    MacondoBotSpec,
    MacondoSIUClient,
    csr_move_to_siu,
    obs_to_cgp,
    siu_move_to_csr_idx,
)
from zeroberry.models.belief import PublicHistoryTracker, _match_placement_in_csr  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_SPREAD_Q_BETA_GRID,
    compute_lagged_neural_log_prior_ratios,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.web_server import LocalZeroberryEngine  # noqa: E402

V16_DIR = str(ROOT / "artifacts/weights/v1.6/nwl23")
N_PARTICLES = 2048
BLOCK_SIZE = 128
N_BLOCKS = N_PARTICLES // BLOCK_SIZE  # 16 nested 128-particle blocks
M_CAND = 4


def _dseed(tag: str, base: int, p_idx: int, seat: int, ply: int, extra: int = 0) -> int:
    h = hashlib.blake2b(f"{tag}:{base}:{p_idx}:{seat}:{ply}:{extra}".encode("ascii"), digest_size=8).digest()
    v = int.from_bytes(h, "little") & 0x7FFFFFFF
    return v if v > 0 else 1


def _bma_and_nml2_ratios_from_block(
    log_q: np.ndarray,       # [U] proposal log-prob (counts / N)
    lpr_u: np.ndarray,       # [U] log_jac + log_v5 for proposal unique leaves
    lp_u: np.ndarray,        # [K, U] log P(move | rack) for proposal unique leaves
    lpr_eval: np.ndarray,    # [E] log_jac + log_v5 for target eval leaves
    lp_eval: np.ndarray,     # [K, E] log P(move | rack) for target eval leaves
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact normalized density ratios w_P(L) = P(L)/U(L) for BMA and NML2.

    Returns:
      - `r_bma_u [U]`:    BMA density ratio on proposal unique leaves
      - `r_nml2_u [U]`:   NML2 density ratio on proposal unique leaves
      - `r_bma_eval [E]`: BMA density ratio on target eval leaves
      - `r_nml2_eval [E]`:NML2 density ratio on target eval leaves
      - `z_nml2`:         Shtarkov normalizer Z = E_q[max(1, r_bma)]
    """
    K = lp_u.shape[0]
    q_u = np.exp(np.clip(log_q - _lse(log_q, axis=0), -700.0, 0.0))
    q_u /= float(q_u.sum())

    lw_b = log_q + lpr_u
    lz_pr = _lse(lw_b, axis=0)
    log_ev = np.empty(K, dtype=np.float64)
    rk_u = np.empty((K, lpr_u.size), dtype=np.float64)
    rk_e = np.empty((K, lpr_eval.size), dtype=np.float64)
    for k in range(K):
        lj = lw_b + lp_u[k]
        lz = _lse(lj, axis=0)
        log_ev[k] = lz - lz_pr
        rk_u[k] = np.exp(np.clip((lpr_u + lp_u[k]) - lz, -700.0, 700.0))
        rk_e[k] = np.exp(np.clip((lpr_eval + lp_eval[k]) - lz, -700.0, 700.0))

    lw_m = log_ev - _lse(log_ev, axis=0)
    wm = np.exp(np.clip(lw_m, -700.0, 0.0))
    wm /= float(wm.sum())

    r_bma_u = wm @ rk_u
    r_bma_e = wm @ rk_e
    z_nml2 = float(q_u @ np.maximum(1.0, r_bma_u))
    z_nml2 = max(1e-300, z_nml2)
    r_nml2_u = np.maximum(1.0, r_bma_u) / z_nml2
    r_nml2_e = np.maximum(1.0, r_bma_e) / z_nml2
    return r_bma_u, r_nml2_u, r_bma_e, r_nml2_e, z_nml2


def _eval_candidates_on_leaves(
    sim_vec: VecGameEnv,
    game_vec: VecGameEnv,
    cand_locs: np.ndarray,      # [M] local move indices at root
    opp_leaves: np.ndarray,     # [N, 27] uint8 kept leaves
    world_seeds: np.ndarray,    # [N] uint64 CRN seeds (shared across all M candidates!)
    root_mover: int,
    rollout_as: Any,
    as_ens3: Any,
    opp_as_k: int = 2,
) -> np.ndarray:
    """Evaluate `Q[c, i]` (WP in [0,1]) for `M` candidates x `N` particle leaves using frozen v1.6 dense `as_sym_de_ply2`."""
    M = int(cand_locs.size)
    N = int(opp_leaves.shape[0])
    B = int(sim_vec.batch_size)
    q_mat = np.full((M, N), 0.5, dtype=np.float64)

    for c_i in range(M):
        c_loc = int(cand_locs[c_i])
        for s0 in range(0, N, B):
            s1 = min(s0 + B, N)
            nu = s1 - s0
            src_idx = np.full((B,), -1, dtype=np.int32)
            src_idx[:nu] = 0
            cands = np.zeros((B,), dtype=np.int32)
            cands[:nu] = c_loc
            wseeds = np.ones((B,), dtype=np.uint64)
            wseeds[:nu] = world_seeds[s0:s1]
            ol = np.zeros((B, ALPHABET_SIZE), dtype=np.uint8)
            ol[:nu] = opp_leaves[s0:s1]

            obs1, csr1 = sim_vec.fork_crn_opp_leave_csr(
                game_vec, src_idx, cands, wseeds, ol, sort_by_equity=False, sort_moves=False
            )
            wp_chunk = np.full((B,), 0.5, dtype=np.float64)
            active = np.zeros((B,), dtype=bool)
            active[:nu] = True
            term1 = active & (obs1.game_over == 1)
            live1 = active & (obs1.game_over == 0)
            if np.any(term1):
                s0_sc, s1_sc = sim_vec.get_scores()
                idx_t = np.flatnonzero(term1)
                sp_t = s0_sc[idx_t] - s1_sc[idx_t] if root_mover == 0 else s1_sc[idx_t] - s0_sc[idx_t]
                wp_chunk[idx_t] = np.where(sp_t > 0, 1.0, np.where(sp_t < 0, 0.0, 0.5))

            if np.any(live1):
                opp_envs, opp_loc, _, _, opp_nc = rollout_as.score_top_k(
                    obs1, csr1, live1, top_k=opp_as_k, fast_single=True, use_coarse_filter=True
                )
                opp_acts = np.full((B,), -1, dtype=np.int32)
                for ri, ei in enumerate(opp_envs):
                    opp_acts[int(ei)] = int(opp_loc[ri, 0]) if int(opp_nc[ri]) > 0 else 0
                obs2, csr2 = sim_vec.step_obs_gen_csr(
                    move_indices=opp_acts, auto_reply_policy=Policy.NONE,
                    env_mask=live1.astype(np.uint8), sort_by_equity=False, sort_moves=False,
                )
                term2 = live1 & (obs2.game_over == 1)
                live2 = live1 & (obs2.game_over == 0)
                if np.any(term2):
                    s0_sc, s1_sc = sim_vec.get_scores()
                    idx_t = np.flatnonzero(term2)
                    sp_t = s0_sc[idx_t] - s1_sc[idx_t] if root_mover == 0 else s1_sc[idx_t] - s0_sc[idx_t]
                    wp_chunk[idx_t] = np.where(sp_t > 0, 1.0, np.where(sp_t < 0, 0.0, 0.5))
                if np.any(live2):
                    mv2_envs, mv2_loc, _, _, mv2_nc = rollout_as.score_top_k(
                        obs2, csr2, live2, top_k=opp_as_k, fast_single=True, model_idx=0, use_coarse_filter=True
                    )
                    acts2 = np.full((B,), -1, dtype=np.int32)
                    for ri, ei in enumerate(mv2_envs):
                        acts2[int(ei)] = int(mv2_loc[ri, 0]) if int(mv2_nc[ri]) > 0 else 0
                    # Frozen v1.6 dense leaf (as_a, model_idx=0, static_kv_cutoff=None)
                    l2_envs, l2_wdl, _ = as_ens3.score_selected_moves(
                        obs2, csr2, live2, acts2, fast_single=True, model_idx=0, static_kv_cutoff=None
                    )
                    wp_chunk[l2_envs] = l2_wdl[:, 2].astype(np.float64) + 0.5 * l2_wdl[:, 1].astype(np.float64)

            q_mat[c_i, s0:s1] = wp_chunk[:nu]
    return q_mat


def _sample_revealed_leaves(
    unseen: np.ndarray,
    true_leave: np.ndarray,
    j_reveal: int,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Draw `n_samples` leaves conditioned on revealing `j_reveal` uniformly random physical tiles of `true_leave`.

    Returns `(leaves [n_samples, 27], exact_info_bits)` where `exact_info_bits = H_unif(L_true) - H(L_true | revealed)`.
    """
    k_keep = int(true_leave.sum())
    l_pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), true_leave.astype(np.int32))
    rev_idx = rng.choice(k_keep, size=j_reveal, replace=False)
    rev_counts = np.bincount(l_pool[rev_idx], minlength=ALPHABET_SIZE).astype(np.uint8)
    rem_k = k_keep - j_reveal
    rem_unseen = (unseen.astype(np.int32) - rev_counts.astype(np.int32)).clip(0)
    rem_pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), rem_unseen)
    rem_true = (true_leave.astype(np.int32) - rev_counts.astype(np.int32)).astype(np.uint8)

    # Exact information gain (bits) on L_true: log2 P(L_true | rev) - log2 P_unif(L_true)
    lp_unif = float(log_hypergeom_leaves(true_leave[None, :], unseen, k_keep)[0])
    lp_cond = float(log_hypergeom_leaves(rem_true[None, :], rem_unseen.astype(np.uint8), rem_k)[0])
    info_bits = (lp_cond - lp_unif) / math.log(2.0)

    out = np.repeat(rev_counts[None, :], n_samples, axis=0)
    for i in range(n_samples):
        pick = rem_pool[rng.choice(rem_pool.size, size=rem_k, replace=False)]
        out[i] += np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
    return out, float(info_bits)


def _worker(
    worker_id: int,
    gpu_id: int,
    pair_indices: list[int],
    seed_offset: int,
    r_exact: int,
    r_ladder: int,
    k_hasty: int,
    search_threads: int,
    macondo_threads: int,
    out_q: mp.Queue,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(max(1, min(4, search_threads)))

    eng = LocalZeroberryEngine(V16_DIR, device="cuda:0", num_threads=search_threads)
    ctx = eng.ctx
    search_pol = eng.search_full
    as_ens3 = eng.as_ens3
    rollout_as = eng.rollout_as
    q_pol = as_ens3.proposal_policy
    v5_pol = eng.belief_pol.belief_pol
    bel_nml2 = eng.belief_pol
    assert rollout_as is not None

    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    b_sp_t = torch.tensor(DEFAULT_SPREAD_Q_BETA_GRID, device="cuda:0", dtype=torch.float64)

    sim_vec = VecGameEnv(ctx, batch_size=1024, num_threads=search_threads)
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_hasty, 64), num_threads=search_threads)
    work_vec = VecGameEnv(ctx, batch_size=512, num_threads=search_threads)
    game_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)
    prev_opp_vec = VecGameEnv(ctx, batch_size=1, num_threads=1)

    mac_spec = MacondoBotSpec(
        kind="auto",
        sim_candidates=100,
        sim_cap=1000,
        sim_bestcap=10000,
        movetime_ms=0,
        infer_budget=200,
        infer_time_ms=0,
        threads=macondo_threads,
        lexicon="NWL23",
    )

    root_recs: list[dict[str, Any]] = []
    skip_counts = {"opening_no_prev": 0, "exchange": 0, "pass": 0, "k_keep_0": 0, "n_legal_lt2": 0, "eval_unmatched": 0}
    mac_diag: dict[str, Any] = {}
    t_w0 = time.perf_counter()

    try:
        with MacondoSIUClient(mac_spec) as mac:
            mac.warmup()
            for pi_loc, p_idx in enumerate(pair_indices):
                game_seed = VAL_SEED + seed_offset + p_idx
                for start_seat in (0, 1):
                    game_vec.reset_paired(np.array([game_seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    mac.new_game()
                    obs, csr = game_vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                    bel_nml2.reset()
                    hist_zb = PublicHistoryTracker(hist_len=int(v5_pol.model.config.hist_len))
                    has_prev = False
                    last_pub_mv = None
                    last_board_bef = None
                    last_sc = 0
                    last_sp_bef = 0
                    last_zb_siu: str | None = None
                    last_zb_score: int | None = None
                    last_true_leave: np.ndarray | None = None
                    prev_v5_clean: dict | None = None
                    ply = 0

                    while not bool(obs.game_over[0]):
                        mover = int(obs.player_on_turn[0])
                        bag_sz = int(obs.bag_size[0])
                        if bag_sz < 15:
                            break
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        n_legal = hi - lo
                        board_bef = obs.board_tiles[0].copy()
                        blank_bef = obs.board_is_blank[0].copy()
                        spread_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                        if mover == 0:
                            opp_post_nml2 = None
                            if has_prev and last_pub_mv is not None and last_board_bef is not None:
                                inf_s = _dseed("r27_bel", VAL_SEED, p_idx, start_seat, ply)
                                opp_post_nml2 = bel_nml2.infer(
                                    obs, prev_opp_vec, last_board_bef, last_pub_mv,
                                    last_sc, hist_zb.copy_array(), np.random.default_rng(inf_s),
                                )

                                # Accounting for B0/B1 eligibility
                                mt_prev = int(last_pub_mv.move_type)
                                if n_legal < 2:
                                    skip_counts["n_legal_lt2"] += 1
                                elif mt_prev == 1:
                                    skip_counts["exchange"] += 1
                                elif mt_prev == 2:
                                    skip_counts["pass"] += 1
                                elif last_true_leave is not None:
                                    k_keep = int(last_true_leave.sum())
                                    if k_keep <= 0:
                                        skip_counts["k_keep_0"] += 1
                                    else:
                                        # Eligible placement root with k_keep >= 1!
                                        unseen = obs.unseen_counts[0].copy()
                                        opp_post_draw_rack = game_vec.get_opp_racks()[0].copy()
                                        assert int(opp_post_draw_rack.sum()) == 7
                                        assert np.all(opp_post_draw_rack >= last_true_leave)
                                        assert np.all(opp_post_draw_rack <= unseen)

                                        # 1. Generate N=2048 i.i.d. hypergeometric proposal particles (16 nested 128-blocks!)
                                        rng_p = np.random.default_rng(_dseed("r27_prop", VAL_SEED, p_idx, start_seat, ply))
                                        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
                                        raw_lvs = np.zeros((N_PARTICLES, ALPHABET_SIZE), dtype=np.uint8)
                                        for s_i in range(N_PARTICLES):
                                            pick = pool[rng_p.choice(pool.size, size=k_keep, replace=False)]
                                            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
                                        uniq_prop, inv_prop = np.unique(raw_lvs, axis=0, return_inverse=True)
                                        U_prop = int(uniq_prop.shape[0])

                                        # 2. Exact C(7, k_keep) <= 35 physical subsets of Macondo's actual post-draw rack!
                                        r_phys = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), opp_post_draw_rack.astype(np.int32))
                                        sub_raw = np.zeros((math.comb(7, k_keep), ALPHABET_SIZE), dtype=np.uint8)
                                        for ci_s, comb in enumerate(itertools.combinations(r_phys, k_keep)):
                                            sub_raw[ci_s] = np.bincount(comb, minlength=ALPHABET_SIZE).astype(np.uint8)
                                        uniq_sub, sub_mult = np.unique(sub_raw, axis=0, return_counts=True)
                                        sub_frac = sub_mult.astype(np.float64) / float(math.comb(7, k_keep))
                                        n_sub = int(uniq_sub.shape[0])

                                        # Stack all leaves to score with Q once: [uniq_prop (U_prop), L_true (1), uniq_sub (n_sub)]
                                        all_lvs = np.vstack([uniq_prop, last_true_leave[None, :], uniq_sub])
                                        placed = last_pub_mv.placed_counts.astype(np.uint8)
                                        all_racks = all_lvs + placed[None, :]
                                        M_tot = int(all_lvs.shape[0])

                                        B_w = int(work_vec.batch_size)
                                        lp_s = np.full((int(b_sp_t.shape[0]), M_tot), -1e9, dtype=np.float64)
                                        valid_all = np.zeros((M_tot,), dtype=bool)
                                        for s0 in range(0, M_tot, B_w):
                                            s1 = min(s0 + B_w, M_tot)
                                            nu = s1 - s0
                                            src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
                                            rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = all_racks[s0:s1]
                                            obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
                                                prev_opp_vec, src, rp, sort_by_equity=False, sort_moves=False
                                            )
                                            with torch.inference_mode():
                                                _, _, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                                                    obs_inf, csr_inf, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
                                                )
                                            offs = csr_inf.move_offsets
                                            tot_m = int(offs[nu])
                                            if tot_m <= 0:
                                                continue
                                            act_idx = np.zeros((nu,), dtype=np.int64)
                                            valid = np.zeros((nu,), dtype=bool)
                                            for i_u in range(nu):
                                                lo_i, hi_i = int(offs[i_u]), int(offs[i_u + 1])
                                                if hi_i <= lo_i:
                                                    continue
                                                ml = _match_placement_in_csr(csr_inf, lo_i, hi_i, last_pub_mv)
                                                if ml >= 0:
                                                    act_idx[i_u] = lo_i + ml
                                                    valid[i_u] = True
                                            valid_all[s0:s1] = valid
                                            env_ids = np.repeat(np.arange(nu, dtype=np.int64), np.diff(offs[: nu + 1]))
                                            lp_s[:, s0:s1] = gb._gpu_batch_lse(
                                                q_sp_t[:tot_m].double(),
                                                torch.from_numpy(env_ids).to("cuda:0"),
                                                nu, b_sp_t,
                                                torch.from_numpy(act_idx).to("cuda:0"),
                                                torch.from_numpy(valid).to("cuda:0"),
                                            )

                                        if not bool(valid_all[U_prop]):
                                            skip_counts["eval_unmatched"] += 1
                                        else:
                                            # Every subset S of Macondo's post-draw rack satisfies S+placed <= unseen_before,
                                            # so last_pub_mv MUST be legal on every subset S!
                                            assert bool(np.all(valid_all[U_prop:])), (
                                                f"Unmatched post-draw rack subset at p={p_idx} ss={start_seat} ply={ply}: "
                                                f"{int(valid_all[U_prop:].sum())}/{M_tot - U_prop}"
                                            )
                                            log_jac = g2b._log_rack_leave_jacobian(all_lvs, placed)
                                            u_bef = unseen.astype(np.int64) + placed.astype(np.int64)
                                            if prev_v5_clean is not None:
                                                log_v5_c = compute_lagged_neural_log_prior_ratios(
                                                    prev_v5_clean, u_bef, all_racks, log_comb_cpu
                                                )
                                            else:
                                                log_v5_c = np.zeros((M_tot,), dtype=np.float64)
                                            lpr_all = log_jac + log_v5_c

                                            # Entropy denominators (multiset hypergeometric)
                                            h_leave = float(-log_hypergeom_leaves(last_true_leave[None, :], unseen, k_keep)[0] / math.log(2.0))
                                            h_rack = float(-log_hypergeom_leaves(opp_post_draw_rack[None, :], unseen, 7)[0] / math.log(2.0))

                                            # Full N=2048 & split-half JK bits for kept leave AND exact post-draw rack!
                                            c_f = np.bincount(inv_prop, minlength=U_prop).astype(np.float64)
                                            c_a = np.bincount(inv_prop[: N_PARTICLES // 2], minlength=U_prop).astype(np.float64)
                                            c_b = np.bincount(inv_prop[N_PARTICLES // 2 :], minlength=U_prop).astype(np.float64)
                                            lq_f = np.log(c_f) - math.log(float(N_PARTICLES))
                                            lq_a = np.where(c_a > 0, np.log(np.maximum(c_a, 1e-300)) - math.log(float(N_PARTICLES // 2)), -1e9)
                                            lq_b = np.where(c_b > 0, np.log(np.maximum(c_b, 1e-300)) - math.log(float(N_PARTICLES // 2)), -1e9)

                                            eval_sl = slice(U_prop, M_tot)  # [0]=L_true, [1:]=uniq_sub
                                            rb_f, rn_f, rbe_f, rne_f, _ = _bma_and_nml2_ratios_from_block(
                                                lq_f, lpr_all[:U_prop], lp_s[:, :U_prop], lpr_all[eval_sl], lp_s[:, eval_sl]
                                            )
                                            _, _, rbe_a, rne_a, _ = _bma_and_nml2_ratios_from_block(
                                                lq_a, lpr_all[:U_prop], lp_s[:, :U_prop], lpr_all[eval_sl], lp_s[:, eval_sl]
                                            )
                                            _, _, rbe_b, rne_b, _ = _bma_and_nml2_ratios_from_block(
                                                lq_b, lpr_all[:U_prop], lp_s[:, :U_prop], lpr_all[eval_sl], lp_s[:, eval_sl]
                                            )

                                            def _jk_bits(vf: float, va: float, vb: float) -> tuple[float, float]:
                                                bf = math.log2(max(1e-300, vf))
                                                ba = math.log2(max(1e-300, va))
                                                bb = math.log2(max(1e-300, vb))
                                                return bf, 2.0 * bf - 0.5 * (ba + bb)

                                            lv_nml2_2k, lv_nml2_jk = _jk_bits(float(rne_f[0]), float(rne_a[0]), float(rne_b[0]))
                                            lv_bma_2k, lv_bma_jk = _jk_bits(float(rbe_f[0]), float(rbe_a[0]), float(rbe_b[0]))
                                            rk_nml2_2k, rk_nml2_jk = _jk_bits(
                                                float(np.dot(sub_frac, rne_f[1:])),
                                                float(np.dot(sub_frac, rne_a[1:])),
                                                float(np.dot(sub_frac, rne_b[1:])),
                                            )
                                            rk_bma_2k, rk_bma_jk = _jk_bits(
                                                float(np.dot(sub_frac, rbe_f[1:])),
                                                float(np.dot(sub_frac, rbe_a[1:])),
                                                float(np.dot(sub_frac, rbe_b[1:])),
                                            )
                                            # Negative control: uniform ratio == 1.0 -> 0.0000 bits
                                            assert abs(float(np.dot(sub_frac, np.ones(n_sub))) - 1.0) < 1e-12

                                            # 3. Full N=2048 particle weights (indexed per particle 0..2047) + ESS
                                            w_unif_2k = np.full(N_PARTICLES, 1.0 / N_PARTICLES, dtype=np.float64)
                                            w_nml2_2k = rn_f[inv_prop]
                                            w_nml2_2k /= w_nml2_2k.sum()
                                            w_bma_2k = rb_f[inv_prop]
                                            w_bma_2k /= w_bma_2k.sum()
                                            ess_n2048 = float(1.0 / np.sum(w_nml2_2k ** 2))
                                            ess_p2048 = float(1.0 / np.sum(w_bma_2k ** 2))

                                            # 4. 16 nested 128-particle blocks (recomputing BMA evidence & NML2 Z per block!)
                                            w_nml2_blk = np.zeros((N_BLOCKS, BLOCK_SIZE), dtype=np.float64)
                                            w_bma_blk = np.zeros((N_BLOCKS, BLOCK_SIZE), dtype=np.float64)
                                            ess_n128_l = []
                                            ess_p128_l = []
                                            for bi in range(N_BLOCKS):
                                                b_inv = inv_prop[bi * BLOCK_SIZE : (bi + 1) * BLOCK_SIZE]
                                                u_ids, loc_inv, loc_cnt = np.unique(b_inv, return_inverse=True, return_counts=True)
                                                lq_bl = np.log(loc_cnt.astype(np.float64)) - math.log(float(BLOCK_SIZE))
                                                rb_bl, rn_bl, _, _, _ = _bma_and_nml2_ratios_from_block(
                                                    lq_bl, lpr_all[u_ids], lp_s[:, u_ids], lpr_all[U_prop : U_prop + 1], lp_s[:, U_prop : U_prop + 1]
                                                )
                                                wn = rn_bl[loc_inv]; wn /= wn.sum()
                                                wb = rb_bl[loc_inv]; wb /= wb.sum()
                                                w_nml2_blk[bi] = wn
                                                w_bma_blk[bi] = wb
                                                ess_n128_l.append(float(1.0 / np.sum(wn ** 2)))
                                                ess_p128_l.append(float(1.0 / np.sum(wb ** 2)))

                                            # 5. Freeze top M_CAND candidates independently of belief (Stage-0 ENS3+TTA)
                                            _, c_loc_2d, _, _, nc_arr = as_ens3.score_top_k(
                                                obs, csr, np.array([True], dtype=bool), top_k=24
                                            )
                                            m_here = min(M_CAND, int(nc_arr[0]))
                                            cand_locs = c_loc_2d[0, :m_here].astype(np.int32)

                                            # 6. Evaluate Q_halfA[m, 2048] & Q_halfB[m, 2048] on shared particle bank!
                                            rng_wa = np.random.default_rng(_dseed("r27_wA", VAL_SEED, p_idx, start_seat, ply))
                                            rng_wb = np.random.default_rng(_dseed("r27_wB", VAL_SEED, p_idx, start_seat, ply))
                                            ws_a = rng_wa.integers(1, (1 << 62), size=N_PARTICLES, dtype=np.uint64)
                                            ws_b = rng_wb.integers(1, (1 << 62), size=N_PARTICLES, dtype=np.uint64)
                                            q_a = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, raw_lvs, ws_a, mover, rollout_as, as_ens3)
                                            q_b = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, raw_lvs, ws_b, mover, rollout_as, as_ens3)

                                            # 6b. Matched-R=768 evaluation on block 0 (128 particles x 6 independent redraw worlds = 768 worlds/half)
                                            # Eliminates the 128-vs-2048 continuation-world confound for nonlinear argmax regret!
                                            r_mult_b0 = 6
                                            b0_lvs = np.repeat(raw_lvs[:BLOCK_SIZE], r_mult_b0, axis=0)  # [768, 27]
                                            ws_b0a = rng_wa.integers(1, (1 << 62), size=BLOCK_SIZE * r_mult_b0, dtype=np.uint64)
                                            ws_b0b = rng_wb.integers(1, (1 << 62), size=BLOCK_SIZE * r_mult_b0, dtype=np.uint64)
                                            qb0_a = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, b0_lvs, ws_b0a, mover, rollout_as, as_ens3).reshape(m_here, BLOCK_SIZE, r_mult_b0).mean(axis=2)
                                            qb0_b = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, b0_lvs, ws_b0b, mover, rollout_as, as_ens3).reshape(m_here, BLOCK_SIZE, r_mult_b0).mean(axis=2)
                                            q_u128_r768_a = qb0_a.mean(axis=1)
                                            q_u128_r768_b = qb0_b.mean(axis=1)
                                            q_n128_r768_a = qb0_a @ w_nml2_blk[0]
                                            q_n128_r768_b = qb0_b @ w_nml2_blk[0]
                                            q_p128_r768_a = qb0_a @ w_bma_blk[0]
                                            q_p128_r768_b = qb0_b @ w_bma_blk[0]

                                            # 7. Evaluate Exact Leave target (r_exact worlds per half -> ultra-low variance!)
                                            ex_lvs = np.repeat(last_true_leave[None, :], r_exact, axis=0)
                                            ws_exa = rng_wa.integers(1, (1 << 62), size=r_exact, dtype=np.uint64)
                                            ws_exb = rng_wb.integers(1, (1 << 62), size=r_exact, dtype=np.uint64)
                                            q_ex_a = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, ex_lvs, ws_exa, mover, rollout_as, as_ens3).mean(axis=1)
                                            q_ex_b = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, ex_lvs, ws_exb, mover, rollout_as, as_ens3).mean(axis=1)

                                            # 8. Reveal ladder j = 1 .. k_keep - 1 (calibrated hypergeometric partial information!)
                                            ladder_out: dict[str, dict[str, Any]] = {}
                                            rng_lad = np.random.default_rng(_dseed("r27_lad", VAL_SEED, p_idx, start_seat, ply))
                                            for j_rev in range(1, k_keep):
                                                l_lvs, l_bits = _sample_revealed_leaves(unseen, last_true_leave, j_rev, r_ladder, rng_lad)
                                                ws_la = rng_wa.integers(1, (1 << 62), size=r_ladder, dtype=np.uint64)
                                                ws_lb = rng_wb.integers(1, (1 << 62), size=r_ladder, dtype=np.uint64)
                                                ql_a = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, l_lvs, ws_la, mover, rollout_as, as_ens3).mean(axis=1)
                                                ql_b = _eval_candidates_on_leaves(sim_vec, game_vec, cand_locs, l_lvs, ws_lb, mover, rollout_as, as_ens3).mean(axis=1)
                                                ladder_out[str(j_rev)] = {
                                                    "bits": round(l_bits, 4),
                                                    "q_a": ql_a.tolist(),
                                                    "q_b": ql_b.tolist(),
                                                }

                                            # 9. Independent external HASTY K=512 exact-leave judge on top-2 pair (a_0, a_1)!
                                            y_hasty_01 = 0.0
                                            if m_here >= 2:
                                                nh = 2 * k_hasty
                                                Bh = sim_hasty.batch_size
                                                es_h = _dseed("r27_jh", VAL_SEED, p_idx, start_seat, ply)
                                                sh_i = np.full(Bh, -1, dtype=np.int32); sh_i[:nh] = 0
                                                ch = np.zeros(Bh, dtype=np.int32); ch[0:nh:2] = int(cand_locs[0]); ch[1:nh:2] = int(cand_locs[1])
                                                wsh = np.ones(Bh, dtype=np.uint64)
                                                for k_i in range(k_hasty):
                                                    ws_h = np.uint64(es_h + k_i); wsh[2 * k_i] = ws_h; wsh[2 * k_i + 1] = ws_h
                                                olh = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); olh[:nh] = last_true_leave[None, :]
                                                rmh = np.full(Bh, mover, dtype=np.int32)
                                                sim_hasty.fork_crn_opp_leave_csr(
                                                    game_vec, sh_i, ch, wsh, olh, sort_by_equity=False, sort_moves=False
                                                )
                                                wph, _ = _run_hasty_to_end(sim_hasty, rmh, nh)
                                                y_hasty_01 = float(np.mean(wph[0:nh:2] - wph[1:nh:2]))

                                            # 10. Compute weighted Q vectors for all posterior arms (both halves + 16 nested blocks!)
                                            q_unif_a = (q_a @ w_unif_2k)
                                            q_unif_b = (q_b @ w_unif_2k)
                                            q_n2k_a = (q_a @ w_nml2_2k)
                                            q_n2k_b = (q_b @ w_nml2_2k)
                                            q_p2k_a = (q_a @ w_bma_2k)
                                            q_p2k_b = (q_b @ w_bma_2k)

                                            # 16 nested 128-particle block Q vectors!
                                            q_u128_a = np.empty((N_BLOCKS, m_here), dtype=np.float64)
                                            q_u128_b = np.empty((N_BLOCKS, m_here), dtype=np.float64)
                                            q_n128_a = np.empty((N_BLOCKS, m_here), dtype=np.float64)
                                            q_n128_b = np.empty((N_BLOCKS, m_here), dtype=np.float64)
                                            q_p128_a = np.empty((N_BLOCKS, m_here), dtype=np.float64)
                                            q_p128_b = np.empty((N_BLOCKS, m_here), dtype=np.float64)
                                            for bi in range(N_BLOCKS):
                                                sl = slice(bi * BLOCK_SIZE, (bi + 1) * BLOCK_SIZE)
                                                q_u128_a[bi] = q_a[:, sl].mean(axis=1)
                                                q_u128_b[bi] = q_b[:, sl].mean(axis=1)
                                                q_n128_a[bi] = q_a[:, sl] @ w_nml2_blk[bi]
                                                q_n128_b[bi] = q_b[:, sl] @ w_nml2_blk[bi]
                                                q_p128_a[bi] = q_a[:, sl] @ w_bma_blk[bi]
                                                q_p128_b[bi] = q_b[:, sl] @ w_bma_blk[bi]

                                            root_recs.append({
                                                "pair_idx": int(p_idx), "start_seat": int(start_seat),
                                                "ply": int(ply), "bag": int(bag_sz), "k_keep": int(k_keep),
                                                "m_cand": int(m_here),
                                                "h_leave": h_leave, "h_rack": h_rack,
                                                "lv_nml2_2k": lv_nml2_2k, "lv_nml2_jk": lv_nml2_jk,
                                                "lv_bma_2k": lv_bma_2k, "lv_bma_jk": lv_bma_jk,
                                                "rk_nml2_2k": rk_nml2_2k, "rk_nml2_jk": rk_nml2_jk,
                                                "rk_bma_2k": rk_bma_2k, "rk_bma_jk": rk_bma_jk,
                                                "ess_n2048": ess_n2048, "ess_p2048": ess_p2048,
                                                "ess_n128_mean": float(np.mean(ess_n128_l)),
                                                "ess_p128_mean": float(np.mean(ess_p128_l)),
                                                "q_ex_a": q_ex_a.tolist(), "q_ex_b": q_ex_b.tolist(),
                                                "q_u2k_a": q_unif_a.tolist(), "q_u2k_b": q_unif_b.tolist(),
                                                "q_n2k_a": q_n2k_a.tolist(), "q_n2k_b": q_n2k_b.tolist(),
                                                "q_p2k_a": q_p2k_a.tolist(), "q_p2k_b": q_p2k_b.tolist(),
                                                "q_u128_a": q_u128_a.tolist(), "q_u128_b": q_u128_b.tolist(),
                                                "q_n128_a": q_n128_a.tolist(), "q_n128_b": q_n128_b.tolist(),
                                                "q_p128_a": q_p128_a.tolist(), "q_p128_b": q_p128_b.tolist(),
                                                "q_u128_r768_a": q_u128_r768_a.tolist(), "q_u128_r768_b": q_u128_r768_b.tolist(),
                                                "q_n128_r768_a": q_n128_r768_a.tolist(), "q_n128_r768_b": q_n128_r768_b.tolist(),
                                                "q_p128_r768_a": q_p128_r768_a.tolist(), "q_p128_r768_b": q_p128_r768_b.tolist(),
                                                "ladder": ladder_out,
                                                "y_hasty_01": y_hasty_01,
                                            })

                                # Advance lagged v5 state cleanly
                                v5_p: dict = {}
                                v5_pol.infer(
                                    obs, prev_opp_vec, last_board_bef, last_pub_mv, last_sc, hist_zb.copy_array(),
                                    np.random.default_rng(inf_s + 7), out_params=v5_p, skip_sampling=True,
                                )
                                if int(last_pub_mv.move_type) == 0 and v5_p and "pi_logits" in v5_p and int(v5_p.get("k_keep", 0)) > 0:
                                    eff_sc = float(v5_p.get("eff_scale", 1.0))
                                    prev_v5_clean = {
                                        "pi_logits": v5_p["pi_logits"].detach().cpu().float().unsqueeze(0),
                                        "f_logits": (v5_p["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                                        "k_keep": int(v5_p["k_keep"]),
                                        "u_after": obs.unseen_counts[0].copy(),
                                        "eps": 0.0,
                                    }
                                else:
                                    prev_v5_clean = None
                            else:
                                skip_counts["opening_no_prev"] += 1

                            chosen_loc = (
                                int(search_pol.choose_move(
                                    game_vec, obs, csr, opp_posterior=opp_post_nml2,
                                    det_seed=_dseed("r27_zb", VAL_SEED, p_idx, start_seat, ply),
                                ))
                                if n_legal >= 2 else 0
                            )
                            chosen_flat_zb = lo + chosen_loc
                            last_zb_siu = csr_move_to_siu(
                                board_bef, blank_bef, csr, chosen_flat_zb, is_opponent_last_move=True
                            )
                            last_zb_score = int(csr.score[chosen_flat_zb])
                            has_prev = False
                            last_pub_mv = None
                            obs, csr = game_vec.step_obs_gen_csr(
                                np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                                sort_by_equity=False, sort_moves=False,
                            )
                        else:
                            cgp_bef = obs_to_cgp(
                                obs, env_idx=0, lexicon=mac_spec.lexicon,
                                last_move_siu=last_zb_siu, last_move_score=last_zb_score,
                            )
                            mac_seed = _dseed("r27_mac", VAL_SEED, p_idx, start_seat, ply)
                            mac_siu, _ = mac.choose_move(cgp_bef, spread_now=spread_now, bag_size=bag_sz, sim_seed=mac_seed)
                            chosen_loc = siu_move_to_csr_idx(mac_siu, board_bef, blank_bef, csr, env_idx=0) - lo
                            chosen_flat = lo + chosen_loc

                            mt_m = int(csr.move_type[chosen_flat])
                            mac_rack_bef = obs.my_rack[0].copy()
                            lv_m = csr.leave_counts[chosen_flat].copy()
                            if mt_m == 2:
                                lv_m = mac_rack_bef.copy()
                            last_true_leave = lv_m

                            prev_opp_vec.copy_slot_from(game_vec, 0, 0)
                            last_board_bef = board_bef.copy()
                            last_pub_mv = extract_public_opp_move(board_bef, bag_sz, csr, chosen_flat)
                            last_sc = int(csr.score[chosen_flat])
                            last_sp_bef = spread_now
                            has_prev = True

                            obs, csr = game_vec.step_obs_gen_csr(
                                np.array([chosen_loc], dtype=np.int32), auto_reply_policy=Policy.NONE,
                                sort_by_equity=False, sort_moves=False,
                            )
                            mt_o = int(last_pub_mv.move_type)
                            opp_rs_o = int(obs.opp_rack_size[0])
                            kk_o = (
                                max(0, opp_rs_o - min(int(last_pub_mv.bag_before), int(last_pub_mv.tiles_played)))
                                if mt_o == 0 else (max(0, 7 - int(last_pub_mv.tiles_played)) if mt_o == 1 else opp_rs_o)
                            )
                            hist_zb.push(last_pub_mv, last_sc, last_sp_bef, kk_o)
                        ply += 1

                if (pi_loc + 1) % max(1, len(pair_indices) // 2) == 0 or (pi_loc + 1) == len(pair_indices):
                    el = time.perf_counter() - t_w0
                    print(f"[W{worker_id:2d} GPU{gpu_id}] {pi_loc+1}/{len(pair_indices)}p | roots={len(root_recs)} | infer={mac.diag['infer_ran']} | {el/60.0:.1f}m", flush=True)
            mac_diag = dict(mac.diag)
    finally:
        sim_vec.close()
        sim_hasty.close()
        work_vec.close()
        game_vec.close()
        prev_opp_vec.close()
        eng.close()
    out_q.put((worker_id, root_recs, skip_counts, mac_diag))


def _pair_ci(vals_by_pair: dict[int, float], pair_ids: list[int], scale: float = 1.0) -> dict[str, float]:
    arr = np.array([vals_by_pair.get(p, 0.0) * scale for p in pair_ids], dtype=np.float64)
    m = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(m, 5), "ci95": round(1.96 * se, 5), "z": round(m / se, 2) if se > 1e-12 else 0.0}


def _center(q: np.ndarray) -> np.ndarray:
    return q - q.mean(axis=-1, keepdims=True)


def summarize_r27_gate0(recs: list[dict[str, Any]], pair_ids: list[int]) -> dict[str, Any]:
    """Compute Fable + Astra 6.3 R27.0 readouts, strictly clustered by seed pair."""
    n_roots = len(recs)
    n_zb_games = 2 * len(pair_ids)
    if n_roots == 0:
        return {"n_roots": 0}

    # --- 1. Stage 1: Information Survival Chain (Leave Bits -> Post-Draw Rack Bits + Entropy Denominators) ---
    def _info_stratum(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n_roots": 0}
        hl = np.array([r["h_leave"] for r in sub])
        hr = np.array([r["h_rack"] for r in sub])
        l_n = np.array([r["lv_nml2_jk"] for r in sub])
        l_p = np.array([r["lv_bma_jk"] for r in sub])
        r_n = np.array([r["rk_nml2_jk"] for r in sub])
        r_p = np.array([r["rk_bma_jk"] for r in sub])
        l_n2 = np.array([r["lv_nml2_2k"] for r in sub])
        l_p2 = np.array([r["lv_bma_2k"] for r in sub])
        r_n2 = np.array([r["rk_nml2_2k"] for r in sub])
        r_p2 = np.array([r["rk_bma_2k"] for r in sub])
        k5 = max(1, int(math.ceil(0.05 * len(sub))))
        return {
            "n_roots": len(sub),
            "h_leave_bits": round(float(hl.mean()), 4),
            "h_rack_bits": round(float(hr.mean()), 4),
            "leave_nml2_jk": round(float(l_n.mean()), 4),
            "leave_nml2_frac_H": round(float(l_n.mean() / max(1e-9, hl.mean())), 4),
            "leave_nml2_cvar5": round(float(np.sort(l_n2)[:k5].mean()), 4),
            "leave_bma_jk": round(float(l_p.mean()), 4),
            "leave_bma_frac_H": round(float(l_p.mean() / max(1e-9, hl.mean())), 4),
            "leave_bma_cvar5": round(float(np.sort(l_p2)[:k5].mean()), 4),
            "leave_delta_bma_nml2": round(float((l_p - l_n).mean()), 4),
            "rack_nml2_jk": round(float(r_n.mean()), 4),
            "rack_nml2_frac_H": round(float(r_n.mean() / max(1e-9, hr.mean())), 4),
            "rack_nml2_cvar5": round(float(np.sort(r_n2)[:k5].mean()), 4),
            "rack_bma_jk": round(float(r_p.mean()), 4),
            "rack_bma_frac_H": round(float(r_p.mean() / max(1e-9, hr.mean())), 4),
            "rack_bma_cvar5": round(float(np.sort(r_p2)[:k5].mean()), 4),
            "rack_delta_bma_nml2": round(float((r_p - r_n).mean()), 4),
            "rack_survival_ratio_nml2": round(float(r_n.mean() / max(1e-9, l_n.mean())), 4),
            "rack_survival_ratio_bma": round(float(r_p.mean() / max(1e-9, l_p.mean())), 4),
            "rack_delta_survival_ratio": round(float((r_p - r_n).mean() / max(1e-9, (l_p - l_n).mean())), 4),
            "ess_n128": round(float(np.mean([r["ess_n128_mean"] for r in sub])), 2),
            "ess_p128": round(float(np.mean([r["ess_p128_mean"] for r in sub])), 2),
            "ess_n2048": round(float(np.mean([r["ess_n2048"] for r in sub])), 2),
            "ess_p2048": round(float(np.mean([r["ess_p2048"] for r in sub])), 2),
        }

    info_chain = {
        "all_mid": _info_stratum(recs),
        "bag_15_28": _info_stratum([r for r in recs if 15 <= r["bag"] <= 28]),
        "bag_29_49": _info_stratum([r for r in recs if 29 <= r["bag"] <= 49]),
        "bag_50_plus": _info_stratum([r for r in recs if r["bag"] >= 50]),
    }
    for kk in range(1, 7):
        sub_k = [r for r in recs if r["k_keep"] == kk]
        if sub_k:
            info_chain[f"k_keep_{kk}"] = _info_stratum(sub_k)

    # --- 2. Stage 2 & 3: Centered Advantage MSE, Candidate-Gap MSE/Cov, Particle Noise S vs M, Internal Regret ---
    # All sums normalized per ZB player-game (/ 2.0 per pair -> exact pair-clustered CI!)
    arm_names = ["U2048", "N2048", "P2048", "U128_R768", "N128_R768", "P128_R768", "U128", "N128", "P128", "EXACT"]
    mse_by_pair = {a: {p: 0.0 for p in pair_ids} for a in arm_names}
    reg_by_pair = {a: {p: 0.0 for p in pair_ids} for a in arm_names}
    # Pairwise deltas vs NML2 (in bps/pg for regret, in 1e-6 WP^2 per root for MSE)
    dreg_p2k_n2k = {p: 0.0 for p in pair_ids}
    dreg_p128_r768 = {p: 0.0 for p in pair_ids}
    dreg_p128_n128 = {p: 0.0 for p in pair_ids}
    dreg_interact = {p: 0.0 for p in pair_ids}  # (reg(P2k)-reg(N2k)) - (reg(P128)-reg(N128)) -> negative means N=2048 rescues BMA!
    dreg_interact_r768 = {p: 0.0 for p in pair_ids}
    dmse_p2k_n2k = {p: 0.0 for p in pair_ids}
    dmse_p128_n128 = {p: 0.0 for p in pair_ids}

    # Astra candidate-gap (a0 - a1) metrics on (N128 vs P128) & (N2048 vs P2048)
    gap_G_ex_2k = {p: 0.0 for p in pair_ids}
    gap_G_ex_128 = {p: 0.0 for p in pair_ids}
    gap_G_hasty_2k = {p: 0.0 for p in pair_ids}
    gap_G_hasty_128 = {p: 0.0 for p in pair_ids}
    gap_cov_2k = {p: 0.0 for p in pair_ids}
    gap_cov_128 = {p: 0.0 for p in pair_ids}
    gap_S_128 = {p: 0.0 for p in pair_ids}  # systematic signal squared at N=128 (cross-block d_b1 * d_b2)
    gap_M_128 = {p: 0.0 for p in pair_ids}  # MC variance at N=128 (0.5 * (d_b1 - d_b2)^2)
    gap_S_2k = {p: 0.0 for p in pair_ids}   # split-half A*B systematic signal squared at N=2048
    gap_M_2k = {p: 0.0 for p in pair_ids}   # split-half continuation noise at N=2048

    # Per-root tail diagnostics (join per-root bit delta to regret delta!)
    root_diag: list[tuple[float, float, float]] = []  # (bit_delta_bma_nml2, reg_delta_2k, reg_delta_128)

    # Reveal ladder (keyed by j_rev)
    lad_stats: dict[int, dict[str, Any]] = {}

    for r in recs:
        p = int(r["pair_idx"])
        qea = np.asarray(r["q_ex_a"], dtype=np.float64)
        qeb = np.asarray(r["q_ex_b"], dtype=np.float64)
        aea, aeb = _center(qea), _center(qeb)

        def _score_arm(qa: np.ndarray, qb: np.ndarray) -> tuple[float, float]:
            """Debiased split-half centered-advantage MSE & cross-half internal regret (WP units)."""
            aa, ab = _center(qa), _center(qb)
            mse_deb = float(np.dot(aa - aea, ab - aeb))
            # Cross-half internal regret: choose on A, score on B (and vice versa!)
            c_a = int(np.argmax(qa)); c_b = int(np.argmax(qb))
            c_exa = int(np.argmax(qea)); c_exb = int(np.argmax(qeb))
            reg_ab = float(qeb[c_exa] - qeb[c_a])
            reg_ba = float(qea[c_exb] - qea[c_b])
            return mse_deb, 0.5 * (reg_ab + reg_ba)

        arms_2k = {
            "U2048": (np.asarray(r["q_u2k_a"]), np.asarray(r["q_u2k_b"])),
            "N2048": (np.asarray(r["q_n2k_a"]), np.asarray(r["q_n2k_b"])),
            "P2048": (np.asarray(r["q_p2k_a"]), np.asarray(r["q_p2k_b"])),
            "U128_R768": (np.asarray(r["q_u128_r768_a"]), np.asarray(r["q_u128_r768_b"])),
            "N128_R768": (np.asarray(r["q_n128_r768_a"]), np.asarray(r["q_n128_r768_b"])),
            "P128_R768": (np.asarray(r["q_p128_r768_a"]), np.asarray(r["q_p128_r768_b"])),
            "EXACT": (qea, qeb),
        }
        res_root: dict[str, tuple[float, float]] = {}
        for an, (qa, qb) in arms_2k.items():
            m_v, rg_v = _score_arm(qa, qb)
            mse_by_pair[an][p] += m_v
            reg_by_pair[an][p] += rg_v
            res_root[an] = (m_v, rg_v)

        # Average across all 16 nested 128-particle blocks for ultra-low variance N=128 estimate!
        for an, k_a, k_b in (("U128", "q_u128_a", "q_u128_b"), ("N128", "q_n128_a", "q_n128_b"), ("P128", "q_p128_a", "q_p128_b")):
            qa_bl = np.asarray(r[k_a], dtype=np.float64)
            qb_bl = np.asarray(r[k_b], dtype=np.float64)
            m_acc = 0.0; rg_acc = 0.0
            for bi in range(N_BLOCKS):
                mv, rgv = _score_arm(qa_bl[bi], qb_bl[bi])
                m_acc += mv; rg_acc += rgv
            m_acc /= N_BLOCKS; rg_acc /= N_BLOCKS
            mse_by_pair[an][p] += m_acc
            reg_by_pair[an][p] += rg_acc
            res_root[an] = (m_acc, rg_acc)

        dr_2k = res_root["P2048"][1] - res_root["N2048"][1]
        dr_128_r768 = res_root["P128_R768"][1] - res_root["N128_R768"][1]
        dr_128 = res_root["P128"][1] - res_root["N128"][1]
        dreg_p2k_n2k[p] += dr_2k
        dreg_p128_r768[p] += dr_128_r768
        dreg_p128_n128[p] += dr_128
        dreg_interact[p] += (dr_2k - dr_128)
        dreg_interact_r768[p] += (dr_2k - dr_128_r768)
        dmse_p2k_n2k[p] += (res_root["N2048"][0] - res_root["P2048"][0])  # >0 means P2048 has LOWER MSE
        dmse_p128_n128[p] += (res_root["N128"][0] - res_root["P128"][0])
        root_diag.append((float(r["lv_bma_2k"] - r["lv_nml2_2k"]), dr_2k, dr_128))

        # Astra paired candidate-gap diagnostics on frozen top-2 pair (a0 - a1)
        if int(r["m_cand"]) >= 2:
            ge_a = float(qea[0] - qea[1]); ge_b = float(qeb[0] - qeb[1])
            gn2k_a = float(arms_2k["N2048"][0][0] - arms_2k["N2048"][0][1])
            gn2k_b = float(arms_2k["N2048"][1][0] - arms_2k["N2048"][1][1])
            gp2k_a = float(arms_2k["P2048"][0][0] - arms_2k["P2048"][0][1])
            gp2k_b = float(arms_2k["P2048"][1][0] - arms_2k["P2048"][1][1])
            d2k_a = gp2k_a - gn2k_a; d2k_b = gp2k_b - gn2k_b
            yh = float(r["y_hasty_01"])
            # Exact realized MSE gain E[(Y - g_N)^2 - (Y - g_P)^2] using independent half target ge_b / yh!
            g_ex_2k = 0.5 * (
                ((ge_b - gn2k_a) ** 2 - (ge_b - gp2k_a) ** 2)
                + ((ge_a - gn2k_b) ** 2 - (ge_a - gp2k_b) ** 2)
            )
            g_h_2k = 0.5 * (
                ((yh - gn2k_a) ** 2 - (yh - gp2k_a) ** 2)
                + ((yh - gn2k_b) ** 2 - (yh - gp2k_b) ** 2)
            )
            gap_G_ex_2k[p] += float(g_ex_2k)
            gap_G_hasty_2k[p] += float(g_h_2k)
            # Cross-half covariance E[(g_P - g_N)(g_exact - g_N)] (strictly disjoint halves; note N=2048 shares particle bank)
            gap_cov_2k[p] += 0.5 * (d2k_a * (ge_b - gn2k_b) + d2k_b * (ge_a - gn2k_a))
            gap_S_2k[p] += (d2k_a * d2k_b)
            gap_M_2k[p] += 0.5 * ((d2k_a - d2k_b) ** 2)

            # Nested 128-particle block S vs M (8 independent adjacent pairs of 128-blocks!)
            qn128_a = np.asarray(r["q_n128_a"]); qn128_b = np.asarray(r["q_n128_b"])
            qp128_a = np.asarray(r["q_p128_a"]); qp128_b = np.asarray(r["q_p128_b"])
            gn128_a = qn128_a[:, 0] - qn128_a[:, 1]; gn128_b = qn128_b[:, 0] - qn128_b[:, 1]
            gp128_a = qp128_a[:, 0] - qp128_a[:, 1]; gp128_b = qp128_b[:, 0] - qp128_b[:, 1]
            d128_a = gp128_a - gn128_a; d128_b = gp128_b - gn128_b
            # Cross-block S and M (adjacent independent 128-blocks 2*k vs 2*k+1, averaged over halves A & B)
            s128 = 0.5 * (np.mean(d128_a[0::2] * d128_a[1::2]) + np.mean(d128_b[0::2] * d128_b[1::2]))
            m128 = 0.25 * (np.mean((d128_a[0::2] - d128_a[1::2]) ** 2) + np.mean((d128_b[0::2] - d128_b[1::2]) ** 2))
            gap_S_128[p] += float(s128)
            gap_M_128[p] += float(m128)
            # Realized N=128 MSE gain E[(Y - g_N128)^2 - (Y - g_P128)^2] using independent half target!
            g_ex_128_v = 0.5 * (
                np.mean((ge_b - gn128_a) ** 2 - (ge_b - gp128_a) ** 2)
                + np.mean((ge_a - gn128_b) ** 2 - (ge_a - gp128_b) ** 2)
            )
            g_h_128_v = 0.5 * (
                np.mean((yh - gn128_a) ** 2 - (yh - gp128_a) ** 2)
                + np.mean((yh - gn128_b) ** 2 - (yh - gp128_b) ** 2)
            )
            # Strictly independent cross-block AND cross-half covariance (zero shared baseline noise!)
            cov_128_v = 0.25 * (
                np.mean(d128_a[0::2] * (ge_b - gn128_b[1::2]))
                + np.mean(d128_a[1::2] * (ge_b - gn128_b[0::2]))
                + np.mean(d128_b[0::2] * (ge_a - gn128_a[1::2]))
                + np.mean(d128_b[1::2] * (ge_a - gn128_a[0::2]))
            )
            gap_G_ex_128[p] += float(g_ex_128_v)
            gap_G_hasty_128[p] += float(g_h_128_v)
            gap_cov_128[p] += float(cov_128_v)

        # Reveal ladder
        for jk_s, lv in r["ladder"].items():
            jk = int(jk_s)
            if jk not in lad_stats:
                lad_stats[jk] = {"n": 0, "bits_sum": 0.0, "h_sum": 0.0, "mse_u": 0.0, "mse_l": 0.0, "reg_u": 0.0, "reg_l": 0.0, "reg_n2k": 0.0, "reg_p2k": 0.0}
            qla = np.asarray(lv["q_a"], dtype=np.float64); qlb = np.asarray(lv["q_b"], dtype=np.float64)
            ml, rgl = _score_arm(qla, qlb)
            st = lad_stats[jk]
            st["n"] += 1
            st["bits_sum"] += float(lv["bits"])
            st["h_sum"] += float(r["h_leave"])
            st["mse_u"] += res_root["U2048"][0]
            st["mse_l"] += ml
            st["reg_u"] += res_root["U2048"][1]
            st["reg_l"] += rgl
            st["reg_n2k"] += res_root["N2048"][1]
            st["reg_p2k"] += res_root["P2048"][1]

    # Normalize T = E[||A_unif - A_exact||^2]
    T_tot = sum(mse_by_pair["U2048"].values())
    arms_summary: dict[str, Any] = {}
    for an in arm_names:
        m_tot = sum(mse_by_pair[an].values())
        info_frac = 1.0 - (m_tot / T_tot) if abs(T_tot) > 1e-12 else 0.0
        # Regret in bps per ZB player-game (/ 2.0 per pair * 1e4)
        reg_ci = _pair_ci(reg_by_pair[an], pair_ids, scale=0.5 * 1e4)
        # Regret reduction over U2048 (bps/pg)
        red_by_pair = {p: (reg_by_pair["U2048"][p] - reg_by_pair[an][p]) for p in pair_ids}
        red_ci = _pair_ci(red_by_pair, pair_ids, scale=0.5 * 1e4)
        arms_summary[an] = {
            "mse_per_root_e4": round((m_tot / n_roots) * 1e4, 4),
            "info_over_T": round(info_frac, 4),
            "internal_regret_bps_pg": reg_ci,
            "gain_over_unif_bps_pg": red_ci,
        }

    # Tail concentration check: sort roots by (lv_bma - lv_nml2) bit delta -> bottom 10% vs rest!
    root_diag.sort(key=lambda t: t[0])
    k10 = max(1, int(0.10 * len(root_diag)))
    bot10 = root_diag[:k10]
    top90 = root_diag[k10:]
    tail_conc = {
        "n_bot10": len(bot10),
        "bot10_mean_bit_delta": round(float(np.mean([t[0] for t in bot10])), 4),
        "bot10_reg_delta_2k_bps_pg": round(float(sum(t[1] for t in bot10) / n_zb_games * 1e4), 2),
        "top90_reg_delta_2k_bps_pg": round(float(sum(t[1] for t in top90) / n_zb_games * 1e4), 2),
        "bot10_reg_delta_128_bps_pg": round(float(sum(t[2] for t in bot10) / n_zb_games * 1e4), 2),
        "top90_reg_delta_128_bps_pg": round(float(sum(t[2] for t in top90) / n_zb_games * 1e4), 2),
    }

    ladder_summary: dict[str, Any] = {}
    for jk in sorted(lad_stats):
        st = lad_stats[jk]
        n_l = st["n"]
        ladder_summary[f"reveal_{jk}"] = {
            "n_roots": n_l,
            "mean_bits": round(st["bits_sum"] / n_l, 4),
            "frac_H": round(st["bits_sum"] / max(1e-9, st["h_sum"]), 4),
            "info_over_T": round(1.0 - st["mse_l"] / max(1e-12, st["mse_u"]), 4),
            "gain_over_unif_bps_per_root": round((st["reg_u"] - st["reg_l"]) / n_l * 1e4, 2),
            "nml2_gain_same_roots_bps_per_root": round((st["reg_u"] - st["reg_n2k"]) / n_l * 1e4, 2),
            "bma_gain_same_roots_bps_per_root": round((st["reg_u"] - st["reg_p2k"]) / n_l * 1e4, 2),
        }

    return {
        "n_pairs": len(pair_ids),
        "n_zb_games": n_zb_games,
        "n_roots": n_roots,
        "T_per_root_e4": round((T_tot / n_roots) * 1e4, 4),
        "info_survival_chain": info_chain,
        "arms": arms_summary,
        "causal_comparisons": {
            "note": "regret_delta < 0 means BMA beats NML2; interaction < 0 means N=2048 rescues BMA vs N=128",
            "regret_delta_P2048_minus_N2048_bps_pg": _pair_ci(dreg_p2k_n2k, pair_ids, scale=0.5 * 1e4),
            "regret_delta_P128_R768_minus_N128_R768_bps_pg": _pair_ci(dreg_p128_r768, pair_ids, scale=0.5 * 1e4),
            "regret_delta_P128_minus_N128_bps_pg": _pair_ci(dreg_p128_n128, pair_ids, scale=0.5 * 1e4),
            "regret_interaction_2048_minus_128_R768_bps_pg": _pair_ci(dreg_interact_r768, pair_ids, scale=0.5 * 1e4),
            "regret_interaction_2048_minus_128_bps_pg": _pair_ci(dreg_interact, pair_ids, scale=0.5 * 1e4),
            "mse_gain_P2048_over_N2048_e6_per_pg": _pair_ci(dmse_p2k_n2k, pair_ids, scale=0.5 * 1e6),
            "mse_gain_P128_over_N128_e6_per_pg": _pair_ci(dmse_p128_n128, pair_ids, scale=0.5 * 1e6),
            "gap_G_exact_2048_e6_per_pg": _pair_ci(gap_G_ex_2k, pair_ids, scale=0.5 * 1e6),
            "gap_G_exact_128_e6_per_pg": _pair_ci(gap_G_ex_128, pair_ids, scale=0.5 * 1e6),
            "gap_G_hasty_2048_e6_per_pg": _pair_ci(gap_G_hasty_2k, pair_ids, scale=0.5 * 1e6),
            "gap_G_hasty_128_e6_per_pg": _pair_ci(gap_G_hasty_128, pair_ids, scale=0.5 * 1e6),
            "gap_cov_2048_e6_per_pg": _pair_ci(gap_cov_2k, pair_ids, scale=0.5 * 1e6),
            "gap_cov_128_e6_per_pg": _pair_ci(gap_cov_128, pair_ids, scale=0.5 * 1e6),
            "particle_noise_S_128_e6_per_pg": _pair_ci(gap_S_128, pair_ids, scale=0.5 * 1e6),
            "particle_noise_M_128_e6_per_pg": _pair_ci(gap_M_128, pair_ids, scale=0.5 * 1e6),
            "particle_noise_S_2048_e6_per_pg": _pair_ci(gap_S_2k, pair_ids, scale=0.5 * 1e6),
            "particle_noise_M_2048_e6_per_pg": _pair_ci(gap_M_2k, pair_ids, scale=0.5 * 1e6),
        },
        "tail_concentration": tail_conc,
        "reveal_ladder": ladder_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed-offset", type=int, default=510000)
    ap.add_argument("--r-exact", type=int, default=512)
    ap.add_argument("--r-ladder", type=int, default=256)
    ap.add_argument("--k-hasty", type=int, default=512)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--macondo-threads", type=int, default=4)
    ap.add_argument("--out", type=str, default="runs/r27-gate0-belief-action-gap/r27_gate0_report.json")
    args = ap.parse_args()

    n_gpus = max(1, torch.cuda.device_count())
    n_w = min(args.workers, args.pairs)
    all_pairs = list(range(args.pairs))
    buckets = [all_pairs[i::n_w] for i in range(n_w)]

    print(f"=== R27 Gate 0 (R27.0): {args.pairs} pairs ({2*args.pairs} ZB games vs bestbot-infer), N={N_PARTICLES} ({N_BLOCKS}x{BLOCK_SIZE}), {n_w}w / {n_gpus} GPUs ===", flush=True)
    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    out_q: mp.Queue = ctx_mp.Queue()
    procs = [
        ctx_mp.Process(
            target=_worker,
            args=(wid, wid % n_gpus, buckets[wid], args.seed_offset, args.r_exact, args.r_ladder, args.k_hasty, args.search_threads, args.macondo_threads, out_q),
        )
        for wid in range(n_w)
    ]
    for p in procs:
        p.start()

    all_recs: list[dict[str, Any]] = []
    skip_agg: dict[str, int] = {}
    mac_diag_agg: dict[str, Any] = {"infer_ran": 0, "infer_skipped_noinfo": 0, "infer_skipped_other": 0, "infer_movetime_trunc": 0, "infer_sims_sum": 0, "modes": {}}
    done = 0
    while done < n_w:
        try:
            _, r, sk, md = out_q.get(timeout=5.0)
            all_recs.extend(r)
            for k, v in sk.items():
                skip_agg[k] = skip_agg.get(k, 0) + int(v)
            for k in ("infer_ran", "infer_skipped_noinfo", "infer_skipped_other", "infer_movetime_trunc", "infer_sims_sum"):
                mac_diag_agg[k] += int(md.get(k, 0))
            for mk, mv in md.get("modes", {}).items():
                mac_diag_agg["modes"][mk] = mac_diag_agg["modes"].get(mk, 0) + int(mv)
            done += 1
        except queue.Empty:
            for p in procs:
                if p.exitcode is not None and p.exitcode != 0:
                    for pp in procs:
                        if pp.is_alive():
                            pp.terminate()
                    raise RuntimeError(f"Worker exited with code {p.exitcode}")
    for p in procs:
        p.join()

    all_recs.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))
    summary = summarize_r27_gate0(all_recs, all_pairs)
    report = {
        "config": vars(args),
        "wall_sec": round(time.perf_counter() - t0, 1),
        "macondo_diag": mac_diag_agg,
        "skip_accounting": skip_agg,
        "summary": summary,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")

    print(f"\n=== DONE in {report['wall_sec']:.1f}s ({len(all_recs)} eligible midgame placement roots) -> {out_p} ===", flush=True)
    print(f"Skip accounting: {skip_agg}", flush=True)
    ic = summary["info_survival_chain"]["all_mid"]
    print(
        f"\n--- STAGE 1: INFORMATION SURVIVAL CHAIN (n={ic['n_roots']}) ---\n"
        f"  H_leave={ic['h_leave_bits']:.3f}b -> NML2={ic['leave_nml2_jk']:+.4f}b ({100*ic['leave_nml2_frac_H']:.1f}%H, CVaR5={ic['leave_nml2_cvar5']:+.2f}) | "
        f"BMA={ic['leave_bma_jk']:+.4f}b ({100*ic['leave_bma_frac_H']:.1f}%H, CVaR5={ic['leave_bma_cvar5']:+.2f}, d={ic['leave_delta_bma_nml2']:+.4f}b)\n"
        f"  H_rack ={ic['h_rack_bits']:.3f}b -> NML2={ic['rack_nml2_jk']:+.4f}b ({100*ic['rack_nml2_frac_H']:.1f}%H, surv={100*ic['rack_survival_ratio_nml2']:.1f}%) | "
        f"BMA={ic['rack_bma_jk']:+.4f}b ({100*ic['rack_bma_frac_H']:.1f}%H, surv={100*ic['rack_survival_ratio_bma']:.1f}%, d={ic['rack_delta_bma_nml2']:+.4f}b, d_surv={100*ic['rack_delta_survival_ratio']:.1f}%)\n"
        f"  ESS: N128={ic['ess_n128']:.1f}, P128={ic['ess_p128']:.1f} | N2048={ic['ess_n2048']:.1f}, P2048={ic['ess_p2048']:.1f}",
        flush=True,
    )
    print(f"\n--- STAGE 2 & 3: ACTION-VALUE ADVANTAGE MSE (Info/T) & INTERNAL REGRET (T={summary['T_per_root_e4']:.3f}e-4) ---", flush=True)
    for an, st in summary["arms"].items():
        rg = st["internal_regret_bps_pg"]; gn = st["gain_over_unif_bps_pg"]
        print(
            f"  {an:10s} | Info/T={100*st['info_over_T']:+6.2f}% | Regret={rg['mean']:+6.1f}±{rg['ci95']:5.1f} bps/pg | GainVsUnif={gn['mean']:+6.1f}±{gn['ci95']:5.1f} (z={gn['z']:+5.2f})",
            flush=True,
        )
    cc = summary["causal_comparisons"]
    print("\n--- CAUSAL COMPARISONS (BMA vs NML2 & N=128 vs N=2048) ---", flush=True)
    for k in (
        "regret_delta_P128_R768_minus_N128_R768_bps_pg",
        "regret_delta_P128_minus_N128_bps_pg",
        "regret_delta_P2048_minus_N2048_bps_pg",
        "regret_interaction_2048_minus_128_R768_bps_pg",
        "regret_interaction_2048_minus_128_bps_pg",
        "gap_G_exact_128_e6_per_pg",
        "gap_G_exact_2048_e6_per_pg",
        "gap_G_hasty_128_e6_per_pg",
        "gap_G_hasty_2048_e6_per_pg",
        "gap_cov_128_e6_per_pg",
        "gap_cov_2048_e6_per_pg",
        "particle_noise_S_128_e6_per_pg",
        "particle_noise_M_128_e6_per_pg",
        "particle_noise_S_2048_e6_per_pg",
        "particle_noise_M_2048_e6_per_pg",
    ):
        v = cc[k]
        print(f"  {k:44s}: {v['mean']:+9.2f} ± {v['ci95']:7.2f} (z={v['z']:+5.2f})", flush=True)
    print(f"\n--- TAIL CONCENTRATION (bottom 10% bit delta vs top 90%) ---\n  {summary['tail_concentration']}", flush=True)
    print("\n--- REVEAL LADDER ---", flush=True)
    for lk, lv in summary["reveal_ladder"].items():
        print(f"  {lk:10s} (n={lv['n_roots']:4d}): bits={lv['mean_bits']:+.3f} ({100*lv['frac_H']:4.1f}%H) | Info/T={100*lv['info_over_T']:+5.1f}% | gain/root={lv['gain_over_unif_bps_per_root']:+5.2f} vs N2k={lv['nml2_gain_same_roots_bps_per_root']:+5.2f}, P2k={lv['bma_gain_same_roots_bps_per_root']:+5.2f}", flush=True)


if __name__ == "__main__":
    main()
