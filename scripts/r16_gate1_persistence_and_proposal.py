#!/usr/bin/env python3
"""Rung 16 Gate 1 — Proposal-Noise Audit + Persistent Sharpness & Lapse Kill-Gate (Zero Training).

Answers two cleanly separated questions on frozen dev populations (NEVER touching `human_sealed_test`!):
  Part A — Proposal-Noise Audit (Fable):
    On `macondo_eval` (48g), `human_dev` (75g), and `ALLETEN` Ply 21 (diagnostic fixture only),
    evaluates `ZeroPriorLogitBMAInferrer` at `N in {128, 512, 2048}` proposals on the EXACT same
    turns to test whether `effective_beta`, `tier_weights`, `ESS`, or leave-bits drift with `N`.
    If `effective_beta` drifts up strongly with `N`, under-inference is MC proposal noise, not
    missing persistence!

  Part B — Marginal-Preserving Persistence + Lapse (Astra 6.3) & 2-Level Type Mixture (Fable):
    Using `BETA_GRID_9 = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)` (adding `beta=0.0`
    uniform over legal moves per Fable) across all 5 dev populations (`sp_as10_eval`, `sp_greedy_eval`,
    `sp_vocab_eval`, `macondo_eval`, `human_dev`):
      1. `stateless_q_pure_def`: shipped 8-tier baseline (`beta >= 0.5`, `eps_def = 0.2585`)
      2. `stateless_9tier`: 9-tier stateless (`beta >= 0.0`, `eps_def = 0.2585`)
      3. `astra_persist_lapse`: marginal-preserving persistent component `J_g` with per-turn lapse
         `p(a_t | R_t, J_g=j) = (1 - eps_t) p_j + eps_t * p_bar` (`eps_t in [0, 1]` fit strictly
         by 5-fold game-grouped CV on action evidence! `eps_t = 1` = exact stateless BMA).
         Includes a **shuffled-history negative control** (shuffling turn order across games within
         each population to verify persistence comes from within-game consistency!).
      4. `fable_type_em`: 2-level persistent game-type mixture `k_t ~ pi_z` (`Z in {2, 3}` types),
         fit strictly by EM on action evidence ONLY (zero true racks used during fitting!), evaluated
         causally turn-by-turn out-of-fold.
      5. `pop_oracle_pi_ceiling`: cross-fitted population-oracle `pi_P` (upper bound on ANY
         persistent skill filter knowing the opponent population from turn 1!).

Reports paired per-game `Delta bits` vs `stateless_q_pure_def` with game-cluster bootstrap 95% CIs
and `CVaR5`, separately for every population (plus `ALLETEN` Ply 21 diagnostic only).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize_scalar

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_nigel_elbbarcs as elb  # noqa: E402
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
import r14_qfull_bma_ablations as r14a  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import DEFAULT_LOGIT_Q_DEFENSIVE_EPS, ZeroPriorLogitBMAInferrer, extract_public_opp_move  # noqa: E402

INV_LN2 = 1.0 / math.log(2.0)
BETA_GRID_9 = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float64)


def _lse(a: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    res = m + np.log(np.sum(np.exp(np.clip(a - m, -700.0, 0.0)), axis=axis, keepdims=True))
    return np.squeeze(res, axis=axis)


def _eval_turn_multi_n(
    *,
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    obs_after,
    public_move,
    true_leave: np.ndarray,
    q_pol: NeuralQPolicy,
    n_list: tuple[int, ...],
    rng: np.random.Generator,
) -> dict[str, Any] | None:
    """Compute exact 9-tier `(lr, ev)` at `max(n_list)` proposals (and optional sub-prefix `N`s for Part A!)."""
    bag_after = int(obs_after.bag_size[0])
    if bag_after < 1 or public_move.move_type != 0 or public_move.placed_counts is None:
        return None
    opp_rs = int(obs_after.opp_rack_size[0])
    k_keep = max(0, opp_rs - min(int(public_move.bag_before), int(public_move.tiles_played)))
    if k_keep <= 0 or int(true_leave.sum()) != k_keep:
        return None
    unseen = obs_after.unseen_counts[0].copy()
    if np.any(true_leave > unseen):
        return None

    n_max = max(n_list)
    n_dist = g2b._count_distinct_multiset_leaves(unseen, k_keep)
    exact_flag = 0 < n_dist <= 128
    if exact_flag:
        uniq_lvs = g2b._enumerate_multiset_leaves(unseen, k_keep)
        log_q_w_max = g2b._log_p0_leaves(uniq_lvs, unseen, k_keep)
        raw_idx = None
    else:
        pool_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.int32), unseen.astype(np.int32))
        n_pool = int(pool_tiles.size)
        if n_pool < k_keep:
            return None
        raw_lvs = np.zeros((n_max, ALPHABET_SIZE), dtype=np.uint8)
        for s_i in range(n_max):
            pick = pool_tiles[rng.choice(n_pool, size=k_keep, replace=False)]
            raw_lvs[s_i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs, inv_idx, counts = np.unique(raw_lvs, axis=0, return_inverse=True, return_counts=True)
        log_q_w_max = np.log(counts.astype(np.float64)) - math.log(float(n_max))
        raw_idx = inv_idx

    U = int(uniq_lvs.shape[0])
    if U == 0:
        return None
    placed = public_move.placed_counts.astype(np.uint8)
    all_leaves = np.vstack([uniq_lvs, true_leave[None, :]])
    all_racks = all_leaves + placed[None, :]
    M_tot = U + 1

    # Score in fixed-size chunks matching `work_vec.batch_size` (zero per-U cuDNN autotune!)
    B_w = int(work_vec.batch_size)
    K_b = int(BETA_GRID_9.size)
    lp = np.full((K_b, M_tot), -1e9, dtype=np.float64)

    for st in range(0, M_tot, B_w):
        en = min(st + B_w, M_tot)
        nu = en - st
        src_idx = np.full((B_w,), -1, dtype=np.int32)
        src_idx[:nu] = 0
        racks_pad = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8)
        racks_pad[:nu] = all_racks[st:en]
        obs_inf, csr_inf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks_pad, sort_by_equity=False, sort_moves=False
        )
        with torch.inference_mode():
            _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(
                obs_inf, csr_inf, np.arange(B_w, dtype=np.int32)
            )
        q_wp = q_wp_t.cpu().numpy().astype(np.float64)
        offs = csr_inf.move_offsets
        for loc_i in range(nu):
            g_i = st + loc_i
            lo, hi = int(offs[loc_i]), int(offs[loc_i + 1])
            if hi <= lo:
                continue
            m_loc = _match_placement_in_csr(csr_inf, lo, hi, public_move)
            if m_loc < 0:
                continue
            seg_q = np.clip(q_wp[lo:hi], 1e-4, 1.0 - 1e-4)
            lgt = np.log(seg_q / (1.0 - seg_q))
            best_l = float(np.max(lgt))
            act_l = float(lgt[m_loc])
            diff_l = lgt - best_l
            act_dl = act_l - best_l
            for bi, b in enumerate(BETA_GRID_9):
                if b == 0.0:
                    lp[bi, g_i] = -math.log(float(hi - lo))
                else:
                    lse_b = float(np.log(np.sum(np.exp(np.clip(b * diff_l, -700.0, 0.0)))))
                    lp[bi, g_i] = b * act_dl - lse_b

    if lp[1, U] <= -1e8:
        return None

    log_jac = g2b._log_rack_leave_jacobian(all_leaves, placed)
    log_jac_u = log_jac[:U]
    log_jac_t = float(log_jac[U])

    def _stats_for_log_w(log_qw: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        lj = log_qw[mask] + log_jac_u[mask]
        lz_j = float(_lse(lj, axis=0))
        lr = np.zeros((K_b,), dtype=np.float64)
        ev = np.zeros((K_b,), dtype=np.float64)
        ess_b = np.zeros((K_b,), dtype=np.float64)
        for bi in range(K_b):
            log_num = log_jac_t + lp[bi, U]
            lj_l = lj + lp[bi, :U][mask]
            log_den = float(_lse(lj_l, axis=0))
            lr[bi] = log_num - log_den
            ev[bi] = log_den - lz_j
            w_t = np.exp(np.clip(lj_l - log_den, -700.0, 0.0))
            w_t /= max(float(w_t.sum()), 1e-30)
            ess_b[bi] = float(1.0 / max(float(np.sum(w_t * w_t)), 1e-30))
        # Compute 8-tier (beta >= 0.5) stateless effective_beta & bits
        ev8 = ev[1:]
        w8 = np.exp(np.clip(ev8 - float(_lse(ev8)), -700.0, 0.0))
        w8 /= float(w8.sum())
        eff_b = float(np.dot(w8, BETA_GRID_9[1:]))
        # Defensive mixture leave ratio
        eps_d = DEFAULT_LOGIT_Q_DEFENSIVE_EPS
        r8 = float(np.dot(w8, np.exp(np.clip(lr[1:], -700.0, 700.0))))
        bits_def = math.log2((1.0 - eps_d) * r8 + eps_d)
        return {
            "lr": lr.tolist(),
            "ev": ev.tolist(),
            "ess_tiers": [round(float(x), 2) for x in ess_b],
            "eff_beta8": round(eff_b, 4),
            "bits_def8": round(bits_def, 5),
        }

    # Always compute stats at `n_max`, plus nested prefix `N`s if requested
    by_n: dict[str, Any] = {}
    for n_sub in n_list:
        if exact_flag or n_sub >= n_max:
            mask = np.ones((U,), dtype=bool)
            by_n[str(n_sub)] = _stats_for_log_w(log_q_w_max, mask)
        else:
            assert raw_idx is not None
            cnt_sub = np.bincount(raw_idx[:n_sub], minlength=U)
            mask = cnt_sub > 0
            log_w_sub = np.full((U,), -1e9, dtype=np.float64)
            log_w_sub[mask] = np.log(cnt_sub[mask].astype(np.float64)) - math.log(float(n_sub))
            by_n[str(n_sub)] = _stats_for_log_w(log_w_sub, mask)

    main_s = by_n[str(n_max)]
    return {
        "bag": bag_after,
        "k_keep": k_keep,
        "exact": exact_flag,
        "lr": main_s["lr"],
        "ev": main_s["ev"],
        "by_n": {k: {"eff_beta8": v["eff_beta8"], "bits_def8": v["bits_def8"], "ess_b32": v["ess_tiers"][7], "ess_b64": v["ess_tiers"][8]} for k, v in by_n.items()},
    }


def _collect_worker(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    gpu_id = int(cfg["gpu_id"])
    pop = str(cfg["pop"])
    items = cfg["items"]
    n_list = tuple(int(x) for x in cfg["n_list"])
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)

    rel = load_release_defaults(cfg["weights_dir"], preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_pol = None
    if pop.startswith("sp_"):
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            top_k=12, device=device, use_bf16=True, compile_models=False, num_threads=2,
        )

    games_out: list[dict[str, Any]] = []
    try:
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec,
            VecGameEnv(ctx, batch_size=256, num_threads=2) as work_vec,
        ):
            for it in items:
                turns_out: list[dict[str, Any]] = []
                if pop.startswith("sp_"):
                    seed = int(it)
                    rng = np.random.default_rng(seed * 97 + 13)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed & 1], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    salt = int(rng.integers(1, 2**31 - 1))
                    vkeep = float(rng.uniform(0.35, 0.85))
                    ply = 0
                    while int(obs.game_over[0]) == 0 and ply < 80:
                        seat = int(obs.player_on_turn[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if seat == 0:
                            assert as_pol is not None
                            _, cl, _, _, _ = as_pol.score_top_k(obs, csr, np.array([True]), top_k=12)
                            act = int(cl[0, 0])
                            obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                        else:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            if pop.startswith("sp_as10"):
                                assert as_pol is not None
                                _, cl, _, _, _ = as_pol.score_top_k(obs, csr, np.array([True]), top_k=12)
                                act = int(cl[0, 0])
                            elif pop.startswith("sp_greedy"):
                                act = int(np.argmax(csr.score[lo:hi]))
                            else:
                                with torch.inference_mode():
                                    _, qwp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32))
                                    qwp = qwp_t.cpu().numpy().astype(np.float64)
                                tiles_seg = csr.tiles[lo:hi].astype(np.int64)
                                h_w = ((tiles_seg * np.arange(1, tiles_seg.shape[1] + 1, dtype=np.int64)[None, :]).sum(axis=1) * 2654435761 + salt) & 0xFFFFFFFF
                                known = (h_w.astype(np.float64) / float(0xFFFFFFFF)) < vkeep
                                known |= (csr.move_type[lo:hi] != 0) | (csr.tiles_played[lo:hi] <= 2)
                                if not np.any(known):
                                    known[:] = True
                                k_idx = np.flatnonzero(known)
                                if rng.random() < 0.20:
                                    scs = csr.score[lo + k_idx].astype(np.float64)
                                    bsc = float(math.exp(rng.uniform(math.log(0.05), math.log(0.4))))
                                    x = np.clip((scs - scs.max()) * bsc, -60.0, 0.0)
                                    p = np.exp(x); p /= p.sum()
                                    act = int(k_idx[int(rng.choice(k_idx.size, p=p))])
                                else:
                                    wpc = np.clip(qwp[k_idx], 1e-4, 1.0 - 1e-4)
                                    lgt = np.log(wpc / (1.0 - wpc))
                                    bt = float(math.exp(rng.uniform(math.log(1.0), math.log(32.0))))
                                    x = np.clip((lgt - lgt.max()) * bt, -60.0, 0.0)
                                    p = np.exp(x); p /= p.sum()
                                    act = int(k_idx[int(rng.choice(k_idx.size, p=p))])
                            mi = lo + act
                            bt_bef = obs.board_tiles[0].copy()
                            rk_bef = obs.my_rack[0].copy()
                            pub = extract_public_opp_move(bt_bef, int(obs.bag_size[0]), csr, mi)
                            lv_true = (rk_bef.astype(np.int32) - pub.placed_counts.astype(np.int32)).clip(min=0).astype(np.uint8) if (pub.move_type == 0 and pub.placed_counts is not None) else rk_bef.copy()
                            obs, csr = vec.step_obs_gen_csr(np.array([act], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                            if int(obs.game_over[0]) == 0 and pub.move_type == 0:
                                rec = _eval_turn_multi_n(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol, n_list=n_list, rng=rng,
                                )
                                if rec is not None:
                                    turns_out.append(rec)
                        ply += 1
                    games_out.append({"game_id": f"{pop}_{seed}", "turns": turns_out})

                elif pop == "macondo_eval":
                    seed = int(it["seed"])
                    g = it["game"]
                    start_seat = int(g["start_seat"])
                    rng = np.random.default_rng(seed * 131 + start_seat * 7 + 19)
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    for t in g["turns"]:
                        if bool(obs.game_over[0]):
                            break
                        lo = int(csr.move_offsets[0])
                        board_before = obs.board_tiles[0].copy()
                        blank_before = obs.board_is_blank[0].copy()
                        rack_before = obs.my_rack[0].copy()
                        mi = siu_move_to_csr_idx(str(t["siu_move"]), board_before, blank_before, csr, env_idx=0)
                        if mi < lo:
                            break
                        ml = mi - lo
                        if int(t["mover"]) == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                            lv_true = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                            if not bool(obs.game_over[0]) and pub.move_type == 0:
                                rec = _eval_turn_multi_n(
                                    work_vec=work_vec, prev_vec=prev_vec, obs_after=obs,
                                    public_move=pub, true_leave=lv_true, q_pol=q_pol, n_list=n_list, rng=rng,
                                )
                                if rec is not None:
                                    turns_out.append(rec)
                        else:
                            obs, csr = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                    games_out.append({"game_id": str(it["gid"]), "turns": turns_out})

                elif pop == "human_dev":
                    gcg_path = Path(str(it))
                    gcg_text = gcg_path.read_text(encoding="utf-8", errors="replace")
                    headers, raw_turns = elb._clean_gcg_lines(gcg_text)
                    ok_rep, _, states = elb._replay_game_states(headers, raw_turns, ctx)
                    if not ok_rep or len(states) < 4:
                        continue
                    rng = np.random.default_rng((hash(gcg_path.name) & 0xFFFFFFFF) + 31)
                    bt_cur = np.zeros((15, 15), dtype=np.uint8)
                    bb_cur = np.zeros((15, 15), dtype=np.uint8)
                    for idx_s, st_tr in enumerate(states):
                        seat = int(st_tr["seat"])
                        nxt_opp_rack = (
                            str(states[idx_s + 1]["my_rack"])
                            if (idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 1 - seat)
                            else ""
                        )
                        if not nxt_opp_rack:
                            break
                        cgp = elb._cgp_from_board_racks(
                            bt_cur, bb_cur, str(st_tr["my_rack"]), nxt_opp_rack,
                            int(st_tr["my_score"]), int(st_tr["opp_score"]), int(st_tr["consec"]),
                        )
                        try:
                            vec.load_cgp(cgp, slot=0, turn_number=idx_s)
                        except Exception:
                            break
                        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ml = int(st_tr["played_ml"])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        if ml < 0 or ml >= (hi - lo):
                            break
                        mi = lo + ml
                        board_before = obs.board_tiles[0].copy()
                        rack_before = obs.my_rack[0].copy()
                        if seat == 1:
                            prev_vec.copy_slot_from(vec, 0, 0)
                            pub = extract_public_opp_move(board_before, int(obs.bag_size[0]), csr, mi)
                            true_leave = (rack_before.astype(np.int32) - (pub.placed_counts.astype(np.int32) if pub.placed_counts is not None else 0)).clip(min=0).astype(np.uint8)
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                            if idx_s + 1 < len(states) and int(states[idx_s + 1]["seat"]) == 0 and not bool(obs_a.game_over[0]):
                                st_us = states[idx_s + 1]
                                opp_r_next = (
                                    str(states[idx_s + 2]["my_rack"])
                                    if (idx_s + 2 < len(states) and int(states[idx_s + 2]["seat"]) == 1)
                                    else ""
                                )
                                if not opp_r_next:
                                    break
                                cgp_us = elb._cgp_from_board_racks(
                                    bt_cur, bb_cur, str(st_us["my_rack"]), opp_r_next,
                                    int(st_us["my_score"]), int(st_us["opp_score"]), int(st_us["consec"]),
                                )
                                try:
                                    vec.load_cgp(cgp_us, slot=0, turn_number=idx_s + 1)
                                    obs_us, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                                except Exception:
                                    break
                                if pub.move_type == 0:
                                    rec = _eval_turn_multi_n(
                                        work_vec=work_vec, prev_vec=prev_vec, obs_after=obs_us,
                                        public_move=pub, true_leave=true_leave, q_pol=q_pol, n_list=n_list, rng=rng,
                                    )
                                    if rec is not None:
                                        turns_out.append(rec)
                        else:
                            obs_a, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                            bt_cur = obs_a.board_tiles[0].copy()
                            bb_cur = obs_a.board_is_blank[0].copy()
                    if turns_out:
                        games_out.append({"game_id": gcg_path.name, "turns": turns_out})
    finally:
        if as_pol is not None:
            as_pol.close()
        ctx.close()
    return games_out


def _game_cluster_paired_ci(
    game_bits_a: list[list[float]],
    game_bits_b: list[list[float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired turn-weighted mean delta (A - B) + game-cluster bootstrap 95% CI + CVaR5 of A."""
    rng = np.random.default_rng(seed)
    n_g = len(game_bits_a)
    arr_a = [np.asarray(g, dtype=np.float64) for g in game_bits_a if len(g) > 0]
    arr_b = [np.asarray(g, dtype=np.float64) for g in game_bits_b if len(g) > 0]
    n_g = len(arr_a)
    flat_a = np.concatenate(arr_a)
    flat_b = np.concatenate(arr_b)
    mean_a = float(flat_a.mean())
    mean_b = float(flat_b.mean())
    cvar5_a = float(np.sort(flat_a)[: max(1, int(0.05 * flat_a.size))].mean())
    sums_d = np.array([(a - b).sum() for a, b in zip(arr_a, arr_b)], dtype=np.float64)
    cnts = np.array([a.size for a in arr_a], dtype=np.float64)
    deltas = np.empty((n_boot,), dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n_g, size=n_g)
        deltas[bi] = sums_d[idx].sum() / max(cnts[idx].sum(), 1.0)
    return {
        "mean_bits": round(mean_a, 4),
        "delta_vs_base": round(mean_a - mean_b, 4),
        "ci95_lo": round(float(np.percentile(deltas, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(deltas, 97.5)), 4),
        "cvar5": round(cvar5_a, 4),
        "n_games": n_g,
        "n_turns": int(flat_a.size),
    }


def _score_game_stateless(turns: list[dict[str, Any]], pi: np.ndarray, eps_def: float, use_beta0: bool) -> tuple[list[float], float]:
    """Return `(turn_bits, total_action_log_ev)` under fixed tier prior `pi`."""
    sl = slice(0, 9) if use_beta0 else slice(1, 9)
    log_pi = np.log(np.clip(pi[sl], 1e-12, 1.0))
    bits = []
    act_ev_sum = 0.0
    for t in turns:
        lr = np.asarray(t["lr"][sl], dtype=np.float64)
        ev = np.asarray(t["ev"][sl], dtype=np.float64)
        lpost = log_pi + ev
        lz = float(_lse(lpost))
        act_ev_sum += lz
        w = np.exp(np.clip(lpost - lz, -700.0, 0.0))
        w /= float(w.sum())
        r_bma = float(np.dot(w, np.exp(np.clip(lr, -700.0, 700.0))))
        bits.append(math.log2((1.0 - eps_def) * r_bma + eps_def))
    return bits, act_ev_sum


def _score_game_astra_persist_lapse(
    turns: list[dict[str, Any]],
    eps_lapse: float,
    eps_def: float,
    use_beta0: bool = False,
) -> tuple[list[float], float]:
    """Astra 6.3's marginal-preserving persistent `beta` + per-turn lapse:
      p(a_t | R_t, J_g=j) = (1 - eps_lapse) * p_j(a_t | R_t) + eps_lapse * p_bar(a_t | R_t)
    Notice `sum_j w_j p(a_t | R_t, J_g=j) == p_bar(a_t | R_t)` identically for ANY `eps_lapse in [0, 1]`!
    - `eps_lapse = 1.0`: exact stateless BMA!
    - `eps_lapse = 0.0`: fully persistent `beta`!
    """
    sl = slice(0, 9) if use_beta0 else slice(1, 9)
    K = 9 if use_beta0 else 8
    w0 = np.full((K,), 1.0 / K, dtype=np.float64)
    log_w = np.log(w0)
    bits = []
    act_ev_sum = 0.0
    for t in turns:
        lr = np.asarray(t["lr"][sl], dtype=np.float64)
        ev = np.asarray(t["ev"][sl], dtype=np.float64)
        # Stateless marginal `p_bar` evidence and leave ratio
        ev_bar = float(_lse(np.log(w0) + ev))
        w_bar = np.exp(np.clip(np.log(w0) + ev - ev_bar, -700.0, 0.0))
        w_bar /= float(w_bar.sum())
        r_bar = float(np.dot(w_bar, np.exp(np.clip(lr, -700.0, 700.0))))

        # Per-component marginal evidence: log((1-e)*exp(ev_j) + e*exp(ev_bar))
        if eps_lapse >= 1.0 - 1e-12:
            ev_mix = np.full((K,), ev_bar, dtype=np.float64)
            r_j = np.full((K,), r_bar, dtype=np.float64)
        elif eps_lapse <= 1e-12:
            ev_mix = ev
            r_j = np.exp(np.clip(lr, -700.0, 700.0))
        else:
            t1 = math.log(1.0 - eps_lapse) + ev
            t2 = math.log(eps_lapse) + ev_bar
            ev_mix = np.logaddexp(t1, t2)
            # Posterior leave ratio conditional on J_g=j:
            # P(L_true | a_t, J_g=j) / P_0(L_true) = [ (1-e) exp(ev_j + lr_j) + e exp(ev_bar) * r_bar ] / exp(ev_mix_j)
            w_nonlapse = np.exp(np.clip(t1 - ev_mix, -700.0, 0.0))
            w_lapse = 1.0 - w_nonlapse
            r_j = w_nonlapse * np.exp(np.clip(lr, -700.0, 700.0)) + w_lapse * r_bar

        # Causal Bayes update of P(J_g = j | H_t)
        lpost = log_w + ev_mix
        lz = float(_lse(lpost))
        act_ev_sum += lz
        log_w = lpost - lz
        w_post = np.exp(np.clip(log_w, -700.0, 0.0))
        w_post /= float(w_post.sum())
        r_tot = float(np.dot(w_post, r_j))
        bits.append(math.log2((1.0 - eps_def) * r_tot + eps_def))
    return bits, act_ev_sum


def _fit_fable_type_em(train_games: list[dict[str, Any]], n_types: int, n_iter: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Fit Fable's 2-level persistent game-type mixture `k_t ~ pi_z` over 9 tiers by EM on ACTION EVIDENCE ONLY
    (zero true leaves used!)."""
    K = 9
    rng = np.random.default_rng(1234 + n_types)
    # Initialize types symmetrically across low/mid/high sharpness
    pi_z = np.zeros((n_types, K), dtype=np.float64)
    for z in range(n_types):
        ctr = (z + 0.5) * (K - 1) / n_types
        raw = np.exp(-0.5 * ((np.arange(K) - ctr) / 1.5) ** 2) + 0.05
        pi_z[z] = raw / raw.sum()
    p_z = np.full((n_types,), 1.0 / n_types, dtype=np.float64)

    game_evs = [np.array([t["ev"] for t in g["turns"]], dtype=np.float64) for g in train_games if g["turns"]]
    for _ in range(n_iter):
        log_pz = np.log(np.clip(p_z, 1e-12, 1.0))
        log_piz = np.log(np.clip(pi_z, 1e-12, 1.0))
        new_pz = np.full((n_types,), 1e-6, dtype=np.float64)
        new_piz = np.full((n_types, K), 1e-4, dtype=np.float64)  # tiny Laplace floor
        for ev_g in game_evs:
            # ev_g: [T, K]
            # Per-type turn log-ev: log sum_k pi_z[z, k] exp(ev[t, k]) -> [Z, T]
            lt = log_piz[:, None, :] + ev_g[None, :, :]  # [Z, T, K]
            lse_zt = _lse(lt, axis=2)  # [Z, T]
            lg_z = log_pz + lse_zt.sum(axis=1)  # [Z]
            lg_z -= float(_lse(lg_z))
            rz = np.exp(np.clip(lg_z, -700.0, 0.0))  # [Z]
            rz /= float(rz.sum())
            new_pz += rz
            # Per-turn tier responsibilities [Z, T, K]
            rk = np.exp(np.clip(lt - lse_zt[:, :, None], -700.0, 0.0))
            new_piz += (rz[:, None] * rk.sum(axis=1))
        p_z = new_pz / new_pz.sum()
        pi_z = new_piz / new_piz.sum(axis=1, keepdims=True)
    return p_z, pi_z


def _score_game_fable_types(turns: list[dict[str, Any]], p_z: np.ndarray, pi_z: np.ndarray, eps_def: float) -> tuple[list[float], float]:
    """Causal online filtering over Fable's persistent game types `z` (`k_t ~ pi_z`)."""
    log_pz = np.log(np.clip(p_z, 1e-12, 1.0))
    log_piz = np.log(np.clip(pi_z, 1e-12, 1.0))
    bits = []
    act_ev_sum = 0.0
    for t in turns:
        lr = np.asarray(t["lr"], dtype=np.float64)
        ev = np.asarray(t["ev"], dtype=np.float64)
        # Turn marginal evidence per type z: [Z, K] -> [Z]
        lt = log_piz + ev[None, :]
        lse_z = _lse(lt, axis=1)  # [Z]
        lpost_z = log_pz + lse_z
        lz = float(_lse(lpost_z))
        act_ev_sum += lz
        log_pz = lpost_z - lz
        wz = np.exp(np.clip(log_pz, -700.0, 0.0))
        wz /= float(wz.sum())
        # Marginal tier weights at turn t: sum_z w_z * P(k_t | z, a_t)
        wk_z = np.exp(np.clip(lt - lse_z[:, None], -700.0, 0.0))
        wk = (wz[:, None] * wk_z).sum(axis=0)
        wk /= float(wk.sum())
        r_bma = float(np.dot(wk, np.exp(np.clip(lr, -700.0, 700.0))))
        bits.append(math.log2((1.0 - eps_def) * r_bma + eps_def))
    return bits, act_ev_sum


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.3/nwl23")
    ap.add_argument("--macondo-traces", default="artifacts/r13/phase1a_traces.jsonl")
    ap.add_argument("--n-sp", type=int, default=64)
    ap.add_argument("--n-macondo", type=int, default=64)
    ap.add_argument("--out", default="runs/r16-gate1-persistence-proposal/report.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]

    # Strictly preserve R14's exact sealed split (ZERO touching of 69 human_sealed_test files!)
    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    hum_sealed = set(g2b_rep["human_sealed_test_files"])
    hum_dev_paths = [
        str(p) for p in sorted(Path("artifacts/tmp/elbbarcs/rawdata/gcg").glob("*.gcg"))
        if (p.name.startswith("TWL") or p.name.startswith("OTCWL") or p.name.startswith("NWL"))
        and p.name not in hum_sealed
    ]
    assert len(hum_dev_paths) > 0, "human_dev glob returned 0 files!"
    print(f"[R16 Gate 1] human_dev={len(hum_dev_paths)} (SEALED human_test={len(hum_sealed)} untouched)", flush=True)

    mac_games = []
    with open(args.macondo_traces) as f:
        for line in f:
            row = json.loads(line)
            for gi, g in enumerate(row["games"]):
                mac_games.append({"gid": f"mac_{row['pair_idx']}_{gi}", "seed": int(row["seed"]), "game": g})
            if len(mac_games) >= args.n_macondo:
                break
    mac_games = mac_games[: args.n_macondo]

    pop_items = {
        "sp_as10_eval": [940_000 + i for i in range(args.n_sp)],
        "sp_greedy_eval": [950_000 + i for i in range(args.n_sp)],
        "sp_vocab_eval": [960_000 + i for i in range(args.n_sp)],
        "macondo_eval": mac_games,
        "human_dev": hum_dev_paths,
    }
    # Use multi-N proposal audit (128, 512, 2048) on macondo_eval and human_dev; 512 on sp_*
    jobs = []
    for pop, items in pop_items.items():
        n_list = (128, 512, 2048) if pop in ("macondo_eval", "human_dev") else (128, 512)
        n_chunks = len(gpus)
        for ci in range(n_chunks):
            sub = items[ci::n_chunks]
            if sub:
                jobs.append({
                    "gpu_id": gpus[ci % len(gpus)],
                    "pop": pop,
                    "items": sub,
                    "n_list": n_list,
                    "weights_dir": args.weights_dir,
                })

    ctx_mp = mp.get_context("spawn")
    with ctx_mp.Pool(processes=len(gpus)) as pool:
        res_chunks = pool.map(_collect_worker, jobs)

    pop_games: dict[str, list[dict[str, Any]]] = {k: [] for k in pop_items}
    for j, r in zip(jobs, res_chunks):
        pop_games[j["pop"]].extend(r)

    # Part A: Proposal-noise audit summary
    print("\n=== PART A: PROPOSAL-NOISE AUDIT (N = 128 vs 512 vs 2048) ===", flush=True)
    prop_audit: dict[str, Any] = {}
    for pop in ("macondo_eval", "human_dev", "sp_as10_eval", "sp_greedy_eval", "sp_vocab_eval"):
        turns_all = [t for g in pop_games[pop] for t in g["turns"]]
        ns = sorted(turns_all[0]["by_n"].keys(), key=int) if turns_all else []
        prop_audit[pop] = {}
        print(f"  {pop:15s} (n_turns={len(turns_all)}):", flush=True)
        for n_k in ns:
            eb = np.mean([t["by_n"][n_k]["eff_beta8"] for t in turns_all])
            bt = np.mean([t["by_n"][n_k]["bits_def8"] for t in turns_all])
            e32 = np.mean([t["by_n"][n_k]["ess_b32"] for t in turns_all])
            e64 = np.mean([t["by_n"][n_k]["ess_b64"] for t in turns_all])
            prop_audit[pop][n_k] = {"eff_beta8": round(float(eb), 3), "bits_def8": round(float(bt), 4), "ess_b32": round(float(e32), 2), "ess_b64": round(float(e64), 2)}
            print(f"    N={int(n_k):4d} | eff_beta={eb:6.3f} | bits_def8={bt:+.4f} | ESS(b=32)={e32:6.2f} ESS(b=64)={e64:6.2f}", flush=True)

    # Part B: 5-fold game-grouped CV across ALL populations for Persistence + Lapse
    eps_def = DEFAULT_LOGIT_Q_DEFENSIVE_EPS
    all_pops = list(pop_items.keys())
    all_games_tagged = [(pop, g) for pop in all_pops for g in pop_games[pop] if g["turns"]]
    n_folds = 5
    fold_ids = {pop: np.arange(len(pop_games[pop])) % n_folds for pop in all_pops}

    # Collect out-of-fold per-game bits for every arm
    arms = ("stateless_8", "stateless_9", "astra_persist_8", "astra_persist_9", "astra_shuffled_ctrl", "fable_em_z2", "fable_em_z3", "pop_oracle_ceiling")
    oof_bits: dict[str, dict[str, list[list[float]]]] = {a: {p: [] for p in all_pops} for a in arms}
    fitted_params: list[dict[str, Any]] = []

    for fi in range(n_folds):
        tr_games = [g for p in all_pops for gi, g in enumerate(pop_games[p]) if fold_ids[p][gi] != fi and g["turns"]]
        # 1. Fit Astra's single scalar eps_lapse in [0, 1] by action evidence on training folds
        def _neg_ev_8(e_val: float) -> float:
            return -sum(_score_game_astra_persist_lapse(g["turns"], float(e_val), eps_def, use_beta0=False)[1] for g in tr_games)
        def _neg_ev_9(e_val: float) -> float:
            return -sum(_score_game_astra_persist_lapse(g["turns"], float(e_val), eps_def, use_beta0=True)[1] for g in tr_games)
        opt8 = minimize_scalar(_neg_ev_8, bounds=(0.0, 1.0), method="bounded")
        opt9 = minimize_scalar(_neg_ev_9, bounds=(0.0, 1.0), method="bounded")
        eps8, eps9 = float(opt8.x), float(opt9.x)

        # 2. Fit Fable's 2-level type mixtures (Z=2, Z=3) by EM on action evidence ONLY
        pz2, piz2 = _fit_fable_type_em(tr_games, n_types=2)
        pz3, piz3 = _fit_fable_type_em(tr_games, n_types=3)

        # 3. Fit population-oracle static pi_P ceiling per population (on training fold action evidence)
        pi_oracle: dict[str, np.ndarray] = {}
        for p in all_pops:
            tr_p = [g for gi, g in enumerate(pop_games[p]) if fold_ids[p][gi] != fi and g["turns"]]
            _, piz_1 = _fit_fable_type_em(tr_p, n_types=1)
            pi_oracle[p] = piz_1[0]

        fitted_params.append({"fold": fi, "astra_eps8": round(eps8, 4), "astra_eps9": round(eps9, 4)})

        # Evaluate out-of-fold
        rng_shuf = np.random.default_rng(7000 + fi)
        for p in all_pops:
            te_games = [g for gi, g in enumerate(pop_games[p]) if fold_ids[p][gi] == fi and g["turns"]]
            # Build shuffled-history negative control within population test fold
            pool_turns = [t for g in te_games for t in g["turns"]]
            perm = rng_shuf.permutation(len(pool_turns))
            cur_i = 0
            for g in te_games:
                T_g = len(g["turns"])
                shuf_turns = [pool_turns[int(perm[cur_i + k])] for k in range(T_g)]
                cur_i += T_g

                u9 = np.full((9,), 1.0 / 9.0)
                u8 = np.array([0.0] + [1.0 / 8.0] * 8)
                oof_bits["stateless_8"][p].append(_score_game_stateless(g["turns"], u8, eps_def, use_beta0=False)[0])
                oof_bits["stateless_9"][p].append(_score_game_stateless(g["turns"], u9, eps_def, use_beta0=True)[0])
                oof_bits["astra_persist_8"][p].append(_score_game_astra_persist_lapse(g["turns"], eps8, eps_def, use_beta0=False)[0])
                oof_bits["astra_persist_9"][p].append(_score_game_astra_persist_lapse(g["turns"], eps9, eps_def, use_beta0=True)[0])
                oof_bits["astra_shuffled_ctrl"][p].append(_score_game_astra_persist_lapse(shuf_turns, eps8, eps_def, use_beta0=False)[0])
                oof_bits["fable_em_z2"][p].append(_score_game_fable_types(g["turns"], pz2, piz2, eps_def)[0])
                oof_bits["fable_em_z3"][p].append(_score_game_fable_types(g["turns"], pz3, piz3, eps_def)[0])
                oof_bits["pop_oracle_ceiling"][p].append(_score_game_stateless(g["turns"], pi_oracle[p], eps_def, use_beta0=True)[0])

    print("\n=== PART B: PERSISTENT BETA + LAPSE 5-FOLD GAME-GROUPED CV (paired vs stateless_8) ===", flush=True)
    print("Fitted Astra eps_lapse across 5 folds:", fitted_params, flush=True)
    cv_summary: dict[str, Any] = {}
    for pop in all_pops:
        cv_summary[pop] = {}
        print(f"\n--- Population: {pop} ---", flush=True)
        base_g = oof_bits["stateless_8"][pop]
        for arm in arms:
            st = _game_cluster_paired_ci(oof_bits[arm][pop], base_g)
            cv_summary[pop][arm] = st
            print(
                f"  {arm:22s} | bits={st['mean_bits']:+.4f} | d={st['delta_vs_base']:+.4f} "
                f"[{st['ci95_lo']:+.4f}, {st['ci95_hi']:+.4f}] | CVaR5={st['cvar5']:+.4f}",
                flush=True,
            )

    out_d = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "proposal_audit": prop_audit,
        "fitted_params": fitted_params,
        "cv_summary": cv_summary,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_d, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
