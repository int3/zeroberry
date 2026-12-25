#!/usr/bin/env python3
"""Rung 18 Step 1c — Contested Bag==1 Safe Exploitation Capacity + Read-Only Human Bag==1 + Fixed ALLETEN/TRIGO Gifts.

Measures the decisive scientific question raised by Astra 6.3 & Fable:
  On CONTESTED `bag == 1` positions (where unconstrained belief actually disagrees with uniform!),
  what is the true Safe Exploitation Capacity of Candidate 1 (pointwise per-leaf gift LP), how often
  does it flip vs stay pinned to `x0`, how does mixed vs pure behave, and what happens on read-only
  expert human `bag == 1` turns against the human's actual true rack?

Also recomputes `g_split_q_as` and `g_as` on the cached `ALLETEN` and `TRIGO` `M_bar` matrices
using the corrected `wdl[:, 2] + 0.5 * wdl[:, 1]` WIN convention.
"""

from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r16_crab2_prior_lik_diag import _lse  # noqa: E402
from r18_step1b_bag12_exact_and_adv import (  # noqa: E402
    _eval_racks_gifts_and_v14,
    _panel_c_human_worker,
    _replay_to_state,
    _score_v5_exact,
    _solve_exact_bag1_matrix,
)

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import (  # noqa: E402
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    _match_placement_in_csr,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    PublicOppMove,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.safe_subgame import (  # noqa: E402
    bag1_worlds_to_leave_matrix,
    local_safety_violation,
    solve_maxmargin_lp,
    solve_safe_best_response_lp,
)


def _harvest_all_bag1_val(
    weights_dir: str,
    n_games: int = 512,
    seed_offset: int = 220000,
) -> list[dict[str, Any]]:
    """Harvest ALL natural `bag_after == 1` (`k_keep >= 1`, placement) turns from VAL AS-10L self-play."""
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    device = "cuda:0"
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=8,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    items: list[dict[str, Any]] = []
    B = 32
    try:
        with VecGameEnv(ctx, batch_size=B, num_threads=4) as env:
            for g0 in range(0, n_games, B):
                nb = min(B, n_games - g0)
                seeds = np.array([VAL_SEED + seed_offset + g0 + i for i in range(B)], dtype=np.uint64)
                env.reset_paired(seeds, np.zeros((B,), dtype=np.int32))
                obs, csr = env.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                hists = [{0: PublicHistoryTracker(hist_len=12), 1: PublicHistoryTracker(hist_len=12)} for _ in range(B)]
                move_hists: list[list[int]] = [[] for _ in range(B)]
                prev_bts = [None] * B
                prev_racks = [None] * B
                prev_bags = [86] * B
                prev_scores = [0] * B
                prev_spreads = [0] * B

                for _ply in range(60):
                    live = np.zeros((B,), dtype=bool); live[:nb] = (obs.game_over[:nb] == 0)
                    if not np.any(live):
                        break
                    for i in range(nb):
                        if not live[i]:
                            continue
                        prev_bts[i] = obs.board_tiles[i].copy()
                        prev_racks[i] = obs.my_rack[i].copy()
                        prev_bags[i] = int(obs.bag_size[i])
                        prev_scores[i] = int(obs.my_score[i])
                        prev_spreads[i] = int(obs.my_score[i]) - int(obs.opp_score[i])

                    le_p, cl_p, _, _, _ = as_ens.score_top_k(obs, csr, live, top_k=8)
                    acts = np.zeros((B,), dtype=np.int32)
                    pms: list[PublicOppMove | None] = [None] * B
                    mover_before = obs.player_on_turn.copy()
                    for ri, si in enumerate(le_p):
                        i = int(si)
                        ml = int(cl_p[ri, 0])
                        acts[i] = ml
                        lo = int(csr.move_offsets[i])
                        pms[i] = extract_public_opp_move(obs.board_tiles[i], int(obs.bag_size[i]), csr, lo + ml)
                    obs, csr = env.step_obs_gen_csr(acts, Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)

                    for i in range(nb):
                        if not live[i] or pms[i] is None:
                            continue
                        pm = pms[i]
                        moves_before = list(move_hists[i])
                        move_hists[i].append(int(acts[i]))
                        seat_m = int(mover_before[i])
                        move_sc = int(obs.opp_score[i]) - prev_scores[i]
                        drawn = min(int(pm.bag_before), int(pm.tiles_played))
                        k_k = max(0, int(obs.opp_rack_size[i]) - drawn) if pm.move_type == 0 else (max(0, 7 - int(pm.tiles_played)) if pm.move_type == 1 else int(obs.opp_rack_size[i]))
                        hists[i][seat_m].push(pm, move_sc, prev_spreads[i], k_k)
                        if obs.game_over[i] == 0 and int(obs.bag_size[i]) == 1 and pm.move_type == 0 and pm.placed_counts is not None and k_k >= 1:
                            true_leave = prev_racks[i].astype(np.int32) - pm.placed_counts.astype(np.int32)
                            if int(true_leave.sum()) == k_k and np.all(true_leave >= 0) and int(obs.unseen_counts[i].sum()) == 8:
                                items.append({
                                    "seed": int(seeds[i]),
                                    "bag_before": int(pm.bag_before),
                                    "k_keep": int(k_k),
                                    "moves_prev": moves_before,
                                    "moves_cur": list(move_hists[i]),
                                    "prev_bt": prev_bts[i].copy(),
                                    "pm": pm,
                                    "last_score": move_sc,
                                    "hist_arr": hists[i][seat_m].hist.copy(),
                                    "true_leave": true_leave.astype(np.uint8),
                                })
    finally:
        as_ens.close(); ctx.close()
    return items


def _eval_bag1_worker(args_t: tuple) -> list[dict[str, Any]]:
    gpu_id, weights_dir, items = args_t
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    as_ro = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=4,
        device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(18400 + gpu_id)
    out_rows = []
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as va, VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=64, num_threads=8) as wv, VecGameEnv(ctx, batch_size=256, num_threads=24) as sim_vec:
            for it in items:
                obs_c, csr_c = _replay_to_state(va, it["seed"], it["moves_cur"])
                _replay_to_state(vp, it["seed"], it["moves_prev"])
                pm = it["pm"]
                unseen = obs_c.unseen_counts[0].astype(np.uint8)
                k_keep = int(it["k_keep"])
                _, cl_c, _, _, nc_c = as_ens.score_top_k(obs_c, csr_c, np.array([True]), top_k=24)
                n_cand = min(24, int(nc_c[0]))
                if n_cand <= 1:
                    continue
                cand_locals = cl_c[0, :n_cand].astype(np.int32)
                u_letters, M_bag1 = _solve_exact_bag1_matrix(ctx, va, sim_vec, as_ro, obs_c, cand_locals, eg_budget=16000)
                uniq_lvs, M_bar, p_hg, _ = bag1_worlds_to_leave_matrix(M_bag1, u_letters, unseen, k_keep)
                mt = np.flatnonzero(np.all(uniq_lvs == it["true_leave"][None, :], axis=1))
                if mt.size == 0:
                    continue
                idx_true = int(mt[0])
                # Skip strictly decided positions where all candidate moves have identical max WP across all leaves
                if float(np.max(M_bar) - np.min(M_bar)) < 1e-9:
                    continue
                log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
                p_v5 = _score_v5_exact(v5_pol, obs_c, vp, it["prev_bt"], pm, it["last_score"], it["hist_arr"], uniq_lvs, k_keep, rng)
                gv = _eval_racks_gifts_and_v14(
                    ctx=ctx, vp=vp, wv=wv, sim_vec=sim_vec,
                    q_pol=q_pol, as_ens=as_ens, as_ro=as_ro,
                    pm=pm, uniq_lvs=uniq_lvs, unseen=unseen, log_p0=log_p0,
                    prev_v5=None, log_comb_cpu=log_comb_cpu, compute_exact_bag2=False,
                )

                ev_u = M_bar @ p_hg
                b0 = int(np.argmax(ev_u))
                x0 = np.zeros((n_cand,), dtype=np.float64); x0[b0] = 1.0
                # Check if any informed posterior strictly prefers a move with different M_bar row!
                ev_v5 = M_bar @ p_v5
                ev_qf = M_bar @ gv["p_qfull"]
                ev_v14 = M_bar @ gv["p_v14"]
                b_v5 = int(np.argmax(ev_v5))
                b_qf = int(np.argmax(ev_qf))
                b_v14 = int(np.argmax(ev_v14))
                # Strict tie-aware check: contested only if informed EV strictly beats x0's EV by > 1e-6!
                contested = (
                    (float(ev_v5[b_v5] - ev_v5[b0]) > 1e-5)
                    or (float(ev_qf[b_qf] - ev_qf[b0]) > 1e-5)
                    or (float(ev_v14[b_v14] - ev_v14[b0]) > 1e-5)
                )

                x_v5 = np.zeros_like(x0); x_v5[b_v5 if float(ev_v5[b_v5] - ev_v5[b0]) > 1e-5 else b0] = 1.0
                x_qf = np.zeros_like(x0); x_qf[b_qf if float(ev_qf[b_qf] - ev_qf[b0]) > 1e-5 else b0] = 1.0
                x_v14 = np.zeros_like(x0); x_v14[b_v14 if float(ev_v14[b_v14] - ev_v14[b0]) > 1e-5 else b0] = 1.0

                g_sp = gv["g_split_q_as"]
                g_qn = gv["g_qnet"]
                r_v5_g0 = solve_safe_best_response_lp(M_bar, p_v5, x0, np.zeros_like(g_sp))
                r_v5_1x = solve_safe_best_response_lp(M_bar, p_v5, x0, g_sp)
                r_v5_1xp = solve_safe_best_response_lp(M_bar, p_v5, x0, g_sp, pure_only=True)
                r_v5_2x = solve_safe_best_response_lp(M_bar, p_v5, x0, 2.0 * g_sp)
                r_v5_qn = solve_safe_best_response_lp(M_bar, p_v5, x0, g_qn)
                r_qf_1x = solve_safe_best_response_lp(M_bar, gv["p_qfull"], x0, g_sp)
                r_qf_1xp = solve_safe_best_response_lp(M_bar, gv["p_qfull"], x0, g_sp, pure_only=True)
                r_v14_1x = solve_safe_best_response_lp(M_bar, gv["p_v14"], x0, g_sp)

                arms = {
                    "A_unif": x0,
                    "B_v5_uncon": x_v5,
                    "B2_qfull_uncon": x_qf,
                    "I_v14_uncon": x_v14,
                    "C_v5_safe_g0": r_v5_g0.x,
                    "D1_v5_safe_split1x": r_v5_1x.x,
                    "D1p_v5_safe_split1x_pure": r_v5_1xp.x,
                    "D2_v5_safe_split2x": r_v5_2x.x,
                    "D3_v5_safe_qnet": r_v5_qn.x,
                    "E1_qfull_safe_split1x": r_qf_1x.x,
                    "E1p_qfull_safe_split1x_pure": r_qf_1xp.x,
                    "F1_v14_safe_split1x": r_v14_1x.x,
                }
                am = {}
                for nm, xv in arms.items():
                    w_v, m_v = local_safety_violation(M_bar, xv, x0, g_sp, p_hg)
                    diff_pay = float(np.max(np.abs((xv @ M_bar) - (x0 @ M_bar))))
                    am[nm] = {
                        "wp_true": float(xv @ M_bar[:, idx_true]),
                        "wp_v5": float(xv @ ev_v5),
                        "wp_v14": float(xv @ ev_v14),
                        "viol_mean": w_v,
                        "viol_max": m_v,
                        "changed_payoff": bool(diff_pay > 1e-6),
                        "mixed": bool(np.max(xv) < 1.0 - 1e-6),
                    }
                out_rows.append({
                    "seed": it["seed"],
                    "bag_before": it["bag_before"],
                    "k_keep": k_keep,
                    "U": int(uniq_lvs.shape[0]),
                    "contested": contested,
                    "safe_cap_v5_1x": r_v5_1x.safe_exploit_capacity,
                    "safe_cap_v5_1xp": r_v5_1xp.safe_exploit_capacity,
                    "safe_cap_v5_uncon": max(0.0, float(ev_v5[b_v5] - ev_v5[b0])),
                    "safe_cap_v14_1x": r_v14_1x.safe_exploit_capacity,
                    "safe_cap_v14_uncon": max(0.0, float(ev_v14[b_v14] - ev_v14[b0])),
                    "mean_g_split": float(p_hg @ g_sp),
                    "mean_g_qnet": float(p_hg @ g_qn),
                    "arms": am,
                })
    finally:
        v5_pol.close(); as_ro.close(); as_ens.close(); ctx.close()
    return out_rows


def _recompute_nigel_fixed_wdl(weights_dir: str) -> dict[str, Any]:
    """Recompute fixed `wdl[:, 2]` `g_split` & `g_as` on cached ALLETEN and TRIGO `M_bar` matrices (~5s)."""
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    device = "cuda:0"
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=12, device=device, use_bf16=True, rank_mode="wp", tta_transpose=False,
        compile_models=False, num_threads=4,
    )
    out = {}
    try:
        all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
        p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
        pub_al = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
        tr_lines = Path("web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg").read_text().splitlines()
        tr_pre = []
        for ln in tr_lines:
            if "TRIGO" in ln:
                break
            tr_pre.append(ln)
        pub_tr = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(tr_pre), "?EGIORT"), hist_len=12)

        al_cands = ["ex.ELLT", "ex.AEELLNT", "ex.EELLNT", "ex.EELLT", "B6.ALLEE", "B6.ANELE", "8K.(YE)NTE"]
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as vp, VecGameEnv(ctx, batch_size=256, num_threads=8) as wv:
            for tag, pub, cands in [("alleten", pub_al, al_cands), ("trigo", pub_tr, None)]:
                d = np.load(f"artifacts/tmp/r18_step1a_{tag}.npz")
                M_bar, phg, pv5, pqf, pv14, lvs = d["M_bar"], d["p_hg"], d["p_v5"], d["p_qfull"], d["p_v14"], d["uniq_lvs"]
                U = lvs.shape[0]
                vp.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)
                vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                pm = pub.last_public_opp_move
                racks = lvs + pm.placed_counts.astype(np.uint8)[None, :]
                g_split = np.zeros(U); g_as = np.zeros(U); g_qnet = d["g_qnet"]
                for s0 in range(0, U, 256):
                    s1 = min(s0 + 256, U); nu = s1 - s0
                    src = np.full(256, -1, dtype=np.int32); src[:nu] = 0
                    rp = np.zeros((256, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
                    oi, ci = wv.fork_set_mover_rack_csr(vp, src, rp, sort_by_equity=False, sort_moves=False)
                    with torch.inference_mode():
                        _, q_wp_t, _, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(256, dtype=np.int32), use_coarse_filter=False)
                    wp_np = np.clip(q_wp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
                    act_ml = np.full(nu, -1, dtype=np.int32); qs_ml = np.full(nu, -1, dtype=np.int32)
                    for i in range(nu):
                        lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
                        ml = _match_placement_in_csr(ci, lo_i, hi_i, pm)
                        if ml >= 0:
                            act_ml[i] = ml
                            qs_ml[i] = int(np.argmax(wp_np[lo_i:hi_i]))
                    act_m = np.zeros(256, dtype=bool); act_m[:nu] = (act_ml >= 0)
                    if np.any(act_m):
                        af = np.zeros(256, dtype=np.int32); af[:nu] = np.maximum(act_ml, 0)
                        qf = np.zeros(256, dtype=np.int32); qf[:nu] = np.maximum(qs_ml, 0)
                        le1, wa, _ = as_ens.score_selected_moves(oi, ci, act_m, af)
                        le2, wq, _ = as_ens.score_selected_moves(oi, ci, act_m, qf)
                        ma = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le1, wa)}
                        mq = {int(e): float(w[2] + 0.5 * w[1]) for e, w in zip(le2, wq)}
                        le_tk, _, cw, _, nc = as_ens.score_top_k(oi, ci, act_m, top_k=12)
                        tkr = {int(e): ri for ri, e in enumerate(le_tk)}
                        for i in range(nu):
                            if i in ma:
                                g_split[s0 + i] = max(0.0, mq[i] - ma[i])
                                ri = tkr.get(i, -1)
                                vmax = max(ma[i], float(np.max(cw[ri, :int(nc[ri])])) if ri >= 0 and int(nc[ri]) > 0 else ma[i])
                                g_as[s0 + i] = max(0.0, vmax - ma[i])
                b0 = int(np.argmax(M_bar @ phg))
                x0 = np.zeros(M_bar.shape[0]); x0[b0] = 1.0
                r_sp = solve_safe_best_response_lp(M_bar, pv5, x0, g_split)
                r_as = solve_safe_best_response_lp(M_bar, pv5, x0, g_as)
                r_qn = solve_safe_best_response_lp(M_bar, pv5, x0, g_qnet)
                names = cands if cands is not None else [f"c{i}" for i in range(M_bar.shape[0])]
                out[tag] = {
                    "g_split_mean_pct": round(100.0 * float(phg @ g_split), 2),
                    "g_split_p10_p50_p90_pct": [round(100.0 * float(x), 2) for x in np.percentile(g_split, [10, 50, 90])],
                    "g_as_mean_pct": round(100.0 * float(phg @ g_as), 2),
                    "g_qnet_mean_pct": round(100.0 * float(phg @ g_qnet), 2),
                    "safe_split_support": [(names[i], round(float(r_sp.x[i]), 4)) for i in np.argsort(-r_sp.x) if r_sp.x[i] > 1e-4],
                    "safe_as_support": [(names[i], round(float(r_as.x[i]), 4)) for i in np.argsort(-r_as.x) if r_as.x[i] > 1e-4],
                    "safe_qnet_support": [(names[i], round(float(r_qn.x[i]), 4)) for i in np.argsort(-r_qn.x) if r_qn.x[i] > 1e-4],
                }
                if tag == "alleten":
                    idx_t = int(np.flatnonzero(np.all(lvs == rack_str_to_counts("EIRSTU")[None, :], axis=1))[0])
                    out[tag]["EIRSTU_g_split_pct"] = round(100.0 * float(g_split[idx_t]), 2)
                    out[tag]["EIRSTU_g_as_pct"] = round(100.0 * float(g_as[idx_t]), 2)
                    out[tag]["EIRSTU_g_qnet_pct"] = round(100.0 * float(g_qnet[idx_t]), 2)
    finally:
        as_ens.close(); ctx.close()
    return out


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    n_gpus = min(8, torch.cuda.device_count())
    ctx_mp = mp.get_context("spawn")

    print("[R18 Step 1c] 1. Recomputing ALLETEN/TRIGO fixed WDL gifts on cached M_bar...", flush=True)
    nigel_fixed = _recompute_nigel_fixed_wdl(weights_dir)
    print("  ALLETEN fixed:", json.dumps(nigel_fixed["alleten"]), flush=True)
    print("  TRIGO fixed  :", json.dumps(nigel_fixed["trigo"]), flush=True)

    print("\n[R18 Step 1c] 2. Harvesting ALL natural bag==1 turns from 512 VAL self-play games...", flush=True)
    bag1_items = _harvest_all_bag1_val(weights_dir, n_games=512, seed_offset=220000)
    print(f"  Harvested {len(bag1_items)} bag==1 turns (k_keep>=1) in {time.time()-t0:.1f}s.", flush=True)

    t1 = time.time()
    with ctx_mp.Pool(n_gpus) as pool:
        res_b1 = pool.map(_eval_bag1_worker, [(g, weights_dir, bag1_items[g::n_gpus]) for g in range(n_gpus)])
    rows_b1 = [r for sub in res_b1 for r in sub]
    contested_rows = [r for r in rows_b1 if r["contested"]]
    print(f"\n=== ALL NON-DECIDED BAG==1 TURNS (n={len(rows_b1)}, CONTESTED={len(contested_rows)} [{100*len(contested_rows)/max(1,len(rows_b1)):.1f}%], {time.time()-t1:.1f}s) ===", flush=True)

    def _summarize(tag: str, subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {}
        print(f"\n  --- Subset: {tag} (n={len(subset)}) ---", flush=True)
        out_s = {}
        arm_names = list(subset[0]["arms"].keys())
        wu = np.array([r["arms"]["A_unif"]["wp_true"] for r in subset])
        for nm in arm_names:
            wt = np.array([r["arms"][nm]["wp_true"] for r in subset])
            dw = (wt - wu) * 1e4
            vm = np.array([r["arms"][nm]["viol_mean"] for r in subset]) * 1e4
            vx = np.array([r["arms"][nm]["viol_max"] for r in subset]) * 1e4
            chg = 100.0 * float(np.mean([r["arms"][nm]["changed_payoff"] for r in subset]))
            mix = 100.0 * float(np.mean([r["arms"][nm]["mixed"] for r in subset]))
            se = float(dw.std(ddof=1) / math.sqrt(len(dw))) if len(dw) > 1 else 0.0
            out_s[nm] = {
                "dWP_true_bps": round(float(dw.mean()), 2),
                "ci95_bps": round(1.96 * se, 2),
                "viol_mean_bps": round(float(vm.mean()), 2),
                "viol_Dmax_bps": round(float(vx.max()), 1),
                "changed_pct": round(chg, 1),
                "mixed_pct": round(mix, 1),
            }
            print(f"    {nm:28s}: dWP_true={dw.mean():+6.1f}±{1.96*se:5.1f}bp | viol_mean={vm.mean():5.2f}bp D_max={vx.max():6.1f}bp | chg={chg:4.1f}% mix={mix:4.1f}%", flush=True)
        cap_v5_u = 1e4 * float(np.mean([r["safe_cap_v5_uncon"] for r in subset]))
        cap_v5_s = 1e4 * float(np.mean([r["safe_cap_v5_1x"] for r in subset]))
        cap_v5_p = 1e4 * float(np.mean([r["safe_cap_v5_1xp"] for r in subset]))
        cap_v14_u = 1e4 * float(np.mean([r["safe_cap_v14_uncon"] for r in subset]))
        cap_v14_s = 1e4 * float(np.mean([r["safe_cap_v14_1x"] for r in subset]))
        print(f"    Safe Exploit Capacity (bps/turn): v5 uncon={cap_v5_u:.1f} -> safe_mix={cap_v5_s:.1f} ({100*cap_v5_s/max(1e-9,cap_v5_u):.1f}%), safe_pure={cap_v5_p:.1f} | v14 uncon={cap_v14_u:.1f} -> safe_mix={cap_v14_s:.1f} ({100*cap_v14_s/max(1e-9,cap_v14_u):.1f}%)", flush=True)
        return out_s

    sum_all = _summarize("ALL_NON_DECIDED", rows_b1)
    sum_con = _summarize("CONTESTED_ONLY", contested_rows)

    # 3. Read-Only Expert Human bag == 1 True-Rack WP
    t2 = time.time()
    human_dir = Path("artifacts/tmp/elbbarcs/rawdata/gcg")
    g2b_rep = json.loads(Path("runs/r14-belief-gate2b/report.json").read_text())
    sealed_set = set(g2b_rep["human_sealed_test_files"])
    all_nwl_gcgs = sorted([str(p) for p in human_dir.glob("*.gcg") if p.name.startswith(("OTCWL", "TWL", "NWL")) or p.name in sealed_set])
    print(f"\n[R18 Step 1c] 3. Read-Only Expert Human bag==1 True-Rack WP ({len(all_nwl_gcgs)} NWL/TWL/OTCWL GCG files)...", flush=True)
    with ctx_mp.Pool(n_gpus) as pool:
        res_c = pool.map(_panel_c_human_worker, [(g, weights_dir, all_nwl_gcgs[g::n_gpus]) for g in range(n_gpus)])
    rows_c = [r for sub in res_c for r in sub]
    print(f"=== READ-ONLY EXPERT HUMAN BAG==1 TRUE-RACK WP (n={len(rows_c)} turns, {time.time()-t2:.1f}s) ===", flush=True)
    hum_sum = {}
    if rows_c:
        wu = np.array([r["wp_unif"] for r in rows_c])
        for k in ("wp_v5_uncon", "wp_v5_safe_split", "wp_v5_safe_split_pure", "wp_v5_safe_qnet", "wp_qfull_safe_split", "wp_v14_uncon"):
            wk = np.array([r[k] for r in rows_c])
            dw = (wk - wu) * 1e4
            se = float(dw.std(ddof=1) / math.sqrt(len(dw))) if len(dw) > 1 else 0.0
            n_chg = int(np.sum(np.abs(dw) > 1e-3))
            hum_sum[k] = {
                "delta_vs_unif_bps": round(float(dw.mean()), 2),
                "ci95_bps": round(1.96 * se, 2),
                "n_changed": n_chg,
                "worst_loss_bps": round(float(dw.min()), 1),
                "best_gain_bps": round(float(dw.max()), 1),
                "n_blunders_lt_m500bp": int(np.sum(dw < -500.0)),
            }
            print(f"  {k:24s}: dWP={dw.mean():+6.1f}±{1.96*se:5.1f}bp | chg={n_chg:3d}/{len(rows_c)} | best={dw.max():+6.1f}bp worst={dw.min():+7.1f}bp | blunders(<-5%)={hum_sum[k]['n_blunders_lt_m500bp']}", flush=True)

    out_p = Path("runs/r18-step1-exact-diag/contested_bag1_and_human.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "nigel_fixed_wdl": nigel_fixed,
        "n_bag1_non_decided": len(rows_b1),
        "n_bag1_contested": len(contested_rows),
        "bag1_all": sum_all,
        "bag1_contested": sum_con,
        "n_human_bag1": len(rows_c),
        "human_bag1_readonly": hum_sum,
    }, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly in {time.time()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
