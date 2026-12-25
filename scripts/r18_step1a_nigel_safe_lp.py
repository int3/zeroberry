#!/usr/bin/env python3
"""Rung 18 Step 1a — Exact Safe Subgame LP Diagnostic on ALLETEN Ply 22 & TRIGO Ply 22.

Case-study diagnostic (NEVER tuned on!) evaluating strictly zero-prior Candidate 1
(Gift-Constrained Safe Best Response) against:
  - A_unif:                Blueprint x0 (uniform hypergeometric)
  - B_v5_uncon:            Clean zero-prior Belief v5 at H_t (eps=0, unconstrained)
  - C_v5_safe_g0:          Belief v5 + zero gift (Pareto-safe relative to x0)
  - F_v5_safe_split_g:     Belief v5 + unbiased split gift g_split (QNet -> AS-10L)
  - G_v5_safe_qnet_g:      Belief v5 + raw QNet gift g_qnet (audit optimizer's curse)
  - H_qfull_safe_split_g:  Sharp zero-prior qfull (beta_wp=16, no stacking) + g_split
  - I_v14_uncon:           Frozen v1.4 (C1_proper, unconstrained)
  - J_maxmargin:           Brown & Sandholm Maxmargin control with g_split
  - Pure-only restriction of F_v5_safe_split_g & H_qfull_safe_split_g

Computes high-precision M_bar[m, L] over ALL distinct leaves L (U=1,201 on ALLETEN)
using R=16 paired CRN exact bag==0 endgame solves per leaf across 8 GPUs.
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

from zeroberry._lib import ALPHABET_SIZE, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, _match_placement_in_csr, dp_multiset_log_prob  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    log_hypergeom_leaves,
)
from zeroberry.safe_subgame import (  # noqa: E402
    local_safety_violation,
    log_rack_leave_jacobian,
    solve_maxmargin_lp,
    solve_safe_best_response_lp,
)


def _eval_leaves_worker(
    gpu_id: int,
    weights_dir: str,
    cgp: str,
    turn_num: int,
    cands_ml: list[int],
    leaves: np.ndarray,
    leaf_indices: np.ndarray,
    r_per_leaf: int,
    eg_budget: int,
    seed_base: int,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    as_ro = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=rel["agent"],
        as_ckpt=rel["rollout_as_checkpoint"],
        top_k=4,
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=False,
        num_threads=4,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
        coarse_filter_k=64,
    )
    M = len(cands_ml)
    c_arr = np.asarray(cands_ml, dtype=np.int32)
    U_sub = int(leaf_indices.size)
    S = 256
    out_mean = np.zeros((M, U_sub), dtype=np.float64)
    exact_cnt = 0
    tot_cnt = M * U_sub * r_per_leaf

    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as pvec, VecGameEnv(ctx, batch_size=S, num_threads=4) as sim_vec:
            pvec.load_cgp(cgp, slot=0, turn_number=turn_num)
            obs0, _ = pvec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            root_mover = int(obs0.player_on_turn[0])
            src_buf = np.full((S,), -1, dtype=np.int32)
            c_buf = np.zeros((S,), dtype=np.int32)
            s_buf = np.zeros((S,), dtype=np.uint64)
            lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8)

            # Flatten (m, u_local, r)
            total_tasks = M * U_sub * r_per_leaf
            m_flat = np.repeat(np.arange(M, dtype=np.int32), U_sub * r_per_leaf)
            u_flat = np.tile(np.repeat(np.arange(U_sub, dtype=np.int32), r_per_leaf), M)
            r_flat = np.tile(np.arange(r_per_leaf, dtype=np.int32), M * U_sub)
            wp_accum = np.zeros((M, U_sub), dtype=np.float64)

            for st in range(0, total_tasks, S):
                en = min(st + S, total_tasks)
                nu = en - st
                bm = m_flat[st:en]
                bu = u_flat[st:en]
                br = r_flat[st:en]
                src_buf[:nu] = 0
                if nu < S:
                    src_buf[nu:] = -1
                c_buf[:nu] = c_arr[bm]
                # Shared CRN seeds per draw index r across ALL candidates m (and offset by global leaf idx)
                s_buf[:nu] = (seed_base + leaf_indices[bu].astype(np.uint64) * 1009 + br.astype(np.uint64)).astype(np.uint64)
                lv_buf[:nu] = leaves[bu]
                if nu < S:
                    lv_buf[nu:] = 0

                obs_s, csr_s = sim_vec.fork_crn_opp_leave_csr(
                    pvec, src_buf, c_buf, s_buf, lv_buf, None,
                    sort_by_equity=False, sort_moves=False,
                )
                active = np.zeros((S,), dtype=bool)
                active[:nu] = True
                wp_c = np.zeros((nu,), dtype=np.float64)
                term = active & (obs_s.game_over != 0)
                if np.any(term):
                    s0, s1 = sim_vec.get_scores()
                    ti = np.flatnonzero(term)
                    sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                    wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
                live = active & (obs_s.game_over == 0)

                for _step in range(30):
                    if not np.any(live):
                        break
                    b0_mask = live & (obs_s.bag_size == 0)
                    if np.any(b0_mask):
                        _, eg_sp, _, eg_st = sim_vec.solve_endgame(
                            env_mask=b0_mask,
                            plies=15,
                            movegen_budget=eg_budget,
                            first_win=True,
                            return_stats=True,
                        )
                        b0_i = np.flatnonzero(b0_mask)
                        untr = (eg_st["is_exact"][b0_i] != 0)
                        if np.any(untr):
                            ui = b0_i[untr]
                            exact_cnt += int(ui.size)
                            m_on = obs_s.player_on_turn[ui]
                            lead_m = obs_s.my_score[ui].astype(np.float64) - obs_s.opp_score[ui].astype(np.float64)
                            fin_m = lead_m + eg_sp[ui].astype(np.float64)
                            sp_r = np.where(m_on == root_mover, fin_m, -fin_m)
                            wp_c[ui] = (sp_r > 0).astype(np.float64) + 0.5 * (sp_r == 0).astype(np.float64)
                            live[ui] = False
                        # Fallback for truncated bag==0: continue rollout with as_ro
                    if not np.any(live):
                        break
                    acts = np.zeros((S,), dtype=np.int32)
                    le_r, cl_r, _, _, _ = as_ro.score_top_k(obs_s, csr_s, live, top_k=4)
                    for ri, si in enumerate(le_r):
                        acts[int(si)] = int(cl_r[ri, 0])
                    obs_s, csr_s = sim_vec.step_obs_gen_csr(acts, Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
                    nt = live & (obs_s.game_over != 0)
                    if np.any(nt):
                        s0, s1 = sim_vec.get_scores()
                        ti = np.flatnonzero(nt)
                        sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                        wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)
                        live[ti] = False

                if np.any(live):
                    s0, s1 = sim_vec.get_scores()
                    ti = np.flatnonzero(live)
                    sp = (s0[ti] - s1[ti]) if root_mover == 0 else (s1[ti] - s0[ti])
                    wp_c[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

                np.add.at(wp_accum, (bm, bu), wp_c)

            out_mean = wp_accum / float(r_per_leaf)
    except Exception as exc:
        import traceback
        res_q.put({"gpu_id": gpu_id, "error": traceback.format_exc()})
        return
    finally:
        as_ro.close()
        ctx.close()
    res_q.put({"gpu_id": gpu_id, "leaf_indices": leaf_indices, "M_bar": out_mean, "exact": exact_cnt, "tot": tot_cnt})


def _compute_gifts_and_posteriors(
    *,
    tag_name: str,
    weights_dir: str,
    pub_cur: Any,
    pub_prev: Any | None,
    cands_siu: list[str],
    cands_ml: list[int],
    true_leave_str: str,
    r_per_leaf: int,
    eg_budget: int,
    seed_base: int,
) -> dict[str, Any]:
    rel = load_release_defaults(weights_dir, preset="search")
    device = "cuda:0"
    ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx,
        proposal_ckpt=rel["agent"],
        proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=12,
        device=device,
        use_bf16=True,
        rank_mode="wp",
        tta_transpose=False,
        compile_models=False,
        num_threads=4,
    )
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=1.0, defensive_eps=0.0, max_bag=86, min_bag=1, num_threads=4,
    )
    log_comb_cpu = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(seed_base)

    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as va, VecGameEnv(ctx, batch_size=1, num_threads=1) as vp, VecGameEnv(ctx, batch_size=256, num_threads=4) as wv:
            prev_v5 = None
            if pub_prev is not None:
                va.load_cgp(pub_prev.current_cgp, slot=0, turn_number=pub_prev.turn_number)
                obs_p, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                vp.load_cgp(pub_prev.prev_opp_cgp, slot=0, turn_number=pub_prev.prev_opp_turn_number)
                vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                vp_out: dict[str, Any] = {}
                v5_pol.infer(obs_p, vp, pub_prev.prev_opp_board_tiles, pub_prev.last_public_opp_move, int(pub_prev.last_opp_score), pub_prev.opp_hist_array, rng, out_params=vp_out, skip_sampling=True)
                if vp_out and "pi_logits" in vp_out:
                    prev_v5 = {
                        "pi_logits": vp_out["pi_logits"].detach().cpu().float().unsqueeze(0),
                        "f_logits": (vp_out["f_keep"].detach().cpu().float() * float(vp_out["eff_scale"])).unsqueeze(0),
                        "k_keep": int(vp_out["k_keep"]),
                        "u_after": obs_p.unseen_counts[0].copy(),
                        "eps": 0.1102,  # for v1.4 baseline parity
                    }

            va.load_cgp(pub_cur.current_cgp, slot=0, turn_number=pub_cur.turn_number)
            obs_c, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            vp.load_cgp(pub_cur.prev_opp_cgp, slot=0, turn_number=pub_cur.prev_opp_turn_number)
            vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

            pm = pub_cur.last_public_opp_move
            bag_after = int(obs_c.bag_size[0])
            opp_rs = int(obs_c.opp_rack_size[0])
            drawn = min(int(pm.bag_before), int(pm.tiles_played))
            k_keep = max(0, opp_rs - drawn) if pm.move_type == 0 else (max(0, 7 - int(pm.tiles_played)) if pm.move_type == 1 else opp_rs)
            unseen = obs_c.unseen_counts[0].copy()

            # Exact Belief v5 at CURRENT turn H_t (zero stacking, eps=0!)
            v5_cur_out: dict[str, Any] = {}
            v5_pol.infer(obs_c, vp, pub_cur.prev_opp_board_tiles, pm, int(pub_cur.last_opp_score), pub_cur.opp_hist_array, rng, out_params=v5_cur_out, skip_sampling=True)

            n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=4096)
            assert 0 < n_dist <= 4096, f"Expected enumerable leaves, got n_dist={n_dist} (bag={bag_after}, k={k_keep})"
            uniq_lvs = enumerate_multiset_leaves(unseen, k_keep)
            U = int(uniq_lvs.shape[0])
            log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, k_keep)
            p_hg = np.exp(log_p0 - log_p0.max()); p_hg /= p_hg.sum()

            # Exact Belief v5 posterior at H_t (eps=0, strictly self-play zero-prior!)
            with torch.inference_mode():
                pi_t = v5_cur_out["pi_logits"].to(device).unsqueeze(0).expand(U, -1)
                fk_t = (v5_cur_out["f_keep"] * float(v5_cur_out["eff_scale"])).to(device).unsqueeze(0).expand(U, -1, -1, -1)
                u_t = torch.from_numpy(unseen).to(device).unsqueeze(0).expand(U, -1)
                lk_t = torch.from_numpy(uniq_lvs).to(device)
                k_t = torch.full((U,), k_keep, dtype=torch.long, device=device)
                lp_v5_t, _ = dp_multiset_log_prob(pi_t, fk_t, u_t, lk_t, k_t, v5_pol.model.log_comb_table)
                lp_v5 = lp_v5_t.cpu().numpy().astype(np.float64)
            p_v5 = np.exp(lp_v5 - lp_v5.max()); p_v5 /= p_v5.sum()

            # Pre-move rack evaluation for gifts & v1.4 baseline
            placed = pm.placed_counts.astype(np.uint8)
            racks = uniq_lvs + placed[None, :]
            log_jac = log_rack_leave_jacobian(uniq_lvs, placed)
            if prev_v5 is not None:
                log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb_cpu)
            else:
                log_v5_lag = np.zeros((U,), dtype=np.float64)

            g_qnet = np.zeros((U,), dtype=np.float64)
            g_as = np.zeros((U,), dtype=np.float64)
            g_split = np.zeros((U,), dtype=np.float64)
            lp_qwp16 = np.full((U,), -1e9, dtype=np.float64)
            lp_sp = np.full((8, U), -1e9, dtype=np.float64)

            B_w = 256
            for s0 in range(0, U, B_w):
                s1 = min(s0 + B_w, U); nu = s1 - s0
                src = np.full((B_w,), -1, dtype=np.int32); src[:nu] = 0
                rp = np.zeros((B_w, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
                oi, ci = wv.fork_set_mover_rack_csr(vp, src, rp, sort_by_equity=False, sort_moves=False)
                with torch.inference_mode():
                    _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                        oi, ci, np.arange(B_w, dtype=np.int32), use_coarse_filter=False
                    )
                wp_np = np.clip(q_wp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
                sp_np = q_sp_t.cpu().numpy().astype(np.float64)

                # Match observed move & pick QNet argmax a* for each rack
                act_ml = np.full((nu,), -1, dtype=np.int32)
                qstar_ml = np.full((nu,), -1, dtype=np.int32)
                for i in range(nu):
                    lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
                    if hi_i <= lo_i:
                        continue
                    ml = _match_placement_in_csr(ci, lo_i, hi_i, pm)
                    if ml < 0:
                        continue
                    act_ml[i] = ml
                    w_sl = wp_np[lo_i:hi_i]
                    qstar_ml[i] = int(np.argmax(w_sl))
                    g_qnet[s0 + i] = max(0.0, float(w_sl[qstar_ml[i]] - w_sl[ml]))
                    # Sharp pure self-play qfull (beta_wp=16, WP head)
                    dw = w_sl - float(w_sl.max())
                    lp_qwp16[s0 + i] = 16.0 * float(w_sl[ml] - w_sl.max()) - float(np.log(np.sum(np.exp(np.clip(16.0 * dw, -700.0, 0.0)))))
                    # v1.4 spread grid
                    ss = sp_np[lo_i:hi_i]; ms = float(ss.max()); ds = ss - ms; as_ = float(ss[ml]) - ms
                    for bi, b in enumerate(DEFAULT_SPREAD_Q_BETA_GRID):
                        lp_sp[bi, s0 + i] = b * as_ - float(np.log(np.sum(np.exp(np.clip(b * ds, -700.0, 0.0)))))

                # Unbiased Fable double-estimator `g_split`: QNet selects `qstar_ml`, AS-10L scores BOTH `act_ml` and `qstar_ml`!
                active_m = np.zeros((B_w,), dtype=bool); active_m[:nu] = (act_ml >= 0)
                if np.any(active_m):
                    act_full = np.zeros((B_w,), dtype=np.int32); act_full[:nu] = np.maximum(act_ml, 0)
                    qs_full = np.zeros((B_w,), dtype=np.int32); qs_full[:nu] = np.maximum(qstar_ml, 0)
                    le1, wdl_act, _ = as_ens.score_selected_moves(oi, ci, active_m, act_full)
                    le2, wdl_qs, _ = as_ens.score_selected_moves(oi, ci, active_m, qs_full)
                    wp_act_as = wdl_act[:, 2].astype(np.float64) + 0.5 * wdl_act[:, 1].astype(np.float64)
                    wp_qs_as = wdl_qs[:, 2].astype(np.float64) + 0.5 * wdl_qs[:, 1].astype(np.float64)
                    as_act_map = {int(e): float(w) for e, w in zip(le1, wp_act_as)}
                    as_qs_map = {int(e): float(w) for e, w in zip(le2, wp_qs_as)}

                    # Also compute raw `g_as` = max_{top-12 AS} - AS(act_ml) for diagnostic comparison
                    le_tk, _, cw_as, _, nc_as = as_ens.score_top_k(oi, ci, active_m, top_k=12)
                    tk_row = {int(e): ri for ri, e in enumerate(le_tk)}
                    for i in range(nu):
                        if i not in as_act_map:
                            continue
                        va_i = as_act_map[i]
                        vq_i = as_qs_map[i]
                        g_split[s0 + i] = max(0.0, vq_i - va_i)
                        ri = tk_row.get(i, -1)
                        nc = int(nc_as[ri]) if ri >= 0 else 0
                        vmax_i = max(va_i, float(np.max(cw_as[ri, :nc])) if nc > 0 else va_i)
                        g_as[s0 + i] = max(0.0, vmax_i - va_i)

            # Posteriors
            log_pr_v14 = log_p0 + log_jac + log_v5_lag
            wt_s = np.empty((8, U), dtype=np.float64)
            for bi in range(8):
                lj = log_pr_v14 + lp_sp[bi]; lz = _lse(lj, axis=0)
                wt_s[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt_s[bi] /= wt_s[bi].sum()
            xb = float(pm.bag_before) / 86.0
            w0_np = np.asarray(DEFAULT_STACK_SPREAD_W0, dtype=np.float64); w0_np /= w0_np.sum()
            w1_np = np.asarray(DEFAULT_STACK_SPREAD_W1, dtype=np.float64); w1_np /= w1_np.sum()
            wb = (1.0 - xb) * w0_np + xb * w1_np
            p_v14 = float(wb[0]) * p_hg + (wb[1:, None] * wt_s).sum(axis=0); p_v14 /= p_v14.sum()

            lj_q = log_p0 + log_jac + lp_qwp16
            p_qfull = np.exp(np.clip(lj_q - _lse(lj_q, axis=0), -700.0, 0.0)); p_qfull /= p_qfull.sum()
    finally:
        v5_pol.close(); as_ens.close(); ctx.close()

    # Parallel exact bag==0 CRN evaluation of M_bar[M, U] across 8 GPUs
    ctx_mp = mp.get_context("spawn")
    rq = ctx_mp.Queue()
    procs = []
    n_gpus = min(8, torch.cuda.device_count())
    all_idx = np.arange(U, dtype=np.int32)
    for g in range(n_gpus):
        sub_idx = all_idx[g::n_gpus]
        pr = ctx_mp.Process(
            target=_eval_leaves_worker,
            args=(g, weights_dir, pub_cur.current_cgp, pub_cur.turn_number, cands_ml, uniq_lvs[sub_idx], sub_idx, r_per_leaf, eg_budget, seed_base, rq),
        )
        pr.start()
        procs.append(pr)

    M_bar = np.zeros((len(cands_ml), U), dtype=np.float64)
    ex_sum = 0; tot_sum = 0
    for _ in range(n_gpus):
        r = rq.get()
        if "error" in r:
            for pr in procs:
                pr.terminate()
            raise RuntimeError(f"Worker GPU {r['gpu_id']} failed:\n{r['error']}")
        M_bar[:, r["leaf_indices"]] = r["M_bar"]
        ex_sum += int(r["exact"]); tot_sum += int(r["tot"])
    for pr in procs:
        pr.join()

    np.savez_compressed(
        f"artifacts/tmp/r18_step1a_{tag_name}.npz",
        M_bar=M_bar, g_split=g_split, g_qnet=g_qnet, g_as=g_as,
        p_hg=p_hg, p_v5=p_v5, p_qfull=p_qfull, p_v14=p_v14, uniq_lvs=uniq_lvs,
    )
    # Identify true leave index
    true_lv = rack_str_to_counts(true_leave_str)
    matches = np.flatnonzero(np.all(uniq_lvs == true_lv[None, :], axis=1))
    idx_true = int(matches[0]) if matches.size > 0 else -1

    # Blueprint x0 = argmax under uniform hypergeometric p_hg
    ev_unif = M_bar @ p_hg
    b0 = int(np.argmax(ev_unif))
    x0 = np.zeros((len(cands_ml),), dtype=np.float64); x0[b0] = 1.0

    # Solve all arms!
    arms_out = {}
    def _rec(name: str, x: np.ndarray, res=None) -> None:
        ev_u = float(x @ (M_bar @ p_hg))
        ev_v5 = float(x @ (M_bar @ p_v5))
        ev_v14 = float(x @ (M_bar @ p_v14))
        ev_true = float(x @ M_bar[:, idx_true]) if idx_true >= 0 else float("nan")
        w_v, m_v = local_safety_violation(M_bar, x, x0, g_split, p_hg)
        supp = [(cands_siu[i], round(float(x[i]), 4)) for i in np.argsort(-x) if x[i] > 1e-4]
        arms_out[name] = {
            "support": supp,
            "is_mixed": bool(np.max(x) < 1.0 - 1e-6),
            "ev_unif_pct": round(100.0 * ev_u, 2),
            "ev_v5_pct": round(100.0 * ev_v5, 2),
            "ev_v14_pct": round(100.0 * ev_v14, 2),
            "ev_true_leave_pct": round(100.0 * ev_true, 2),
            "viol_vs_gsplit_mean_bps": round(1e4 * w_v, 2),
            "viol_vs_gsplit_max_bps": round(1e4 * m_v, 2),
            "safe_cap_bps": round(1e4 * res.safe_exploit_capacity, 2) if res is not None else None,
        }

    _rec("A_unif", x0)
    x_v5 = np.zeros_like(x0); x_v5[int(np.argmax(M_bar @ p_v5))] = 1.0
    _rec("B_v5_uncon", x_v5)
    r_g0 = solve_safe_best_response_lp(M_bar, p_v5, x0, np.zeros(U))
    _rec("C_v5_safe_g0", r_g0.x, r_g0)
    r_sp = solve_safe_best_response_lp(M_bar, p_v5, x0, g_split)
    _rec("F_v5_safe_split_g", r_sp.x, r_sp)
    r_sp_p = solve_safe_best_response_lp(M_bar, p_v5, x0, g_split, pure_only=True)
    _rec("F_v5_safe_split_pure", r_sp_p.x, r_sp_p)
    r_qn = solve_safe_best_response_lp(M_bar, p_v5, x0, g_qnet)
    _rec("G_v5_safe_qnet_g", r_qn.x, r_qn)
    r_as = solve_safe_best_response_lp(M_bar, p_v5, x0, g_as)
    _rec("G2_v5_safe_as_g", r_as.x, r_as)
    r_qf = solve_safe_best_response_lp(M_bar, p_qfull, x0, g_split)
    _rec("H_qfull_safe_split_g", r_qf.x, r_qf)
    r_qfp = solve_safe_best_response_lp(M_bar, p_qfull, x0, g_split, pure_only=True)
    _rec("H_qfull_safe_split_pure", r_qfp.x, r_qfp)
    x_v14 = np.zeros_like(x0); x_v14[int(np.argmax(M_bar @ p_v14))] = 1.0
    _rec("I_v14_uncon", x_v14)
    x_mm, t_mm = solve_maxmargin_lp(M_bar, x0, g_split)
    _rec("J_maxmargin_split", x_mm)

    # Top binding dual leaves for F_v5_safe_split_g and H_qfull_safe_split_g
    _ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    def _lv_str(row: np.ndarray) -> str:
        return "".join(_ALPHA[c] * int(row[c]) for c in range(ALPHABET_SIZE) if row[c] > 0)

    def _top_duals(lam: np.ndarray) -> list[dict[str, Any]]:
        ord_d = np.argsort(-lam)[:8]
        return [
            {
                "leave": _lv_str(uniq_lvs[i]),
                "lambda": round(float(lam[i]), 5),
                "g_split_pct": round(100.0 * float(g_split[i]), 2),
                "g_qnet_pct": round(100.0 * float(g_qnet[i]), 2),
                "p_hg_pct": round(100.0 * float(p_hg[i]), 3),
                "p_v5_pct": round(100.0 * float(p_v5[i]), 3),
            }
            for i in ord_d if lam[i] > 1e-6
        ]

    gift_stats = {
        "U_leaves": U,
        "exact_eg_pct": round(100.0 * ex_sum / max(1, tot_sum), 2),
        "g_split_mean_pct": round(100.0 * float(p_hg @ g_split), 2),
        "g_split_p10_p50_p90_pct": [round(100.0 * float(x), 2) for x in np.percentile(g_split, [10, 50, 90])],
        "g_qnet_mean_pct": round(100.0 * float(p_hg @ g_qnet), 2),
        "g_as_mean_pct": round(100.0 * float(p_hg @ g_as), 2),
        "true_leave": true_leave_str,
        "true_leave_g_split_pct": round(100.0 * float(g_split[idx_true]), 2) if idx_true >= 0 else None,
        "true_leave_g_qnet_pct": round(100.0 * float(g_qnet[idx_true]), 2) if idx_true >= 0 else None,
        "true_leave_p_v5_bits": round(math.log2(float(p_v5[idx_true]) / float(p_hg[idx_true])), 3) if idx_true >= 0 else None,
        "true_leave_p_v14_bits": round(math.log2(float(p_v14[idx_true]) / float(p_hg[idx_true])), 3) if idx_true >= 0 else None,
        "maxmargin_t_pct": round(100.0 * t_mm, 2),
    }

    return {
        "cands": cands_siu,
        "gift_stats": gift_stats,
        "arms": arms_out,
        "top_duals_v5": _top_duals(r_sp.dual_lambda),
        "top_duals_qfull": _top_duals(r_qf.dual_lambda),
    }


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.4/nwl23"
    ctx = GameContext()
    # 1. ALLETEN Ply 22
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_al22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_al20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)
    al_cands = ["ex.ELLT", "ex.AEELLNT", "ex.EELLNT", "ex.EELLT", "B6.ALLEE", "B6.ANELE", "8K.(YE)NTE"]
    with VecGameEnv(ctx, batch_size=1, num_threads=1) as va:
        va.load_cgp(pub_al22.current_cgp, slot=0, turn_number=pub_al22.turn_number)
        obs_a, csr_a = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo0, hi0 = int(csr_a.move_offsets[0]), int(csr_a.move_offsets[1])
        s2m = {csr_move_to_siu(obs_a.board_tiles[0].reshape(15, 15), obs_a.board_is_blank[0].reshape(15, 15), csr_a, lo0 + k): k for k in range(hi0 - lo0)}
        al_mls = [s2m[s] for s in al_cands]

    # 2. TRIGO Ply 22
    tr_lines = Path("web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg").read_text().splitlines()
    tr_pre = []
    for ln in tr_lines:
        if "TRIGO" in ln:
            break
        tr_pre.append(ln)
    pub_tr = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(tr_pre), "?EGIORT"), hist_len=12)
    rel = load_release_defaults(weights_dir, preset="search")
    as_tmp = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=24, device="cuda:0", use_bf16=True, rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=2,
    )
    with VecGameEnv(ctx, batch_size=1, num_threads=1) as vt:
        vt.load_cgp(pub_tr.current_cgp, slot=0, turn_number=pub_tr.turn_number)
        obs_t, csr_t = vt.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo_t, hi_t = int(csr_t.move_offsets[0]), int(csr_t.move_offsets[1])
        _, cl_t, _, _, nc_t = as_tmp.score_top_k(obs_t, csr_t, np.array([True]), top_k=hi_t - lo_t)
        tr_cands, tr_mls = [], []
        for i in range(min(10, int(nc_t[0]))):
            ml = int(cl_t[0, i])
            tr_mls.append(ml)
            tr_cands.append(csr_move_to_siu(obs_t.board_tiles[0].reshape(15, 15), obs_t.board_is_blank[0].reshape(15, 15), csr_t, lo_t + ml))
        for ml in range(hi_t - lo_t):
            s = csr_move_to_siu(obs_t.board_tiles[0].reshape(15, 15), obs_t.board_is_blank[0].reshape(15, 15), csr_t, lo_t + ml)
            if s == "15B.TRIGO" and s not in tr_cands:
                tr_cands.append(s); tr_mls.append(ml)
    as_tmp.close(); ctx.close()

    print("[R18 Step 1a] Running ALLETEN Ply 22 (exact U=1,201 leaves, R=16 CRN exact bag==0/leaf)...", flush=True)
    al_out = _compute_gifts_and_posteriors(
        tag_name="alleten",
        weights_dir=weights_dir, pub_cur=pub_al22, pub_prev=pub_al20,
        cands_siu=al_cands, cands_ml=al_mls, true_leave_str="EIRSTU",
        r_per_leaf=16, eg_budget=16000, seed_base=180001,
    )
    print("\n=== ALLETEN Ply 22 Safe Subgame LP Results ===", flush=True)
    print("  Gift stats:", json.dumps(al_out["gift_stats"]), flush=True)
    for k, v in al_out["arms"].items():
        print(f"  {k:24s}: {v['support']} | true={v['ev_true_leave_pct']:5.2f}% | v5={v['ev_v5_pct']:5.2f}% | unif={v['ev_unif_pct']:5.2f}% | max_viol={v['viol_vs_gsplit_max_bps']:5.1f}bp", flush=True)
    print("  Top binding dual leaves (v5):", al_out["top_duals_v5"][:5], flush=True)

    print("\n[R18 Step 1a] Running TRIGO Ply 22...", flush=True)
    tr_out = _compute_gifts_and_posteriors(
        tag_name="trigo",
        weights_dir=weights_dir, pub_cur=pub_tr, pub_prev=None,
        cands_siu=tr_cands, cands_ml=tr_mls, true_leave_str="CGINNST",
        r_per_leaf=16, eg_budget=16000, seed_base=180002,
    )
    print("\n=== TRIGO Ply 22 Safe Subgame LP Results ===", flush=True)
    print("  Gift stats:", json.dumps(tr_out["gift_stats"]), flush=True)
    for k, v in tr_out["arms"].items():
        print(f"  {k:24s}: {v['support']} | true={v['ev_true_leave_pct']:5.2f}% | v5={v['ev_v5_pct']:5.2f}% | unif={v['ev_unif_pct']:5.2f}% | max_viol={v['viol_vs_gsplit_max_bps']:5.1f}bp", flush=True)
    print("  Top binding dual leaves (v5):", tr_out["top_duals_v5"][:5], flush=True)

    out_p = Path("runs/r18-step1-exact-diag/nigel_safe_lp.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "alleten": al_out, "trigo": tr_out}, indent=2) + "\n")
    print(f"\nSaved {out_p} in {time.time() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
