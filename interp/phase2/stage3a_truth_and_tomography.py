#!/usr/bin/env python3
"""Phase 2 Stage 3A: Truth Anchor & 2x2 Matched-World Continuation-Gap Tomography.

Answers Fable's #1 validity question ("Is 97.6%-reliable `r_post_lex` actually RIGHT, or shared
teacher bias?") and Astra's #1 strategic question ("Does ZeroBerry systematically choose moves
whose value only becomes apparent when a strong player executes the continuation?").

Runs on 800 stratified VAL `diff_leave_h24` pairs (oversampling the `unexplained_diff_leave_board`
mystery bucket and the top `|r_post_lex|` tail; NEVER touches TEST_SEED = 42!):
  - High-precision H/H control: R=128 matched worlds (split-half R=64 vs R=64) at 4-ply AND terminal!
  - Full 2x2 continuation factorial: H/H, Q/H, H/Q, Q/Q on R=32 matched hidden worlds (identical
    world seeds across all 4 arms!) at 4-ply AND terminal!
  - Computes:
      1. Truth slope: regress realized terminal Δ(ZB - C16) on `r_post_lex` under H/H, Q/H, H/Q, Q/Q!
      2. Exact Astra decomposition:
           G_horizon = D_HH^term - D_HH^4ply
           G_own     = D_QH^term - D_HH^term   (our strong execution advantage!)
           G_opp     = D_HQ^term - D_HH^term   (opponent threat recognition!)
           G_inter   = D_QQ^term - D_QH^term - D_HQ^term + D_HH^term
      3. Incremental R2 explaining `r_post_lex` from [G_mc_hi_prec, G_horizon, G_own, G_opp, G_inter]
      4. Fable's 3-Bin Triage of large `|r_post_lex| >= 3pt` positions:
           - Bin 1: H/H-confirmed (prosaic horizon/lexical)
           - Bin 2: Confirmed under NEITHER (shared ZB teacher bias!)
           - Bin 3: Q/Q or Q/H-ONLY confirmed (true alien / strong-continuation setups!)
         Exports the top Bin 3 positions for direct inspection!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from interp.rollout_verify import build_cgp_from_state, find_matching_move_idx
from interp.verify_surprising_rules import _format_move_str

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")
ALPHA = "?" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - p) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    return float(np.dot(a0, b0) / max(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)), 1e-12))


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - x.mean()
    yc = y - y.mean()
    return float(np.dot(xc, yc) / max(float(np.dot(xc, xc)), 1e-12))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 2 Stage 3A: Truth Anchor & Continuation Tomography.")
    p.add_argument("--n-pairs", type=int, default=600)
    p.add_argument("--worlds-hh", type=int, default=128)
    p.add_argument("--worlds-fac", type=int, default=32)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading Stage 1A cache, datasets, primitives, and Cyborg-16...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    lex = dict(np.load(PHASE2_TMP / "stage1a_lexical_oracle_cache.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)
    c16_va = (va_rm["R_mid"] @ w16).astype(np.float64)

    dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
    ti, tj = lex["dl_tr_i"][dl_v_tr], lex["dl_tr_j"][dl_v_tr]
    vi, vj = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
    L_tr, L_va = lex["dl_L_tr"][dl_v_tr], lex["dl_L_va"][dl_v_va]

    y_tr = (tr_ds["mv_as_sp"][ti] - tr_ds["mv_as_sp"][tj]).astype(np.float64) - (tr_ds["mv_eq"][ti] - tr_ds["mv_eq"][tj]).astype(np.float64)
    y_va = (va_ds["mv_as_sp"][vi] - va_ds["mv_as_sp"][vj]).astype(np.float64) - (va_ds["mv_eq"][vi] - va_ds["mv_eq"][vj]).astype(np.float64)
    y_va_total_sp = (va_ds["mv_as_sp"][vi] - va_ds["mv_as_sp"][vj]).astype(np.float64)
    y_va_total_wp = (va_ds["mv_as_wp"][vi] - va_ds["mv_as_wp"][vj]).astype(np.float64)

    dX_tr = (tr_fv["X"][ti] - tr_fv["X"][tj]).astype(np.float32)
    dX_va = (va_fv["X"][vi] - va_fv["X"][vj]).astype(np.float32)

    m129 = Ridge(alpha=200.0).fit(dX_tr, y_tr)
    mlex = Ridge(alpha=200.0).fit(np.hstack([dX_tr, L_tr]), y_tr)
    pred_129_va = m129.predict(dX_va)
    pred_lex_va = mlex.predict(np.hstack([dX_va, L_va]))
    r129_va = y_va - pred_129_va
    rlex_va = y_va - pred_lex_va

    # Identify mystery bucket ("unexplained_diff_leave_board": both placements, dSp > 0, -dOpp < 3.0)
    mt_a, mt_b = va_ds["mv_type"][vi], va_ds["mv_type"][vj]
    neg_dopp = -(va_ds["mv_as_opp"][vi] - va_ds["mv_as_opp"][vj])
    is_mystery = (mt_a == 0) & (mt_b == 0) & (y_va_total_sp > 0.0) & (neg_dopp < 3.0)

    # Stratified sample of `n_pairs`: 50% top |r_post_lex| (half from mystery bucket!), 50% random across VAL
    rng = np.random.default_rng(3030)
    n_tot = len(vi)
    n_sel = min(args.n_pairs, n_tot)
    n_top_m = n_sel // 4
    n_top_a = n_sel // 4
    m_idx = np.flatnonzero(is_mystery)
    top_m = m_idx[np.argsort(-np.abs(rlex_va[m_idx]))[:n_top_m]]
    rem1 = np.setdiff1d(np.arange(n_tot), top_m, assume_unique=True)
    top_a = rem1[np.argsort(-np.abs(rlex_va[rem1]))[:n_top_a]]
    rem2 = np.setdiff1d(rem1, top_a, assume_unique=True)
    rand_u = rng.choice(rem2, size=n_sel - len(top_m) - len(top_a), replace=False)
    sel = np.sort(np.concatenate([top_m, top_a, rand_u]))
    sel_is_rand = np.isin(sel, rand_u)
    sel_is_mystery = is_mystery[sel]
    print(f"Selected {len(sel)} VAL diff_leave_h24 pairs (mystery={sel_is_mystery.sum()}, rand_ctrl={sel_is_rand.sum()}, mean |r_post_lex|={np.abs(rlex_va[sel]).mean():.2f} pts)", flush=True)

    R_hh = int(args.worlds_hh)
    R_fac = int(args.worlds_fac)
    arms = [("H/H", "hasty", "hasty"), ("Q/H", "zbq", "hasty"), ("H/Q", "hasty", "zbq"), ("Q/Q", "zbq", "zbq")]

    # Output arrays [n_sel]
    hh_4p_sp = np.zeros(len(sel), dtype=np.float64)
    hh_term_sp = np.zeros(len(sel), dtype=np.float64)
    hh_term_wp = np.zeros(len(sel), dtype=np.float64)
    hh_term_sp_h0 = np.zeros(len(sel), dtype=np.float64)
    hh_term_sp_h1 = np.zeros(len(sel), dtype=np.float64)
    hh_term_std_diff = np.zeros(len(sel), dtype=np.float64)  # std(sp_A) - std(sp_B) -> realized volatility diff!

    fac_4p_sp = {a[0]: np.zeros(len(sel), dtype=np.float64) for a in arms}
    fac_term_sp = {a[0]: np.zeros(len(sel), dtype=np.float64) for a in arms}
    fac_term_wp = {a[0]: np.zeros(len(sel), dtype=np.float64) for a in arms}
    fac_term_se_sp = {a[0]: np.zeros(len(sel), dtype=np.float64) for a in arms}
    ok_mask = np.zeros(len(sel), dtype=bool)

    with GameContext() as ctx:
        plq = torch.load("artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", map_location="cpu", weights_only=False)
        qnet = ZeroBerryQNet(
            ModelConfig.from_dict(plq["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        ).to(device).eval()
        qnet.load_state_dict(plq["model_state_dict"])
        qpol = NeuralQPolicy(qnet, device=device)

        src = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=True)
        sim_hh = VecGameEnv(ctx, batch_size=2 * R_hh, num_threads=20, include_diagnostics=False)
        sim_fac = VecGameEnv(ctx, batch_size=2 * R_fac, num_threads=20, include_diagnostics=True)

        t_loop = time.perf_counter()
        try:
            for si, k_idx in enumerate(sel):
                ma, mb = int(vi[k_idx]), int(vj[k_idx])
                pos = int(va_ds["mv_pos_idx"][ma])
                sc = va_ds["pos_scalars"][pos]
                cgp = build_cgp_from_state(
                    va_ds["pos_board_tiles"][pos], va_ds["pos_board_is_blank"][pos],
                    va_ds["pos_my_rack"][pos], va_ds["pos_unseen"][pos],
                    int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4]),
                )
                src.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr0 = src.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
                la = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][ma]), int(va_ds["mv_row"][ma]), int(va_ds["mv_col"][ma]), int(va_ds["mv_dir"][ma]), int(va_ds["mv_tlen"][ma]), va_ds["mv_tiles"][ma], va_ds["mv_tblank"][ma])
                lb = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][mb]), int(va_ds["mv_row"][mb]), int(va_ds["mv_col"][mb]), int(va_ds["mv_dir"][mb]), int(va_ds["mv_tlen"][mb]), va_ds["mv_tiles"][mb], va_ds["mv_tblank"][mb])
                if la < 0 or lb < 0:
                    continue
                ok_mask[si] = True

                # --- 1) High-precision pure-C H/H (R_hh = 128 worlds, 4-ply + terminal) ---
                ws_hh = ctx.xoshiro_seeds(7_100_000 + pos * 31, R_hh)
                obs, _ = sim_hh.fork_crn_csr(
                    src, np.zeros(2 * R_hh, dtype=np.int32),
                    np.array([la] * R_hh + [lb] * R_hh, dtype=np.int32),
                    np.concatenate([ws_hh, ws_hh]),
                    sort_by_equity=False, sort_moves=False, preserve_opp_leave=False,
                )
                for ply in range(1, 80):
                    live = obs.game_over == 0
                    if not np.any(live):
                        break
                    sim_hh.play_policy(Policy.HASTY, env_mask=live.astype(np.uint8))
                    if ply == 3:
                        # 1 move already played (la/lb) + 3 plies = 4 plies total!
                        s0_4, s1_4 = sim_hh.get_scores()
                        sp4 = (s0_4 - s1_4).astype(np.float64)
                        hh_4p_sp[si] = float(np.mean(sp4[:R_hh] - sp4[R_hh:]))
                    obs, _ = sim_hh.observe_and_gen_csr(env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
                s0_t, s1_t = sim_hh.get_scores()
                spt = (s0_t - s1_t).astype(np.float64)
                wpt = (s0_t > s1_t).astype(np.float64) + 0.5 * (s0_t == s1_t).astype(np.float64)
                dsp_hh = spt[:R_hh] - spt[R_hh:]
                hh_term_sp[si] = float(np.mean(dsp_hh))
                hh_term_wp[si] = float(np.mean(wpt[:R_hh] - wpt[R_hh:]))
                hh_term_sp_h0[si] = float(np.mean(dsp_hh[: R_hh // 2]))
                hh_term_sp_h1[si] = float(np.mean(dsp_hh[R_hh // 2 :]))
                hh_term_std_diff[si] = float(np.std(spt[:R_hh]) - np.std(spt[R_hh:]))

                # --- 2) Matched-world 2x2 factorial (H/H, Q/H, H/Q, Q/Q on identical R_fac = 32 worlds!) ---
                ws_fac = ws_hh[:R_fac]
                for aname, my_pol, opp_pol in arms:
                    obs, csr = sim_fac.fork_crn_csr(
                        src, np.zeros(2 * R_fac, dtype=np.int32),
                        np.array([la] * R_fac + [lb] * R_fac, dtype=np.int32),
                        np.concatenate([ws_fac, ws_fac]),
                        sort_by_equity=True, sort_moves=False, preserve_opp_leave=False,
                    )
                    for ply in range(1, 70):
                        live = obs.game_over == 0
                        if not np.any(live):
                            break
                        if my_pol == "hasty" and opp_pol == "hasty":
                            sim_fac.play_policy(Policy.HASTY, env_mask=live.astype(np.uint8))
                            obs, _ = sim_fac.observe_and_gen_csr(env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
                        else:
                            on_p0 = obs.player_on_turn == 0
                            actions = np.full(2 * R_fac, -1, dtype=np.int32)
                            need_q = live & ((on_p0 & (my_pol == "zbq")) | ((~on_p0) & (opp_pol == "zbq")))
                            need_h = live & (~need_q)
                            if np.any(need_q):
                                qa = qpol(obs, csr, need_q)
                                actions[need_q] = qa[need_q]
                            if np.any(need_h):
                                for e in np.flatnonzero(need_h):
                                    lo, hi = int(csr.move_offsets[e]), int(csr.move_offsets[e + 1])
                                    eq = csr.static_equity[lo:hi]
                                    actions[e] = int(np.argmax(np.where(np.isfinite(eq), eq, -1e9)))
                            obs, csr = sim_fac.step_obs_gen_csr(
                                move_indices=actions, auto_reply_policy=Policy.NONE,
                                env_mask=live.astype(np.uint8),
                                sort_by_equity=(my_pol == "hasty" or opp_pol == "hasty"),
                                sort_moves=False,
                            )
                        if ply == 3:
                            s0_4, s1_4 = sim_fac.get_scores()
                            sp4 = (s0_4 - s1_4).astype(np.float64)
                            fac_4p_sp[aname][si] = float(np.mean(sp4[:R_fac] - sp4[R_fac:]))
                    s0_t, s1_t = sim_fac.get_scores()
                    spt = (s0_t - s1_t).astype(np.float64)
                    wpt = (s0_t > s1_t).astype(np.float64) + 0.5 * (s0_t == s1_t).astype(np.float64)
                    dsp_f = spt[:R_fac] - spt[R_fac:]
                    fac_term_sp[aname][si] = float(np.mean(dsp_f))
                    fac_term_wp[aname][si] = float(np.mean(wpt[:R_fac] - wpt[R_fac:]))
                    fac_term_se_sp[aname][si] = float(dsp_f.std(ddof=1) / np.sqrt(R_fac))

                if (si + 1) % 50 == 0 or (si + 1) == len(sel):
                    el = time.perf_counter() - t_loop
                    print(f"  Tomography progress: {si+1:3d}/{len(sel)} pairs ({(si+1)/max(el,1e-6):.2f} pairs/s, {el:.1f}s)", flush=True)
        finally:
            src.close()
            sim_hh.close()
            sim_fac.close()

    # Save raw tomography arrays for Stage 3B/3D reuse!
    np.savez_compressed(
        PHASE2_TMP / "stage3a_tomography_arrays.npz",
        sel=sel, ok_mask=ok_mask, sel_is_rand=sel_is_rand, sel_is_mystery=sel_is_mystery,
        y_va_total_sp=y_va_total_sp[sel], y_va_total_wp=y_va_total_wp[sel],
        y_va_resid=y_va[sel], r129_va=r129_va[sel], rlex_va=rlex_va[sel],
        hh_4p_sp=hh_4p_sp, hh_term_sp=hh_term_sp, hh_term_wp=hh_term_wp,
        hh_term_sp_h0=hh_term_sp_h0, hh_term_sp_h1=hh_term_sp_h1, hh_term_std_diff=hh_term_std_diff,
        **{f"fac_4p_{k.replace('/','')}": v for k, v in fac_4p_sp.items()},
        **{f"fac_term_sp_{k.replace('/','')}": v for k, v in fac_term_sp.items()},
        **{f"fac_term_wp_{k.replace('/','')}": v for k, v in fac_term_wp.items()},
    )

    # =========================================================================
    # ANALYSIS: Truth Slope, Continuation Decomposition, & 3-Bin Alien Triage!
    # =========================================================================
    ok = ok_mask
    d_eq = (va_ds["mv_eq"][vi[sel]] - va_ds["mv_eq"][vj[sel]]).astype(np.float64)
    # Realized post-equity spread diff: D_real_resid = D_term_sp - Δeq (same scale as y_va!)
    # And residualized realized truth beyond pred_lex: real_rlex = (D_term_sp - Δeq) - pred_lex_va[sel]
    real_hh_rlex = (hh_term_sp - d_eq) - pred_lex_va[sel]
    real_qh_rlex = (fac_term_sp["Q/H"] - d_eq) - pred_lex_va[sel]
    real_hq_rlex = (fac_term_sp["H/Q"] - d_eq) - pred_lex_va[sel]
    real_qq_rlex = (fac_term_sp["Q/Q"] - d_eq) - pred_lex_va[sel]

    rlex_s = rlex_va[sel]
    ytot_s = y_va_total_sp[sel]
    ywp_s = y_va_total_wp[sel]

    # Split-half reliability of H/H 128-world terminal spread
    rh_hh = _corr(hh_term_sp_h0[ok], hh_term_sp_h1[ok])
    rel_hh_128 = 2.0 * rh_hh / max(1.0 + rh_hh, 1e-6)

    truth_report = {}
    for slice_tag, sm in [
        ("all_selected", ok),
        ("random_unbiased_subset", ok & sel_is_rand),
        ("mystery_unexplained_diff_leave", ok & sel_is_mystery),
    ]:
        sl = {}
        for aname, sp_arr, wp_arr, rr_arr in [
            ("H/H_128w", hh_term_sp, hh_term_wp, real_hh_rlex),
            ("H/H_32w", fac_term_sp["H/H"], fac_term_wp["H/H"], (fac_term_sp["H/H"] - d_eq) - pred_lex_va[sel]),
            ("Q/H_32w", fac_term_sp["Q/H"], fac_term_wp["Q/H"], real_qh_rlex),
            ("H/Q_32w", fac_term_sp["H/Q"], fac_term_wp["H/Q"], real_hq_rlex),
            ("Q/Q_32w", fac_term_sp["Q/Q"], fac_term_wp["Q/Q"], real_qq_rlex),
        ]:
            sl[aname] = {
                "mean_real_dsp_pts": round(float(np.mean(sp_arr[sm])), 3),
                "mean_real_dwp_pp": round(float(np.mean(wp_arr[sm]) * 100.0), 3),
                "zb_mean_dsp_pts": round(float(np.mean(ytot_s[sm])), 3),
                "zb_mean_dwp_pp": round(float(np.mean(ywp_s[sm]) * 100.0), 3),
                "slope_real_total_on_zb_total": round(_slope(ytot_s[sm], sp_arr[sm]), 4),
                "corr_real_total_zb_total": round(_corr(ytot_s[sm], sp_arr[sm]), 4),
                "truth_slope_on_r_post_lex": round(_slope(rlex_s[sm], rr_arr[sm]), 4),
                "corr_real_rlex_with_zb_rlex": round(_corr(rlex_s[sm], rr_arr[sm]), 4),
            }
        truth_report[slice_tag] = {"n": int(sm.sum()), "arms": sl}

    # Astra's exact continuation-gap decomposition on `ok` pairs (5-fold / half-split CV R2 predicting `r_post_lex`!)
    G_mc_4p = (hh_4p_sp - d_eq) - pred_lex_va[sel]   # higher-precision 128w 4-ply minus 64w pred
    G_horizon = hh_term_sp - hh_4p_sp                # terminal - 4-ply under H/H
    G_own = fac_term_sp["Q/H"] - fac_term_sp["H/H"]  # our own Q execution advantage
    G_opp = fac_term_sp["H/Q"] - fac_term_sp["H/H"]  # opponent Q threat recognition
    G_inter = fac_term_sp["Q/Q"] - fac_term_sp["Q/H"] - fac_term_sp["H/Q"] + fac_term_sp["H/H"]

    idx_ok = np.flatnonzero(ok)
    half = len(idx_ok) // 2
    tr_i_cv, va_i_cv = idx_ok[:half], idx_ok[half:]
    decomp_ladder = {}
    blocks = [
        ("A1_hi_prec_4ply_HH", np.column_stack([hh_4p_sp - d_eq])),
        ("A2_plus_horizon_HH_term", np.column_stack([hh_4p_sp - d_eq, G_horizon])),
        ("A3_plus_G_own_QH", np.column_stack([hh_4p_sp - d_eq, G_horizon, G_own])),
        ("A4_plus_G_opp_HQ", np.column_stack([hh_4p_sp - d_eq, G_horizon, G_own, G_opp])),
        ("A5_plus_G_inter_QQ", np.column_stack([hh_4p_sp - d_eq, G_horizon, G_own, G_opp, G_inter])),
    ]
    for bname, Xb in blocks:
        reg = Ridge(alpha=10.0).fit(Xb[tr_i_cv], rlex_s[tr_i_cv])
        p_va = reg.predict(Xb[va_i_cv])
        decomp_ladder[bname] = {
            "cv_r2_on_r_post_lex": round(_r2(rlex_s[va_i_cv], p_va), 4),
            "cv_corr_on_r_post_lex": round(_corr(rlex_s[va_i_cv], p_va), 4),
        }

    # Fable's 3-Bin Triage on large |r_post_lex| >= 3.0 pts (where ZB predicts a big non-lexical edge!)
    # Normalize direction so ZB prefers A over B on `r_post_lex` -> sign = sign(rlex_s)
    sgn = np.sign(rlex_s)
    big = ok & (np.abs(rlex_s) >= 3.0)
    hh_dir = sgn * real_hh_rlex
    qq_dir = sgn * real_qq_rlex
    qh_dir = sgn * real_qh_rlex

    bin1_hh = big & (hh_dir >= 1.5)
    bin3_qq_only = big & (hh_dir < 1.5) & ((qq_dir >= 2.5) | (qh_dir >= 2.5))
    bin2_neither = big & (~bin1_hh) & (~bin3_qq_only)

    # Export top 15 Bin-3 (Q/Q or Q/H ONLY!) alien candidates!
    b3_idx = np.flatnonzero(bin3_qq_only)
    b3_order = b3_idx[np.argsort(-(np.maximum(qq_dir[b3_idx], qh_dir[b3_idx]) - hh_dir[b3_idx]))[:15]]
    bin3_examples = []
    for si in b3_order:
        k_idx = int(sel[si])
        ma, mb = int(vi[k_idx]), int(vj[k_idx])
        pos = int(va_ds["mv_pos_idx"][ma])
        sc = va_ds["pos_scalars"][pos]
        bin3_examples.append({
            "pos_idx": pos,
            "bag": int(sc[2]),
            "lead_pre": int(sc[0] - sc[1]),
            "rack": "".join(ALPHA[t] * int(va_ds["pos_my_rack"][pos, t]) for t in range(27)),
            "move_A_ZB": _format_move_str(va_ds, ma),
            "move_B_C16": _format_move_str(va_ds, mb),
            "r_post_lex_pts": round(float(rlex_s[si]), 2),
            "zb_total_dsp": round(float(ytot_s[si]), 2),
            "zb_total_dwp_pp": round(float(ywp_s[si] * 100.0), 2),
            "HH_128w_dsp": round(float(hh_term_sp[si]), 2),
            "QH_32w_dsp": round(float(fac_term_sp["Q/H"][si]), 2),
            "HQ_32w_dsp": round(float(fac_term_sp["H/Q"][si]), 2),
            "QQ_32w_dsp": round(float(fac_term_sp["Q/Q"][si]), 2),
            "G_own_pts": round(float(G_own[si]), 2),
            "G_opp_pts": round(float(G_opp[si]), 2),
            "HH_128w_dwp_pp": round(float(hh_term_wp[si] * 100.0), 2),
            "QQ_32w_dwp_pp": round(float(fac_term_wp["Q/Q"][si] * 100.0), 2),
        })

    triage = {
        "n_big_rlex_ge3": int(big.sum()),
        "bin1_HH_confirmed": {"n": int(bin1_hh.sum()), "frac": round(float(bin1_hh.sum() / max(big.sum(), 1)), 4)},
        "bin2_neither_zb_bias_or_noise": {"n": int(bin2_neither.sum()), "frac": round(float(bin2_neither.sum() / max(big.sum(), 1)), 4)},
        "bin3_QQ_or_QH_only_alien": {"n": int(bin3_qq_only.sum()), "frac": round(float(bin3_qq_only.sum() / max(big.sum(), 1)), 4)},
        "top_bin3_examples": bin3_examples,
    }

    print("\n=== STAGE 3A TRUTH ANCHOR (VAL diff_leave_h24) ===", flush=True)
    print(f"H/H 128w split-half reliability: {rel_hh_128:.4f}")
    for stag, blk in truth_report.items():
        print(f"  [{stag} (n={blk['n']})]")
        for an, st in blk["arms"].items():
            print(
                f"    {an:10s}: real_dSp={st['mean_real_dsp_pts']:+5.2f} (ZB={st['zb_mean_dsp_pts']:+5.2f}) | "
                f"real_dWP={st['mean_real_dwp_pp']:+5.2f}% (ZB={st['zb_mean_dwp_pp']:+5.2f}%) | "
                f"slope_tot={st['slope_real_total_on_zb_total']:+.3f} | TRUTH_SLOPE(r_post_lex)={st['truth_slope_on_r_post_lex']:+.3f} (r={st['corr_real_rlex_with_zb_rlex']:+.3f})"
            )

    print("\n=== STAGE 3A CONTINUATION DECOMPOSITION LADDER (CV R2 on r_post_lex) ===", flush=True)
    for bn, st in decomp_ladder.items():
        print(f"  {bn:28s}: CV R2={st['cv_r2_on_r_post_lex']:+.4f} (r={st['cv_corr_on_r_post_lex']:+.4f})")

    print("\n=== FABLE 3-BIN TRIAGE (|r_post_lex| >= 3.0 pts) ===", flush=True)
    print(f"  Total big={triage['n_big_rlex_ge3']} | Bin1(H/H)={triage['bin1_HH_confirmed']} | Bin2(Neither)={triage['bin2_neither_zb_bias_or_noise']} | Bin3(Q/Q or Q/H ONLY)={triage['bin3_QQ_or_QH_only_alien']}")
    for ex in bin3_examples[:8]:
        print(
            f"  [BIN3] pos={ex['pos_idx']:5d} bag={ex['bag']:2d} lead={ex['lead_pre']:+4d} rack={ex['rack']:7s} | rlex={ex['r_post_lex_pts']:+5.1f} | "
            f"HH={ex['HH_128w_dsp']:+5.1f} QH={ex['QH_32w_dsp']:+5.1f} HQ={ex['HQ_32w_dsp']:+5.1f} QQ={ex['QQ_32w_dsp']:+5.1f} (G_own={ex['G_own_pts']:+5.1f})\n"
            f"         A(ZB): {ex['move_A_ZB']}  vs  B(C16): {ex['move_B_C16']}"
        )

    out = {
        "n_pairs_ok": int(ok.sum()),
        "worlds_hh": R_hh,
        "worlds_fac": R_fac,
        "hh_128w_split_half_rel": round(rel_hh_128, 4),
        "truth_anchor": truth_report,
        "continuation_decomp_ladder": decomp_ladder,
        "fable_3bin_triage": triage,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage3a_truth_and_tomography.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
