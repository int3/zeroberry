#!/usr/bin/env python3
"""Phase 2 Stage 3F: Fable's Partial Truth-Slope Test + Astra's Decision-Level Pure-C Substitution Audit.

Closes Phase 2 with the two highest-signal decision-level causal tests (strictly on VAL;
NEVER touches TEST_SEED = 42):

PART A — Fable's Partial Truth-Slope Test (on all 500 Stage 3A VAL diff_leave_h24 pairs):
  - Evaluates Pure-C 4-ply CRN (a -> b* -> c* -> d*, ZERO neural nets, preserve_opp_leave=False)
    on R=128 COMPLETELY DISJOINT world seeds (64/64 split-half for exact noise ceiling!).
  - Computes disattenuated R2 of ZeroBerry's `y_resid` and `r_post_lex` explained by Pure-C 4-ply.
  - Regresses Stage 3A's independent H/H_128w (and Q/Q_32w) terminal truth on
    `[Pure-C_4ply_resid, r_post_lex]` simultaneously to estimate the exact PARTIAL truth slope
    of `r_post_lex` controlling for Pure-C lookahead!

PART B — Astra's Common-Position Counterfactual Substitution Audit (N=500 representative VAL states):
  - Evaluates H (HastyBot), Z (ZeroBerry v1.0 AS-a), C8 (Pure-C 4-ply K=8 W=64, spread & WP),
    and C8+Z (forced-inclusion control: Top-8 Hasty U {Z}) at the EXACT same 500 public states.
  - Adjudicates every disagreement set `{H_i, Z_i, C_i}` on R=128 COMPLETELY DISJOINT matched
    H/H terminal worlds (split 64/64 for unbiased cross-fitted `R_shared`!).
  - Reports exact 5-way decision partition (`Z=C=H`, `Z=C!=H`, `Z!=H & C=H`, `C!=H & Z=H`, `All diff`),
    signed independent WP & spread contributions with bootstrap CIs, cross-fitted `R_shared`,
    and how much of any surviving `Z > C` gap is explained by Rule 19 (`r19_excess_duplicate_risk`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import Ridge

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from interp.phase2.stage1a_lexical_oracle import build_cgp_from_state, find_matching_move_idx
from interp.phase2.stage3c_pure_c_lookahead import (
    _safe_leave_adj_scalar,
    _safe_leave_adj_vec,
    calibrate_hasty_sigma_curve,
)
from interp.phase2.stage3d_cyborg19_20 import TILE_DIST_NORM
from interp.slices_and_baseline import _pos_offsets

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0, b0 = a - np.mean(a), b - np.mean(b)
    return float(np.dot(a0, b0) / max(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)), 1e-12))


def _eval_4ply_cands(
    sim: VecGameEnv,
    src: VecGameEnv,
    csr0,
    cand_local_idxs: list[int],
    world_seeds: np.ndarray,
    sig_ab: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Run turn-balanced 4-ply Pure-C CRN (a -> b* -> c* -> d*) on `cand_local_idxs` x `world_seeds`.
    Returns `(vals_sp [K, W], vals_wp [K, W])` from mover's perspective."""
    K = len(cand_local_idxs)
    W = len(world_seeds)
    tot = K * W
    bs = sim.batch_size
    sig_a, sig_b = sig_ab
    zeros = np.zeros(bs, dtype=np.int32)

    se_all = np.zeros(tot, dtype=np.int32)
    cm_all = np.repeat(np.asarray(cand_local_idxs, dtype=np.int32), W)
    ws_all = np.tile(world_seeds, K)
    klv_all = np.repeat(
        np.array([
            _safe_leave_adj_scalar(
                float(csr0.static_equity[c]), float(csr0.score[c]), float(csr0.klv_leave_value[c])
            )
            for c in cand_local_idxs
        ], dtype=np.float64),
        W,
    )

    out_sp = np.zeros(tot, dtype=np.float64)
    out_wp = np.zeros(tot, dtype=np.float64)
    for c0 in range(0, tot, bs):
        c1 = min(c0 + bs, tot)
        m = c1 - c0
        se = np.full(bs, -1, dtype=np.int32); se[:m] = se_all[c0:c1]
        cm = np.zeros(bs, dtype=np.int32); cm[:m] = cm_all[c0:c1]
        ws = np.zeros(bs, dtype=np.uint64); ws[:m] = ws_all[c0:c1]

        s_obs, s_csr = sim.fork_crn_csr(src, se, cm, ws, sort_by_equity=True, sort_moves=True, preserve_opp_leave=False)
        act = np.zeros(bs, dtype=bool); act[:m] = True
        done = np.zeros(bs, dtype=bool); done[:m] = (s_obs.game_over[:m] == 1)
        m_klv = np.zeros(bs, dtype=np.float64); m_klv[:m] = klv_all[c0:c1]
        o_klv = np.zeros(bs, dtype=np.float64)
        lbag = np.zeros(bs, dtype=np.float64); lbag[:m] = s_obs.bag_size[:m].astype(np.float64)

        for t in range(2):  # 2 full turns = 4 plies (a -> b* -> c* -> d*)
            if t > 0:
                lv = act & (~done)
                if np.any(lv):
                    il = np.flatnonzero(lv)
                    offs = s_csr.move_offsets[il]
                    m_klv[il] = _safe_leave_adj_vec(s_csr.static_equity[offs], s_csr.score[offs], s_csr.klv_leave_value[offs])
                    s_obs, s_csr = sim.step_obs_gen_csr(zeros, Policy.NONE, lv.astype(np.uint8), sort_by_equity=True, sort_moves=True)
                    done[il] |= (s_obs.game_over[il] == 1)
                    lbag[il] = s_obs.bag_size[il].astype(np.float64)
            lv = act & (~done)
            if np.any(lv):
                il = np.flatnonzero(lv)
                offs = s_csr.move_offsets[il]
                o_klv[il] = _safe_leave_adj_vec(s_csr.static_equity[offs], s_csr.score[offs], s_csr.klv_leave_value[offs])
                need = (t == 0)
                s_obs, s_csr = sim.step_obs_gen_csr(zeros, Policy.NONE, lv.astype(np.uint8), sort_by_equity=need, sort_moves=need)
                done[il] |= (s_obs.game_over[il] == 1)
                lbag[il] = s_obs.bag_size[il].astype(np.float64)

        s0_s, s1_s = sim.get_scores()
        sp_m = (s0_s[:m] - s1_s[:m]).astype(np.float64)  # src slot 0 always has mover as player 0!
        dm = done[:m]
        vm = np.where(dm, sp_m, sp_m + m_klv[:m] - o_klv[:m])
        out_sp[c0:c1] = vm
        term_wp = np.where(sp_m > 0, 1.0, np.where(sp_m == 0, 0.5, 0.0))
        sig_m = np.sqrt(sig_a + sig_b * np.maximum(lbag[:m], 0.0))
        out_wp[c0:c1] = np.where(dm, term_wp, ndtr(vm / sig_m))

    return out_sp.reshape(K, W), out_wp.reshape(K, W)


def _eval_terminal_hh_cands(
    sim: VecGameEnv,
    src: VecGameEnv,
    cand_local_idxs: list[int],
    world_seeds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent pure-C H/H terminal rollout of `cand_local_idxs` on matched `world_seeds`."""
    K = len(cand_local_idxs)
    W = len(world_seeds)
    tot = K * W
    bs = sim.batch_size
    se_all = np.zeros(tot, dtype=np.int32)
    cm_all = np.repeat(np.asarray(cand_local_idxs, dtype=np.int32), W)
    ws_all = np.tile(world_seeds, K)
    out_sp = np.zeros(tot, dtype=np.float64)
    out_wp = np.zeros(tot, dtype=np.float64)
    for c0 in range(0, tot, bs):
        c1 = min(c0 + bs, tot)
        m = c1 - c0
        se = np.full(bs, -1, dtype=np.int32); se[:m] = se_all[c0:c1]
        cm = np.zeros(bs, dtype=np.int32); cm[:m] = cm_all[c0:c1]
        ws = np.zeros(bs, dtype=np.uint64); ws[:m] = ws_all[c0:c1]
        s_obs, _ = sim.fork_crn_csr(src, se, cm, ws, sort_by_equity=False, sort_moves=False, preserve_opp_leave=False)
        act = np.zeros(bs, dtype=bool); act[:m] = True
        done = np.zeros(bs, dtype=bool); done[:m] = (s_obs.game_over[:m] == 1)
        for _ in range(70):
            lv = act & (~done)
            if not np.any(lv):
                break
            sim.play_policy(Policy.HASTY, env_mask=lv.astype(np.uint8))
            s_obs, _ = sim.observe_and_gen_csr(env_mask=lv.astype(np.uint8), sort_by_equity=False, sort_moves=False)
            il = np.flatnonzero(lv)
            done[il] |= (s_obs.game_over[il] == 1)
        s0_s, s1_s = sim.get_scores()
        sp_m = (s0_s[:m] - s1_s[:m]).astype(np.float64)
        out_sp[c0:c1] = sp_m
        out_wp[c0:c1] = np.where(sp_m > 0, 1.0, np.where(sp_m == 0, 0.5, 0.0))
    return out_sp.reshape(K, W), out_wp.reshape(K, W)


def _boot_ols_partial(y: np.ndarray, x_pc: np.ndarray, x_rlex: np.ndarray, n_boot: int = 2000, seed: int = 77) -> dict[str, object]:
    """OLS y ~ 1 + b_pc * x_pc + b_rlex * x_rlex with bootstrap 95% CIs."""
    n = len(y)
    X = np.column_stack([np.ones(n), x_pc, x_rlex])
    b_hat, *_ = np.linalg.lstsq(X, y, rcond=None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs_pc = np.zeros(n_boot)
    bs_rl = np.zeros(n_boot)
    for k in range(n_boot):
        ii = idx[k]
        bk, *_ = np.linalg.lstsq(X[ii], y[ii], rcond=None)
        bs_pc[k], bs_rl[k] = bk[1], bk[2]
    return {
        "b_pure_c": round(float(b_hat[1]), 4),
        "b_pure_c_ci95": [round(float(np.percentile(bs_pc, 2.5)), 4), round(float(np.percentile(bs_pc, 97.5)), 4)],
        "b_r_post_lex_partial": round(float(b_hat[2]), 4),
        "b_r_post_lex_ci95": [round(float(np.percentile(bs_rl, 2.5)), 4), round(float(np.percentile(bs_rl, 97.5)), 4)],
    }


def _boot_mean(arr: np.ndarray, n_boot: int = 4000, seed: int = 99) -> dict[str, float]:
    if len(arr) == 0:
        return {"n": 0, "mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    return {
        "n": int(len(arr)),
        "mean": round(float(arr.mean()), 4),
        "se": round(float(ms.std(ddof=1)), 4),
        "ci95_lo": round(float(np.percentile(ms, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(ms, 97.5)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-audit-pos", type=int, default=500)
    ap.add_argument("--search-worlds", type=int, default=64)
    ap.add_argument("--eval-worlds", type=int, default=128)
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading VAL datasets, Stage 1A cache, and Stage 3A arrays...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    lex = dict(np.load(PHASE2_TMP / "stage1a_lexical_oracle_cache.npz"))
    s3a = dict(np.load(PHASE2_TMP / "stage3a_tomography_arrays.npz"))

    dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
    ti, tj = lex["dl_tr_i"][dl_v_tr], lex["dl_tr_j"][dl_v_tr]
    vi, vj = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
    y_tr = (tr_ds["mv_as_sp"][ti] - tr_ds["mv_as_sp"][tj]).astype(np.float64) - (tr_ds["mv_eq"][ti] - tr_ds["mv_eq"][tj]).astype(np.float64)
    mlex = Ridge(alpha=200.0).fit(np.hstack([(tr_fv["X"][ti] - tr_fv["X"][tj]).astype(np.float32), lex["dl_L_tr"][dl_v_tr]]), y_tr)
    pred_lex_va = mlex.predict(np.hstack([(va_fv["X"][vi] - va_fv["X"][vj]).astype(np.float32), lex["dl_L_va"][dl_v_va]]))

    with GameContext() as ctx:
        sig_ab = calibrate_hasty_sigma_curve(ctx, num_games=400, seed=1_500_000)
        src = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=True)
        sim = VecGameEnv(ctx, batch_size=1024, num_threads=20, include_diagnostics=True)
        try:
            # =====================================================================
            # PART A: Fable's Partial Truth-Slope Test on all 500 Stage 3A pairs!
            # =====================================================================
            sel = s3a["sel"]
            ok = s3a["ok_mask"].astype(bool)
            n_p = len(sel)
            pc4_sp_h0 = np.zeros(n_p, dtype=np.float64)
            pc4_sp_h1 = np.zeros(n_p, dtype=np.float64)
            pc4_wp_all = np.zeros(n_p, dtype=np.float64)

            t_a = time.perf_counter()
            for si in range(n_p):
                if not ok[si]:
                    continue
                k_idx = int(sel[si])
                ma, mb = int(vi[k_idx]), int(vj[k_idx])
                pos = int(va_ds["mv_pos_idx"][ma])
                sc = va_ds["pos_scalars"][pos]
                cgp = build_cgp_from_state(
                    va_ds["pos_board_tiles"][pos], va_ds["pos_board_is_blank"][pos],
                    va_ds["pos_my_rack"][pos], va_ds["pos_unseen"][pos],
                    int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4]),
                )
                src.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr0 = src.observe_and_gen_csr(sort_by_equity=True, sort_moves=True)
                la = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][ma]), int(va_ds["mv_row"][ma]), int(va_ds["mv_col"][ma]), int(va_ds["mv_dir"][ma]), int(va_ds["mv_tlen"][ma]), va_ds["mv_tiles"][ma], va_ds["mv_tblank"][ma])
                lb = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][mb]), int(va_ds["mv_row"][mb]), int(va_ds["mv_col"][mb]), int(va_ds["mv_dir"][mb]), int(va_ds["mv_tlen"][mb]), va_ds["mv_tiles"][mb], va_ds["mv_tblank"][mb])
                if la < 0 or lb < 0:
                    ok[si] = False
                    continue
                # Disjoint seeds (8_300_000 base vs Stage 3A's 7_100_000!)
                ws = ctx.xoshiro_seeds(8_300_000 + pos * 37 + si, 128)
                vsp, vwp = _eval_4ply_cands(sim, src, csr0, [la, lb], ws, sig_ab)
                dsp = vsp[0] - vsp[1]
                pc4_sp_h0[si] = float(dsp[:64].mean())
                pc4_sp_h1[si] = float(dsp[64:].mean())
                pc4_wp_all[si] = float((vwp[0] - vwp[1]).mean())
            print(f"Part A (500 Stage-3A pairs x 128w disjoint Pure-C 4-ply) done in {time.perf_counter()-t_a:.1f}s", flush=True)

            pc4_sp = 0.5 * (pc4_sp_h0 + pc4_sp_h1)
            d_eq = (va_ds["mv_eq"][vi[sel]] - va_ds["mv_eq"][vj[sel]]).astype(np.float64)
            zb_tot = s3a["y_va_total_sp"].astype(np.float64)
            zb_res = s3a["y_va_resid"].astype(np.float64)
            rlex = s3a["rlex_va"].astype(np.float64)
            hh_truth = s3a["hh_term_sp"].astype(np.float64)
            qq_truth = s3a["fac_term_sp_QQ"].astype(np.float64)
            pc4_res = pc4_sp - d_eq

            # Split-half reliability of disjoint Pure-C 4-ply (A - B) and residual (A - B - d_eq)
            r_hh_tot = _corr(pc4_sp_h0[ok], pc4_sp_h1[ok])
            rel_tot = (2.0 * r_hh_tot) / (1.0 + r_hh_tot)
            r_hh_res = _corr((pc4_sp_h0 - d_eq)[ok], (pc4_sp_h1 - d_eq)[ok])
            rel_res = (2.0 * r_hh_res) / (1.0 + r_hh_res)

            # Raw & disattenuated R2 of ZB total / ZB resid / r_post_lex explained by Pure-C 4-ply
            r_zb_tot = _corr(zb_tot[ok], pc4_sp[ok])
            r_zb_res = _corr(zb_res[ok], pc4_res[ok])
            # Residualize pc4_res against Stage 1A's pred_lex to match r_post_lex!
            pc4_rlex = pc4_res - pred_lex_va[sel]
            r_rlex_pc4 = _corr(rlex[ok], pc4_rlex[ok])
            r_hh_rlex_pc = _corr((pc4_sp_h0 - d_eq - pred_lex_va[sel])[ok], (pc4_sp_h1 - d_eq - pred_lex_va[sel])[ok])
            rel_rlex_pc = (2.0 * r_hh_rlex_pc) / (1.0 + r_hh_rlex_pc)

            # Fable's Partial Truth-Slope Test: regress truth_rlex on [pc4_rlex, r_post_lex]
            hh_tr_rlex = (hh_truth - d_eq) - pred_lex_va[sel]
            qq_tr_rlex = (qq_truth - d_eq) - pred_lex_va[sel]
            ols_hh = _boot_ols_partial(hh_tr_rlex[ok], pc4_rlex[ok], rlex[ok])
            ols_qq = _boot_ols_partial(qq_tr_rlex[ok], pc4_rlex[ok], rlex[ok])

            # Disagreement regret between ZB and Pure-C 4-ply on the 500 pairs!
            dis = ok & ((zb_tot * pc4_sp) < 0)
            zb_wins_dis = np.where(zb_tot[dis] > 0, hh_truth[dis], -hh_truth[dis])
            zb_wins_dis_qq = np.where(zb_tot[dis] > 0, qq_truth[dis], -qq_truth[dis])

            part_a = {
                "n_ok": int(ok.sum()),
                "pure_c_4ply_mc_rel_total": round(rel_tot, 4),
                "pure_c_4ply_mc_rel_resid": round(rel_res, 4),
                "pure_c_4ply_mc_rel_rlex": round(rel_rlex_pc, 4),
                "corr_zb_total_vs_purec4": round(r_zb_tot, 4),
                "disatt_r2_zb_total_by_purec4": round((r_zb_tot ** 2) / max(rel_tot, 1e-6), 4),
                "corr_zb_resid_vs_purec4_resid": round(r_zb_res, 4),
                "disatt_r2_zb_resid_by_purec4": round((r_zb_res ** 2) / max(rel_res, 1e-6), 4),
                "corr_r_post_lex_vs_purec4_rlex": round(r_rlex_pc4, 4),
                "disatt_r2_r_post_lex_by_purec4": round((r_rlex_pc4 ** 2) / max(rel_rlex_pc, 1e-6), 4),
                "partial_truth_slope_HH128w": ols_hh,
                "partial_truth_slope_QQ32w": ols_qq,
                "disagreements_zb_vs_purec4": {
                    "n_disagree": int(dis.sum()),
                    "zb_minus_purec_truth_HH128w_pts": _boot_mean(zb_wins_dis),
                    "zb_minus_purec_truth_QQ32w_pts": _boot_mean(zb_wins_dis_qq),
                },
            }

            print("\n=== PART A: FABLE PARTIAL TRUTH-SLOPE TEST (500 STAGE-3A PAIRS) ===", flush=True)
            print(f"  Pure-C 4-ply vs ZB total: r={r_zb_tot:+.3f} (disatt R2={part_a['disatt_r2_zb_total_by_purec4']*100:.1f}%) | vs ZB resid: r={r_zb_res:+.3f} (disatt R2={part_a['disatt_r2_zb_resid_by_purec4']*100:.1f}%)", flush=True)
            print(f"  Pure-C 4-ply vs r_post_lex: r={r_rlex_pc4:+.3f} (rel={rel_rlex_pc:.3f}, disatt R2={part_a['disatt_r2_r_post_lex_by_purec4']*100:.1f}%)", flush=True)
            print(f"  Partial truth slope (H/H 128w): b_pureC={ols_hh['b_pure_c']:+.3f} {ols_hh['b_pure_c_ci95']} | b_rlex_partial={ols_hh['b_r_post_lex_partial']:+.3f} {ols_hh['b_r_post_lex_ci95']}", flush=True)
            print(f"  Partial truth slope (Q/Q  32w): b_pureC={ols_qq['b_pure_c']:+.3f} {ols_qq['b_pure_c_ci95']} | b_rlex_partial={ols_qq['b_r_post_lex_partial']:+.3f} {ols_qq['b_r_post_lex_ci95']}", flush=True)
            print(f"  Disagreements (n={dis.sum()}): ZB - PureC truth H/H={part_a['disagreements_zb_vs_purec4']['zb_minus_purec_truth_HH128w_pts']['mean']:+.2f} pts | Q/Q={part_a['disagreements_zb_vs_purec4']['zb_minus_purec_truth_QQ32w_pts']['mean']:+.2f} pts", flush=True)

            # =====================================================================
            # PART B: Astra's Common-Position Decision-Level Substitution Audit!
            # =====================================================================
            n_va_p = int(va_ds["pos_scalars"].shape[0])
            va_offs = _pos_offsets(va_ds["mv_pos_idx"], n_va_p)
            bag_all = va_ds["pos_scalars"][:, 2]
            elig_p = np.flatnonzero(bag_all >= 1)
            rng_p = np.random.default_rng(5555)
            audit_p = np.sort(rng_p.choice(elig_p, size=min(args.n_audit_pos, len(elig_p)), replace=False))
            n_aud = len(audit_p)

            W_s = int(args.search_worlds)
            W_e = int(args.eval_worlds)
            half_e = W_e // 2

            # Per-position arrays for H, Z, C8_sp, C8_wp, C8Z_sp, C8Z_wp
            # Each evaluated on split-halves h0/h1 of fresh 128-world H/H terminal rollouts!
            arms_b = ("Z", "C8_sp", "C8_wp", "C8Z_sp", "C8Z_wp")
            wp_h0 = {a: np.zeros(n_aud, dtype=np.float64) for a in arms_b}
            wp_h1 = {a: np.zeros(n_aud, dtype=np.float64) for a in arms_b}
            sp_h0 = {a: np.zeros(n_aud, dtype=np.float64) for a in arms_b}
            sp_h1 = {a: np.zeros(n_aud, dtype=np.float64) for a in arms_b}
            # Decision categories for C8_sp, C8_wp, C8Z_sp, C8Z_wp relative to (H, Z)
            choice_idx = {a: np.full(n_aud, -1, dtype=np.int32) for a in ("H",) + arms_b}
            z_in_top8 = np.zeros(n_aud, dtype=bool)
            dr19_z_minus_c8 = np.zeros(n_aud, dtype=np.float64)
            aud_ok = np.zeros(n_aud, dtype=bool)

            t_b = time.perf_counter()
            n_rolled = 0
            for ai, pos in enumerate(audit_p):
                lo, hi = int(va_offs[pos]), int(va_offs[pos + 1])
                if hi - lo <= 1:
                    continue
                # Find ZeroBerry's chosen move among Hasty-24 / stored candidates in val_dataset!
                # Note: val_dataset stores top-24 Hasty + Q/AS moves; pick argmax mv_as_wp!
                wps = va_ds["mv_as_wp"][lo:hi]
                m_z = lo + int(np.argmax(wps))

                sc = va_ds["pos_scalars"][pos]
                cgp = build_cgp_from_state(
                    va_ds["pos_board_tiles"][pos], va_ds["pos_board_is_blank"][pos],
                    va_ds["pos_my_rack"][pos], va_ds["pos_unseen"][pos],
                    int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4]),
                )
                src.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr0 = src.observe_and_gen_csr(sort_by_equity=True, sort_moves=True)
                nm = int(csr0.move_offsets[1] - csr0.move_offsets[0])
                if nm <= 1:
                    continue
                idx_h = 0  # Classic HastyBot (max static_equity)
                idx_z = find_matching_move_idx(
                    csr0, 0, int(va_ds["mv_type"][m_z]), int(va_ds["mv_row"][m_z]),
                    int(va_ds["mv_col"][m_z]), int(va_ds["mv_dir"][m_z]), int(va_ds["mv_tlen"][m_z]),
                    va_ds["mv_tiles"][m_z], va_ds["mv_tblank"][m_z],
                )
                if idx_z < 0:
                    continue
                aud_ok[ai] = True
                k8 = min(8, nm)
                cands_8 = list(range(k8))
                in_t8 = idx_z in cands_8
                z_in_top8[ai] = in_t8
                cands_u = cands_8 if in_t8 else (cands_8 + [idx_z])

                # Run Pure-C 4-ply search on `cands_u` using search seeds (8_600_000 base)
                ws_s = ctx.xoshiro_seeds(8_600_000 + int(pos) * 41, W_s)
                vsp_s, vwp_s = _eval_4ply_cands(sim, src, csr0, cands_u, ws_s, sig_ab)
                msp_u = vsp_s.mean(axis=1)
                mwp_u = vwp_s.mean(axis=1) + 1e-4 * msp_u

                idx_c8_sp = cands_8[int(np.argmax(msp_u[:k8]))]
                idx_c8_wp = cands_8[int(np.argmax(mwp_u[:k8]))]
                idx_c8z_sp = cands_u[int(np.argmax(msp_u))]
                idx_c8z_wp = cands_u[int(np.argmax(mwp_u))]

                choice_idx["H"][ai] = idx_h
                choice_idx["Z"][ai] = idx_z
                choice_idx["C8_sp"][ai] = idx_c8_sp
                choice_idx["C8_wp"][ai] = idx_c8_wp
                choice_idx["C8Z_sp"][ai] = idx_c8z_sp
                choice_idx["C8Z_wp"][ai] = idx_c8z_wp

                # Rule 19 diff between Z and C8_sp (from csr0 directly!)
                bag_f = float(sc[2])
                un_p = va_ds["pos_unseen"][pos].astype(np.float64)
                rack_p = va_ds["pos_my_rack"][pos].astype(np.float64)
                def _r19_csr(ci: int) -> float:
                    mt = int(csr0.move_type[ci]); tp = float(csr0.tiles_played[ci])
                    lv = csr0.leave_counts[ci].astype(np.float64)
                    un = un_p + (rack_p - lv) if mt == 1 else un_p
                    ut = max(un.sum(), 1.0)
                    td = tp if mt == 1 else (min(bag_f, tp) if mt == 0 else 0.0)
                    return -7.0 * (bag_f >= 1.0) * td * float((lv[1:] * (un[1:] / ut - TILE_DIST_NORM[1:])).sum())
                dr19_z_minus_c8[ai] = _r19_csr(idx_z) - _r19_csr(idx_c8_sp)

                uniq_m = sorted(set([idx_h, idx_z, idx_c8_sp, idx_c8_wp, idx_c8z_sp, idx_c8z_wp]))
                if len(uniq_m) == 1:
                    continue
                n_rolled += 1
                # Independent adjudication on R_eval = 128 COMPLETELY DISJOINT terminal H/H worlds (9_900_000 base)!
                ws_e = ctx.xoshiro_seeds(9_900_000 + int(pos) * 59, W_e)
                esp, ewp = _eval_terminal_hh_cands(sim, src, uniq_m, ws_e)
                m2i = {m_id: j for j, m_id in enumerate(uniq_m)}
                ih = m2i[idx_h]
                for aname, m_id in [
                    ("Z", idx_z), ("C8_sp", idx_c8_sp), ("C8_wp", idx_c8_wp),
                    ("C8Z_sp", idx_c8z_sp), ("C8Z_wp", idx_c8z_wp),
                ]:
                    ia = m2i[m_id]
                    wp_h0[aname][ai] = float((ewp[ia, :half_e] - ewp[ih, :half_e]).mean())
                    wp_h1[aname][ai] = float((ewp[ia, half_e:] - ewp[ih, half_e:]).mean())
                    sp_h0[aname][ai] = float((esp[ia, :half_e] - esp[ih, :half_e]).mean())
                    sp_h1[aname][ai] = float((esp[ia, half_e:] - esp[ih, half_e:]).mean())

                if (ai + 1) % 100 == 0 or (ai + 1) == n_aud:
                    dt = time.perf_counter() - t_b
                    print(f"  Part B audit progress: {ai+1:3d}/{n_aud} (rolled={n_rolled}, {(ai+1)/dt:.2f} pos/s, {dt:.1f}s)", flush=True)
        finally:
            src.close()
            sim.close()

    # Summarize Part B for each Pure-C arm vs Z!
    ok_b = aud_ok
    z_wp = 0.5 * (wp_h0["Z"][ok_b] + wp_h1["Z"][ok_b])
    z_sp = 0.5 * (sp_h0["Z"][ok_b] + sp_h1["Z"][ok_b])
    h_c = choice_idx["H"][ok_b]
    z_c = choice_idx["Z"][ok_b]

    part_b = {
        "n_audit_ok": int(ok_b.sum()),
        "n_positions_with_disagreement": int(n_rolled),
        "z_in_hasty_top8_frac": round(float(z_in_top8[ok_b].mean()), 4),
        "z_overall_vs_hasty_wp_pp": _boot_mean(z_wp * 100.0),
        "z_overall_vs_hasty_sp_pts": _boot_mean(z_sp),
        "pure_c_arms": {},
    }

    print(f"\n=== PART B: ASTRA COMMON-POSITION SUBSTITUTION AUDIT (n={int(ok_b.sum())}, Z in Top-8={z_in_top8[ok_b].mean()*100:.1f}%) ===", flush=True)
    print(f"  ZeroBerry vs Hasty (indep 128w H/H): dWP={z_wp.mean()*100:+.2f}% | dSp={z_sp.mean():+.2f} pts", flush=True)
    for cname in ("C8_sp", "C8_wp", "C8Z_sp", "C8Z_wp"):
        c_c = choice_idx[cname][ok_b]
        c_wp = 0.5 * (wp_h0[cname][ok_b] + wp_h1[cname][ok_b])
        c_sp = 0.5 * (sp_h0[cname][ok_b] + sp_h1[cname][ok_b])

        # 5-way root decision partition
        b_zch = (z_c == h_c) & (c_c == h_c)
        b_zc = (z_c == c_c) & (z_c != h_c)
        b_z_only = (z_c != h_c) & (c_c == h_c)
        b_c_only = (c_c != h_c) & (z_c == h_c)
        b_diff = (z_c != h_c) & (c_c != h_c) & (z_c != c_c)

        # Cross-fitted split-world R_shared (Astra's unbiased estimator!)
        # Use half-0 to select positive-gain positions (z_h0 > 0) and whether c_h0 >= z_h0,
        # evaluate numerator & denominator on independent half-1, and symmetrize (0->1 and 1->0)!
        zh0, zh1 = wp_h0["Z"][ok_b], wp_h1["Z"][ok_b]
        ch0, ch1 = wp_h0[cname][ok_b], wp_h1[cname][ok_b]
        def _cf_rshared(z_sel, c_sel, z_ev, c_ev):
            pos_z = z_sel > 0
            # On pos_z, if c_sel >= z_sel take z_ev, else if c_sel > 0 take c_ev, else 0
            num = np.where(pos_z, np.where(c_sel >= z_sel, z_ev, np.where(c_sel > 0, c_ev, 0.0)), 0.0).sum()
            den = np.where(pos_z, z_ev, 0.0).sum()
            return num / max(den, 1e-12)
        r_sh_wp_cf = 0.5 * (_cf_rshared(zh0, ch0, zh1, ch1) + _cf_rshared(zh1, ch1, zh0, ch0))
        r_sh_sp_cf = 0.5 * (
            _cf_rshared(sp_h0["Z"][ok_b], sp_h0[cname][ok_b], sp_h1["Z"][ok_b], sp_h1[cname][ok_b])
            + _cf_rshared(sp_h1["Z"][ok_b], sp_h1[cname][ok_b], sp_h0["Z"][ok_b], sp_h0[cname][ok_b])
        )
        # Also simple aggregate ratio (sum c / sum z) and exact move agreement on Z != H
        ag_on_z_ne_h = float((z_c[z_c != h_c] == c_c[z_c != h_c]).mean()) if np.any(z_c != h_c) else 0.0
        # Correlation of Rule 19 with (z_sp - c_sp) on Z != C disagreements!
        dis_zc = z_c != c_c
        r19_corr_zc = _corr(dr19_z_minus_c8[ok_b][dis_zc], (z_sp - c_sp)[dis_zc]) if dis_zc.sum() > 5 else 0.0

        buckets = {}
        for bname, bm in [
            ("Z=C=H", b_zch), ("Z=C!=H", b_zc), ("Z!=H_C=H", b_z_only),
            ("C!=H_Z=H", b_c_only), ("All_diff", b_diff),
        ]:
            buckets[bname] = {
                "n": int(bm.sum()),
                "frac": round(float(bm.mean()), 4),
                "mean_z_wp_pp": round(float(z_wp[bm].mean() * 100.0), 3) if bm.any() else 0.0,
                "mean_c_wp_pp": round(float(c_wp[bm].mean() * 100.0), 3) if bm.any() else 0.0,
                "total_z_wp_contrib_pp": round(float(z_wp[bm].sum() / len(z_wp) * 100.0), 3),
                "total_c_wp_contrib_pp": round(float(c_wp[bm].sum() / len(c_wp) * 100.0), 3),
                "total_z_sp_contrib_pts": round(float(z_sp[bm].sum() / len(z_sp)), 3),
                "total_c_sp_contrib_pts": round(float(c_sp[bm].sum() / len(c_sp)), 3),
            }

        part_b["pure_c_arms"][cname] = {
            "overall_vs_hasty_wp_pp": _boot_mean(c_wp * 100.0),
            "overall_vs_hasty_sp_pts": _boot_mean(c_sp),
            "z_minus_c_wp_pp": _boot_mean((z_wp - c_wp) * 100.0),
            "z_minus_c_sp_pts": _boot_mean(z_sp - c_sp),
            "exact_agree_rate_all": round(float((z_c == c_c).mean()), 4),
            "exact_agree_when_Z_ne_H": round(ag_on_z_ne_h, 4),
            "cross_fitted_R_shared_wp": round(float(r_sh_wp_cf), 4),
            "cross_fitted_R_shared_sp": round(float(r_sh_sp_cf), 4),
            "agg_wp_ratio_C_over_Z": round(float(c_wp.mean() / max(z_wp.mean(), 1e-9)), 4),
            "agg_sp_ratio_C_over_Z": round(float(c_sp.mean() / max(z_sp.mean(), 1e-9)), 4),
            "corr_r19_with_Z_minus_C_sp_on_disagree": round(r19_corr_zc, 4),
            "partition": buckets,
        }
        print(
            f"  [{cname:6s}] vs Hasty: dWP={c_wp.mean()*100:+.2f}% (ratio={c_wp.mean()/max(z_wp.mean(),1e-9)*100:5.1f}%), dSp={c_sp.mean():+.2f} | "
            f"Z-C: dWP={(z_wp-c_wp).mean()*100:+.2f}%, dSp={(z_sp-c_sp).mean():+.2f} | "
            f"agree(Z!=H)={ag_on_z_ne_h*100:4.1f}% | R_shared(WP)={r_sh_wp_cf*100:5.1f}% R_shared(Sp)={r_sh_sp_cf*100:5.1f}%",
            flush=True,
        )

    out = {
        "part_a_partial_truth_slope": part_a,
        "part_b_substitution_audit": part_b,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage3f_substitution_audit.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
