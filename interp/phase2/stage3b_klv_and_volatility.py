#!/usr/bin/env python3
"""Phase 2 Stage 3B: Nonlinear Pool-Conditioned KLV Residual + Distributional Volatility Φ(μ/σ) + Lead-Sweep Counterfactuals.

Three high-signal Stage 3 experiments (strictly on TRAIN + VAL; NEVER touches TEST_SEED = 42):
  1. Nonlinear Pool-Conditioned Leave Correction (H2, zero board info!):
     Fits HistGBDT on TRAIN (within-position demeaned) comparing:
       Leave only -> Leave x Bag -> Leave x Bag x Unseen Pool -> + 129 Board Primitives
     Measures exact incremental R2 on VAL 20k H24 and on Stage 1A's `r_post_lex`!
  2. Action-Dependent Volatility & Distributional Scoring (V0 / V1 / V2):
       V0: Φ(μ / σ(bag_pre))             [shared-scale control]
       V1: Φ(μ / σ(bag_after))           [1-line bag-depletion variance control!]
       V2: Φ(μ / (σ(bag_after) * exp(θ^T f_vol)))  [learned coordinate-free action volatility!]
     Evaluates offline VAL H24 WP-regret recovery (midgame & late-game!) AND checks correlation
     with Stage 3A's realized 128-world spread volatility diff `std(sp_A) - std(sp_B)`!
  3. Astra's Lead-Sweep Counterfactual Diagnostic:
     On 256 fixed VAL midgame boards/racks/pools, sweeps `lead_pre` across
     {-100, -60, -30, -10, 0, +10, +30, +60, +100} through `ZeroBerry AS-a`, isolating pairs where
     WP preference REVERSES strictly as a function of lead while expected spread stays nearly fixed!
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from zeroberry._lib import BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types
from interp.slices_and_baseline import _pos_offsets, demean_by_pos
from interp.verify_surprising_rules import _format_move_str

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")
OUT_DIR = Path("runs/interp-phase2")
ALPHA = "?" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - p) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0, b0 = a - np.mean(a), b - np.mean(b)
    return float(np.dot(a0, b0) / max(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)), 1e-12))


def _norm_cdf_np(z: np.ndarray) -> np.ndarray:
    # Fast accurate logistic-probit / erf approximation using torch or scipy
    from scipy.special import ndtr
    return ndtr(z)


def _build_zero_board_leave_feats(ds: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Zero-board leave/bag/unseen features for H2 nonlinear pool-conditioned KLV ladder."""
    lv = ds["mv_leave"][mask].astype(np.float32)  # [M, 27]
    pos = ds["mv_pos_idx"][mask]
    un = ds["pos_unseen"][pos].astype(np.float32) # [M, 27]
    sc = ds["pos_scalars"][pos]
    bag = sc[:, 2].astype(np.float32)
    mt = ds["mv_type"][mask]
    tp = ds["mv_tplay"][mask].astype(np.float32)
    klv = ds["mv_klv2"][mask].astype(np.float32)
    is_ex = (mt == 1).astype(np.float32)
    is_bg = ds["mv_bingo"][mask].astype(np.float32)
    ba = np.where(mt == 0, np.maximum(bag - tp, 0.0), bag)
    td = np.where(mt == 0, np.minimum(bag, tp), np.where(mt == 1, tp, 0.0))

    lv_sz = lv.sum(axis=1)
    vow_ids = [1, 5, 9, 15, 21]
    lv_vow = lv[:, vow_ids].sum(axis=1)
    lv_bl = lv[:, 0]
    lv_s = lv[:, 19]
    lv_cons = lv_sz - lv_vow - lv_bl
    lv_dups = np.maximum(lv - 1.0, 0.0).sum(axis=1)
    lv_q_no_u = ((lv[:, 17] > 0.5) & (lv[:, 21] < 0.5)).astype(np.float32)
    lv_pwr = lv[:, [10, 17, 24, 26]].sum(axis=1)

    un_tot = np.maximum(un.sum(axis=1), 1.0)
    un_vow_frac = un[:, vow_ids].sum(axis=1) / un_tot
    un_bl = un[:, 0]
    un_s = un[:, 19]
    un_q = un[:, 17]
    un_u = un[:, 21]
    un_pwr_frac = un[:, [10, 17, 24, 26]].sum(axis=1) / un_tot
    # Overlap between leave letters and remaining unseen letters (duplicate draw risk!)
    dup_draw_risk = (lv[:, 1:] * un[:, 1:]).sum(axis=1) / un_tot

    X_leave = np.column_stack([
        lv, klv, lv_sz, lv_vow, lv_cons, lv_vow - lv_cons, lv_bl, lv_s, lv_dups, lv_q_no_u, lv_pwr, tp, is_ex, is_bg
    ]).astype(np.float32)
    X_bag = np.column_stack([
        bag, ba, td, (ba <= 6.0).astype(np.float32), (ba <= 2.0).astype(np.float32),
        bag * klv / 100.0, (ba <= 6.0) * lv_bl,
    ]).astype(np.float32)
    X_pool = np.column_stack([
        un / un_tot[:, None], un_vow_frac, un_bl, un_s, un_q, un_u, un_pwr_frac, dup_draw_risk,
        (un_vow_frac - 0.42) * (lv_cons - lv_vow),
        td * (3.0 * un_bl + un_s) / un_tot,
    ]).astype(np.float32)
    return {
        "leave_only": X_leave,
        "leave_bag": np.hstack([X_leave, X_bag]),
        "leave_bag_pool": np.hstack([X_leave, X_bag, X_pool]),
    }


def _wp_regret_scores(
    scores: np.ndarray,
    eq: np.ndarray,
    as_wp: np.ndarray,
    valid: np.ndarray,
    offs: np.ndarray,
) -> float:
    n_pos = len(offs) - 1
    reg_h = reg_m = 0.0
    for p in range(n_pos):
        lo, hi = int(offs[p]), int(offs[p + 1])
        v = valid[lo:hi]
        if not np.any(v):
            continue
        bw = float(np.max(np.where(v, as_wp[lo:hi], -1e9)))
        ih = int(np.argmax(np.where(v, eq[lo:hi], -1e9)))
        im = int(np.argmax(np.where(v, scores[lo:hi], -1e9)))
        reg_h += bw - float(as_wp[lo + ih])
        reg_m += bw - float(as_wp[lo + im])
    return round(1.0 - reg_m / max(reg_h, 1e-12), 4)


def _vol_features_from_v3(ds: dict[str, np.ndarray], fv_X: np.ndarray, fv_names: list[str], mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Build clean coordinate-free volatility features f_vol(s, a) for Distributional Cyborg V2!"""
    pos = ds["mv_pos_idx"][mask]
    sc = ds["pos_scalars"][pos]
    bag = sc[:, 2].astype(np.float32)
    mt = ds["mv_type"][mask]
    tp = ds["mv_tplay"][mask].astype(np.float32)
    ba = np.where(mt == 0, np.maximum(bag - tp, 0.0), bag)
    lv = ds["mv_leave"][mask].astype(np.float32)
    un = ds["pos_unseen"][pos].astype(np.float32)
    klv = ds["mv_klv2"][mask].astype(np.float32)

    def _f(name: str) -> np.ndarray:
        return fv_X[mask, fv_names.index(name)].astype(np.float32)

    cols = {
        "log_tw_windows": _f("log_tw_windows"),
        "log_dw_windows": _f("log_dw_windows"),
        "log_bingo_windows": _f("log_bingo_windows"),
        "prem_hotspot_max": _f("prem_hotspot_max") / 30.0,
        "opp_exp_hook_top2": _f("opp_exp_hook_top2") / 40.0,
        "leave_blanks": lv[:, 0],
        "leave_s": lv[:, 19],
        "leave_klv2_norm": np.clip(klv / 25.0, -1.5, 2.5),
        "tiles_played_norm": tp / 7.0,
        "is_exch": (mt == 1).astype(np.float32),
        "is_bingo": ds["mv_bingo"][mask].astype(np.float32),
        "bag_after_le6": ((bag >= 7.0) & (ba <= 6.0) & (mt == 0)).astype(np.float32),
        "unseen_blanks": un[:, 0],
        "inv_bag_after": 10.0 / (ba + 10.0),
    }
    names = list(cols.keys())
    return np.column_stack([cols[k] for k in names]).astype(np.float32), names


@torch.inference_mode()
def run_lead_sweep_counterfactuals(
    va_ds: dict[str, np.ndarray],
    device: torch.device,
    n_pos: int = 256,
) -> dict[str, object]:
    """Astra's killer volatility diagnostic: sweep lead_pre in {-100,-60,-30,-10,0,+10,+30,+60,+100}
    on 256 fixed VAL boards/racks/pools (top-8 Hasty moves) through ZeroBerry AS-a!"""
    leads = [-100.0, -60.0, -30.0, -10.0, 0.0, 10.0, 30.0, 60.0, 100.0]
    n_all = int(va_ds["pos_scalars"].shape[0])
    offs = _pos_offsets(va_ds["mv_pos_idx"], n_all)
    rng = np.random.default_rng(8888)
    # Pick mid-to-late positions (bag 8..50) where lead sweeps matter most
    bag_all = va_ds["pos_scalars"][:, 2]
    pool_p = np.flatnonzero((bag_all >= 8) & (bag_all <= 50))
    sel_p = np.sort(rng.choice(pool_p, size=min(n_pos, len(pool_p)), replace=False))

    cand_mv = []
    pos_slices = []
    for p in sel_p:
        lo, hi = int(offs[p]), int(offs[p + 1])
        v = (va_ds["mv_type"][lo:hi] != 2) & np.isfinite(va_ds["mv_eq"][lo:hi]) & (va_ds["mv_in_hasty"][lo:hi] > 0)
        v_idx = lo + np.flatnonzero(v)
        if len(v_idx) < 4:
            continue
        top = v_idx[np.argsort(-va_ds["mv_eq"][v_idx])[:8]]
        st = sum(len(x) for x in cand_mv)
        cand_mv.append(top.astype(np.int32))
        pos_slices.append((int(p), st, len(top)))

    flat = np.concatenate(cand_mv)
    p_idx = va_ds["mv_pos_idx"][flat]
    mt = va_ds["mv_type"][flat]
    lv = va_ds["mv_leave"][flat]
    ms = va_ds["mv_score"][flat]
    tp = va_ds["mv_tplay"][flat]
    bg = va_ds["mv_bingo"][flat]
    pre_sc_base = va_ds["pos_scalars"][p_idx, :6].copy()
    un_after = va_ds["pos_unseen"][p_idx].copy()
    exm = mt == 1
    if np.any(exm):
        ret = va_ds["pos_my_rack"][p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
        un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)

    with GameContext() as ctx, AfterstatePool(ctx, num_threads=16, initial_capacity=len(flat)) as pool:
        asv = pool.compute(
            va_ds["pos_board_tiles"], va_ds["pos_board_is_blank"], p_idx,
            mt, va_ds["mv_row"][flat], va_ds["mv_col"][flat], va_ds["mv_dir"][flat],
            va_ds["mv_tlen"][flat], va_ds["mv_tiles"][flat], va_ds["mv_tblank"][flat], copy_output=True,
        )
        pl = torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=False)
        model = ZeroBerryASNet(
            AfterstateModelConfig.from_dict(pl["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        ).to(device).eval()
        model.load_state_dict(pl["model_state_dict"])

        def _t(a): return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

        wp_grid = np.zeros((len(leads), len(flat)), dtype=np.float32)
        sp_grid = np.zeros((len(leads), len(flat)), dtype=np.float32)
        for li, ld in enumerate(leads):
            sc_mod = pre_sc_base.copy()
            # Keep total score realistic around 250 while setting exact lead = my_sc - opp_sc = ld!
            sc_mod[:, 0] = int(250 + ld // 2)
            sc_mod[:, 1] = int(250 - (ld - ld // 2))
            for s in range(0, len(flat), 512):
                e = min(s + 512, len(flat))
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    wl, spn, _ = model(
                        _t(asv.board_tiles[s:e]), _t(asv.board_is_blank[s:e]),
                        _t(asv.cross_sets[s:e].astype(np.int32, copy=False)), _t(asv.cross_scores[s:e]),
                        _t(asv.anchors[s:e]), _t(asv.newly_placed[s:e]),
                        _t(lv[s:e]), _t(un_after[s:e]), _t(sc_mod[s:e]),
                        _t(mt[s:e]), _t(ms[s:e]), _t(tp[s:e]), _t(bg[s:e]),
                    )
                pr = torch.softmax(wl.float(), dim=-1)
                wp_grid[li, s:e] = (pr[:, 2] + 0.5 * pr[:, 1]).cpu().numpy()
                sp_grid[li, s:e] = (spn.float() * 100.0).cpu().numpy()

    # Analyze pure volatility reversals: top move at lead=-60 (idx 1) != top move at lead=+60 (idx 7)!
    n_flips_60 = 0
    pure_vol_examples = []
    # Track mean feature differences (Move_behind - Move_ahead) on ALL lead flips!
    diff_tplay, diff_score, diff_klv, diff_blanks, diff_exch, diff_ba_le6 = [], [], [], [], [], []
    for p, st, cnt in pos_slices:
        i_neg = int(np.argmax(wp_grid[1, st : st + cnt]))  # lead = -60
        i_pos = int(np.argmax(wp_grid[7, st : st + cnt]))  # lead = +60
        if i_neg == i_pos:
            continue
        n_flips_60 += 1
        ma, mb = int(flat[st + i_neg]), int(flat[st + i_pos])  # ma = preferred BEHIND (-60), mb = preferred AHEAD (+60)
        dsp_neg = float(sp_grid[1, st + i_neg] - sp_grid[1, st + i_pos])
        dsp_pos = float(sp_grid[7, st + i_neg] - sp_grid[7, st + i_pos])
        dsp_0 = float(sp_grid[4, st + i_neg] - sp_grid[4, st + i_pos])
        dwp_neg = float(wp_grid[1, st + i_neg] - wp_grid[1, st + i_pos]) * 100.0
        dwp_pos = float(wp_grid[7, st + i_pos] - wp_grid[7, st + i_neg]) * 100.0

        bag = int(va_ds["pos_scalars"][p, 2])
        ba_a = max(0, bag - int(va_ds["mv_tplay"][ma])) if va_ds["mv_type"][ma] == 0 else bag
        ba_b = max(0, bag - int(va_ds["mv_tplay"][mb])) if va_ds["mv_type"][mb] == 0 else bag
        diff_tplay.append(int(va_ds["mv_tplay"][ma]) - int(va_ds["mv_tplay"][mb]))
        diff_score.append(int(va_ds["mv_score"][ma]) - int(va_ds["mv_score"][mb]))
        diff_klv.append(float(va_ds["mv_klv2"][ma] - va_ds["mv_klv2"][mb]))
        diff_blanks.append(int(va_ds["mv_leave"][ma, 0]) - int(va_ds["mv_leave"][mb, 0]))
        diff_exch.append(int(va_ds["mv_type"][ma] == 1) - int(va_ds["mv_type"][mb] == 1))
        diff_ba_le6.append(int(ba_a <= 6) - int(ba_b <= 6))

        # Pure volatility reversal: |dsp_0| <= 3.0 pts (nearly equal expected spread!) AND strong WP swing on BOTH ends!
        if abs(dsp_0) <= 3.0 and dwp_neg >= 1.0 and dwp_pos >= 1.0:
            pure_vol_examples.append({
                "pos_idx": p, "bag": bag,
                "rack": "".join(ALPHA[t] * int(va_ds["pos_my_rack"][p, t]) for t in range(27)),
                "move_behind_m60": _format_move_str(va_ds, ma),
                "move_ahead_p60": _format_move_str(va_ds, mb),
                "dsp_at_0": round(dsp_0, 2),
                "dsp_at_m60": round(dsp_neg, 2),
                "dsp_at_p60": round(dsp_pos, 2),
                "dwp_behind_gain_pp": round(dwp_neg, 2),
                "dwp_ahead_gain_pp": round(dwp_pos, 2),
            })

    pure_vol_examples.sort(key=lambda x: -(x["dwp_behind_gain_pp"] + x["dwp_ahead_gain_pp"]))
    return {
        "n_positions": len(pos_slices),
        "n_flips_m60_vs_p60": n_flips_60,
        "flip_rate": round(n_flips_60 / max(len(pos_slices), 1), 4),
        "mean_diff_behind_minus_ahead": {
            "tiles_played": round(float(np.mean(diff_tplay)), 3),
            "move_score": round(float(np.mean(diff_score)), 3),
            "klv2_leave": round(float(np.mean(diff_klv)), 3),
            "kept_blanks": round(float(np.mean(diff_blanks)), 3),
            "is_exchange": round(float(np.mean(diff_exch)), 3),
            "bag_after_le6": round(float(np.mean(diff_ba_le6)), 3),
        },
        "n_pure_volatility_reversals": len(pure_vol_examples),
        "top_pure_volatility_examples": pure_vol_examples[:10],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading datasets, v3 features, Cyborg-16, and Stage 1A cache...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    lex = dict(np.load(PHASE2_TMP / "stage1a_lexical_oracle_cache.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    fv_names = [str(x) for x in va_fv["feat_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)
    c16_tr_all = (tr_rm["R_mid"] @ w16).astype(np.float64)
    c16_va = (va_rm["R_mid"] @ w16).astype(np.float64)

    # =========================================================================
    # PART 1: Nonlinear Zero-Board Pool-Conditioned KLV Residual (H2)
    # =========================================================================
    print("\n=== PART 1: NONLINEAR ZERO-BOARD POOL-CONDITIONED KLV CORRECTION (H2) ===", flush=True)
    tr_val = (tr_ds["mv_type"] != 2) & np.isfinite(tr_ds["mv_eq"]) & (tr_ds["mv_in_hasty"] > 0) & (tr_ds["mv_pos_idx"] < 30000)
    va_val = (va_ds["mv_type"] != 2) & np.isfinite(va_ds["mv_eq"]) & (va_ds["mv_in_hasty"] > 0)
    n_va_p = int(va_ds["pos_scalars"].shape[0])
    va_offs = _pos_offsets(va_ds["mv_pos_idx"], n_va_p)

    y_tr_dm = demean_by_pos((tr_ds["mv_as_sp"][tr_val] - tr_ds["mv_eq"][tr_val]).astype(np.float64), tr_ds["mv_pos_idx"][tr_val], 30000)
    y_va_dm = demean_by_pos((va_ds["mv_as_sp"][va_val] - va_ds["mv_eq"][va_val]).astype(np.float64), va_ds["mv_pos_idx"][va_val], n_va_p)

    zb_tr = _build_zero_board_leave_feats(tr_ds, tr_val)
    zb_va = _build_zero_board_leave_feats(va_ds, va_val)

    # Also test on Stage 1A diff_leave_h24 r_post_lex!
    dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
    dl_ti, dl_tj = lex["dl_tr_i"][dl_v_tr], lex["dl_tr_j"][dl_v_tr]
    dl_vi, dl_vj = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
    y_dl_tr = (tr_ds["mv_as_sp"][dl_ti] - tr_ds["mv_as_sp"][dl_tj]).astype(np.float64) - (tr_ds["mv_eq"][dl_ti] - tr_ds["mv_eq"][dl_tj]).astype(np.float64)
    y_dl_va = (va_ds["mv_as_sp"][dl_vi] - va_ds["mv_as_sp"][dl_vj]).astype(np.float64) - (va_ds["mv_eq"][dl_vi] - va_ds["mv_eq"][dl_vj]).astype(np.float64)
    mlex_dl = Ridge(alpha=200.0).fit(np.hstack([(tr_fv["X"][dl_ti] - tr_fv["X"][dl_tj]), lex["dl_L_tr"][dl_v_tr]]), y_dl_tr)
    rlex_dl_va = y_dl_va - mlex_dl.predict(np.hstack([(va_fv["X"][dl_vi] - va_fv["X"][dl_vj]), lex["dl_L_va"][dl_v_va]]))

    h2_res = {}
    klv_corr_va_full = None
    for k in ("leave_only", "leave_bag", "leave_bag_pool"):
        gb = HistGradientBoostingRegressor(max_depth=6, max_iter=250, learning_rate=0.06, min_samples_leaf=80, random_state=42)
        gb.fit(zb_tr[k], y_tr_dm)
        p_va_raw = gb.predict(zb_va[k])
        p_va_dm = demean_by_pos(p_va_raw, va_ds["mv_pos_idx"][va_val], n_va_p)
        r2_dm = _r2(y_va_dm, p_va_dm)

        p_full = np.zeros(len(va_ds["mv_eq"]), dtype=np.float64)
        p_full[va_val] = p_va_raw
        wpr_alone = _wp_regret_scores(va_ds["mv_eq"] + p_full, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs)
        wpr_over_c16 = _wp_regret_scores(va_ds["mv_eq"] + c16_va + 0.7 * p_full, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs)
        # Incremental corr on r_post_lex!
        dp_dl = p_full[dl_vi] - p_full[dl_vj]
        r_rlex = _corr(dp_dl, rlex_dl_va)
        h2_res[k] = {
            "within_pos_r2_val": round(r2_dm, 4),
            "val_h24_wpr_alone": wpr_alone,
            "val_h24_wpr_plus_c16": wpr_over_c16,
            "corr_with_diff_leave_r_post_lex": round(r_rlex, 4),
        }
        print(f"  Zero-board GBDT [{k:15s}]: within-pos R2={r2_dm:.4f} | WPR alone={wpr_alone*100:5.2f}% | +C16={wpr_over_c16*100:5.2f}% | corr(r_post_lex)={r_rlex:+.3f}", flush=True)
        if k == "leave_bag_pool":
            klv_corr_va_full = p_full

    # =========================================================================
    # PART 2: Action-Dependent Volatility & Distributional Scoring (V0/V1/V2)
    # =========================================================================
    print("\n=== PART 2: DISTRIBUTIONAL CYBORG — ACTION-DEPENDENT VOLATILITY Φ(μ / σ(s,a)) ===", flush=True)
    # Prepare TRAIN & VAL spread estimates μ(s, a) = lead_pre + move_score + klv2 + C16 (expected final spread!)
    # Wait: in Scrabble, `static_equity = move_score + klv2` is NOT zero-centered around opponent's turn;
    # the true expected final spread relative to lead_pre is `lead_pre + (move_score + klv2 + C16) - baseline_turn_offset(bag)`!
    # Fit exact linear calibration `μ(s,a) = lead_pre + a0 + a1 * (eq + C16) + a2 * bag` on TRAIN against `as_spread`!
    pos_tr = tr_ds["mv_pos_idx"][tr_val]
    pos_va = va_ds["mv_pos_idx"][va_val]
    lead_tr = (tr_ds["pos_scalars"][pos_tr, 0] - tr_ds["pos_scalars"][pos_tr, 1]).astype(np.float32)
    lead_va = (va_ds["pos_scalars"][pos_va, 0] - va_ds["pos_scalars"][pos_va, 1]).astype(np.float32)
    bag_tr = tr_ds["pos_scalars"][pos_tr, 2].astype(np.float32)
    bag_va = va_ds["pos_scalars"][pos_va, 2].astype(np.float32)
    ba_tr = np.where(tr_ds["mv_type"][tr_val] == 0, np.maximum(bag_tr - tr_ds["mv_tplay"][tr_val], 0.0), bag_tr)
    ba_va = np.where(va_ds["mv_type"][va_val] == 0, np.maximum(bag_va - va_ds["mv_tplay"][va_val], 0.0), bag_va)

    eq_c16_tr = (tr_ds["mv_eq"][tr_val] + c16_tr_all[tr_val]).astype(np.float32)
    eq_c16_va = (va_ds["mv_eq"][va_val] + c16_va[va_val]).astype(np.float32)

    # Fit exact offset to map (lead_pre + eq + C16) to calibrated expected final spread μ!
    cal_X_tr = np.column_stack([eq_c16_tr, bag_tr, np.ones_like(bag_tr)])
    cal_X_va = np.column_stack([eq_c16_va, bag_va, np.ones_like(bag_va)])
    cal_y_tr = tr_ds["mv_as_sp"][tr_val].astype(np.float64) - lead_tr.astype(np.float64)
    cal_reg = Ridge(alpha=10.0, fit_intercept=False).fit(cal_X_tr, cal_y_tr)
    mu_tr = lead_tr.astype(np.float64) + cal_reg.predict(cal_X_tr)
    mu_va = lead_va.astype(np.float64) + cal_reg.predict(cal_X_va)
    print(f"  Calibrated μ = lead_pre + {cal_reg.coef_[0]:.3f}*(eq+C16) + {cal_reg.coef_[1]:.3f}*bag + {cal_reg.coef_[2]:+.2f}", flush=True)

    def _sig_bag(b):
        return np.clip(30.83 + 0.9105 * b - 0.00190 * b * b, 22.0, 95.0)

    # V0: shared σ(bag_pre), V1: action-dependent σ(bag_after)
    p_v0 = np.full(len(va_ds["mv_eq"]), -1e9, dtype=np.float64)
    p_v1 = np.full(len(va_ds["mv_eq"]), -1e9, dtype=np.float64)
    p_v0[va_val] = _norm_cdf_np(mu_va / _sig_bag(bag_va))
    p_v1[va_val] = _norm_cdf_np(mu_va / _sig_bag(ba_va))

    # V2: Fit log σ(s, a) = log σ(bag_after) + θ^T f_vol(s, a) + b0 on TRAIN directly against AS WP BCE!
    V_tr, v_names = _vol_features_from_v3(tr_ds, tr_fv["X"], fv_names, tr_val)
    V_va, _ = _vol_features_from_v3(va_ds, va_fv["X"], fv_names, va_val)
    v_mu = V_tr.mean(axis=0, keepdims=True)
    v_sd = np.maximum(V_tr.std(axis=0, keepdims=True), 1e-4)
    V_tr_n = ((V_tr - v_mu) / v_sd).astype(np.float32)
    V_va_n = ((V_va - v_mu) / v_sd).astype(np.float32)

    # Fit θ using exact AS spread `as_sp` (so θ learns PURE volatility, not μ errors!) AND separately using μ_tr!
    as_sp_tr_t = torch.from_numpy(tr_ds["mv_as_sp"][tr_val].astype(np.float32)).to(device)
    as_wp_tr_t = torch.from_numpy(np.clip(tr_ds["mv_as_wp"][tr_val], 1e-4, 1.0 - 1e-4).astype(np.float32)).to(device)
    sig_ba_tr_t = torch.from_numpy(_sig_bag(ba_tr).astype(np.float32)).to(device)
    V_tr_t = torch.from_numpy(V_tr_n).to(device)

    theta = torch.zeros(len(v_names), device=device, requires_grad=True)
    b_sig = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([theta, b_sig], lr=0.03)
    normal = torch.distributions.Normal(0.0, 1.0)
    for step in range(300):
        log_mult = (V_tr_t @ theta + b_sig).clamp(-1.0, 1.0)
        sig = sig_ba_tr_t * torch.exp(log_mult)
        wp_hat = normal.cdf(as_sp_tr_t / sig).clamp(1e-5, 1.0 - 1e-5)
        loss = F.binary_cross_entropy(wp_hat, as_wp_tr_t) + 1e-4 * (theta ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()

    th_np = theta.detach().cpu().numpy()
    bs_np = float(b_sig.detach().cpu().item())
    # Convert back to raw feature weights for readable inspection!
    th_raw = th_np / v_sd[0]
    b_raw = bs_np - float(np.dot(th_raw, v_mu[0]))
    print("  Learned effective volatility log-multipliers (positive = INCREASES game variance!):", flush=True)
    for vn, w_std, w_raw in sorted(zip(v_names, th_np, th_raw), key=lambda x: -abs(x[1])):
        print(f"    {vn:20s}: std_coef={w_std:+.4f} (raw={w_raw:+.4f})")

    sig_v2_va = _sig_bag(ba_va) * np.exp(np.clip(V_va_n @ th_np + bs_np, -1.0, 1.0))
    p_v2 = np.full(len(va_ds["mv_eq"]), -1e9, dtype=np.float64)
    p_v2[va_val] = _norm_cdf_np(mu_va / sig_v2_va)

    # Also test V2 using oracle as_spread (how much of the 14.85% H4 WP-vs-spread gap does our 14-feature volatility head close?!)
    p_v0_or = np.full(len(va_ds["mv_eq"]), -1e9, dtype=np.float64)
    p_v1_or = np.full(len(va_ds["mv_eq"]), -1e9, dtype=np.float64)
    p_v2_or = np.full(len(va_ds["mv_eq"]), -1e9, dtype=np.float64)
    p_v0_or[va_val] = _norm_cdf_np(va_ds["mv_as_sp"][va_val] / _sig_bag(bag_va))
    p_v1_or[va_val] = _norm_cdf_np(va_ds["mv_as_sp"][va_val] / _sig_bag(ba_va))
    p_v2_or[va_val] = _norm_cdf_np(va_ds["mv_as_sp"][va_val] / sig_v2_va)

    vol_res = {
        "c16_additive_spread_wpr": _wp_regret_scores(va_ds["mv_eq"] + c16_va, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "V0_c16_shared_sigma_bag_pre": _wp_regret_scores(p_v0, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "V1_c16_action_sigma_bag_after": _wp_regret_scores(p_v1, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "V2_c16_learned_action_vol": _wp_regret_scores(p_v2, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "V0_oracle_spread_shared_sigma": _wp_regret_scores(p_v0_or, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "V1_oracle_spread_bag_after": _wp_regret_scores(p_v1_or, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "V2_oracle_spread_learned_vol": _wp_regret_scores(p_v2_or, va_ds["mv_eq"], va_ds["mv_as_wp"], va_val, va_offs),
        "learned_vol_weights_raw": {vn: round(float(wr), 4) for vn, wr in zip(v_names, th_raw)},
        "learned_vol_bias_raw": round(b_raw, 4),
        "mu_cal_coefs": [round(float(x), 4) for x in cal_reg.coef_],
    }
    print("  VAL 20k H24 WP-Regret Recovery (Distributional Cyborg):", flush=True)
    for k in ("c16_additive_spread_wpr", "V0_c16_shared_sigma_bag_pre", "V1_c16_action_sigma_bag_after", "V2_c16_learned_action_vol", "V0_oracle_spread_shared_sigma", "V1_oracle_spread_bag_after", "V2_oracle_spread_learned_vol"):
        print(f"    {k:34s}: {vol_res[k]*100:6.2f}%")

    # Check correlation of predicted σ_V2 with Stage 3A realized 128-world spread std (if Stage 3A already saved)!
    s3a_arr_p = PHASE2_TMP / "stage3a_tomography_arrays.npz"
    if s3a_arr_p.exists():
        s3a = dict(np.load(s3a_arr_p))
        ok3 = s3a["ok_mask"].astype(bool)
        sel3 = s3a["sel"]
        sig_full = np.zeros(len(va_ds["mv_eq"]), dtype=np.float64)
        sig_full[va_val] = sig_v2_va
        d_sig_pred = sig_full[dl_vi[sel3]] - sig_full[dl_vj[sel3]]
        d_sig_real = s3a["hh_term_std_diff"]
        vol_res["corr_pred_sigma_with_realized_128w_std_diff"] = round(_corr(d_sig_pred[ok3], d_sig_real[ok3]), 4)
        print(f"  Corr(predicted Δσ_V2, realized 128-world Δstd): {vol_res['corr_pred_sigma_with_realized_128w_std_diff']:+.4f}", flush=True)

    # =========================================================================
    # PART 3: Astra's Lead-Sweep Counterfactual Diagnostic
    # =========================================================================
    print("\n=== PART 3: ASTRA LEAD-SWEEP COUNTERFACTUAL DIAGNOSTIC (256 fixed VAL boards x 9 leads) ===", flush=True)
    ls_res = run_lead_sweep_counterfactuals(va_ds, device, n_pos=256)
    print(f"  Lead flips (-60 vs +60): {ls_res['n_flips_m60_vs_p60']}/{ls_res['n_positions']} ({ls_res['flip_rate']*100:.1f}%) | pure-volatility reversals (|dSp_0|<=3pt): {ls_res['n_pure_volatility_reversals']}", flush=True)
    print("  Mean feature diff (Move_behind - Move_ahead):", ls_res["mean_diff_behind_minus_ahead"], flush=True)
    for ex in ls_res["top_pure_volatility_examples"][:5]:
        print(
            f"    pos={ex['pos_idx']:5d} bag={ex['bag']:2d} rack={ex['rack']:7s} | dSp@0={ex['dsp_at_0']:+5.2f} | behind+={ex['dwp_behind_gain_pp']:+4.2f}pp ahead+={ex['dwp_ahead_gain_pp']:+4.2f}pp\n"
            f"      BEHIND(-60): {ex['move_behind_m60']}\n"
            f"      AHEAD (+60): {ex['move_ahead_p60']}"
        )

    out = {
        "h2_nonlinear_pool_klv": h2_res,
        "distributional_volatility": vol_res,
        "lead_sweep_counterfactuals": ls_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage3b_klv_and_volatility.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
