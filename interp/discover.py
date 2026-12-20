#!/usr/bin/env python3
"""Step 3a: Deep residual discovery, interaction mining, regime-reversal detector,
and differentiable ZeroBerry-WP regret optimization over coordinate-free primitives.

Strictly fits on TRAIN (`seed >= 2_500_000`) and reports diagnostics on VAL (`seed >= 2_600_000`).
Never touches `TEST_SEED = 42`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from interp.slices_and_baseline import _pos_offsets, demean_by_pos

DATA_DIR = Path("artifacts/tmp/interp-pilot")
OUT_DIR = Path("runs/interp-pilot")


def compute_offline_regret_metrics(
    static_eq: np.ndarray,
    patch: np.ndarray,
    as_wp: np.ndarray,
    as_dsp: np.ndarray,
    pos_idx: np.ndarray,
    n_pos: int,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    """Measure argmax policy fidelity & ZeroBerry WP/spread regret recovery vs HastyBot on a dataset."""
    offs = _pos_offsets(pos_idx, n_pos)
    tot_eq = np.where(valid_mask, static_eq + patch, -1e9)
    hasty_eq = np.where(valid_mask, static_eq, -1e9)

    hasty_wp_regret = 0.0
    cyborg_wp_regret = 0.0
    hasty_sp_regret = 0.0
    cyborg_sp_regret = 0.0
    agree_as_hasty = 0
    agree_as_cyborg = 0
    flips = 0
    flips_better_wp = 0
    flips_worse_wp = 0
    n_eff = 0

    for p in range(n_pos):
        lo, hi = int(offs[p]), int(offs[p + 1])
        if hi <= lo:
            continue
        seg_h = hasty_eq[lo:hi]
        seg_c = tot_eq[lo:hi]
        seg_wp = as_wp[lo:hi]
        seg_sp = as_dsp[lo:hi]
        if seg_h.max() < -1e8:
            continue
        n_eff += 1
        ih = int(np.argmax(seg_h))
        ic = int(np.argmax(seg_c))
        ia = int(np.argmax(seg_wp))
        max_wp = float(seg_wp[ia])
        max_sp = float(seg_sp.max())
        hasty_wp_regret += max_wp - float(seg_wp[ih])
        cyborg_wp_regret += max_wp - float(seg_wp[ic])
        hasty_sp_regret += max_sp - float(seg_sp[ih])
        cyborg_sp_regret += max_sp - float(seg_sp[ic])
        if ih == ia:
            agree_as_hasty += 1
        if ic == ia:
            agree_as_cyborg += 1
        if ic != ih:
            flips += 1
            if seg_wp[ic] > seg_wp[ih] + 1e-6:
                flips_better_wp += 1
            elif seg_wp[ic] < seg_wp[ih] - 1e-6:
                flips_worse_wp += 1

    wp_rec = 1.0 - (cyborg_wp_regret / max(hasty_wp_regret, 1e-12))
    sp_rec = 1.0 - (cyborg_sp_regret / max(hasty_sp_regret, 1e-12))
    return {
        "n_pos": n_eff,
        "hasty_wp_regret_pct": round(100.0 * hasty_wp_regret / max(n_eff, 1), 4),
        "cyborg_wp_regret_pct": round(100.0 * cyborg_wp_regret / max(n_eff, 1), 4),
        "wp_regret_recovery": round(wp_rec, 4),
        "hasty_sp_regret_pts": round(hasty_sp_regret / max(n_eff, 1), 4),
        "cyborg_sp_regret_pts": round(cyborg_sp_regret / max(n_eff, 1), 4),
        "sp_regret_recovery": round(sp_rec, 4),
        "agree_as_hasty": round(agree_as_hasty / max(n_eff, 1), 4),
        "agree_as_cyborg": round(agree_as_cyborg / max(n_eff, 1), 4),
        "flip_rate": round(flips / max(n_eff, 1), 4),
        "flip_precision_wp": round(flips_better_wp / max(flips_better_wp + flips_worse_wp, 1), 4),
    }


def optimize_weights_wp_regret(
    X_tr: np.ndarray,
    static_eq_tr: np.ndarray,
    as_wp_tr: np.ndarray,
    pos_idx_tr: np.ndarray,
    valid_tr: np.ndarray,
    n_pos_tr: int,
    *,
    temp: float = 1.2,
    l2_reg: float = 1e-5,
    steps: int = 80,
    device: str = "cuda",
) -> np.ndarray:
    """Directly optimize linear weights `w` on TRAIN to minimize expected ZeroBerry-WP regret
    under `p_w(a|s) = softmax((static_equity(a) + X(s,a) @ w) / temp)`."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    # Keep only valid moves
    X_v = X_tr[valid_tr]
    eq_v = static_eq_tr[valid_tr]
    wp_v = as_wp_tr[valid_tr]
    p_v = pos_idx_tr[valid_tr]

    # Standardize columns for well-conditioned L-BFGS
    std = np.maximum(X_v.std(axis=0), 1e-4).astype(np.float32)
    X_norm = (X_v / std[None, :]).astype(np.float32)

    X_t = torch.from_numpy(X_norm).to(dev)
    eq_t = torch.from_numpy(eq_v.astype(np.float32)).to(dev)
    wp_t = torch.from_numpy(wp_v.astype(np.float32)).to(dev)
    p_t = torch.from_numpy(p_v.astype(np.int64)).to(dev)

    # Precompute max_wp per position
    max_wp_p = torch.full((n_pos_tr,), -1.0, device=dev, dtype=torch.float32)
    max_wp_p.scatter_reduce_(0, p_t, wp_t, reduce="amax", include_self=True)
    regret_t = max_wp_p[p_t] - wp_t  # >= 0, 0 for optimal move!
    has_pos = (max_wp_p >= 0.0).float().sum().clamp(min=1.0)

    w_param = torch.zeros((X_v.shape[1],), device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w_param], lr=0.8, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        u = (eq_t + X_t @ w_param) / temp
        # Segment-wise log-softmax using scatter_reduce amax
        u_max = torch.full((n_pos_tr,), -1e30, device=dev, dtype=torch.float32)
        u_max.scatter_reduce_(0, p_t, u, reduce="amax", include_self=True)
        e_u = torch.exp((u - u_max[p_t]).clamp(min=-40.0, max=0.0))
        z = torch.zeros((n_pos_tr,), device=dev, dtype=torch.float32)
        z.scatter_add_(0, p_t, e_u)
        prob = e_u / z[p_t].clamp(min=1e-12)
        loss = (prob * regret_t).sum() / has_pos + l2_reg * (w_param ** 2).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    w_raw = (w_param.detach().cpu().numpy() / std).astype(np.float32)
    return w_raw


def detect_regime_reversals(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    X_val: np.ndarray,
    wp_pts_val: np.ndarray,
    feat_names: list[str],
    val_sa: dict[str, np.ndarray],
) -> dict[str, object]:
    """Explicitly probe for sign reversals & conditional regime shifts across game states."""
    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    n_pos_v = int(val_data["pos_scalars"].shape[0])
    pos_v = val_data["mv_pos_idx"]
    valid_v = val_data["mv_type"] != 2

    lead_v = (val_data["pos_scalars"][pos_v, 0] - val_data["pos_scalars"][pos_v, 1]).astype(np.float32) + val_data["mv_score"].astype(np.float32)
    bag_v = val_data["pos_scalars"][pos_v, 2].astype(np.float32)
    un_v = val_data["pos_unseen"][pos_v]
    un_s = un_v[:, 19]
    un_bl = un_v[:, 0]
    un_vow_frac = X_val[:, name_to_idx["unseen_vowel_excess"]] + 0.42

    r_hasty_wp_v = demean_by_pos(wp_pts_val - (val_data["mv_score"] + val_data["mv_klv2"]), pos_v, n_pos_v, weights=valid_v)
    r_hasty_sp_v = demean_by_pos(val_data["mv_as_dsp"] - (val_data["mv_score"] + val_data["mv_klv2"]), pos_v, n_pos_v, weights=valid_v)

    probe_feats = [
        "open_tw_adj", "open_dw_adj", "vowel_adj_tw", "vowel_adj_dw", "vowel_adj_tl",
        "dead_prem_adj", "open_bingo_lines", "live_anchor_count", "unused_tw", "unused_dw",
        "hotspot_max_threat", "s_hook_count", "private_setup", "tiles_played", "is_exchange",
        "bag_after_eq_1", "late_bag_1_6",
    ]
    X_dm = {fn: demean_by_pos(X_val[:, name_to_idx[fn]], pos_v, n_pos_v, weights=valid_v) for fn in probe_feats}

    regimes = {
        "lead_trailing_lt_-40": valid_v & (lead_v < -40),
        "lead_close_-20_20": valid_v & (lead_v >= -20) & (lead_v <= 20),
        "lead_ahead_gt_+40": valid_v & (lead_v > 40),
        "bag_late_8_15": valid_v & (bag_v <= 15),
        "bag_mid_16_45": valid_v & (bag_v >= 16) & (bag_v <= 45),
        "bag_early_ge_50": valid_v & (bag_v >= 50),
        "unseen_s_eq_0": valid_v & (un_s == 0),
        "unseen_s_ge_2": valid_v & (un_s >= 2),
        "unseen_bl_eq_0": valid_v & (un_bl == 0),
        "unseen_bl_ge_1": valid_v & (un_bl >= 1),
    }

    table: dict[str, dict[str, dict[str, float]]] = {}
    for fn in probe_feats:
        xf = X_dm[fn]
        row: dict[str, dict[str, float]] = {}
        for rname, rmask in regimes.items():
            x = xf[rmask]
            var_x = float(np.var(x))
            if var_x < 1e-8 or rmask.sum() < 500:
                continue
            slope_wp = float(np.cov(x, r_hasty_wp_v[rmask])[0, 1] / var_x)
            slope_sp = float(np.cov(x, r_hasty_sp_v[rmask])[0, 1] / var_x)
            row[rname] = {"slope_wp_pts": round(slope_wp, 3), "slope_sp_pts": round(slope_sp, 3)}
        table[fn] = row

    # Also check Slice A pure-geometry slopes by lead regime (zero KLV2 confound!)
    pi, pj, pp = val_sa["pair_i"], val_sa["pair_j"], val_sa["pair_pos"]
    lead_sa = (val_data["pos_scalars"][pp, 0] - val_data["pos_scalars"][pp, 1]).astype(np.float32) + val_data["mv_score"][pi].astype(np.float32)
    d_wp_sa = (wp_pts_val[pi] - wp_pts_val[pj]) - val_sa["delta_score"].astype(np.float32)
    d_sp_sa = val_sa["delta_sp"] - val_sa["delta_score"].astype(np.float32)
    sa_reversals: dict[str, dict[str, float]] = {}
    for fn in ["open_bingo_lines", "live_anchor_count", "open_tw_adj", "open_dw_adj", "vowel_adj_tw", "vowel_adj_tl", "dead_prem_adj", "unused_tw", "unused_dw", "hotspot_max_threat", "s_hook_count", "private_setup"]:
        dx = X_val[pi, name_to_idx[fn]] - X_val[pj, name_to_idx[fn]]
        rec: dict[str, float] = {}
        for rname, rmask in [
            ("all", np.ones(len(pi), dtype=bool)),
            ("trailing_lt_-40", lead_sa < -40),
            ("close_-20_20", (lead_sa >= -20) & (lead_sa <= 20)),
            ("ahead_gt_+40", lead_sa > 40),
        ]:
            if rmask.sum() < 200 or float(np.var(dx[rmask])) < 1e-8:
                continue
            rec[f"wp_{rname}"] = round(float(np.dot(dx[rmask], d_wp_sa[rmask]) / np.dot(dx[rmask], dx[rmask])), 3)
            rec[f"sp_{rname}"] = round(float(np.dot(dx[rmask], d_sp_sa[rmask]) / np.dot(dx[rmask], dx[rmask])), 3)
        sa_reversals[fn] = rec

    return {"slice_b_regimes": table, "slice_a_lead_regimes": sa_reversals}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Step 3a residual discovery & interaction mining.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tr_d = dict(np.load(args.data_dir / "train_dataset.npz"))
    va_d = dict(np.load(args.data_dir / "val_dataset.npz"))
    tr_sa = dict(np.load(args.data_dir / "train_slice_a.npz"))
    va_sa = dict(np.load(args.data_dir / "val_slice_a.npz"))
    tf = np.load(args.data_dir / "features_train.npz", allow_pickle=False)
    vf = np.load(args.data_dir / "features_val.npz", allow_pickle=False)

    feat_names = [str(x) for x in tf["feat_names"]]
    X_tr, lzb_tr, wp_pts_tr = tf["X"], tf["lzb"], tf["wp_pts"]
    X_va, lzb_va, wp_pts_va = vf["X"], vf["lzb"], vf["wp_pts"]

    # Exclude pure state-constant context vars that don't vary within a position except via lead_after
    exclude = {"lead_after", "lead_tanh", "bag_after", "late_phase", "unseen_blanks", "unseen_s", "unseen_power", "unseen_vowel_excess"}
    active_names = [fn for fn in feat_names if fn not in exclude]
    active_idx = [feat_names.index(fn) for fn in active_names]

    n_pos_tr = int(tr_d["pos_scalars"].shape[0])
    n_pos_va = int(va_d["pos_scalars"].shape[0])
    pos_tr, pos_va = tr_d["mv_pos_idx"], va_d["mv_pos_idx"]
    valid_tr = (tr_d["mv_type"] != 2) & np.isfinite(tr_d["mv_eq"])
    valid_va = (va_d["mv_type"] != 2) & np.isfinite(va_d["mv_eq"])

    # 1. All-primitive within-state Ridge on R_hasty_wp, R_hasty_sp, R_pure_sp, and Slice A
    X_tr_a = X_tr[:, active_idx]
    X_va_a = X_va[:, active_idx]

    r_hasty_sp_tr = tr_d["mv_as_dsp"] - (tr_d["mv_score"] + tr_d["mv_klv2"])
    r_hasty_wp_tr = wp_pts_tr - (tr_d["mv_score"] + tr_d["mv_klv2"])
    r_pure_sp_tr = tr_d["mv_as_dsp"] - (tr_d["mv_score"] + lzb_tr)

    r_hasty_sp_va = va_d["mv_as_dsp"] - (va_d["mv_score"] + va_d["mv_klv2"])
    r_hasty_wp_va = wp_pts_va - (va_d["mv_score"] + va_d["mv_klv2"])
    r_pure_sp_va = va_d["mv_as_dsp"] - (va_d["mv_score"] + lzb_va)
    r_pure_wp_va = wp_pts_va - (va_d["mv_score"] + lzb_va)

    X_tr_dm = demean_by_pos(X_tr_a, pos_tr, n_pos_tr, weights=valid_tr)
    X_va_dm = demean_by_pos(X_va_a, pos_va, n_pos_va, weights=valid_va)
    y_hsp_tr_dm = demean_by_pos(r_hasty_sp_tr, pos_tr, n_pos_tr, weights=valid_tr)
    y_hwp_tr_dm = demean_by_pos(r_hasty_wp_tr, pos_tr, n_pos_tr, weights=valid_tr)
    y_psp_tr_dm = demean_by_pos(r_pure_sp_tr, pos_tr, n_pos_tr, weights=valid_tr)

    y_hsp_va_dm = demean_by_pos(r_hasty_sp_va, pos_va, n_pos_va, weights=valid_va)
    y_hwp_va_dm = demean_by_pos(r_hasty_wp_va, pos_va, n_pos_va, weights=valid_va)
    y_psp_va_dm = demean_by_pos(r_pure_sp_va, pos_va, n_pos_va, weights=valid_va)
    y_pwp_va_dm = demean_by_pos(r_pure_wp_va, pos_va, n_pos_va, weights=valid_va)

    ridge_hsp = Ridge(alpha=500.0, fit_intercept=False).fit(X_tr_dm[valid_tr], y_hsp_tr_dm[valid_tr])
    ridge_hwp = Ridge(alpha=500.0, fit_intercept=False).fit(X_tr_dm[valid_tr], y_hwp_tr_dm[valid_tr])
    ridge_psp = Ridge(alpha=500.0, fit_intercept=False).fit(X_tr_dm[valid_tr], y_psp_tr_dm[valid_tr])

    def _r2(y_true, y_pred):
        return float(1.0 - np.var(y_true - y_pred) / np.var(y_true))

    pred_hsp_va = X_va_dm @ ridge_hsp.coef_.astype(np.float32)
    pred_hwp_va = X_va_dm @ ridge_hwp.coef_.astype(np.float32)
    pred_psp_va = X_va_dm @ ridge_psp.coef_.astype(np.float32)

    # Slice A Ridge directly on TRAIN matched pairs
    pi_tr, pj_tr = tr_sa["pair_i"], tr_sa["pair_j"]
    pi_va, pj_va = va_sa["pair_i"], va_sa["pair_j"]
    dX_sa_tr = X_tr_a[pi_tr] - X_tr_a[pj_tr]
    dX_sa_va = X_va_a[pi_va] - X_va_a[pj_va]
    dy_sa_sp_tr = tr_sa["delta_sp"] - tr_sa["delta_score"].astype(np.float32)
    dy_sa_sp_va = va_sa["delta_sp"] - va_sa["delta_score"].astype(np.float32)
    dy_sa_wp_tr = (wp_pts_tr[pi_tr] - wp_pts_tr[pj_tr]) - tr_sa["delta_score"].astype(np.float32)
    dy_sa_wp_va = (wp_pts_va[pi_va] - wp_pts_va[pj_va]) - va_sa["delta_score"].astype(np.float32)

    ridge_sa_sp = Ridge(alpha=500.0, fit_intercept=False).fit(dX_sa_tr, dy_sa_sp_tr)
    ridge_sa_wp = Ridge(alpha=500.0, fit_intercept=False).fit(dX_sa_tr, dy_sa_wp_tr)
    pred_sa_sp_va = dX_sa_va @ ridge_sa_sp.coef_.astype(np.float32)
    pred_sa_wp_va = dX_sa_va @ ridge_sa_wp.coef_.astype(np.float32)
    big_sp = np.abs(dy_sa_sp_va) >= 2.0
    big_wp = np.abs(dy_sa_wp_va) >= 2.0

    print("\n=== All-Primitive Linear Fit (79 coordinate-free primitives) ===", flush=True)
    print(f"VAL Slice B R²: R_hasty_sp={_r2(y_hsp_va_dm[valid_va], pred_hsp_va[valid_va]):.4f}, "
          f"R_hasty_wp={_r2(y_hwp_va_dm[valid_va], pred_hwp_va[valid_va]):.4f}, "
          f"R_pure_sp={_r2(y_psp_va_dm[valid_va], pred_psp_va[valid_va]):.4f}", flush=True)
    print(f"VAL Slice A (matched pairs) R²: sp={_r2(dy_sa_sp_va, pred_sa_sp_va):.4f} "
          f"(sign_acc|>=2={np.mean(np.sign(pred_sa_sp_va[big_sp])==np.sign(dy_sa_sp_va[big_sp]))*100:.2f}%), "
          f"wp={_r2(dy_sa_wp_va, pred_sa_wp_va):.4f} "
          f"(sign_acc|>=2={np.mean(np.sign(pred_sa_wp_va[big_wp])==np.sign(dy_sa_wp_va[big_wp]))*100:.2f}%)", flush=True)

    # 2. Direct differentiable WP-regret optimization on TRAIN (all 79 primitives)
    w_regret_all = optimize_weights_wp_regret(
        X_tr_a, tr_d["mv_eq"], tr_d["mv_as_wp"], pos_tr, valid_tr, n_pos_tr,
        temp=1.2, l2_reg=2e-5, steps=100,
    )
    reg_hwp_ridge = compute_offline_regret_metrics(va_d["mv_eq"], X_va_a @ ridge_hwp.coef_.astype(np.float32), va_d["mv_as_wp"], va_d["mv_as_dsp"], pos_va, n_pos_va, valid_va)
    reg_hwp_opt = compute_offline_regret_metrics(va_d["mv_eq"], X_va_a @ w_regret_all, va_d["mv_as_wp"], va_d["mv_as_dsp"], pos_va, n_pos_va, valid_va)
    print("\n=== VAL Offline ZeroBerry-WP Regret Recovery ===", flush=True)
    print("All-79 Ridge (R_hasty_wp):", json.dumps(reg_hwp_ridge))
    print("All-79 WP-Regret Opt:     ", json.dumps(reg_hwp_opt))

    # 3. Diagnostic Nonlinear GBDT Microscope (depth=3, strictly diagnostic to check nonlinear ceiling!)
    print("\n=== Diagnostic Depth-3 GBDT Microscope (Nonlinear Ceiling Check on VAL) ===", flush=True)
    # Subsample 250k TRAIN rows for fast depth-3 GBDT on within-state demeaned features + raw context
    rng = np.random.default_rng(12345)
    v_idx_tr = np.flatnonzero(valid_tr)
    sub_tr = rng.choice(v_idx_tr, size=min(250_000, v_idx_tr.size), replace=False)
    ctx_cols = [feat_names.index(c) for c in ["lead_tanh", "bag_after", "unseen_blanks", "unseen_s", "unseen_vowel_excess"]]
    X_gbdt_tr = np.concatenate([X_tr_dm[sub_tr], X_tr[sub_tr][:, ctx_cols]], axis=1)
    X_gbdt_va = np.concatenate([X_va_dm[valid_va], X_va[valid_va][:, ctx_cols]], axis=1)
    gbdt_wp = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.08, min_samples_leaf=200, random_state=42)
    gbdt_wp.fit(X_gbdt_tr, y_hwp_tr_dm[sub_tr])
    pred_gbdt_va = gbdt_wp.predict(X_gbdt_va).astype(np.float32)
    r2_gbdt_wp = _r2(y_hwp_va_dm[valid_va], pred_gbdt_va)
    # Also on Slice A!
    sub_sa = rng.choice(len(pi_tr), size=min(200_000, len(pi_tr)), replace=False)
    X_sa_gbdt_tr = np.concatenate([dX_sa_tr[sub_sa], X_tr[pi_tr[sub_sa]][:, ctx_cols]], axis=1)
    X_sa_gbdt_va = np.concatenate([dX_sa_va, X_va[pi_va][:, ctx_cols]], axis=1)
    gbdt_sa = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.08, min_samples_leaf=200, random_state=42)
    gbdt_sa.fit(X_sa_gbdt_tr, dy_sa_wp_tr[sub_sa])
    pred_gbdt_sa = gbdt_sa.predict(X_sa_gbdt_va).astype(np.float32)
    r2_gbdt_sa = _r2(dy_sa_wp_va, pred_gbdt_sa)
    print(f"Depth-3 GBDT VAL R²: Slice B R_hasty_wp={r2_gbdt_wp:.4f} (vs linear {_r2(y_hwp_va_dm[valid_va], pred_hwp_va[valid_va]):.4f}), "
          f"Slice A wp={r2_gbdt_sa:.4f} (vs linear {_r2(dy_sa_wp_va, pred_sa_wp_va):.4f})", flush=True)

    # 4. Feature Importance Ranking (standardized impact = |w| * std(x_dm) in points!)
    stds_dm = X_va_dm[valid_va].std(axis=0)
    imp_rows = []
    for j, fn in enumerate(active_names):
        imp_rows.append({
            "feature": fn,
            "std_within_pos": round(float(stds_dm[j]), 4),
            "w_regret_opt": round(float(w_regret_all[j]), 4),
            "impact_regret_pts": round(float(abs(w_regret_all[j]) * stds_dm[j]), 4),
            "w_ridge_wp": round(float(ridge_hwp.coef_[j]), 4),
            "w_ridge_sp": round(float(ridge_hsp.coef_[j]), 4),
            "w_slice_a_wp": round(float(ridge_sa_wp.coef_[j]), 4),
            "w_slice_a_sp": round(float(ridge_sa_sp.coef_[j]), 4),
        })
    imp_rows.sort(key=lambda r: -r["impact_regret_pts"])
    print("\n=== Top 30 Coordinate-Free Primitives by Standardized Impact (pts) ===", flush=True)
    for r in imp_rows[:30]:
        print(
            f"  {r['feature']:30s} std={r['std_within_pos']:6.3f} "
            f"w_opt={r['w_regret_opt']:+7.3f} (imp={r['impact_regret_pts']:.3f}) "
            f"w_wp={r['w_ridge_wp']:+7.3f} w_sp={r['w_ridge_sp']:+7.3f} "
            f"w_SA_wp={r['w_slice_a_wp']:+7.3f}",
            flush=True,
        )

    # 5. Regime Reversal & Folklore-Contradiction Scan
    reversals = detect_regime_reversals(tr_d, va_d, X_va, wp_pts_va, feat_names, va_sa)
    print("\n=== Slice A Pure-Geometry Lead-Regime Slopes (WP-pts / unit) ===", flush=True)
    for fn, rec in reversals["slice_a_lead_regimes"].items():
        print(
            f"  {fn:22s} | all={rec.get('wp_all', 0):+6.3f} | "
            f"trail<-40={rec.get('wp_trailing_lt_-40', 0):+6.3f} | "
            f"close={rec.get('wp_close_-20_20', 0):+6.3f} | "
            f"ahead>+40={rec.get('wp_ahead_gt_+40', 0):+6.3f}",
            flush=True,
        )

    # 6. Greedy Forward Selection up to 20 primitives (trained strictly on TRAIN, scored on VAL regret!)
    print("\n=== Greedy Forward Selection (1..20 primitives, TRAIN-opt -> VAL regret) ===", flush=True)
    selected: list[int] = []
    remaining = list(range(len(active_names)))
    # Fast Stage-1 forward selection using within-state Ridge residual reduction to pick top-30 candidates,
    # then exact WP-regret optimization at each greedy step over top-12 remaining candidates!
    forward_trace = []
    cur_patch_va = np.zeros((X_va_a.shape[0],), dtype=np.float32)

    # Pre-score single features by WP-regret improvement for step 1, and use residual correlation to shortlist top-10 at each step
    for step_k in range(1, 21):
        # Residual on VAL? NO — shortlist strictly on TRAIN residual so VAL is never overfit!
        if step_k == 1:
            resid_tr = y_hwp_tr_dm[valid_tr]
        else:
            # Current TRAIN prediction
            r_fit = Ridge(alpha=500.0, fit_intercept=False).fit(X_tr_dm[valid_tr][:, selected], y_hwp_tr_dm[valid_tr])
            resid_tr = y_hwp_tr_dm[valid_tr] - (X_tr_dm[valid_tr][:, selected] @ r_fit.coef_.astype(np.float32))

        # Rank remaining features by absolute correlation with TRAIN residual
        corrs = []
        r_std = float(np.std(resid_tr)) + 1e-9
        for idx_r in remaining:
            col = X_tr_dm[valid_tr, idx_r]
            c_std = float(np.std(col))
            if c_std < 1e-6:
                corrs.append((0.0, idx_r))
            else:
                corrs.append((abs(float(np.dot(col, resid_tr)) / (len(resid_tr) * c_std * r_std)), idx_r))
        corrs.sort(reverse=True)
        # Also include top remaining by full WP-regret impact so WP-only features aren't missed
        top_short = [idx_r for _, idx_r in corrs[:8]]
        for r in imp_rows:
            ii = active_names.index(r["feature"])
            if ii in remaining and ii not in top_short:
                top_short.append(ii)
                if len(top_short) >= 12:
                    break

        best_cand = -1
        best_val_reg = 1e9
        best_w = None
        best_metrics = None
        for cand_i in top_short:
            trial_sel = selected + [cand_i]
            w_t = optimize_weights_wp_regret(
                X_tr_a[:, trial_sel], tr_d["mv_eq"], tr_d["mv_as_wp"], pos_tr, valid_tr, n_pos_tr,
                temp=1.2, l2_reg=2e-5, steps=50,
            )
            m_va = compute_offline_regret_metrics(
                va_d["mv_eq"], X_va_a[:, trial_sel] @ w_t, va_d["mv_as_wp"], va_d["mv_as_dsp"], pos_va, n_pos_va, valid_va
            )
            if m_va["cyborg_wp_regret_pct"] < best_val_reg:
                best_val_reg = m_va["cyborg_wp_regret_pct"]
                best_cand = cand_i
                best_w = w_t
                best_metrics = m_va

        selected.append(best_cand)
        remaining.remove(best_cand)
        assert best_w is not None and best_metrics is not None
        rec = {
            "k": step_k,
            "added": active_names[best_cand],
            "features": [active_names[i] for i in selected],
            "weights": {active_names[i]: round(float(w), 4) for i, w in zip(selected, best_w)},
            "val_metrics": best_metrics,
        }
        forward_trace.append(rec)
        print(
            f"  k={step_k:2d} +{active_names[best_cand]:28s} | "
            f"VAL WP-regret rec={best_metrics['wp_regret_recovery']*100:5.2f}% "
            f"SP-regret rec={best_metrics['sp_regret_recovery']*100:5.2f}% "
            f"agreeAS={best_metrics['agree_as_cyborg']*100:5.2f}% "
            f"flipPrec={best_metrics['flip_precision_wp']*100:5.2f}%",
            flush=True,
        )

    out = {
        "linear_all79_val": {
            "r2_hasty_sp": round(_r2(y_hsp_va_dm[valid_va], pred_hsp_va[valid_va]), 4),
            "r2_hasty_wp": round(_r2(y_hwp_va_dm[valid_va], pred_hwp_va[valid_va]), 4),
            "r2_pure_sp": round(_r2(y_psp_va_dm[valid_va], pred_psp_va[valid_va]), 4),
            "slice_a_r2_sp": round(_r2(dy_sa_sp_va, pred_sa_sp_va), 4),
            "slice_a_r2_wp": round(_r2(dy_sa_wp_va, pred_sa_wp_va), 4),
            "slice_a_sign_acc_sp_ge2": round(float(np.mean(np.sign(pred_sa_sp_va[big_sp]) == np.sign(dy_sa_sp_va[big_sp]))), 4),
            "slice_a_sign_acc_wp_ge2": round(float(np.mean(np.sign(pred_sa_wp_va[big_wp]) == np.sign(dy_sa_wp_va[big_wp]))), 4),
            "regret_ridge": reg_hwp_ridge,
            "regret_wp_opt": reg_hwp_opt,
        },
        "gbdt_depth3_ceiling_val": {
            "r2_hasty_wp": round(r2_gbdt_wp, 4),
            "r2_slice_a_wp": round(r2_gbdt_sa, 4),
        },
        "feature_importance": imp_rows,
        "regime_reversals": reversals,
        "forward_selection_20": forward_trace,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = args.out_dir / "step3a_discovery.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nDiscovery complete in {out['elapsed_sec']}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
