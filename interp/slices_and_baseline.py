#!/usr/bin/env python3
"""Step 1b & Step 2: Build Slice B implied-leave residuals, extract coordinate-free primitives,
and evaluate the Step 2 Control Baseline (14 textbook human board-geometry features).

All fitting is done strictly on TRAIN (`seed >= 2_500_000`); offline metrics are reported on
disjoint VAL (`seed >= 2_600_000`), and closed-loop arena evaluation runs on `VAL_SEED = 100_000`
(`2,000` pairs = `4,000` games). Never touches `TEST_SEED = 42`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from sklearn.linear_model import Ridge

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.eval import VAL_SEED
from zeroberry.models.qnet import encode_bonus_types
from interp.eval_cyborg import evaluate_cyborg_vs_hasty
from interp.primitives import TEXTBOOK_FEATURES, VOWEL_IDS, CONS_LUT, extract_primitives

DATA_DIR = Path("artifacts/tmp/interp-pilot")
OUT_DIR = Path("runs/interp-pilot")

# Precompute upper-triangular pair indices for 27 tile types (351 pairs)
_PAIR_I, _PAIR_J = np.triu_indices(ALPHABET_SIZE, k=1)


def _pos_offsets(pos_idx: np.ndarray, n_pos: int) -> np.ndarray:
    counts = np.bincount(pos_idx, minlength=n_pos)
    offs = np.zeros((n_pos + 1,), dtype=np.int64)
    np.cumsum(counts, out=offs[1:])
    return offs


def demean_by_pos(arr: np.ndarray, pos_idx: np.ndarray, n_pos: int, weights: np.ndarray | None = None) -> np.ndarray:
    """Subtract within-position (weighted) mean from 1D or 2D array `[M]` or `[M, D]`."""
    a = np.asarray(arr, dtype=np.float64)
    if weights is None:
        w = np.ones((a.shape[0],), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = np.bincount(pos_idx, weights=w, minlength=n_pos)
    w_sum = np.maximum(w_sum, 1e-12)
    if a.ndim == 1:
        num = np.bincount(pos_idx, weights=a * w, minlength=n_pos)
        mean = num / w_sum
        return (a - mean[pos_idx]).astype(np.float32)
    out = np.empty(a.shape, dtype=np.float32)
    for d in range(a.shape[1]):
        num = np.bincount(pos_idx, weights=a[:, d] * w, minlength=n_pos)
        mean = num / w_sum
        out[:, d] = (a[:, d] - mean[pos_idx]).astype(np.float32)
    return out


def _leave_only_features(leave_counts: np.ndarray, bag_pre: np.ndarray, move_type: np.ndarray) -> np.ndarray:
    """Pure leave + bag_bucket feature matrix (STRICTLY zero board info, zero unseen, zero KLV2).

    Includes single tile counts (27), duplicates >=2 (27), triples >=3 (27), all 351 tile pairs,
    leave size one-hot (8), vowel/cons balance (4), exchange/pass flags (2) = 446 base features,
    interacted with 4 bag buckets -> 1,784 features total.
    """
    n = int(leave_counts.shape[0])
    lv = leave_counts.astype(np.float32)
    dup2 = (lv >= 2.0).astype(np.float32)
    dup3 = (lv >= 3.0).astype(np.float32)
    pairs = (lv[:, _PAIR_I] * lv[:, _PAIR_J]).astype(np.float32)  # [N, 351]
    lsize = lv.sum(axis=1).astype(np.int32)
    lsize_oh = np.zeros((n, 8), dtype=np.float32)
    lsize_oh[np.arange(n), np.clip(lsize, 0, 7)] = 1.0
    vow = lv[:, VOWEL_IDS].sum(axis=1, keepdims=True)
    con = lv[:, CONS_LUT > 0].sum(axis=1, keepdims=True)
    vc_feats = np.concatenate(
        [vow, con, (vow - con) ** 2 / 10.0, (vow * con) / 10.0], axis=1
    ).astype(np.float32)
    mt_flags = np.stack([(move_type == 1), (move_type == 2)], axis=1).astype(np.float32)

    base = np.concatenate([lv, dup2, dup3, pairs, lsize_oh, vc_feats, mt_flags], axis=1)  # [N, 446]
    # 4 bag buckets: [8..15], [16..30], [31..55], [56..86]
    b0 = (bag_pre <= 15).astype(np.float32)[:, None]
    b1 = ((bag_pre >= 16) & (bag_pre <= 30)).astype(np.float32)[:, None]
    b2 = ((bag_pre >= 31) & (bag_pre <= 55)).astype(np.float32)[:, None]
    b3 = (bag_pre >= 56).astype(np.float32)[:, None]
    # Additive global + bucket offsets keeps regularization clean across buckets
    return np.concatenate([base, base * b0, base * b1, base * b2, base * b3], axis=1)


def fit_implied_leave_model(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    max_train_rows: int = 800_000,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit ZeroBerry's own implied leave function L_zb(leave, bag_bucket) strictly on TRAIN
    using exact within-state fixed-effects Ridge regression (ZERO board info!)."""
    t0 = time.perf_counter()
    n_pos_tr = int(train_data["pos_scalars"].shape[0])
    pos_tr = train_data["mv_pos_idx"]
    bag_tr = train_data["pos_scalars"][pos_tr, 2].astype(np.float32)
    mt_tr = train_data["mv_type"]
    sc_tr = train_data["mv_score"].astype(np.float32)
    y_tr_raw = train_data["mv_as_dsp"] - sc_tr

    # Use first K positions up to max_train_rows so within-state demeaning stays exact per position
    offs_tr = _pos_offsets(pos_tr, n_pos_tr)
    cut_pos = int(np.searchsorted(offs_tr, min(max_train_rows, int(offs_tr[-1])), side="right") - 1)
    cut_pos = max(1, min(cut_pos, n_pos_tr))
    cut_m = int(offs_tr[cut_pos])
    print(f"Fitting L_zb(leave, bag_bucket) on {cut_pos:,} TRAIN positions ({cut_m:,} moves)...", flush=True)

    # Fit in normal-equation form X^T X and X^T y over chunks to keep peak RAM tiny
    chunk_pos = 4000
    d_feat = 446 * 5
    xtx = np.zeros((d_feat, d_feat), dtype=np.float64)
    xty = np.zeros((d_feat,), dtype=np.float64)

    for p0 in range(0, cut_pos, chunk_pos):
        p1 = min(p0 + chunk_pos, cut_pos)
        lo, hi = int(offs_tr[p0]), int(offs_tr[p1])
        p_sub = pos_tr[lo:hi] - p0
        m_valid = mt_tr[lo:hi] != 2  # exclude pass
        X_c = _leave_only_features(train_data["mv_leave"][lo:hi], bag_tr[lo:hi], mt_tr[lo:hi])
        y_c = y_tr_raw[lo:hi]
        # Demean within each position (valid moves only)
        w_c = m_valid.astype(np.float64)
        X_dm = demean_by_pos(X_c, p_sub, p1 - p0, weights=w_c).astype(np.float64)
        y_dm = demean_by_pos(y_c, p_sub, p1 - p0, weights=w_c).astype(np.float64)
        X_dm *= w_c[:, None]
        y_dm *= w_c
        xtx += X_dm.T @ X_dm
        xty += X_dm.T @ y_dm

    reg = 200.0
    xtx[np.diag_indices_from(xtx)] += reg
    coef = np.linalg.solve(xtx, xty).astype(np.float32)

    def _predict_chunked(data: dict[str, np.ndarray]) -> np.ndarray:
        n_m = int(data["mv_pos_idx"].shape[0])
        out = np.empty((n_m,), dtype=np.float32)
        bag_all = data["pos_scalars"][data["mv_pos_idx"], 2].astype(np.float32)
        bs = 100_000
        for s in range(0, n_m, bs):
            e = min(s + bs, n_m)
            X_b = _leave_only_features(data["mv_leave"][s:e], bag_all[s:e], data["mv_type"][s:e])
            out[s:e] = X_b @ coef
        return out

    lzb_tr = _predict_chunked(train_data)
    lzb_val = _predict_chunked(val_data)

    # Evaluate L_zb vs KLV2 and vs AS on held-out VAL (within-state demeaned!)
    n_pos_v = int(val_data["pos_scalars"].shape[0])
    pos_v = val_data["mv_pos_idx"]
    valid_v = val_data["mv_type"] != 2
    y_v_dm = demean_by_pos(val_data["mv_as_dsp"] - val_data["mv_score"], pos_v, n_pos_v, weights=valid_v)
    lzb_v_dm = demean_by_pos(lzb_val, pos_v, n_pos_v, weights=valid_v)
    klv_v_dm = demean_by_pos(val_data["mv_klv2"], pos_v, n_pos_v, weights=valid_v)

    mv = valid_v
    var_y = float(np.var(y_v_dm[mv]))
    r2_lzb = 1.0 - float(np.var(y_v_dm[mv] - lzb_v_dm[mv])) / var_y
    r2_klv = 1.0 - float(np.var(y_v_dm[mv] - klv_v_dm[mv])) / var_y
    corr_lzb_klv = float(np.corrcoef(lzb_v_dm[mv], klv_v_dm[mv])[0, 1])
    rmse_lzb = float(np.sqrt(np.mean((y_v_dm[mv] - lzb_v_dm[mv]) ** 2)))
    rmse_klv = float(np.sqrt(np.mean((y_v_dm[mv] - klv_v_dm[mv]) ** 2)))

    # Also check by bag bucket on VAL
    bag_v = val_data["pos_scalars"][pos_v, 2]
    bucket_stats = {}
    for name, lo_b, hi_b in [("bag_8_15", 8, 15), ("bag_16_30", 16, 30), ("bag_31_55", 31, 55), ("bag_56_86", 56, 86)]:
        bm = mv & (bag_v >= lo_b) & (bag_v <= hi_b)
        vy = float(np.var(y_v_dm[bm]))
        bucket_stats[name] = {
            "r2_lzb": round(1.0 - float(np.var(y_v_dm[bm] - lzb_v_dm[bm])) / vy, 4),
            "r2_klv": round(1.0 - float(np.var(y_v_dm[bm] - klv_v_dm[bm])) / vy, 4),
            "std_r_pure": round(float(np.std(y_v_dm[bm] - lzb_v_dm[bm])), 3),
            "std_r_hasty": round(float(np.std(y_v_dm[bm] - klv_v_dm[bm])), 3),
        }

    stats = {
        "val_r2_lzb_vs_as_leave_resid": round(r2_lzb, 4),
        "val_r2_klv_vs_as_leave_resid": round(r2_klv, 4),
        "val_corr_lzb_klv": round(corr_lzb_klv, 4),
        "val_rmse_r_pure_pts": round(rmse_lzb, 3),
        "val_rmse_r_hasty_pts": round(rmse_klv, 3),
        "by_bag_bucket": bucket_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"L_zb implied-leave diagnostics (VAL): {json.dumps(stats, indent=2)}", flush=True)
    return lzb_tr, lzb_val, stats


def calibrate_wp_to_pts(train_data: dict[str, np.ndarray], val_data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Map `as_wp` to spread-equivalent points `wp_pts = sigma_0(bag) * Phi^{-1}(as_wp)`
    using a smooth polynomial fit of `sigma_0(bag)` on TRAIN so 1 pt of `wp_pts` == 1 pt of
    expected spread at `lead == 0`, while cleanly capturing lead-dependent variance control."""
    # Fit sigma(bag) via regression of as_spread on z = Phi^{-1}(as_wp) across bag bins on TRAIN
    wp_tr = np.clip(train_data["mv_as_wp"].astype(np.float64), 1e-4, 1.0 - 1e-4)
    z_tr = ndtri(wp_tr)
    sp_tr = train_data["mv_as_sp"].astype(np.float64)
    bag_tr = train_data["pos_scalars"][train_data["mv_pos_idx"], 2].astype(np.float64)

    # Restrict to well-calibrated non-extreme WP [0.05, 0.95] to estimate sigma(bag)
    mid = (wp_tr >= 0.05) & (wp_tr <= 0.95) & (np.abs(z_tr) > 0.15)
    b_edges = np.linspace(8, 86, 14)
    b_mids, sigmas = [], []
    for lo, hi in zip(b_edges[:-1], b_edges[1:]):
        m = mid & (bag_tr >= lo) & (bag_tr < hi)
        if m.sum() < 500:
            continue
        # Least-squares slope sp ≈ sigma * z
        sig = float(np.dot(z_tr[m], sp_tr[m]) / np.dot(z_tr[m], z_tr[m]))
        b_mids.append(0.5 * (lo + hi))
        sigmas.append(sig)

    # Fit smooth degree-2 polynomial sigma(bag) = c0 + c1*bag + c2*bag^2
    poly = np.polyfit(b_mids, sigmas, deg=2)
    print(f"Calibrated sigma_0(bag) poly={poly.tolist()} (bag=10 -> {np.polyval(poly, 10):.1f}, bag=45 -> {np.polyval(poly, 45):.1f}, bag=80 -> {np.polyval(poly, 80):.1f})", flush=True)

    def _to_wp_pts(data: dict[str, np.ndarray]) -> np.ndarray:
        wp = np.clip(data["mv_as_wp"].astype(np.float64), 5e-4, 1.0 - 5e-4)
        z = ndtri(wp)
        bag = data["pos_scalars"][data["mv_pos_idx"], 2].astype(np.float64)
        sig = np.clip(np.polyval(poly, bag), 20.0, 120.0)
        lead_pre = (data["pos_scalars"][data["mv_pos_idx"], 0] - data["pos_scalars"][data["mv_pos_idx"], 1]).astype(np.float64)
        # Return marginal wp_pts delta relative to lead_pre (same scale as as_delta_spread!)
        return (sig * z - lead_pre).astype(np.float32)

    return _to_wp_pts(train_data), _to_wp_pts(val_data), [float(x) for x in poly]


def extract_all_primitives_chunked(
    data: dict[str, np.ndarray],
    ctx: GameContext,
    pool: AfterstatePool,
    chunk_pos: int = 2000,
) -> tuple[list[str], np.ndarray]:
    """Compute C afterstates & extract all coordinate-free primitives in chunks."""
    t0 = time.perf_counter()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    n_pos = int(data["pos_scalars"].shape[0])
    n_mv = int(data["mv_pos_idx"].shape[0])
    pos_idx = data["mv_pos_idx"]
    offs = _pos_offsets(pos_idx, n_pos)

    feat_names: list[str] | None = None
    X_out: np.ndarray | None = None

    for p0 in range(0, n_pos, chunk_pos):
        p1 = min(p0 + chunk_pos, n_pos)
        lo, hi = int(offs[p0]), int(offs[p1])
        if hi <= lo:
            continue
        p_sub = (pos_idx[lo:hi] - p0).astype(np.int32)
        pre_bt = data["pos_board_tiles"][p0:p1]
        pre_bb = data["pos_board_is_blank"][p0:p1]
        mt = data["mv_type"][lo:hi]
        lv = data["mv_leave"][lo:hi]
        as_view = pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=p_sub,
            move_type=mt,
            row=data["mv_row"][lo:hi],
            col=data["mv_col"][lo:hi],
            direction=data["mv_dir"][lo:hi],
            tiles_length=data["mv_tlen"][lo:hi],
            tiles=data["mv_tiles"][lo:hi],
            tile_is_blank=data["mv_tblank"][lo:hi],
            copy_output=False,
        )
        # Exact unseen_after for exchanges
        pre_un = data["pos_unseen"][p0:p1]
        pre_rk = data["pos_my_rack"][p0:p1]
        un_after = pre_un[p_sub].copy()
        exch_m = mt == 1
        if np.any(exch_m):
            ret = pre_rk[p_sub[exch_m]].astype(np.int16) - lv[exch_m].astype(np.int16)
            un_after[exch_m] = np.clip(un_after[exch_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

        sc_pos = data["pos_scalars"][p0:p1]
        lead_pre = (sc_pos[:, 0] - sc_pos[:, 1]).astype(np.float32)[p_sub]
        bag_pre = sc_pos[:, 2].astype(np.float32)[p_sub]

        fdict = extract_primitives(
            as_view.board_tiles,
            as_view.cross_sets,
            as_view.cross_scores,
            as_view.anchors,
            as_view.newly_placed,
            lv,
            un_after,
            lead_pre,
            bag_pre,
            mt,
            data["mv_score"][lo:hi].astype(np.float32),
            data["mv_tplay"][lo:hi].astype(np.float32),
            data["mv_bingo"][lo:hi],
            klv2_leave=data["mv_klv2"][lo:hi],
            bonus_types=bonus_types,
        )
        if feat_names is None:
            feat_names = list(fdict.keys())
            X_out = np.empty((n_mv, len(feat_names)), dtype=np.float32)
        assert X_out is not None
        for j, fn in enumerate(feat_names):
            X_out[lo:hi, j] = fdict[fn]

    dt = time.perf_counter() - t0
    assert feat_names is not None and X_out is not None
    print(f"Extracted {len(feat_names)} primitives for {n_mv:,} moves in {dt:.1f}s ({n_mv/dt:,.0f} as/s)", flush=True)
    return feat_names, X_out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Slice B residuals, extract primitives & run Step 2 Control Baseline.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--eval-pairs", type=int, default=2000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--skip-extract", action="store_true", help="Reuse cached features_{train,val}.npz if present.")
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_data = dict(np.load(args.data_dir / "train_dataset.npz"))
    val_data = dict(np.load(args.data_dir / "val_dataset.npz"))
    val_sa = dict(np.load(args.data_dir / "val_slice_a.npz"))

    # 1. Fit ZeroBerry implied leave L_zb(leave, bag_bucket) strictly on TRAIN
    lzb_tr, lzb_val, lzb_stats = fit_implied_leave_model(train_data, val_data)

    # 2. Calibrate WP-equivalent points on TRAIN
    wp_pts_tr, wp_pts_val, sigma_poly = calibrate_wp_to_pts(train_data, val_data)

    # 3. Extract coordinate-free primitives for all TRAIN & VAL candidate moves
    tr_feat_path = args.data_dir / "features_train.npz"
    val_feat_path = args.data_dir / "features_val.npz"
    if args.skip_extract and tr_feat_path.exists() and val_feat_path.exists():
        tf = np.load(tr_feat_path, allow_pickle=False)
        vf = np.load(val_feat_path, allow_pickle=False)
        feat_names = [str(x) for x in tf["feat_names"]]
        X_tr = tf["X"]
        X_val = vf["X"]
        print(f"Loaded cached features: train={X_tr.shape}, val={X_val.shape}", flush=True)
    else:
        with GameContext() as ctx, AfterstatePool(ctx, num_threads=20, initial_capacity=8192) as pool:
            feat_names, X_tr = extract_all_primitives_chunked(train_data, ctx, pool)
            _, X_val = extract_all_primitives_chunked(val_data, ctx, pool)
        np.savez(
            tr_feat_path,
            feat_names=np.array(feat_names),
            X=X_tr,
            lzb=lzb_tr,
            wp_pts=wp_pts_tr,
        )
        np.savez(
            val_feat_path,
            feat_names=np.array(feat_names),
            X=X_val,
            lzb=lzb_val,
            wp_pts=wp_pts_val,
        )

    # 4. Step 2 Control Baseline: Linear Ridge over 14 basic TEXTBOOK_FEATURES on TRAIN
    name_to_idx = {n: i for i, n in enumerate(feat_names)}
    tb_idx = [name_to_idx[n] for n in TEXTBOOK_FEATURES]

    # Compute competitive mask on TRAIN (within 15 pts of position's best Hasty or AS equity, non-pass)
    n_pos_tr = int(train_data["pos_scalars"].shape[0])
    pos_tr = train_data["mv_pos_idx"]
    valid_tr = train_data["mv_type"] != 2
    # Target: R_hasty_wp (within-state demeaned wp_pts - (score + klv2)) AND R_hasty_sp
    r_hasty_sp_tr = train_data["mv_as_dsp"] - (train_data["mv_score"] + train_data["mv_klv2"])
    r_hasty_wp_tr = wp_pts_tr - (train_data["mv_score"] + train_data["mv_klv2"])

    X_tb_tr_dm = demean_by_pos(X_tr[:, tb_idx], pos_tr, n_pos_tr, weights=valid_tr)
    y_sp_tr_dm = demean_by_pos(r_hasty_sp_tr, pos_tr, n_pos_tr, weights=valid_tr)
    y_wp_tr_dm = demean_by_pos(r_hasty_wp_tr, pos_tr, n_pos_tr, weights=valid_tr)

    ridge_sp = Ridge(alpha=1000.0, fit_intercept=False).fit(X_tb_tr_dm[valid_tr], y_sp_tr_dm[valid_tr])
    ridge_wp = Ridge(alpha=1000.0, fit_intercept=False).fit(X_tb_tr_dm[valid_tr], y_wp_tr_dm[valid_tr])

    # Evaluate offline on VAL (Slice A & Slice B)
    n_pos_v = int(val_data["pos_scalars"].shape[0])
    pos_v = val_data["mv_pos_idx"]
    valid_v = val_data["mv_type"] != 2
    r_hasty_sp_v = val_data["mv_as_dsp"] - (val_data["mv_score"] + val_data["mv_klv2"])
    r_pure_sp_v = val_data["mv_as_dsp"] - (val_data["mv_score"] + lzb_val)
    r_hasty_wp_v = wp_pts_val - (val_data["mv_score"] + val_data["mv_klv2"])

    X_tb_v_dm = demean_by_pos(X_val[:, tb_idx], pos_v, n_pos_v, weights=valid_v)
    y_sp_v_dm = demean_by_pos(r_hasty_sp_v, pos_v, n_pos_v, weights=valid_v)
    y_pure_v_dm = demean_by_pos(r_pure_sp_v, pos_v, n_pos_v, weights=valid_v)
    y_wp_v_dm = demean_by_pos(r_hasty_wp_v, pos_v, n_pos_v, weights=valid_v)

    pred_sp_v = X_tb_v_dm @ ridge_sp.coef_.astype(np.float32)
    pred_wp_v = X_tb_v_dm @ ridge_wp.coef_.astype(np.float32)

    r2_sp = 1.0 - float(np.var(y_sp_v_dm[valid_v] - pred_sp_v[valid_v]) / np.var(y_sp_v_dm[valid_v]))
    r2_pure = 1.0 - float(np.var(y_pure_v_dm[valid_v] - pred_sp_v[valid_v]) / np.var(y_pure_v_dm[valid_v]))
    r2_wp = 1.0 - float(np.var(y_wp_v_dm[valid_v] - pred_wp_v[valid_v]) / np.var(y_wp_v_dm[valid_v]))

    # Slice A fidelity on VAL
    pi, pj = val_sa["pair_i"], val_sa["pair_j"]
    d_sp_sa = val_sa["delta_sp"] - val_sa["delta_score"].astype(np.float32)  # pure geometry residual!
    d_pred_sa = (X_val[pi][:, tb_idx] - X_val[pj][:, tb_idx]) @ ridge_sp.coef_.astype(np.float32)
    r2_sa = 1.0 - float(np.var(d_sp_sa - d_pred_sa) / np.var(d_sp_sa))
    big_sa = np.abs(d_sp_sa) >= 2.0
    sign_acc_sa = float(np.mean(np.sign(d_pred_sa[big_sa]) == np.sign(d_sp_sa[big_sa])))

    weights_sp = {n: round(float(w), 4) for n, w in zip(TEXTBOOK_FEATURES, ridge_sp.coef_)}
    weights_wp = {n: round(float(w), 4) for n, w in zip(TEXTBOOK_FEATURES, ridge_wp.coef_)}
    print("\n=== Step 2 Control Baseline (14 Textbook Features) ===", flush=True)
    print(f"VAL R²: R_hasty_sp={r2_sp:.4f}, R_pure_sp={r2_pure:.4f}, R_hasty_wp={r2_wp:.4f}", flush=True)
    print(f"VAL Slice A (same-tile pairs): R²={r2_sa:.4f}, sign_acc(|Δ|>=2pt)={sign_acc_sa*100:.2f}%", flush=True)
    print("Weights (spread):", json.dumps(weights_sp, indent=2), flush=True)

    # Closed-loop arena evaluation on VAL_SEED=100_000 (2,000 pairs = 4,000 games)
    print(f"\nRunning Control Baseline Arena Eval (VAL_SEED={VAL_SEED}, {args.eval_pairs} pairs)...", flush=True)
    eval_sp = evaluate_cyborg_vs_hasty(
        mode="primitives",
        weights_dict=weights_sp,
        num_pairs=args.eval_pairs,
        master_seed=VAL_SEED,
        top_k=24,
        min_bag_apply=1,
        num_workers=args.workers,
    )
    print(eval_sp.format_summary("Control Baseline (14 textbook, spread-fit) vs HastyBot"), flush=True)

    eval_wp = evaluate_cyborg_vs_hasty(
        mode="primitives",
        weights_dict=weights_wp,
        num_pairs=args.eval_pairs,
        master_seed=VAL_SEED,
        top_k=24,
        min_bag_apply=1,
        num_workers=args.workers,
    )
    print(eval_wp.format_summary("Control Baseline (14 textbook, wp-fit) vs HastyBot"), flush=True)

    report = {
        "implied_leave_lzb": lzb_stats,
        "wp_sigma_poly": sigma_poly,
        "control_baseline_offline_val": {
            "features": TEXTBOOK_FEATURES,
            "r2_hasty_sp": round(r2_sp, 4),
            "r2_pure_sp": round(r2_pure, 4),
            "r2_hasty_wp": round(r2_wp, 4),
            "slice_a_r2": round(r2_sa, 4),
            "slice_a_sign_acc_ge2pt": round(sign_acc_sa, 4),
            "weights_spread_fit": weights_sp,
            "weights_wp_fit": weights_wp,
        },
        "control_baseline_arena_val_spread_fit": eval_sp.to_dict(split="val", seed=VAL_SEED),
        "control_baseline_arena_val_wp_fit": eval_wp.to_dict(split="val", seed=VAL_SEED),
    }
    out_path = args.out_dir / "step2_baseline.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 2 report -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
