#!/usr/bin/env python3
"""Rung 10 Pillar 2: Game-grouped K-fold CV & statistical shootout for continuous tau(b).

Implements every requirement from `notes/tau-modeling-audit.md` + Fable & Astra 6.3:
  1. Never clips negative split-half observations Z_i = (d_bar_a - mu0) * (d_bar_b - mu0).
  2. Strict game-grouped 5-fold CV (all turns/candidates from a game stay in one fold).
  3. Primary predictive loss: E[(w(tau) * X_A - X_B)^2] where X = d_bar - mu0,
     symmetrized across A->B and B->A, scored per structural bag stratum + overall,
     with paired game-clustered bootstrap 95% CIs vs. freshly refit 4-bucket control (M2).
  4. Secondary unbiased variance prediction MSE: D_i = (Z_i - v_cand)^2 - (Z_i - v_bucket)^2.
  5. Compares 10 clean models (simplest first):
       - M0: Global scalar tau
       - M1: 3 structural regimes (3..7, 8..14, >=15 — drops arbitrary b=35 edge!)
       - M2: Legacy 4 buckets freshly refit (3..7, 8..14, 15..34, >=35 — primary control)
       - M2_frozen: Frozen v1.1 4 buckets [0.0098, 0.0176, 0.0341, 0.0861]
       - M3_global_pl: Global floored power law tau^2(b) = tau_inf^2 + c * b^(-2*alpha)
       - M3_regime_pl: Regime-split floored power law (3..14 vs 15..86, no b0)
       - M4_global_spline: Globally smooth penalized log-spline v(b) = exp(f(b)) (inner CV lambda)
       - M4_regime_spline: Regime-split penalized log-spline (3..14 vs 15..86, inner CV lambda)
       - M5_regime_iso: Regime-split non-increasing isotonic regression (zero free knobs!)
       - M6_per_bag_eb: Per-bag Empirical Bayes partial pooling toward regime mean
     PLUS Fable's WP-level heteroskedasticity multiplier 4*p0*(1-p0) (zero free params!)
     and variance-floor ablation (se_floor_wp=0.005 + 0.01/R ON vs se_floor=0 vs both OFF).
  6. Paired Belief ON vs OFF delta-tau^2(b) and Stage 2 vs Stage 3 delta-tau^2(b).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize


STRATA = [
    ("bag_3_7", 3, 7),
    ("bag_8_14", 8, 14),
    ("bag_15_34", 15, 34),
    ("bag_35_86", 35, 86),
]

FROZEN_V11_TAU = (0.0098, 0.0176, 0.0341, 0.0861)  # ge35, 15..34, 8..14, 3..7


def _isotonic_decreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators Algorithm (PAVA) for weighted non-increasing regression."""
    # Blocks: [sum_wy, sum_w, start_idx, end_idx]
    blocks: list[list[float]] = []
    for i in range(y.size):
        if w[i] <= 0.0:
            continue
        blocks.append([float(w[i] * y[i]), float(w[i]), i, i])
        while len(blocks) >= 2:
            m_prev = blocks[-2][0] / blocks[-2][1]
            m_curr = blocks[-1][0] / blocks[-1][1]
            if m_curr > m_prev:
                b_last = blocks.pop()
                blocks[-1][0] += b_last[0]
                blocks[-1][1] += b_last[1]
                blocks[-1][3] = b_last[3]
            else:
                break
    out = np.zeros_like(y, dtype=np.float64)
    for swy, sw, lo, hi in blocks:
        out[int(lo) : int(hi) + 1] = swy / sw
    # Fill any zero-weight interior gaps by nearest neighbor
    valid = w > 0
    if not np.all(valid) and np.any(valid):
        v_idx = np.flatnonzero(valid)
        for i in np.flatnonzero(~valid):
            nearest = v_idx[int(np.argmin(np.abs(v_idx - i)))]
            out[i] = out[nearest]
    return out


def _fit_floored_powerlaw(b: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Fit v(b) = v_inf + c * b^(-2*alpha) by least squares on signed Z_i (no clipping!)."""
    b_f = np.maximum(b.astype(np.float64), 1.0)
    log_b = np.log(b_f)
    mean_z = max(float(np.mean(z)), 1e-8)

    def _loss(params: np.ndarray) -> float:
        v_inf = math.exp(float(np.clip(params[0], -20.0, 2.0)))
        c = math.exp(float(np.clip(params[1], -20.0, 6.0)))
        alpha = float(np.clip(params[2], 0.0, 4.0))
        pred = v_inf + c * np.exp(-2.0 * alpha * log_b)
        diff = z - pred
        return float(np.mean(diff * diff))

    best_p = np.array([math.log(mean_z * 0.5), math.log(mean_z), 1.0], dtype=np.float64)
    best_l = _loss(best_p)
    for a0 in (0.5, 1.0, 1.5, 2.0):
        x0 = np.array([math.log(max(mean_z * 0.25, 1e-7)), math.log(max(mean_z * 4.0, 1e-6)), a0])
        res = minimize(_loss, x0, method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-12})
        if res.fun < best_l:
            best_l = float(res.fun)
            best_p = res.x.copy()
    v_inf = math.exp(float(np.clip(best_p[0], -20.0, 2.0)))
    c = math.exp(float(np.clip(best_p[1], -20.0, 6.0)))
    alpha = float(np.clip(best_p[2], 0.0, 4.0))
    return v_inf, c, alpha


def _fit_penalized_log_spline(
    b: np.ndarray,
    z: np.ndarray,
    b_min: int,
    b_max: int,
    lam: float,
) -> np.ndarray:
    """Fit smooth positive variance lookup table v[b_min..b_max] = exp(f[b]) minimizing
    scale-normalized squared error plus 2nd-difference curvature penalty:
        mean_i ((Z_i - exp(f[b_i])) / scale)^2 + lam * sum (f[b+1] - 2 f[b] + f[b-1])^2
    on signed Z_i (no clipping of negative Z_i!). Normalizing by `scale = mean(Z)` makes
    `lam` dimensionless across all bag regimes (fixes scale collapse where raw MSE ~ 1e-8)."""
    K = b_max - b_min + 1
    idx = np.clip(b.astype(np.int32) - b_min, 0, K - 1)
    cnt = np.bincount(idx, minlength=K).astype(np.float64)
    sum_z = np.bincount(idx, weights=z, minlength=K).astype(np.float64)
    n_tot = float(max(1, z.size))
    mean_pos = max(float(np.mean(z)), 1e-6)
    inv_s2 = 1.0 / (mean_pos * mean_pos)
    f0 = np.full((K,), math.log(mean_pos), dtype=np.float64)

    def _obj_and_grad(f: np.ndarray) -> tuple[float, np.ndarray]:
        fc = np.clip(f, -18.0, 1.0)
        v = np.exp(fc)
        data_loss = float(np.sum(cnt * v * v - 2.0 * sum_z * v)) * inv_s2 / n_tot
        grad = (2.0 * (cnt * v - sum_z) * v) * inv_s2 / n_tot
        if K >= 3 and lam > 0.0:
            d2 = f[2:] - 2.0 * f[1:-1] + f[:-2]
            pen = float(lam * np.sum(d2 * d2))
            g_pen = np.zeros_like(f)
            g_pen[:-2] += 2.0 * lam * d2
            g_pen[1:-1] -= 4.0 * lam * d2
            g_pen[2:] += 2.0 * lam * d2
            return data_loss + pen, grad + g_pen
        return data_loss, grad

    res = minimize(_obj_and_grad, f0, jac=True, method="L-BFGS-B", options={"maxiter": 400, "ftol": 1e-14})
    return np.exp(np.clip(res.x, -18.0, 1.0))


def _fit_model_lookup(
    name: str,
    b_tr: np.ndarray,
    z_tr: np.ndarray,
    g_tr: np.ndarray,
) -> np.ndarray:
    """Return a lookup table `v_tab[0..86]` of predicted tau^2(b) for integer bag b."""
    v_tab = np.zeros((87,), dtype=np.float64)

    if name == "M2_frozen":
        t_ge35, t_15_34, t_8_14, t_3_7 = FROZEN_V11_TAU
        v_tab[0:8] = t_3_7 ** 2
        v_tab[8:15] = t_8_14 ** 2
        v_tab[15:35] = t_15_34 ** 2
        v_tab[35:87] = t_ge35 ** 2
        return v_tab

    if name == "M0_scalar":
        v_tab[:] = max(float(np.mean(z_tr)), 1e-8)
        return v_tab

    if name == "M1_3regimes":
        for lo, hi in ((3, 7), (8, 14), (15, 86)):
            m = (b_tr >= lo) & (b_tr <= hi)
            v_tab[lo : hi + 1] = max(float(np.mean(z_tr[m])), 1e-8) if np.any(m) else 1e-6
        v_tab[0:3] = v_tab[3]
        return v_tab

    if name == "M2_4buckets":
        for _, lo, hi in STRATA:
            m = (b_tr >= lo) & (b_tr <= hi)
            v_tab[lo : hi + 1] = max(float(np.mean(z_tr[m])), 1e-8) if np.any(m) else 1e-6
        v_tab[0:3] = v_tab[3]
        return v_tab

    if name == "M3_global_pl":
        v_inf, c, alpha = _fit_floored_powerlaw(b_tr, z_tr)
        bs = np.arange(87, dtype=np.float64)
        bs[0] = 1.0
        v_tab[:] = np.maximum(v_inf + c * (bs ** (-2.0 * alpha)), 1e-8)
        return v_tab

    if name in ("M3_regime_pl", "M3_3reg_pl"):
        segs = ((3, 7), (8, 14), (15, 86)) if name == "M3_3reg_pl" else ((3, 14), (15, 86))
        for lo, hi in segs:
            m = (b_tr >= lo) & (b_tr <= hi)
            v_inf, c, alpha = _fit_floored_powerlaw(b_tr[m], z_tr[m])
            bs = np.arange(lo, hi + 1, dtype=np.float64)
            v_tab[lo : hi + 1] = np.maximum(v_inf + c * (bs ** (-2.0 * alpha)), 1e-8)
        v_tab[0:3] = v_tab[3]
        return v_tab

    if name in ("M4_global_spline", "M4_regime_spline", "M4_3reg_spline"):
        # Inner 4-fold game-grouped CV to select dimensionless smoothing lambda without eyeballing!
        ug = np.unique(g_tr)
        inner_folds = np.array([int(i % 4) for i in range(ug.size)])
        g_to_f = {int(g): int(f) for g, f in zip(ug, inner_folds)}
        f_arr = np.array([g_to_f[int(g)] for g in g_tr], dtype=np.int32)
        lam_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]

        def _fit_seg(lo: int, hi: int) -> np.ndarray:
            m_seg = (b_tr >= lo) & (b_tr <= hi)
            b_s, z_s, f_s = b_tr[m_seg], z_tr[m_seg], f_arr[m_seg]
            best_lam = lam_grid[0]
            best_mse = float("inf")
            for lam in lam_grid:
                sq_errs = []
                for kf in range(4):
                    tr_m = f_s != kf
                    va_m = f_s == kf
                    if not np.any(tr_m) or not np.any(va_m):
                        continue
                    v_k = _fit_penalized_log_spline(b_s[tr_m], z_s[tr_m], lo, hi, lam)
                    preds = v_k[b_s[va_m] - lo]
                    sq_errs.append((z_s[va_m] - preds) ** 2)
                mse = float(np.mean(np.concatenate(sq_errs)))
                if mse < best_mse:
                    best_mse = mse
                    best_lam = lam
            return _fit_penalized_log_spline(b_s, z_s, lo, hi, best_lam)

        if name == "M4_global_spline":
            v_tab[3:87] = _fit_seg(3, 86)
        elif name == "M4_regime_spline":
            v_tab[3:15] = _fit_seg(3, 14)
            v_tab[15:87] = _fit_seg(15, 86)
        else:
            v_tab[3:8] = _fit_seg(3, 7)
            v_tab[8:15] = _fit_seg(8, 14)
            v_tab[15:87] = _fit_seg(15, 86)
        v_tab[0:3] = v_tab[3]
        return v_tab

    if name in ("M5_regime_iso", "M5_3reg_iso"):
        segs = ((3, 7), (8, 14), (15, 86)) if name == "M5_3reg_iso" else ((3, 14), (15, 86))
        for lo, hi in segs:
            K = hi - lo + 1
            m = (b_tr >= lo) & (b_tr <= hi)
            idx = b_tr[m] - lo
            cnt = np.bincount(idx, minlength=K).astype(np.float64)
            sum_z = np.bincount(idx, weights=z_tr[m], minlength=K).astype(np.float64)
            y_bar = np.divide(sum_z, np.maximum(cnt, 1.0))
            iso = _isotonic_decreasing(y_bar, cnt)
            v_tab[lo : hi + 1] = np.maximum(iso, 1e-8)
        v_tab[0:3] = v_tab[3]
        return v_tab

    if name in ("M6_per_bag_eb", "M6_3reg_eb"):
        segs = ((3, 7), (8, 14), (15, 86)) if name == "M6_3reg_eb" else ((3, 14), (15, 86))
        # Empirical Bayes shrinkage of per-bag mean Z_b toward structural regime mean
        for lo, hi in segs:
            m = (b_tr >= lo) & (b_tr <= hi)
            b_s, z_s = b_tr[m], z_tr[m]
            reg_mean = max(float(np.mean(z_s)), 1e-8)
            K = hi - lo + 1
            bag_means = np.full((K,), reg_mean, dtype=np.float64)
            bag_se2 = np.full((K,), 1e9, dtype=np.float64)
            bag_n = np.zeros((K,), dtype=np.float64)
            for k in range(K):
                mk = b_s == (lo + k)
                nk = int(mk.sum())
                bag_n[k] = nk
                if nk >= 2:
                    bag_means[k] = float(z_s[mk].mean())
                    bag_se2[k] = float(z_s[mk].var(ddof=1)) / float(nk)
                elif nk == 1:
                    bag_means[k] = float(z_s[mk][0])
            # Moment-estimated between-bag variance: Var(bag_means) - mean(bag_se2)
            val_k = bag_n >= 4
            if int(val_k.sum()) >= 3:
                obs_var = float(np.var(bag_means[val_k], ddof=1))
                noise_var = float(np.mean(bag_se2[val_k]))
                between_var = max(obs_var - noise_var, 0.0)
            else:
                between_var = 0.0
            for k in range(K):
                if between_var <= 0.0 or bag_n[k] < 2:
                    v_tab[lo + k] = reg_mean
                else:
                    w_eb = between_var / (between_var + bag_se2[k])
                    v_tab[lo + k] = max(w_eb * bag_means[k] + (1.0 - w_eb) * reg_mean, 1e-8)
        v_tab[0:3] = v_tab[3]
        return v_tab

    raise ValueError(f"Unknown model {name!r}")


def _game_cluster_ci(
    vals: np.ndarray,
    games: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261221,
) -> tuple[float, float, float]:
    """Return `(mean, ci95_lo, ci95_hi)` via game-clustered bootstrap (preserves row weights)."""
    ug, inv = np.unique(games, return_inverse=True)
    n_g = ug.size
    g_sum = np.bincount(inv, weights=vals, minlength=n_g)
    g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
    point = float(vals.mean())
    if n_g < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    b_means = g_sum[idx].sum(axis=1) / g_cnt[idx].sum(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return point, float(lo), float(hi)


def _eval_pred_loss(
    v_pred: np.ndarray,
    x_a: np.ndarray,
    x_b: np.ndarray,
    var_a: np.ndarray,
    var_b: np.ndarray,
    r_half: np.ndarray,
    *,
    use_se_floor: bool = True,
    use_inv_r_floor: bool = True,
) -> tuple[np.ndarray, float]:
    """Symmetrized predictive shrinkage loss: 0.5 * [(w_A X_A - X_B)^2 + (w_B X_B - X_A)^2].
    Also returns fraction of rows where a variance floor bound."""
    s2_raw_a = var_a / r_half
    s2_raw_b = var_b / r_half
    s2_a = s2_raw_a.copy()
    s2_b = s2_raw_b.copy()
    if use_inv_r_floor:
        s2_a = np.maximum(s2_a, 0.01 / r_half)
        s2_b = np.maximum(s2_b, 0.01 / r_half)
    if use_se_floor:
        s2_a = np.maximum(s2_a, 0.005 ** 2)
        s2_b = np.maximum(s2_b, 0.005 ** 2)
    bound_frac = float(0.5 * ((s2_a > s2_raw_a).mean() + (s2_b > s2_raw_b).mean()))
    w_a = v_pred / np.maximum(v_pred + s2_a, 1e-12)
    w_b = v_pred / np.maximum(v_pred + s2_b, 1e-12)
    loss = 0.5 * ((w_a * x_a - x_b) ** 2 + (w_b * x_b - x_a) ** 2)
    return loss, bound_frac


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="runs/r10-continuous-tau/calibration_corpus.npz")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--out", default="runs/r10-continuous-tau/cv_report.json")
    args = p.parse_args()

    data = np.load(args.corpus)
    game_id = data["game_id"]
    bag = data["bag"]
    root_wp = data["root_wp"]
    stage = data["stage"]
    belief_on = data["belief_on"]
    mu0 = data["mu0"]
    d_bar_a = data["d_bar_a"]
    d_bar_b = data["d_bar_b"]
    var_a = data["var_a"]
    var_b = data["var_b"]
    r_half = data["r_half"].astype(np.float64)

    x_a = d_bar_a - mu0
    x_b = d_bar_b - mu0
    z_all = x_a * x_b  # Unbiased signed split-half product (NEVER clipped!)

    # 1. Primary Stage-2 Belief-ON corpus (production Z4a setting)
    m_main = (stage == 2) & (belief_on == 1) & (bag >= 3) & (bag <= 86)
    g_m = game_id[m_main]
    b_m = bag[m_main]
    p0_m = root_wp[m_main]
    xa_m, xb_m = x_a[m_main], x_b[m_main]
    va_m, vb_m = var_a[m_main], var_b[m_main]
    rh_m = r_half[m_main]
    z_m = z_all[m_main]

    # Deterministic game-grouped K-fold partition
    ug = np.unique(g_m)
    rng_f = np.random.default_rng(20261221)
    perm_g = rng_f.permutation(ug)
    g_to_fold = {int(g): int(i % args.folds) for i, g in enumerate(perm_g)}
    fold_m = np.array([g_to_fold[int(g)] for g in g_m], dtype=np.int32)

    print(f"=== Rung 10 Pillar 2: Continuous tau(b) Game-Grouped {args.folds}-Fold CV ===", flush=True)
    print(f"Primary Stage-2 Belief-ON rows: {b_m.size:,} across {ug.size} independent games", flush=True)

    # Fine-binned empirical tau(b) table (with game-clustered CIs!)
    fine_bins = [
        ("3..4", 3, 4), ("5..7", 5, 7), ("8..10", 8, 10), ("11..14", 11, 14),
        ("15..21", 15, 21), ("22..34", 22, 34), ("35..50", 35, 50), ("51..68", 51, 68), ("69..86", 69, 86),
    ]
    print("\n--- Fine-Binned Empirical tau(b) (Stage 2, Belief ON, Game-Clustered 95% CI) ---", flush=True)
    fine_out: dict[str, Any] = {}
    for fname, lo, hi in fine_bins:
        mf = (b_m >= lo) & (b_m <= hi)
        if np.any(mf):
            pt, ci_lo, ci_hi = _game_cluster_ci(z_m[mf], g_m[mf])
            t_pt = math.sqrt(max(pt, 0.0))
            t_lo = math.sqrt(max(ci_lo, 0.0))
            t_hi = math.sqrt(max(ci_hi, 0.0))
            n_g = int(np.unique(g_m[mf]).size)
            fine_out[fname] = {"n_rows": int(mf.sum()), "n_games": n_g, "tau2": pt, "tau": t_pt, "tau_ci95": [t_lo, t_hi]}
            print(f"  bag {fname:6s} (n={int(mf.sum()):4d}, games={n_g:3d}): tau = {t_pt:.4f} [{t_lo:.4f}, {t_hi:.4f}]", flush=True)

    # 2. Paired Belief ON vs OFF diagnostic on identical (game, bag, cand) rows
    print("\n--- Paired Belief ON vs. OFF delta-tau^2(b) (Stage 2, identical positions & CRN seeds) ---", flush=True)
    m_off = (stage == 2) & (belief_on == 0) & (bag >= 3) & (bag <= 86)
    # Match by (game_id, bag, cand_rank)
    key_off = {(int(game_id[i]), int(bag[i]), int(data["cand_rank"][i])): i for i in np.flatnonzero(m_off)}
    bel_diff_by_s: dict[str, Any] = {}
    for sname, lo, hi in STRATA:
        diffs = []
        g_ds = []
        z_on_l, z_off_l = [], []
        for i in np.flatnonzero(m_main & (bag >= lo) & (bag <= hi)):
            k = (int(game_id[i]), int(bag[i]), int(data["cand_rank"][i]))
            if k in key_off:
                j = key_off[k]
                diffs.append(float(z_all[i] - z_all[j]))
                g_ds.append(int(game_id[i]))
                z_on_l.append(float(z_all[i]))
                z_off_l.append(float(z_all[j]))
        if diffs:
            da_arr = np.asarray(diffs, dtype=np.float64)
            ga_arr = np.asarray(g_ds, dtype=np.int64)
            pt, lo_c, hi_c = _game_cluster_ci(da_arr, ga_arr)
            t_on = math.sqrt(max(float(np.mean(z_on_l)), 0.0))
            t_off = math.sqrt(max(float(np.mean(z_off_l)), 0.0))
            bel_diff_by_s[sname] = {
                "n_paired": len(diffs),
                "tau_on": t_on,
                "tau_off": t_off,
                "delta_tau2": pt,
                "delta_tau2_ci95": [lo_c, hi_c],
            }
            print(f"  {sname:10s} (n={len(diffs):4d}): tau_ON={t_on:.4f} vs tau_OFF={t_off:.4f} | d_tau2={pt:+.3e} [{lo_c:+.3e}, {hi_c:+.3e}]", flush=True)

    # 3. Stage 2 vs Stage 3 diagnostic on bag >= 15 (Belief ON)
    print("\n--- Paired Stage 3 (as_sym_de_ply2) vs Stage 2 (as_ply2_k1) on bag >= 15 (Belief ON) ---", flush=True)
    m_s3 = (stage == 3) & (belief_on == 1) & (bag >= 15) & (bag <= 86)
    key_s2 = {(int(game_id[i]), int(bag[i]), int(data["cand_rank"][i])): i for i in np.flatnonzero(m_main)}
    s3_diag: dict[str, Any] = {}
    for sname, lo, hi in (("bag_15_34", 15, 34), ("bag_35_86", 35, 86)):
        diffs, g_ds, z3_l, z2_l = [], [], [], []
        for i in np.flatnonzero(m_s3 & (bag >= lo) & (bag <= hi)):
            k = (int(game_id[i]), int(bag[i]), int(data["cand_rank"][i]))
            if k in key_s2:
                j = key_s2[k]
                diffs.append(float(z_all[i] - z_all[j]))
                g_ds.append(int(game_id[i]))
                z3_l.append(float(z_all[i]))
                z2_l.append(float(z_all[j]))
        if diffs:
            pt, lo_c, hi_c = _game_cluster_ci(np.asarray(diffs), np.asarray(g_ds))
            t3 = math.sqrt(max(float(np.mean(z3_l)), 0.0))
            t2 = math.sqrt(max(float(np.mean(z2_l)), 0.0))
            s3_diag[sname] = {"n": len(diffs), "tau_s3": t3, "tau_s2": t2, "d_tau2": pt, "d_tau2_ci95": [lo_c, hi_c]}
            print(f"  {sname:10s} (n={len(diffs):4d}): tau_S3={t3:.4f} vs tau_S2={t2:.4f} | d_tau2={pt:+.3e} [{lo_c:+.3e}, {hi_c:+.3e}]", flush=True)

    # 4. Run 5-fold game-grouped CV across all models
    base_models = [
        "M0_scalar",
        "M1_3regimes",
        "M2_4buckets",
        "M2_frozen",
        "M3_global_pl",
        "M3_regime_pl",
        "M3_3reg_pl",
        "M4_global_spline",
        "M4_regime_spline",
        "M4_3reg_spline",
        "M5_regime_iso",
        "M5_3reg_iso",
        "M6_per_bag_eb",
        "M6_3reg_eb",
    ]
    # Also test Fable's zero-parameter WP heteroskedasticity scaling: tau(b, p0) = tau_norm(b) * [4*p0*(1-p0)]
    # Fitted directly on scaled Z_i / (4*p0*(1-p0))^2? No! To fit E[Z_i | b, p0] = v_0(b) * g(p0)^2 by unweighted LS:
    # v_0(b) = sum(Z_i * g_i^2) / sum(g_i^4)! Zero free params!
    oof_v: dict[str, np.ndarray] = {}
    full_tables: dict[str, list[float]] = {}
    for mname in base_models:
        oof = np.zeros_like(z_m)
        for kf in range(args.folds):
            tr = fold_m != kf
            va = fold_m == kf
            v_tab = _fit_model_lookup(mname, b_m[tr], z_m[tr], g_m[tr])
            oof[va] = v_tab[b_m[va]]
        oof_v[mname] = oof
        full_tables[mname] = _fit_model_lookup(mname, b_m, z_m, g_m).tolist()

    # Fable's M7 WP-heteroskedasticity variants (zero free constants!):
    #   (a) logit delta-method: tau ~ 4*p0*(1-p0)  => tau^2 ~ [4*p0*(1-p0)]^2
    #   (b) Bernoulli std:      tau ~ sqrt(4*p0*(1-p0)) => tau^2 ~ 4*p0*(1-p0)
    g_bern2 = 4.0 * p0_m * (1.0 - p0_m)          # Bernoulli variance factor (in (0.0396, 1.0])
    g_logit2 = g_bern2 * g_bern2                  # Logit delta-method variance factor

    def _fit_m7_table(base_tag: str, b_tr: np.ndarray, z_tr: np.ndarray, g_tr: np.ndarray, g2_tr: np.ndarray) -> np.ndarray:
        if base_tag == "M1_3regimes":
            vt = np.zeros((87,), dtype=np.float64)
            for lo, hi in ((3, 7), (8, 14), (15, 86)):
                ms = (b_tr >= lo) & (b_tr <= hi)
                if np.any(ms):
                    vt[lo : hi + 1] = max(float(np.sum(z_tr[ms] * g2_tr[ms]) / max(np.sum(g2_tr[ms] ** 2), 1e-12)), 1e-8)
            return vt
        if base_tag == "M2_4buckets":
            vt = np.zeros((87,), dtype=np.float64)
            for _, lo, hi in STRATA:
                ms = (b_tr >= lo) & (b_tr <= hi)
                if np.any(ms):
                    vt[lo : hi + 1] = max(float(np.sum(z_tr[ms] * g2_tr[ms]) / max(np.sum(g2_tr[ms] ** 2), 1e-12)), 1e-8)
            return vt
        if base_tag == "M5_3reg_iso":
            # Exact closed-form weighted PAV minimizing sum_i (Z_i - v(b_i) * g2_i)^2:
            # weights W_b = sum_{b_i=b} g2_i^2, target y_b = sum(Z_i * g2_i) / W_b! Zero free params!
            vt = np.zeros((87,), dtype=np.float64)
            for lo, hi in ((3, 7), (8, 14), (15, 86)):
                K = hi - lo + 1
                ms = (b_tr >= lo) & (b_tr <= hi)
                idx = b_tr[ms] - lo
                w_b = np.bincount(idx, weights=g2_tr[ms] ** 2, minlength=K).astype(np.float64)
                num_b = np.bincount(idx, weights=z_tr[ms] * g2_tr[ms], minlength=K).astype(np.float64)
                y_bar = np.divide(num_b, np.maximum(w_b, 1e-12))
                iso = _isotonic_decreasing(y_bar, w_b)
                vt[lo : hi + 1] = np.maximum(iso, 1e-8)
            vt[0:3] = vt[3]
            return vt
        vt = _fit_model_lookup(base_tag, b_tr, z_tr, g_tr)
        for lo, hi in ((3, 7), (8, 14), (15, 86)):
            ms = (b_tr >= lo) & (b_tr <= hi)
            if np.any(ms):
                pred_raw = vt[b_tr[ms]] * g2_tr[ms]
                c_scale = max(float(np.sum(z_tr[ms] * pred_raw) / max(np.sum(pred_raw * pred_raw), 1e-12)), 1e-4)
                vt[lo : hi + 1] *= c_scale
        return vt

    full_m7_tables: dict[str, dict[str, Any]] = {}
    for link_tag, g2_vec in (("p0x", g_logit2), ("sqrtp0x", g_bern2)):
        for base_tag in ("M2_4buckets", "M4_3reg_spline", "M5_3reg_iso"):
            m7_name = f"M7_{link_tag}_{base_tag}"
            oof = np.zeros_like(z_m)
            for kf in range(args.folds):
                tr = fold_m != kf
                va = fold_m == kf
                vt = _fit_m7_table(base_tag, b_m[tr], z_m[tr], g_m[tr], g2_vec[tr])
                oof[va] = vt[b_m[va]] * g2_vec[va]
            oof_v[m7_name] = oof
            full_m7_tables[m7_name] = {
                "link": link_tag,
                "tau": [round(math.sqrt(max(v, 0.0)), 6) for v in _fit_m7_table(base_tag, b_m, z_m, g_m, g2_vec).tolist()],
            }

    # Nested-CV continuous exponent gamma in [0, 2] for tau^2(b, p0) = v0(b) * [4*p0*(1-p0)]^gamma
    # (addresses Opus audit: selects gamma by inner game-grouped CV rather than testing 2 fixed links)
    gamma_grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
    for base_tag in ("M2_4buckets", "M5_3reg_iso"):
        mname = f"M7_cvgamma_{base_tag}"
        oof = np.zeros_like(z_m)
        chosen_gammas = []
        for kf in range(args.folds):
            tr = fold_m != kf
            va = fold_m == kf
            ug_tr = np.unique(g_m[tr])
            g2f_in = {int(g): int(i % 4) for i, g in enumerate(ug_tr)}
            f_in = np.array([g2f_in[int(g)] for g in g_m[tr]], dtype=np.int32)
            best_g = 1.0
            best_l = float("inf")
            for gam in gamma_grid:
                g2_tr = g_bern2[tr] ** gam
                l_parts = []
                for kf_in in range(4):
                    itr = f_in != kf_in
                    iva = f_in == kf_in
                    if not np.any(itr) or not np.any(iva):
                        continue
                    vt_in = _fit_m7_table(base_tag, b_m[tr][itr], z_m[tr][itr], g_m[tr][itr], g2_tr[itr])
                    v_pred = vt_in[b_m[tr][iva]] * g2_tr[iva]
                    li, _ = _eval_pred_loss(v_pred, xa_m[tr][iva], xb_m[tr][iva], va_m[tr][iva], vb_m[tr][iva], rh_m[tr][iva])
                    l_parts.append(li)
                mean_l = float(np.mean(np.concatenate(l_parts)))
                if mean_l < best_l:
                    best_l = mean_l
                    best_g = gam
            chosen_gammas.append(best_g)
            vt = _fit_m7_table(base_tag, b_m[tr], z_m[tr], g_m[tr], g_bern2[tr] ** best_g)
            oof[va] = vt[b_m[va]] * (g_bern2[va] ** best_g)
        oof_v[mname] = oof
        print(f"  [nested-CV] {mname}: fold gammas = {chosen_gammas}", flush=True)

    # Reference baseline: M2_4buckets freshly refit
    loss_ref, bound_ref = _eval_pred_loss(oof_v["M2_4buckets"], xa_m, xb_m, va_m, vb_m, rh_m)
    loss_ref_nf, _ = _eval_pred_loss(oof_v["M2_4buckets"], xa_m, xb_m, va_m, vb_m, rh_m, use_se_floor=False, use_inv_r_floor=False)
    zmse_ref = (z_m - oof_v["M2_4buckets"]) ** 2

    print(f"\n--- 5-Fold Game-Grouped CV Predictive Shrinkage Loss vs. M2_4buckets (floor bound={bound_ref*100:.1f}%) ---", flush=True)
    print(f"  {'Model':24s} | {'All dLoss (1e-4)':24s} | {'3..7':10s} | {'8..14':10s} | {'15..34':10s} | {'35..86':10s} | {'dVarMSE (1e-6)':22s}", flush=True)
    cv_results: dict[str, Any] = {}
    for mname, v_oof in oof_v.items():
        loss_m, _ = _eval_pred_loss(v_oof, xa_m, xb_m, va_m, vb_m, rh_m)
        d_loss = loss_m - loss_ref
        pt_l, lo_l, hi_l = _game_cluster_ci(d_loss, g_m)
        d_zmse = (z_m - v_oof) ** 2 - zmse_ref
        pt_z, lo_z, hi_z = _game_cluster_ci(d_zmse, g_m)
        per_s: dict[str, Any] = {}
        s_strs = []
        for sname, lo, hi in STRATA:
            ms = (b_m >= lo) & (b_m <= hi)
            sp_pt, sp_lo, sp_hi = _game_cluster_ci(d_loss[ms], g_m[ms])
            per_s[sname] = {"d_loss": sp_pt, "ci95": [sp_lo, sp_hi]}
            s_strs.append(f"{sp_pt*1e4:+8.3f}")
        cv_results[mname] = {
            "mean_pred_loss": float(loss_m.mean()),
            "d_pred_loss_vs_m2": pt_l,
            "d_pred_loss_ci95": [lo_l, hi_l],
            "d_var_mse_vs_m2": pt_z,
            "d_var_mse_ci95": [lo_z, hi_z],
            "per_stratum_d_loss": per_s,
        }
        sig_l = "*" if (hi_l < 0 or lo_l > 0) else " "
        sig_z = "*" if (hi_z < 0 or lo_z > 0) else " "
        print(
            f"  {mname:24s} | {pt_l*1e4:+7.3f} [{lo_l*1e4:+7.3f},{hi_l*1e4:+7.3f}]{sig_l} | "
            f"{' | '.join(s_strs)} | {pt_z*1e6:+6.2f} [{lo_z*1e6:+6.2f},{hi_z*1e6:+6.2f}]{sig_z}",
            flush=True,
        )

    # 5. Variance-floor ablation on M2_4buckets (for free on exact same OOF predictions!)
    print("\n--- Variance-Floor Ablation (on M2_4buckets OOF predictions) ---", flush=True)
    floor_ablation: dict[str, Any] = {}
    for flabel, use_sf, use_ir in [
        ("prod (se_floor=0.005 + 0.01/R)", True, True),
        ("no_se_floor (0.01/R only)", False, True),
        ("no_inv_r (se_floor=0.005 only)", True, False),
        ("no_floors (raw sample var/R)", False, False),
    ]:
        l_f, bf = _eval_pred_loss(oof_v["M2_4buckets"], xa_m, xb_m, va_m, vb_m, rh_m, use_se_floor=use_sf, use_inv_r_floor=use_ir)
        pt_f, lo_f, hi_f = _game_cluster_ci(l_f - loss_ref, g_m)
        per_sf = {}
        for sname, lo, hi in STRATA:
            ms = (b_m >= lo) & (b_m <= hi)
            p_s, l_s, h_s = _game_cluster_ci((l_f - loss_ref)[ms], g_m[ms])
            per_sf[sname] = {"d_loss": p_s, "ci95": [l_s, h_s]}
        floor_ablation[flabel] = {"bound_frac": bf, "d_loss": pt_f, "ci95": [lo_f, hi_f], "per_stratum": per_sf}
        print(
            f"  {flabel:34s} | bound={bf*100:5.1f}% | dLoss(1e-4)={pt_f*1e4:+7.3f} [{lo_f*1e4:+7.3f},{hi_f*1e4:+7.3f}]",
            flush=True,
        )

    # 6. Direct paired comparisons requested by Opus audit (M7-iso vs M7-M2, plus no-floor check)
    print("\n--- Direct Paired Diagnostics (Floors ON & Floors OFF) ---", flush=True)
    direct_pairs: dict[str, Any] = {}
    for a_name, b_name in [
        ("M7_sqrtp0x_M5_3reg_iso", "M7_sqrtp0x_M2_4buckets"),
        ("M7_sqrtp0x_M4_3reg_spline", "M7_sqrtp0x_M2_4buckets"),
        ("M7_sqrtp0x_M5_3reg_iso", "M2_4buckets"),
        ("M7_sqrtp0x_M2_4buckets", "M2_4buckets"),
        ("M7_cvgamma_M5_3reg_iso", "M2_4buckets"),
        ("M7_cvgamma_M2_4buckets", "M2_4buckets"),
    ]:
        la_on, _ = _eval_pred_loss(oof_v[a_name], xa_m, xb_m, va_m, vb_m, rh_m, use_se_floor=True, use_inv_r_floor=True)
        lb_on, _ = _eval_pred_loss(oof_v[b_name], xa_m, xb_m, va_m, vb_m, rh_m, use_se_floor=True, use_inv_r_floor=True)
        la_off, _ = _eval_pred_loss(oof_v[a_name], xa_m, xb_m, va_m, vb_m, rh_m, use_se_floor=False, use_inv_r_floor=False)
        lb_off, _ = _eval_pred_loss(oof_v[b_name], xa_m, xb_m, va_m, vb_m, rh_m, use_se_floor=False, use_inv_r_floor=False)
        p_on, l_on, h_on = _game_cluster_ci(la_on - lb_on, g_m)
        p_off, l_off, h_off = _game_cluster_ci(la_off - lb_off, g_m)
        s_on = "*" if (h_on < 0 or l_on > 0) else " "
        s_off = "*" if (h_off < 0 or l_off > 0) else " "
        tag = f"{a_name} vs {b_name}"
        direct_pairs[tag] = {
            "floors_on": [p_on, l_on, h_on],
            "floors_off": [p_off, l_off, h_off],
        }
        print(
            f"  {tag:48s} | ON={p_on*1e4:+6.3f} [{l_on*1e4:+6.3f},{h_on*1e4:+6.3f}]{s_on} | "
            f"OFF={p_off*1e4:+6.3f} [{l_off*1e4:+6.3f},{h_off*1e4:+6.3f}]{s_off}",
            flush=True,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "n_rows_main": int(b_m.size),
        "n_games_main": int(ug.size),
        "fine_bins": fine_out,
        "belief_on_vs_off": bel_diff_by_s,
        "stage3_vs_stage2": s3_diag,
        "cv_results": cv_results,
        "floor_ablation": floor_ablation,
        "direct_pairs": direct_pairs,
        "full_fit_tables_tau": {k: [round(math.sqrt(max(v, 0.0)), 6) for v in tab] for k, tab in full_tables.items()},
        "full_fit_m7_tables_tau": full_m7_tables,
    }
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[R10.2] Wrote full CV report to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
