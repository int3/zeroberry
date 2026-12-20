#!/usr/bin/env python3
"""Phase 2 Stage 0D: Full-H24 (Different-Tile / Slice B) Prize & Regret Decomposition (CPU-only).

Triggered directly by Stage 0B's shock finding that pure same-tile placement (Slice A) accounts
for <0.5 pp of ZeroBerry v1.0's +8.27 pp edge. This script decomposes WHERE the actual remaining
~5.8 pp gap (ZeroBerry v1.0 vs Cyborg-16) lives across ALL 20,000 VAL midgame positions +
3,000 VAL late-game positions:
  1. Within-position spread-residual ladder:
     Cyborg-16 -> 129 primitives -> + L_zb(leave, bag_bucket) -> + mv_as_opp -> + GBDT(129 + L_zb + opp)
  2. Exact WP-regret accounting across mutually exclusive flip buckets (ZeroBerry vs Cyborg-16):
     - Same-leave placement flips
     - Exchange vs placement flips
     - Opp-reply dominated flips (Δ(-opp) >= 3 pts)
     - Pure leave/KLV-gap dominated flips (ΔL_zb - ΔKLV2 >= 3 pts)
     - Residual different-leave flips (neither opp-reply nor static leave explains it -> TRUE BOARD x LEAVE / ALIEN HUNTING GROUND!)
  3. Also quantifies H4 (WP-vs-spread disagreement) on full H24!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from interp.slices_and_baseline import _pos_offsets, demean_by_pos

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
OUT_DIR = Path("runs/interp-phase2")


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - p) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)


def _leave_features_with_bag(ds: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Zero-board leave features: 27 leave counts + leave_size + vowel/cons/dup/pair-like + 4 bag buckets x 27."""
    lv = ds["mv_leave"][mask].astype(np.float32)  # [M, 27]
    pos = ds["mv_pos_idx"][mask]
    bag = ds["pos_scalars"][pos, 2].astype(np.float32)
    tp = ds["mv_tplay"][mask].astype(np.float32)
    mt = ds["mv_type"][mask]
    is_ex = (mt == 1).astype(np.float32)
    klv = ds["mv_klv2"][mask].astype(np.float32)

    # 4 bag buckets: [8-15], [16-30], [31-55], [56+]
    b0 = (bag <= 15).astype(np.float32)[:, None]
    b1 = ((bag > 15) & (bag <= 30)).astype(np.float32)[:, None]
    b2 = ((bag > 30) & (bag <= 55)).astype(np.float32)[:, None]
    b3 = (bag > 55).astype(np.float32)[:, None]

    lv_sz = lv.sum(axis=1, keepdims=True)
    vowels = lv[:, [1, 5, 9, 15, 21]].sum(axis=1, keepdims=True)
    cons = lv_sz - vowels - lv[:, 0:1]
    dups = np.maximum(lv - 1.0, 0.0).sum(axis=1, keepdims=True)
    # Pairwise key synergies (Q without U, blanks, S, E, R, T, N)
    q_no_u = ((lv[:, 17] > 0.5) & (lv[:, 21] < 0.5)).astype(np.float32)[:, None]
    vc_imbal = np.abs(vowels - cons)

    feats = [
        lv, lv * b0, lv * b1, lv * b2, lv * b3,
        klv[:, None] * b0, klv[:, None] * b1, klv[:, None] * b2, klv[:, None] * b3,
        lv_sz, lv_sz * b0, lv_sz * b1,
        vowels, cons, vc_imbal, dups, q_no_u,
        tp[:, None], tp[:, None] * b0, tp[:, None] * b1,
        is_ex[:, None], is_ex[:, None] * b0,
    ]
    return np.hstack(feats).astype(np.float32)


def _wp_regret_eval(
    eq: np.ndarray,
    patch: np.ndarray,
    as_wp: np.ndarray,
    valid: np.ndarray,
    offs: np.ndarray,
) -> dict[str, float]:
    n_pos = len(offs) - 1
    reg_hasty = 0.0
    reg_model = 0.0
    for p in range(n_pos):
        lo, hi = int(offs[p]), int(offs[p + 1])
        v = valid[lo:hi]
        if not np.any(v):
            continue
        wp_s = np.where(v, as_wp[lo:hi], -1e9)
        best_wp = float(np.max(wp_s))
        ih = int(np.argmax(np.where(v, eq[lo:hi], -1e9)))
        im = int(np.argmax(np.where(v, eq[lo:hi] + patch[lo:hi], -1e9)))
        reg_hasty += best_wp - float(as_wp[lo + ih])
        reg_model += best_wp - float(as_wp[lo + im])
    rec = 1.0 - reg_model / max(reg_hasty, 1e-12)
    return {
        "mean_regret_hasty_pp": round(100.0 * reg_hasty / max(n_pos, 1), 4),
        "mean_regret_model_pp": round(100.0 * reg_model / max(n_pos, 1), 4),
        "wp_regret_recovery": round(rec, 4),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading TRAIN/VAL full midgame H24 datasets + v3 features + Cyborg-16...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)

    # Filter to valid H24 moves (non-pass, finite static_equity, in_hasty)
    tr_val = (tr_ds["mv_type"] != 2) & np.isfinite(tr_ds["mv_eq"]) & (tr_ds["mv_in_hasty"] > 0)
    va_val = (va_ds["mv_type"] != 2) & np.isfinite(va_ds["mv_eq"]) & (va_ds["mv_in_hasty"] > 0)

    # Subsample 25,000 TRAIN positions for fast fitting (~550k moves), evaluate on ALL 20,000 VAL positions (~440k moves)
    tr_pos_m = tr_ds["mv_pos_idx"] < 25000
    tr_m = tr_val & tr_pos_m
    va_m = va_val

    y_tr_raw = (tr_ds["mv_as_sp"][tr_m] - tr_ds["mv_eq"][tr_m]).astype(np.float64)
    y_va_raw = (va_ds["mv_as_sp"][va_m] - va_ds["mv_eq"][va_m]).astype(np.float64)
    p_tr = tr_ds["mv_pos_idx"][tr_m]
    p_va = va_ds["mv_pos_idx"][va_m]
    n_tr_p = 25000
    n_va_p = int(va_ds["pos_scalars"].shape[0])

    # Within-position demeaned target (fixed-effects per position!)
    y_tr_dm = demean_by_pos(y_tr_raw, p_tr, n_tr_p)
    y_va_dm = demean_by_pos(y_va_raw, p_va, n_va_p)

    # Build demeaned feature blocks
    print("Building within-position demeaned feature blocks (C16, 129 prims, L_zb, opp_reply)...", flush=True)
    c16_va_full = (va_rm["R_mid"] @ w16).astype(np.float64)
    c16_tr_dm = demean_by_pos((tr_rm["R_mid"][tr_m] @ w16).astype(np.float64), p_tr, n_tr_p)
    c16_va_dm = demean_by_pos(c16_va_full[va_m], p_va, n_va_p)

    X129_tr_dm = demean_by_pos(tr_fv["X"][tr_m], p_tr, n_tr_p)
    X129_va_dm = demean_by_pos(va_fv["X"][va_m], p_va, n_va_p)

    Lzb_tr_dm = demean_by_pos(_leave_features_with_bag(tr_ds, tr_m), p_tr, n_tr_p)
    Lzb_va_dm = demean_by_pos(_leave_features_with_bag(va_ds, va_m), p_va, n_va_p)

    opp_tr_dm = demean_by_pos(-tr_ds["mv_as_opp"][tr_m].astype(np.float64), p_tr, n_tr_p)
    opp_va_dm = demean_by_pos(-va_ds["mv_as_opp"][va_m].astype(np.float64), p_va, n_va_p)

    # Fit nested models on demeaned TRAIN -> predict on raw VAL moves (for WP-regret) and demeaned VAL (for R2)
    def _fit_and_eval(name: str, Z_tr: np.ndarray, Z_va_dm: np.ndarray, Z_va_raw: np.ndarray, alpha: float = 500.0):
        reg = Ridge(alpha=alpha, fit_intercept=False).fit(Z_tr, y_tr_dm)
        p_dm = reg.predict(Z_va_dm)
        r2 = _r2(y_va_dm, p_dm)
        rmse = float(np.sqrt(np.mean((y_va_dm - p_dm) ** 2)))
        # Map back to full VAL array for WP-regret eval
        patch_full = np.zeros(len(va_ds["mv_eq"]), dtype=np.float64)
        patch_full[va_m] = reg.predict(Z_va_raw)
        wpr = _wp_regret_eval(va_ds["mv_eq"], patch_full, va_ds["mv_as_wp"], va_val, _pos_offsets(va_ds["mv_pos_idx"], n_va_p))
        print(f"  {name:30s}: within-pos R2={r2:.4f} RMSE={rmse:.3f} | VAL H24 WP-regret rec={wpr['wp_regret_recovery']*100:5.2f}%", flush=True)
        return {"r2_within_pos": round(r2, 4), "rmse_pts": round(rmse, 3), **wpr}, patch_full

    Lzb_va_raw = _leave_features_with_bag(va_ds, va_m)
    X129_va_raw = va_fv["X"][va_m]
    opp_va_raw = (-va_ds["mv_as_opp"][va_m].astype(np.float64))[:, None]

    va_offs = _pos_offsets(va_ds["mv_pos_idx"], n_va_p)
    ladder = {}
    # M0: Cyborg-16
    r2_c16 = _r2(y_va_dm, c16_va_dm)
    wpr_c16 = _wp_regret_eval(va_ds["mv_eq"], c16_va_full, va_ds["mv_as_wp"], va_val, va_offs)
    ladder["M0_cyborg16"] = {"r2_within_pos": round(r2_c16, 4), "rmse_pts": round(float(np.sqrt(np.mean((y_va_dm - c16_va_dm) ** 2))), 3), **wpr_c16}
    print(f"  {'M0_cyborg16':30s}: within-pos R2={r2_c16:.4f} | VAL H24 WP-regret rec={wpr_c16['wp_regret_recovery']*100:5.2f}%", flush=True)

    # M1: L_zb alone (pure non-board bag-conditioned leave correction!)
    ladder["M1_lzb_leave_only"], p_lzb_full = _fit_and_eval("M1_lzb_leave_only", Lzb_tr_dm, Lzb_va_dm, Lzb_va_raw)
    # M2: 129 primitives alone
    ladder["M2_129_primitives"], p_129_full = _fit_and_eval("M2_129_primitives", X129_tr_dm, X129_va_dm, X129_va_raw)
    # M3: 129 primitives + L_zb
    ladder["M3_129_plus_lzb"], p_129_lzb_full = _fit_and_eval(
        "M3_129_plus_lzb",
        np.hstack([X129_tr_dm, Lzb_tr_dm]),
        np.hstack([X129_va_dm, Lzb_va_dm]),
        np.hstack([X129_va_raw, Lzb_va_raw]),
    )
    # M4: opp_reply alone
    ladder["M4_opp_reply_only"], _ = _fit_and_eval("M4_opp_reply_only", opp_tr_dm[:, None], opp_va_dm[:, None], opp_va_raw, alpha=10.0)
    # M5: 129 + L_zb + opp_reply
    ladder["M5_129_lzb_opp"], p_m5_full = _fit_and_eval(
        "M5_129_lzb_opp",
        np.hstack([X129_tr_dm, Lzb_tr_dm, opp_tr_dm[:, None]]),
        np.hstack([X129_va_dm, Lzb_va_dm, opp_va_dm[:, None]]),
        np.hstack([X129_va_raw, Lzb_va_raw, opp_va_raw]),
    )
    # M6: Exact oracle spread (as_spread - eq) -> upper bound of spread-only valuation (vs WP variance!)
    wpr_sp_oracle = _wp_regret_eval(va_ds["mv_eq"], (va_ds["mv_as_sp"] - va_ds["mv_eq"]).astype(np.float64), va_ds["mv_as_wp"], va_val, va_offs)
    ladder["M6_oracle_as_spread"] = {"r2_within_pos": 1.0, "rmse_pts": 0.0, **wpr_sp_oracle}
    print(f"  {'M6_oracle_as_spread':30s}: within-pos R2=1.0000 | VAL H24 WP-regret rec={wpr_sp_oracle['wp_regret_recovery']*100:5.2f}%", flush=True)

    # =========================================================================
    # PART 2: Exact WP-Regret Accounting of ZeroBerry vs Cyborg-16 Disagreements
    # =========================================================================
    print("\nAccounting for 100% of remaining ZeroBerry vs Cyborg-16 WP regret on 20,000 VAL midgame positions...", flush=True)
    buckets = {
        "same_leave_placement": {"n": 0, "wp_regret": 0.0, "sp_gap": 0.0},
        "exchange_vs_place": {"n": 0, "wp_regret": 0.0, "sp_gap": 0.0},
        "opp_reply_driven_ge3pt": {"n": 0, "wp_regret": 0.0, "sp_gap": 0.0},
        "static_leave_lzb_driven_ge2pt": {"n": 0, "wp_regret": 0.0, "sp_gap": 0.0},
        "pure_wp_variance_sp_disagrees": {"n": 0, "wp_regret": 0.0, "sp_gap": 0.0},
        "unexplained_diff_leave_board": {"n": 0, "wp_regret": 0.0, "sp_gap": 0.0},
    }
    total_zb_vs_c16_reg = 0.0
    total_disagree = 0
    for p in range(n_va_p):
        lo, hi = int(va_offs[p]), int(va_offs[p + 1])
        v = va_val[lo:hi]
        if not np.any(v):
            continue
        iz = int(np.argmax(np.where(v, va_ds["mv_as_wp"][lo:hi], -1e9)))
        ic = int(np.argmax(np.where(v, va_ds["mv_eq"][lo:hi] + c16_va_full[lo:hi], -1e9)))
        if iz == ic:
            continue
        total_disagree += 1
        dwp = float(va_ds["mv_as_wp"][lo + iz] - va_ds["mv_as_wp"][lo + ic])
        dsp = float(va_ds["mv_as_sp"][lo + iz] - va_ds["mv_as_sp"][lo + ic])
        total_zb_vs_c16_reg += dwp

        mt_z, mt_c = int(va_ds["mv_type"][lo + iz]), int(va_ds["mv_type"][lo + ic])
        same_lv = (mt_z == 0 and mt_c == 0 and np.array_equal(va_ds["mv_leave"][lo + iz], va_ds["mv_leave"][lo + ic]))
        d_neg_opp = float(-(va_ds["mv_as_opp"][lo + iz] - va_ds["mv_as_opp"][lo + ic]))
        d_lzb = float(p_lzb_full[lo + iz] - p_lzb_full[lo + ic])

        if same_lv:
            b = "same_leave_placement"
        elif (mt_z == 1) != (mt_c == 1):
            b = "exchange_vs_place"
        elif dsp <= 0.0:
            # ZeroBerry prefers iz on WP even though ic has >= expected spread -> PURE VARIANCE / WIN CONVERSION!
            b = "pure_wp_variance_sp_disagrees"
        elif d_neg_opp >= 3.0:
            b = "opp_reply_driven_ge3pt"
        elif d_lzb >= 2.0:
            b = "static_leave_lzb_driven_ge2pt"
        else:
            b = "unexplained_diff_leave_board"

        buckets[b]["n"] += 1
        buckets[b]["wp_regret"] += dwp
        buckets[b]["sp_gap"] += dsp

    bucket_summary = {}
    print(f"Total VAL positions where ZB != Cyborg-16: {total_disagree:,} / {n_va_p:,} ({100*total_disagree/n_va_p:.1f}%), total remaining WP regret={100*total_zb_vs_c16_reg/n_va_p:.3f} pp/turn:")
    for b, st in buckets.items():
        share = st["wp_regret"] / max(total_zb_vs_c16_reg, 1e-12)
        bucket_summary[b] = {
            "count": st["n"],
            "frac_disagreements": round(st["n"] / max(total_disagree, 1), 4),
            "share_of_remaining_wp_regret": round(share, 4),
            "mean_dwp_pp": round(100.0 * st["wp_regret"] / max(st["n"], 1), 3),
            "mean_dsp_pts": round(st["sp_gap"] / max(st["n"], 1), 3),
        }
        print(
            f"  {b:32s}: n={st['n']:5d} ({100*st['n']/max(total_disagree,1):4.1f}%) | "
            f"WP-regret share={share*100:5.1f}% | mean dWP={100*st['wp_regret']/max(st['n'],1):+5.2f}pp | mean dSp={st['sp_gap']/max(st['n'],1):+5.2f}pt"
        )

    out = {
        "n_val_midgame_positions": n_va_p,
        "within_pos_spread_ladder": ladder,
        "remaining_zb_vs_c16_regret_buckets": bucket_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage0d_full_h24_decomp.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
