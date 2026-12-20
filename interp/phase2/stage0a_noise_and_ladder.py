#!/usr/bin/env python3
"""Phase 2 Stage 0A: Ensemble/TTA Noise Ceiling & Nested Residual Decomposition Ladder.

Runs strictly on TRAIN (80k midgame / 176,839 Slice A pairs) and VAL (20k midgame / 44,338 Slice A pairs;
21,711 exact-equal-score pairs). NEVER touches TEST_SEED = 42.

Measures:
  1. Ensemble & orientation (transpose TTA) consistency across v1.0 AS-a, AS-b, AS-c on:
     - Total board-geometry preference `y = ΔAS_spread - Δscore`
     - Cyborg-16 unexplained residual `r_16 = y - ΔC_16`
     - 129-primitive unexplained residual `r_129 = y - ΔM_129`
  2. Nested behavioral ladder (trained strictly on TRAIN, evaluated on VAL):
     - M0: Deployed Cyborg-16 (raw & scalar-calibrated)
     - M1a: Linear Ridge on all 129 v3 coordinate-free primitives
     - M1b: Nonlinear GBDT (depth 4 & 6) on 129 primitives + pre-move context (spread target!)
     - M2: M1a + 225-square additive coordinate table (Fable's H2: placed squares + newly exposed empty adj)
     - M3a: M1a + cached AS-a auxiliary head `q_ab = -Δmv_as_opp`
     - M3b: M3a + interactions of `q_ab` with bag, lead, openness, leave
     - M4: M1a + H2 coordinate table + M3b
  3. Fable's H4 (WP-at-fixed-spread): how much of `ΔAS_wp` remains unexplained after `ΔAS_spread`
     on Slice A and on full H24 VAL moves.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types, get_transpose_sq_perm

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
WEIGHTS_DIR = Path("artifacts/weights/v1.0/nwl23")
OUT_DIR = Path("runs/interp-phase2")
TMP_DIR = Path("artifacts/tmp/interp-phase2")


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _r2_cal(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.dot(y_pred, y_pred))
    slope = float(np.dot(y_pred, y_true)) / max(denom, 1e-12)
    return _r2(y_true, slope * y_pred)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    return float(np.dot(a0, b0) / max(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)), 1e-12))


def _adj4_flat(mask_2d: np.ndarray) -> np.ndarray:
    """[N, 15, 15] bool -> [N, 225] float32 orthogonal adjacency."""
    out = np.zeros_like(mask_2d, dtype=bool)
    out[:, 1:, :] |= mask_2d[:, :-1, :]
    out[:, :-1, :] |= mask_2d[:, 1:, :]
    out[:, :, 1:] |= mask_2d[:, :, :-1]
    out[:, :, :-1] |= mask_2d[:, :, 1:]
    return out.reshape(mask_2d.shape[0], 225).astype(np.float32)


@torch.inference_mode()
def score_unique_moves_with_as_ckpts(
    val_ds: dict[str, np.ndarray],
    unique_mv_idx: np.ndarray,
    ckpt_names: list[str],
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, dict[str, np.ndarray]]:
    """Score `unique_mv_idx` with each AS checkpoint under BOTH orig and transpose orientations."""
    p_idx = val_ds["mv_pos_idx"][unique_mv_idx]
    mt = val_ds["mv_type"][unique_mv_idx]
    row = val_ds["mv_row"][unique_mv_idx]
    col = val_ds["mv_col"][unique_mv_idx]
    dr = val_ds["mv_dir"][unique_mv_idx]
    tl = val_ds["mv_tlen"][unique_mv_idx]
    ti = val_ds["mv_tiles"][unique_mv_idx]
    tb = val_ds["mv_tblank"][unique_mv_idx]
    lv = val_ds["mv_leave"][unique_mv_idx]
    ms = val_ds["mv_score"][unique_mv_idx]
    tp = val_ds["mv_tplay"][unique_mv_idx]
    bg = val_ds["mv_bingo"][unique_mv_idx]

    pre_un = val_ds["pos_unseen"]
    pre_rk = val_ds["pos_my_rack"]
    pre_sc = val_ds["pos_scalars"][:, :6]
    un_after = pre_un[p_idx].copy()
    exm = mt == 1
    if np.any(exm):
        ret = pre_rk[p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
        un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)

    n = int(unique_mv_idx.shape[0])
    print(f"Computing MAGPIE afterstates for {n:,} unique VAL Slice A moves...", flush=True)
    with GameContext() as ctx, AfterstatePool(ctx, num_threads=16, initial_capacity=n) as pool:
        asv = pool.compute(
            val_ds["pos_board_tiles"],
            val_ds["pos_board_is_blank"],
            p_idx,
            mt,
            row,
            col,
            dr,
            tl,
            ti,
            tb,
            copy_output=True,
        )
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        tile_counts = ctx.tile_counts
        tile_scores = ctx.tile_scores

    # Precompute transposed board arrays for exact TTA orientation comparison
    perm = get_transpose_sq_perm().numpy()
    bt_o = asv.board_tiles
    bb_o = asv.board_is_blank
    cs_o = asv.cross_sets.astype(np.int32, copy=False)
    csc_o = asv.cross_scores
    anc_o = asv.anchors
    np_o = asv.newly_placed

    bt_t = np.ascontiguousarray(bt_o[:, perm])
    bb_t = np.ascontiguousarray(bb_o[:, perm])
    cs_t = np.ascontiguousarray(cs_o[:, perm, ::-1])
    csc_t = np.ascontiguousarray(csc_o[:, perm, ::-1])
    anc_t = np.ascontiguousarray(anc_o[:, perm, ::-1])
    np_t = np.ascontiguousarray(np_o[:, perm])

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    results: dict[str, dict[str, np.ndarray]] = {}
    for cname in ckpt_names:
        t0 = time.perf_counter()
        ckpt_p = WEIGHTS_DIR / f"zeroberry-as-7.2m-{cname}.pt"
        payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        cfg = AfterstateModelConfig.from_dict(payload["model_config"])
        model = ZeroBerryASNet(
            config=cfg,
            bonus_types=bonus_types,
            tile_counts=tile_counts,
            tile_scores=tile_scores,
        )
        model.load_state_dict(payload["model_state_dict"])
        model = model.to(device).eval()

        out_c: dict[str, np.ndarray] = {}
        for orient, (bt, bb, cs, csc, anc, npm) in [
            ("orig", (bt_o, bb_o, cs_o, csc_o, anc_o, np_o)),
            ("trans", (bt_t, bb_t, cs_t, csc_t, anc_t, np_t)),
        ]:
            sp = np.empty((n,), dtype=np.float32)
            wp = np.empty((n,), dtype=np.float32)
            opp = np.empty((n,), dtype=np.float32)
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    w_log, sp_norm, opp_norm = model(
                        _t(bt[s:e]),
                        _t(bb[s:e]),
                        _t(cs[s:e]),
                        _t(csc[s:e]),
                        _t(anc[s:e]),
                        _t(npm[s:e]),
                        _t(lv[s:e]),
                        _t(un_after[s:e]),
                        _t(pre_sc[p_idx[s:e]]),
                        _t(mt[s:e]),
                        _t(ms[s:e]),
                        _t(tp[s:e]),
                        _t(bg[s:e]),
                    )
                pr = torch.softmax(w_log.float(), dim=-1)
                wp[s:e] = (pr[:, 2] + 0.5 * pr[:, 1]).cpu().numpy()
                sp[s:e] = (sp_norm.float() * 100.0).cpu().numpy()
                opp[s:e] = (opp_norm.float() * 50.0).cpu().numpy() if opp_norm is not None else 0.0
            out_c[f"sp_{orient}"] = sp
            out_c[f"wp_{orient}"] = wp
            out_c[f"opp_{orient}"] = opp

        out_c["sp_tta"] = 0.5 * (out_c["sp_orig"] + out_c["sp_trans"])
        out_c["wp_tta"] = 0.5 * (out_c["wp_orig"] + out_c["wp_trans"])
        out_c["opp_tta"] = 0.5 * (out_c["opp_orig"] + out_c["opp_trans"])
        results[cname] = out_c
        print(f"  Scored AS-{cname} (orig + trans, {n:,} moves) in {time.perf_counter() - t0:.1f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    return results


def build_coord_features_for_pairs(ds: dict[str, np.ndarray], pair_i: np.ndarray, pair_j: np.ndarray) -> np.ndarray:
    """Build Fable's H2 450-dim per-square additive coordinate diff:
    [Δnewly_placed(225), Δnewly_exposed_empty_adj(225)] without needing AfterstatePool!"""
    # Compute exact placement mask directly from move (row, col, dir, tlen, tiles)
    uniq, inv = np.unique(np.concatenate([pair_i, pair_j]), return_inverse=True)
    n_p = len(pair_i)
    ui, uj = inv[:n_p], inv[n_p:]

    p_idx = ds["mv_pos_idx"][uniq]
    mt = ds["mv_type"][uniq]
    row = ds["mv_row"][uniq].astype(np.int32)
    col = ds["mv_col"][uniq].astype(np.int32)
    dr = ds["mv_dir"][uniq].astype(np.int32)
    tl = ds["mv_tlen"][uniq].astype(np.int32)
    ti = ds["mv_tiles"][uniq]

    n_u = len(uniq)
    pre_bt = ds["pos_board_tiles"][p_idx].reshape(n_u, 15, 15)
    np_mask = np.zeros((n_u, 15, 15), dtype=bool)
    # Vectorized over word length k=0..14
    place_m = mt == 0
    for k in range(15):
        active = place_m & (k < tl) & (ti[:, k] > 0)
        if not np.any(active):
            continue
        idx_a = np.nonzero(active)[0]
        rr = row[idx_a] + np.where(dr[idx_a] == 1, k, 0)
        cc = col[idx_a] + np.where(dr[idx_a] == 0, k, 0)
        np_mask[idx_a, rr, cc] = True

    post_empty = (pre_bt == 0) & (~np_mask)
    adj_new_empty = (_adj4_flat(np_mask) > 0.5) & post_empty.reshape(n_u, 225)
    np_flat = np_mask.reshape(n_u, 225).astype(np.float32)
    ae_flat = adj_new_empty.astype(np.float32)

    d_np = np_flat[ui] - np_flat[uj]
    d_ae = ae_flat[ui] - ae_flat[uj]
    return np.concatenate([d_np, d_ae], axis=1)


def main() -> int:
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading TRAIN/VAL Slice A, v3 features, and Cyborg-16 rule matrices...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_sa = dict(np.load(PILOT_TMP / "train_slice_a.npz"))
    va_sa = dict(np.load(PILOT_TMP / "val_slice_a.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)

    # Targets on TRAIN & VAL Slice A: y = ΔAS_spread - Δscore (pure non-immediate-score preference)
    tr_i, tr_j = tr_sa["pair_i"], tr_sa["pair_j"]
    va_i, va_j = va_sa["pair_i"], va_sa["pair_j"]

    y_tr = (tr_sa["delta_sp"] - tr_sa["delta_score"]).astype(np.float64)
    y_va = (va_sa["delta_sp"] - va_sa["delta_score"]).astype(np.float64)
    dscore_tr = tr_sa["delta_score"]
    dscore_va = va_sa["delta_score"]
    eq0_tr = dscore_tr == 0
    eq0_va = dscore_va == 0

    c16_tr = (tr_rm["R_mid"] @ w16)
    c16_va = (va_rm["R_mid"] @ w16)
    dc16_tr = c16_tr[tr_i] - c16_tr[tr_j]
    dc16_va = c16_va[va_i] - c16_va[va_j]
    r16_tr = y_tr - dc16_tr
    r16_va = y_va - dc16_va

    # Fit M1a (129 primitives Ridge) strictly on TRAIN Slice A
    dX_tr = (tr_fv["X"][tr_i] - tr_fv["X"][tr_j]).astype(np.float32)
    dX_va = (va_fv["X"][va_i] - va_fv["X"][va_j]).astype(np.float32)
    feat_names = [str(x) for x in va_fv["feat_names"]]

    m1a = Ridge(alpha=100.0).fit(dX_tr, y_tr)
    p_m1a_tr = m1a.predict(dX_tr)
    p_m1a_va = m1a.predict(dX_va)
    r129_va = y_va - p_m1a_va

    # =========================================================================
    # PART 1: Ensemble (AS-a, AS-b, AS-c) & Transpose TTA Noise Ceiling on VAL
    # =========================================================================
    uniq_va, inv_va = np.unique(np.concatenate([va_i, va_j]), return_inverse=True)
    ui_va, uj_va = inv_va[: len(va_i)], inv_va[len(va_i) :]

    cache_p = TMP_DIR / "val_slice_a_ensemble_scores.npz"
    if cache_p.exists():
        print(f"Loading cached ensemble scores from {cache_p}", flush=True)
        ens_raw = dict(np.load(cache_p))
        ens = {c: {k.split(":", 1)[1]: v for k, v in ens_raw.items() if k.startswith(f"{c}:")} for c in ("a", "b", "c")}
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ens = score_unique_moves_with_as_ckpts(va_ds, uniq_va, ["a", "b", "c"], device=device)
        flat_save = {f"{c}:{k}": v for c, d in ens.items() for k, v in d.items()}
        np.savez_compressed(cache_p, **flat_save)

    def _pair_y(sp_arr: np.ndarray) -> np.ndarray:
        return (sp_arr[ui_va] - sp_arr[uj_va]).astype(np.float64) - dscore_va.astype(np.float64)

    ya_orig = _pair_y(ens["a"]["sp_orig"])
    ya_trans = _pair_y(ens["a"]["sp_trans"])
    ya_tta = _pair_y(ens["a"]["sp_tta"])
    yb_tta = _pair_y(ens["b"]["sp_tta"])
    yc_tta = _pair_y(ens["c"]["sp_tta"])
    ybc_mean = 0.5 * (yb_tta + yc_tta)
    yabc_mean = (ya_tta + yb_tta + yc_tta) / 3.0

    # Parity check against cached dataset mv_as_sp
    max_diff_cache = float(np.max(np.abs(ya_tta - y_va)))
    print(f"Parity check max|recomputed AS-a TTA - cached val_slice_a|: {max_diff_cache:.4f} pts", flush=True)

    noise_ceiling = {}
    for slice_name, mask in [
        ("all_slice_a", np.ones(len(y_va), dtype=bool)),
        ("exact_score_eq0", eq0_va),
        ("large_r16_ge3", np.abs(r16_va) >= 3.0),
    ]:
        # Compare on total y, on r_16, and on r_129
        def _pair_stats(u: np.ndarray, v: np.ndarray) -> dict[str, float]:
            u_m, v_m = u[mask], v[mask]
            r = _corr(u_m, v_m)
            # Reliable variance share of single member = corr(a, b) under parallel-forms tau-equivalence
            # And R2 of predicting a from (b+c)/2
            return {
                "corr": round(r, 4),
                "r2_u_from_v": round(_r2(u_m, v_m), 4),
                "r2_u_from_v_cal": round(_r2_cal(u_m, v_m), 4),
                "rmse_pts": round(float(np.sqrt(np.mean((u_m - v_m) ** 2))), 3),
                "sign_acc": round(float(np.mean(np.sign(u_m) == np.sign(v_m))), 4),
            }

        ra_o, ra_t = ya_orig - dc16_va, ya_trans - dc16_va
        ra, rb, rc = ya_tta - dc16_va, yb_tta - dc16_va, yc_tta - dc16_va
        rbc = ybc_mean - dc16_va

        ra129, rb129, rc129 = ya_tta - p_m1a_va, yb_tta - p_m1a_va, yc_tta - p_m1a_va
        rbc129 = ybc_mean - p_m1a_va

        # Pairwise average inter-checkpoint correlation (estimates reliability of 1 AS checkpoint)
        r_ab_y = _corr(ya_tta[mask], yb_tta[mask])
        r_ac_y = _corr(ya_tta[mask], yc_tta[mask])
        r_bc_y = _corr(yb_tta[mask], yc_tta[mask])
        rel_1_y = (r_ab_y + r_ac_y + r_bc_y) / 3.0

        r_ab_16 = _corr(ra[mask], rb[mask])
        r_ac_16 = _corr(ra[mask], rc[mask])
        r_bc_16 = _corr(rb[mask], rc[mask])
        rel_1_16 = (r_ab_16 + r_ac_16 + r_bc_16) / 3.0

        r_ab_129 = _corr(ra129[mask], rb129[mask])
        r_ac_129 = _corr(ra129[mask], rc129[mask])
        r_bc_129 = _corr(rb129[mask], rc129[mask])
        rel_1_129 = (r_ab_129 + r_ac_129 + r_bc_129) / 3.0

        noise_ceiling[slice_name] = {
            "n_pairs": int(mask.sum()),
            "total_y": {
                "std_as_a_pts": round(float(np.std(ya_tta[mask])), 3),
                "tta_orig_vs_trans": _pair_stats(ya_orig, ya_trans),
                "as_a_vs_as_b": _pair_stats(ya_tta, yb_tta),
                "as_a_vs_as_c": _pair_stats(ya_tta, yc_tta),
                "as_b_vs_as_c": _pair_stats(yb_tta, yc_tta),
                "as_a_vs_bc_mean": _pair_stats(ya_tta, ybc_mean),
                "single_ckpt_reliability_est": round(rel_1_y, 4),
            },
            "resid_r16": {
                "std_as_a_pts": round(float(np.std(ra[mask])), 3),
                "tta_orig_vs_trans": _pair_stats(ra_o, ra_t),
                "as_a_vs_as_b": _pair_stats(ra, rb),
                "as_a_vs_as_c": _pair_stats(ra, rc),
                "as_b_vs_as_c": _pair_stats(rb, rc),
                "as_a_vs_bc_mean": _pair_stats(ra, rbc),
                "single_ckpt_reliability_est": round(rel_1_16, 4),
            },
            "resid_r129": {
                "std_as_a_pts": round(float(np.std(ra129[mask])), 3),
                "as_a_vs_as_b": _pair_stats(ra129, rb129),
                "as_a_vs_as_c": _pair_stats(ra129, rc129),
                "as_b_vs_as_c": _pair_stats(rb129, rc129),
                "as_a_vs_bc_mean": _pair_stats(ra129, rbc129),
                "single_ckpt_reliability_est": round(rel_1_129, 4),
            },
        }
        print(
            f"\n[Noise Ceiling: {slice_name} (n={mask.sum():,})] "
            f"y_rel={rel_1_y:.4f} (TTA r={noise_ceiling[slice_name]['total_y']['tta_orig_vs_trans']['corr']:.4f}) | "
            f"r16_rel={rel_1_16:.4f} (a vs bc R2={noise_ceiling[slice_name]['resid_r16']['as_a_vs_bc_mean']['r2_u_from_v']:.4f}, TTA r={noise_ceiling[slice_name]['resid_r16']['tta_orig_vs_trans']['corr']:.4f}) | "
            f"r129_rel={rel_1_129:.4f}",
            flush=True,
        )

    # =========================================================================
    # PART 2: Nested Behavioral Decomposition Ladder (TRAIN -> VAL)
    # =========================================================================
    print("\nBuilding H2 per-square coordinate features (450-dim) & M1b/M2/M3/M4 ladder...", flush=True)
    X_coord_tr = build_coord_features_for_pairs(tr_ds, tr_i, tr_j)
    X_coord_va = build_coord_features_for_pairs(va_ds, va_i, va_j)

    # Auxiliary head q_ab = -(mv_as_opp[i] - mv_as_opp[j])
    q_tr = -(tr_ds["mv_as_opp"][tr_i] - tr_ds["mv_as_opp"][tr_j]).astype(np.float64)
    q_va = -(va_ds["mv_as_opp"][va_i] - va_ds["mv_as_opp"][va_j]).astype(np.float64)
    # Also cross-checkpoint opp reply (mean of AS-b and AS-c!) so we test non-shared-trunk opp reply!
    q_va_bc = -0.5 * (
        (ens["b"]["opp_tta"][ui_va] - ens["b"]["opp_tta"][uj_va])
        + (ens["c"]["opp_tta"][ui_va] - ens["c"]["opp_tta"][uj_va])
    ).astype(np.float64)

    # Context scalars for interactions (pre-move bag, lead, openness, leave_pts)
    def _ctx_feats(ds, pi, pj):
        pos = ds["mv_pos_idx"][pi]
        sc = ds["pos_scalars"][pos]
        bag = sc[:, 2].astype(np.float64) / 86.0
        lead = np.tanh((sc[:, 0] - sc[:, 1]).astype(np.float64) / 60.0)
        lv_cnt = ds["mv_leave"][pi].sum(axis=1).astype(np.float64) / 7.0
        lv_bl = ds["mv_leave"][pi, 0].astype(np.float64)
        lv_s = ds["mv_leave"][pi, 19].astype(np.float64)
        klv = ds["mv_klv2"][pi].astype(np.float64) / 20.0
        return np.column_stack([bag, lead, bag * bag, lv_cnt, lv_bl, lv_s, klv]).astype(np.float32)

    ctx_tr = _ctx_feats(tr_ds, tr_i, tr_j)
    ctx_va = _ctx_feats(va_ds, va_i, va_j)

    # M1b: Nonlinear GBDT on 129 primitives + context (directly on spread target y!)
    X_gbdt_tr = np.hstack([dX_tr, ctx_tr])
    X_gbdt_va = np.hstack([dX_va, ctx_va])
    print("  Fitting M1b HistGBDT (depth 4 & depth 6) on TRAIN spread target...", flush=True)
    gbdt4 = HistGradientBoostingRegressor(max_depth=4, max_iter=250, learning_rate=0.06, min_samples_leaf=50, random_state=42)
    gbdt4.fit(X_gbdt_tr, y_tr)
    p_m1b4_va = gbdt4.predict(X_gbdt_va)

    gbdt6 = HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.05, min_samples_leaf=50, random_state=42)
    gbdt6.fit(X_gbdt_tr, y_tr)
    p_m1b6_va = gbdt6.predict(X_gbdt_va)

    # M2: M1a + H2 450-dim per-square coordinate table
    m2 = Ridge(alpha=500.0).fit(np.hstack([dX_tr, X_coord_tr]), y_tr)
    p_m2_va = m2.predict(np.hstack([dX_va, X_coord_va]))
    # Also H2 alone (just to inspect standalone coord strength)
    m2_only = Ridge(alpha=500.0).fit(X_coord_tr, y_tr)
    p_m2_only_va = m2_only.predict(X_coord_va)

    # M3a: M1a + q_ab (AS-a opp_reply)
    m3a = Ridge(alpha=100.0).fit(np.column_stack([dX_tr, q_tr]), y_tr)
    p_m3a_va = m3a.predict(np.column_stack([dX_va, q_va]))
    p_m3a_bc_va = m3a.predict(np.column_stack([dX_va, q_va_bc]))  # non-shared-trunk opp reply!

    # M3b: M3a + q_ab interactions with context
    q_int_tr = np.column_stack([q_tr, q_tr[:, None] * ctx_tr, np.sign(q_tr) * np.sqrt(np.abs(q_tr))])
    q_int_va = np.column_stack([q_va, q_va[:, None] * ctx_va, np.sign(q_va) * np.sqrt(np.abs(q_va))])
    q_int_va_bc = np.column_stack([q_va_bc, q_va_bc[:, None] * ctx_va, np.sign(q_va_bc) * np.sqrt(np.abs(q_va_bc))])
    m3b = Ridge(alpha=100.0).fit(np.hstack([dX_tr, q_int_tr]), y_tr)
    p_m3b_va = m3b.predict(np.hstack([dX_va, q_int_va]))
    p_m3b_bc_va = m3b.predict(np.hstack([dX_va, q_int_va_bc]))

    # M4: M1a + H2 coord + M3b (both AS-a opp and AS-bc opp)
    m4 = Ridge(alpha=300.0).fit(np.hstack([dX_tr, X_coord_tr, q_int_tr]), y_tr)
    p_m4_va = m4.predict(np.hstack([dX_va, X_coord_va, q_int_va]))
    p_m4_bc_va = m4.predict(np.hstack([dX_va, X_coord_va, q_int_va_bc]))

    # M4_gbdt: GBDT depth 6 on 129 primitives + context + q_ab
    gbdt_opp = HistGradientBoostingRegressor(max_depth=6, max_iter=300, learning_rate=0.05, min_samples_leaf=50, random_state=42)
    gbdt_opp.fit(np.hstack([X_gbdt_tr, q_int_tr]), y_tr)
    p_m4_gbdt_va = gbdt_opp.predict(np.hstack([X_gbdt_va, q_int_va]))
    p_m4_gbdt_bc_va = gbdt_opp.predict(np.hstack([X_gbdt_va, q_int_va_bc]))

    models_preds = {
        "M0_cyborg16_raw": dc16_va,
        "M0_cyborg16_cal": dc16_va * (float(np.dot(dc16_tr, y_tr)) / float(np.dot(dc16_tr, dc16_tr))),
        "M1a_129_linear": p_m1a_va,
        "M1b_129_gbdt_d4": p_m1b4_va,
        "M1b_129_gbdt_d6": p_m1b6_va,
        "M2_coord_only": p_m2_only_va,
        "M2_129_plus_coord": p_m2_va,
        "M3a_129_plus_opp_a": p_m3a_va,
        "M3a_129_plus_opp_bc": p_m3a_bc_va,
        "M3b_129_plus_opp_int_a": p_m3b_va,
        "M3b_129_plus_opp_int_bc": p_m3b_bc_va,
        "M4_129_coord_opp_a": p_m4_va,
        "M4_129_coord_opp_bc": p_m4_bc_va,
        "M4_gbdt_129_opp_a": p_m4_gbdt_va,
        "M4_gbdt_129_opp_bc": p_m4_gbdt_bc_va,
    }

    ladder = {}
    for target_name, y_tgt in [("as_a_tta", ya_tta), ("as_abc_ens_mean", yabc_mean)]:
        ladder[target_name] = {}
        for slice_name, mask in [
            ("all_slice_a", np.ones(len(y_va), dtype=bool)),
            ("exact_score_eq0", eq0_va),
            ("large_r16_ge3", np.abs(r16_va) >= 3.0),
        ]:
            yt = y_tgt[mask]
            sse_m0 = float(np.sum((yt - models_preds["M0_cyborg16_raw"][mask]) ** 2))
            sse_m1a = float(np.sum((yt - models_preds["M1a_129_linear"][mask]) ** 2))
            rel_y = noise_ceiling[slice_name]["total_y"]["single_ckpt_reliability_est"]
            # For 3-member ensemble mean, Spearman-Brown reliability is 3r / (1 + 2r)
            rel_tgt = rel_y if target_name == "as_a_tta" else (3.0 * rel_y / (1.0 + 2.0 * rel_y))
            rows = {}
            for mname, pred in models_preds.items():
                pm = pred[mask]
                r2 = _r2(yt, pm)
                sse = float(np.sum((yt - pm) ** 2))
                rows[mname] = {
                    "r2": round(r2, 4),
                    "share_of_reliable_var": round(r2 / max(rel_tgt, 1e-6), 4),
                    "partial_r2_over_M0": round(1.0 - sse / max(sse_m0, 1e-12), 4),
                    "partial_r2_over_M1a": round(1.0 - sse / max(sse_m1a, 1e-12), 4),
                    "rmse_pts": round(float(np.sqrt(np.mean((yt - pm) ** 2))), 3),
                }
            ladder[target_name][slice_name] = {"reliability_ceiling": round(rel_tgt, 4), "models": rows}

    print("\n=== NESTED LADDER ON EXACT-SCORE SLICE A (n=21,711) ===", flush=True)
    for tgt in ("as_a_tta", "as_abc_ens_mean"):
        block = ladder[tgt]["exact_score_eq0"]
        print(f"Target={tgt} (reliability ceiling={block['reliability_ceiling']:.4f}):")
        for mn, st in block["models"].items():
            print(
                f"  {mn:25s}: R2={st['r2']:.4f} | %rel={st['share_of_reliable_var']*100:5.1f}% | "
                f"partR2(>M0)={st['partial_r2_over_M0']:+.4f} | partR2(>M1a)={st['partial_r2_over_M1a']:+.4f} | RMSE={st['rmse_pts']:.3f}"
            )

    # =========================================================================
    # PART 3: Fable's H4 Check (WP at fixed spread on Slice A & Full H24 VAL)
    # =========================================================================
    # Predict ΔAS_wp from ΔAS_spread + lead_pre/bag interactions on Slice A
    def _wp_from_sp_feats(ds, pi, pj, dsp):
        pos = ds["mv_pos_idx"][pi]
        sc = ds["pos_scalars"][pos]
        lead = (sc[:, 0] - sc[:, 1]).astype(np.float64)
        bag = sc[:, 2].astype(np.float64)
        sigma = np.clip(30.83 + 0.9105 * bag - 0.00190 * bag * bag, 22.0, 95.0)
        z = lead / sigma
        sech2 = 1.0 / (np.cosh(np.clip(z, -8.0, 8.0)) ** 2)
        d_wp_approx = dsp * sech2 / sigma
        return np.column_stack([dsp, d_wp_approx, d_wp_approx * (bag / 86.0), d_wp_approx * np.tanh(z), dsp / sigma])

    dwp_tr = tr_sa["delta_wp"].astype(np.float64)
    dwp_va = va_sa["delta_wp"].astype(np.float64)
    dsp_tr = tr_sa["delta_sp"].astype(np.float64)
    dsp_va = va_sa["delta_sp"].astype(np.float64)
    m_h4 = Ridge(alpha=1.0).fit(_wp_from_sp_feats(tr_ds, tr_i, tr_j, dsp_tr), dwp_tr)
    p_h4_va = m_h4.predict(_wp_from_sp_feats(va_ds, va_i, va_j, dsp_va))
    h4_slice_a = {
        "r2_dwp_from_dsp_all": round(_r2(dwp_va, p_h4_va), 4),
        "r2_dwp_from_dsp_eq0": round(_r2(dwp_va[eq0_va], p_h4_va[eq0_va]), 4),
        "sign_acc_all_ge005": round(float(np.mean(np.sign(p_h4_va[np.abs(dwp_va) >= 0.005]) == np.sign(dwp_va[np.abs(dwp_va) >= 0.005]))), 4),
    }
    print("\n=== H4 WP-AT-FIXED-SPREAD (SLICE A) ===", h4_slice_a, flush=True)

    out = {
        "max_diff_cache_parity_pts": round(max_diff_cache, 5),
        "noise_ceiling": noise_ceiling,
        "nested_ladder": ladder,
        "h4_wp_given_spread_slice_a": h4_slice_a,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    out_p = OUT_DIR / "stage0a_noise_and_ladder.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
