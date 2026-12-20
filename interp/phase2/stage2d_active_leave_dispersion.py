#!/usr/bin/env python3
"""Phase 2 Stage 2D: Catching "Active-Leave-Only Broadcasting" (c_l > 0) vs. True Within-Leave Letter Pricing.

Directly tests Jez's refinement on Stage 2C:
  Because all 27 tile tokens attend to each other across all 10 layers, the Transformer can
  compute a holistic `g(board, full_leave)` and broadcast it ONLY to the active leave slots
  (`c_l > 0`), leaving inactive (`c_l == 0`) slots near zero/different. That would make
  `mean_{k=0..26}(Δtile_out[k]) != Δleave_pool`, yet all active letters inside the leave would
  still carry the same holistic vector!

Runs 4 exact tests strictly on VAL exact-score Slice A (1,024 pairs, NEVER touches TEST_SEED=42):
  1. Within-Active-Leave Variance & Cosine Decomposition (L5, L6, L7, L10, on pairs with >=2
     distinct active leave letters):
     - Exact decomposition of `Δtile_out[l]` for `l ∈ L_act`:
         total_active_var = shared_active_var (||mean_{l ∈ L_act} Δtile_out[l]||^2)
                          + within_active_var (mean_{l ∈ L_act} ||Δtile_out[l] - mean_{act}||^2)
     - Also splits `shared_active` into `all27_shared` vs `active_only_broadcast = mean_act - mean_all27`!
     - Pairwise cosines: within-active (`l1 != l2 ∈ L_act`), active-vs-inactive, within-inactive.
  2. Readout-Projected Per-Letter Scalar Effect `Δv_unit[l]` (L10 readout):
     - For each active letter `l ∈ L_act`, patches `lp_c -> lp_c ± Δtile_out[l]` (unit weight 1.0)
       to measure the exact scalar value shift `Δv_unit[l]` encoded inside slot `l`.
     - Reports exact fraction of active-letter readout variance that is shared across `L_act`
       vs. varies *between* letters inside the same leave!
  3. Letter-Specific Hook / Cross-Set Sensitivity (Strictly Within Active Leave):
     - Specifically tests Jez's S-vs-T case (pairs with both S and T in active leave where
       S-playable anchor cross-sets change more than T's, and vice versa), PLUS all 26 letters
       demeaned strictly within each pair's active leave `L_act`!
  4. Counterfactual Partner-Swap Test (`leave = {S, T}` vs `leave = {R_other, T}` on identical
     S-hook board pairs):
     - Measures how much `Δtile_out['T']` (and `Δv_unit['T']`) changes merely because its
       partner letter `S` was swapped out of the active leave — directly quantifying
       active-leave-only holistic broadcasting `g(board, full_leave)` into bystander active slots!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types
from interp.phase2.stage0c_paired_patching import (
    _prepare_pair_tensors,
    _readout_from_pools,
    _select_stratified_eq0_pairs,
    embed_decomposed,
)

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")
OUT_DIR = Path("runs/interp-phase2")
ALPHA = "?" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    return float(np.dot(a0, b0) / max(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)), 1e-12))


def _playable_anchor_letter_counts(
    bt: np.ndarray,
    cs: np.ndarray,
    anc: np.ndarray,
) -> np.ndarray:
    """Count per-letter (1..26) playable cross-set anchor openings on each afterstate board.

    A square is an open anchor where letter `l` (1..26) fits in cross-set bit `(1 << l)` across
    either horizontal (`cs[..., 0]`) or vertical (`cs[..., 1]`) cross-sets.
    Specifically counts BOTH:
      - `non_trivial_cs_open[i, l]`: empty anchor squares where cross-set is restricted
        (not trivial 0x7FFFFFE all-letters) and allows letter `l` (i.e., real hooks/cross-words!)
      - `all_anchor_cs_open[i, l]`: all empty anchor squares allowing letter `l` in either dir.
    Returns `(non_trivial, all_anchor)` each of shape `[N, 27]` float32 (index 0 = blank = 0).
    """
    n = bt.shape[0]
    empty = (bt == 0)  # [N, 225]
    anc0 = (anc[:, :, 0] > 0) & empty
    anc1 = (anc[:, :, 1] > 0) & empty
    cs0 = cs[:, :, 0].astype(np.uint32)
    cs1 = cs[:, :, 1].astype(np.uint32)
    # Restricted cross-set: non-zero and not all-26-letters (0x07FFFFFE = bits 1..26)
    ALL26 = np.uint32(0x07FFFFFE)
    r0 = anc0 & (cs0 != 0) & ((cs0 & ALL26) != ALL26)
    r1 = anc1 & (cs1 != 0) & ((cs1 & ALL26) != ALL26)
    # Also track any non-zero cross-set on anchor
    a0 = anc0 & (cs0 != 0)
    a1 = anc1 & (cs1 != 0)

    nontriv = np.zeros((n, ALPHABET_SIZE), dtype=np.float32)
    allanc = np.zeros((n, ALPHABET_SIZE), dtype=np.float32)
    for l in range(1, ALPHABET_SIZE):
        bit = np.uint32(1 << l)
        # Count anchor squares where letter l is allowed in a restricted cross-set
        h0 = r0 & ((cs0 & bit) != 0)
        h1 = r1 & ((cs1 & bit) != 0)
        nontriv[:, l] = (h0.astype(np.float32) + h1.astype(np.float32)).sum(axis=1)
        u0 = a0 & ((cs0 & bit) != 0)
        u1 = a1 & ((cs1 & bit) != 0)
        allanc[:, l] = (u0.astype(np.float32) + u1.astype(np.float32)).sum(axis=1)
    return nontriv, allanc


@torch.inference_mode()
def run_active_leave_dispersion(
    model: ZeroBerryASNet,
    pack: dict[str, np.ndarray],
    device: torch.device,
    batch_pairs: int = 128,
) -> dict[str, object]:
    n_p = int(pack["n_pairs"])
    target_layers = [5, 6, 7, 10]

    # Accumulators for pairs with >= 2 distinct active letters
    acc = {
        L: {
            "n_ge2": 0,
            "tot_act_var": 0.0,
            "sh_act_var": 0.0,
            "within_act_var": 0.0,
            "sh_all27_var": 0.0,
            "act_minus_all27_var": 0.0,
            "act_sh_proj_on_all27": 0.0,
            "cos_act_act_sum": 0.0,
            "cos_act_act_cnt": 0,
            "cos_act_inact_sum": 0.0,
            "cos_act_inact_cnt": 0,
            "cos_inact_inact_sum": 0.0,
            "cos_inact_inact_cnt": 0,
            "norm_act_sum": 0.0,
            "norm_inact_sum": 0.0,
        }
        for L in target_layers
    }

    # Per-letter L10 readout scalar effect Δv_unit[p, l] and Δtile_out norm [p, l]
    dv_unit = np.zeros((n_p, ALPHABET_SIZE), dtype=np.float32)
    dtile_norm_l10 = np.zeros((n_p, ALPHABET_SIZE), dtype=np.float32)
    dtile_spec_act_norm_l10 = np.zeros((n_p, ALPHABET_SIZE), dtype=np.float32)
    clean_dv = np.zeros(n_p, dtype=np.float32)
    clean_dlp_dv = np.zeros(n_p, dtype=np.float32)

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    for p0 in range(0, n_p, batch_pairs):
        p1 = min(p0 + batch_pairs, n_p)
        b = p1 - p0
        idx_ab = np.concatenate([np.arange(p0, p1), n_p + np.arange(p0, p1)])

        bt = _t(pack["bt"][idx_ab]); bb = _t(pack["bb"][idx_ab])
        cs = _t(pack["cs"][idx_ab]); csc = _t(pack["csc"][idx_ab])
        anc = _t(pack["anc"][idx_ab]); npm = _t(pack["npm"][idx_ab])
        lv = _t(pack["lv"][idx_ab]); un = _t(pack["un"][idx_ab])
        sc = _t(pack["sc"][idx_ab]); mt = _t(pack["mt"][idx_ab])
        ms = _t(pack["ms"][idx_ab]); tp = _t(pack["tp"][idx_ab]); bg = _t(pack["bg"][idx_ab])

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            emb = embed_decomposed(model, bt, bb, cs, csc, anc, npm, lv, un, sc, mt, ms, tp, bg)
            board_tok = emb["emb_static"] + emb["emb_tile_id"] + emb["emb_np"] + emb["emb_base_cs"] + emb["emb_playable_cs"]
            x = torch.cat([emb["cls_tok"], board_tok, emb["tile_tok"]], dim=1)
            states = {}
            for L_idx, blk in enumerate(model.blocks, start=1):
                x = blk(x)
                if L_idx in (5, 6, 7):
                    states[L_idx] = x
            x_fin = model.trunk_ln(x)
            states[10] = x_fin

            lv_f = emb["leave_f"].float()  # [2b, 27]
            np_m = emb["np_mask"]
            w_lv = lv_f / lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            in_lv = (lv_f[:b] > 0.5)  # [b, 27] (identical for A and B on Slice A!)
            n_dist = in_lv.sum(dim=1)  # [b]
            ge2 = n_dist >= 2

            cls_c = x_fin[:, 0, :]
            sq_c = x_fin[:, 1 : 1 + BOARD_SQUARES, :]
            ti_c = x_fin[:, 1 + BOARD_SQUARES :, :]
            lp_c = torch.bmm(w_lv.to(ti_c.dtype).unsqueeze(1), ti_c).squeeze(1)
            np_c = torch.bmm(np_m.unsqueeze(1), sq_c).squeeze(1) / np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v_c, _, _ = _readout_from_pools(model, cls_c, lp_c, np_c)
            v_a, v_b = v_c[:b], v_c[b:]
            clean_dv[p0:p1] = (v_a - v_b).cpu().numpy()

            # Exact full leave_pool readout patch effect
            d_lp_ab = (lp_c[:b] - lp_c[b:])
            vp_lp, _, _ = _readout_from_pools(model, cls_c, lp_c + torch.cat([-d_lp_ab, d_lp_ab], dim=0), np_c)
            clean_dlp_dv[p0:p1] = (0.5 * ((vp_lp[b:] - v_b) + (v_a - vp_lp[:b]))).cpu().numpy()

            # Per-letter L10 unit readout effect: for each l in 0..26, patch lp_c by ±(ti_A[l] - ti_B[l])
            ti_a10 = ti_c[:b].float()
            ti_b10 = ti_c[b:].float()
            d_ti10 = ti_a10 - ti_b10  # [b, 27, d]
            dtile_norm_l10[p0:p1] = torch.linalg.norm(d_ti10, dim=-1).cpu().numpy()
            act_m = in_lv.float()  # [b, 27]
            act_den = act_m.sum(dim=1, keepdim=True).clamp(min=1.0)
            d_act_mean10 = (d_ti10 * act_m.unsqueeze(-1)).sum(dim=1, keepdim=True) / act_den.unsqueeze(-1)
            dtile_spec_act_norm_l10[p0:p1] = torch.linalg.norm(d_ti10 - d_act_mean10, dim=-1).cpu().numpy()

            for l in range(ALPHABET_SIZE):
                d_l = d_ti10[:, l, :].to(lp_c.dtype)  # [b, d]
                vp_l, _, _ = _readout_from_pools(model, cls_c, lp_c + torch.cat([-d_l, d_l], dim=0), np_c)
                eff_l = 0.5 * ((vp_l[b:] - v_b) + (v_a - vp_l[:b]))
                dv_unit[p0:p1, l] = eff_l.cpu().numpy()

            # Within-active-leave variance & cosine decomposition across L = 5, 6, 7, 10
            ge2_idx = torch.where(ge2)[0]
            if len(ge2_idx) > 0:
                for L in target_layers:
                    ti = states[L][:, 1 + BOARD_SQUARES :, :].float()
                    d_ti = (ti[:b] - ti[b:])[ge2_idx]  # [m, 27, d]
                    m_in = in_lv[ge2_idx]              # [m, 27]
                    m_f = m_in.float()
                    m_cnt = m_f.sum(dim=1, keepdim=True)  # [m, 1] >= 2

                    d_all27 = d_ti.mean(dim=1)  # [m, d]
                    d_act_mean = (d_ti * m_f.unsqueeze(-1)).sum(dim=1) / m_cnt  # [m, d]
                    d_act_diff = d_act_mean - d_all27  # active-only shift beyond all-27!

                    # Exact per-pair active-leave variance decomposition:
                    # mean_{l in act} ||d_l||^2 == ||d_act_mean||^2 + mean_{l in act} ||d_l - d_act_mean||^2
                    sq_all = (d_ti ** 2).sum(dim=-1)  # [m, 27]
                    tot_v = (sq_all * m_f).sum(dim=1) / m_cnt.squeeze(1)
                    sh_v = (d_act_mean ** 2).sum(dim=-1)
                    w_v = (((d_ti - d_act_mean.unsqueeze(1)) ** 2).sum(dim=-1) * m_f).sum(dim=1) / m_cnt.squeeze(1)

                    a = acc[L]
                    a["n_ge2"] += len(ge2_idx)
                    a["tot_act_var"] += float(tot_v.sum().item())
                    a["sh_act_var"] += float(sh_v.sum().item())
                    a["within_act_var"] += float(w_v.sum().item())
                    a["sh_all27_var"] += float((d_all27 ** 2).sum(dim=-1).sum().item())
                    a["act_minus_all27_var"] += float((d_act_diff ** 2).sum(dim=-1).sum().item())
                    # Orthogonalized projection of d_act_mean onto d_all27
                    a["act_sh_proj_on_all27"] += float((d_act_mean * d_all27).sum(dim=-1).sum().item())

                    not_f = (~m_in).float()
                    a["norm_act_sum"] += float(((sq_all.sqrt() * m_f).sum(dim=1) / m_cnt.squeeze(1)).sum().item())
                    a["norm_inact_sum"] += float(((sq_all.sqrt() * not_f).sum(dim=1) / not_f.sum(dim=1).clamp(min=1.0)).sum().item())

                    # Pairwise cosines inside each board pair
                    d_norm = d_ti / torch.linalg.norm(d_ti, dim=-1, keepdim=True).clamp(min=1e-8)
                    cos_mat = torch.bmm(d_norm, d_norm.transpose(1, 2))  # [m, 27, 27]
                    eye = torch.eye(ALPHABET_SIZE, device=device, dtype=torch.bool).unsqueeze(0)
                    aa_mask = m_in.unsqueeze(2) & m_in.unsqueeze(1) & (~eye)
                    ai_mask = m_in.unsqueeze(2) & (~m_in).unsqueeze(1)
                    ii_mask = (~m_in).unsqueeze(2) & (~m_in).unsqueeze(1) & (~eye)

                    a["cos_act_act_sum"] += float(cos_mat[aa_mask].sum().item())
                    a["cos_act_act_cnt"] += int(aa_mask.sum().item())
                    a["cos_act_inact_sum"] += float(cos_mat[ai_mask].sum().item())
                    a["cos_act_inact_cnt"] += int(ai_mask.sum().item())
                    a["cos_inact_inact_sum"] += float(cos_mat[ii_mask].sum().item())
                    a["cos_inact_inact_cnt"] += int(ii_mask.sum().item())

    # Summarize Test 1 (vector variance & cosines)
    lv_a = pack["lv"][:n_p]  # [n_p, 27]
    in_lv_np = lv_a > 0
    ge2_np = in_lv_np.sum(axis=1) >= 2
    n_ge2 = int(ge2_np.sum())

    layer_summary = {}
    for L in target_layers:
        a = acc[L]
        n = max(a["n_ge2"], 1)
        tot = a["tot_act_var"] / n
        sh = a["sh_act_var"] / n
        wi = a["within_act_var"] / n
        all27 = a["sh_all27_var"] / n
        act_only = a["act_minus_all27_var"] / n
        layer_summary[f"L{L}"] = {
            "n_ge2_distinct_leave_pairs": a["n_ge2"],
            "total_active_var": round(tot, 4),
            "shared_active_var": round(sh, 4),
            "within_active_var": round(wi, 4),
            "shared_active_frac": round(sh / max(tot, 1e-12), 4),
            "within_active_frac": round(wi / max(tot, 1e-12), 4),
            "all27_shared_var": round(all27, 4),
            "active_minus_all27_var": round(act_only, 4),
            "cos_active_vs_active": round(a["cos_act_act_sum"] / max(a["cos_act_act_cnt"], 1), 4),
            "cos_active_vs_inactive": round(a["cos_act_inact_sum"] / max(a["cos_act_inact_cnt"], 1), 4),
            "cos_inactive_vs_inactive": round(a["cos_inact_inact_sum"] / max(a["cos_inact_inact_cnt"], 1), 4),
            "mean_l2_active": round(a["norm_act_sum"] / n, 3),
            "mean_l2_inactive": round(a["norm_inact_sum"] / n, 3),
        }

    # Summarize Test 2 (L10 readout scalar variance decomposition inside L_act!)
    sc_tot, sc_sh, sc_wi = 0.0, 0.0, 0.0
    sc_all27_sh, sc_act_only = 0.0, 0.0
    for p in np.where(ge2_np)[0]:
        ls = np.where(in_lv_np[p])[0]
        vals = dv_unit[p, ls].astype(np.float64)
        mu_act = float(vals.mean())
        mu_all = float(dv_unit[p].mean())
        sc_tot += float(np.mean(vals ** 2))
        sc_sh += mu_act ** 2
        sc_wi += float(np.mean((vals - mu_act) ** 2))
        sc_all27_sh += mu_all ** 2
        sc_act_only += (mu_act - mu_all) ** 2
    readout_scalar_decomp = {
        "n_ge2": n_ge2,
        "total_active_scalar_msq": round(sc_tot / max(n_ge2, 1), 4),
        "shared_active_scalar_msq": round(sc_sh / max(n_ge2, 1), 4),
        "within_active_scalar_msq": round(sc_wi / max(n_ge2, 1), 4),
        "shared_active_scalar_frac": round(sc_sh / max(sc_tot, 1e-12), 4),
        "within_active_scalar_frac": round(sc_wi / max(sc_tot, 1e-12), 4),
        "all27_mean_scalar_msq": round(sc_all27_sh / max(n_ge2, 1), 4),
        "active_minus_all27_scalar_msq": round(sc_act_only / max(n_ge2, 1), 4),
    }

    # Test 3: Within-Active-Leave Hook / Cross-Set Opening Specificity (S vs T AND all 26 letters!)
    nt_a, aa_a = _playable_anchor_letter_counts(pack["bt"][:n_p], pack["cs"][:n_p], pack["anc"][:n_p])
    nt_b, aa_b = _playable_anchor_letter_counts(pack["bt"][n_p:], pack["cs"][n_p:], pack["anc"][n_p:])
    d_nt = nt_a - nt_b  # [n_p, 27] restricted cross-set anchor openings for letter l!
    d_aa = aa_a - aa_b  # [n_p, 27] all anchor openings for letter l

    # 3A: All 26 letters, strictly demeaned WITHIN each pair's active leave (excluding blank index 0)
    wl_dnt, wl_daa, wl_dv, wl_abs_dnt, wl_norm_diff = [], [], [], [], []
    wl_dv_raw, wl_dnt_raw = [], []
    for p in np.where(ge2_np)[0]:
        ls = np.where(in_lv_np[p] & (np.arange(ALPHABET_SIZE) >= 1))[0]
        if len(ls) < 2:
            continue
        x_nt = d_nt[p, ls].astype(np.float64)
        x_aa = d_aa[p, ls].astype(np.float64)
        y_dv = dv_unit[p, ls].astype(np.float64)
        y_nm = dtile_spec_act_norm_l10[p, ls].astype(np.float64)
        if np.ptp(x_nt) > 0:
            wl_dnt.extend((x_nt - x_nt.mean()).tolist())
            wl_daa.extend((x_aa - x_aa.mean()).tolist())
            wl_dv.extend((y_dv - y_dv.mean()).tolist())
            wl_abs_dnt.extend((np.abs(x_nt) - np.abs(x_nt).mean()).tolist())
            wl_norm_diff.extend((y_nm - y_nm.mean()).tolist())
            wl_dnt_raw.extend(x_nt.tolist())
            wl_dv_raw.extend(y_dv.tolist())

    wl_dnt_a = np.array(wl_dnt, dtype=np.float64)
    wl_daa_a = np.array(wl_daa, dtype=np.float64)
    wl_dv_a = np.array(wl_dv, dtype=np.float64)
    wl_abs_a = np.array(wl_abs_dnt, dtype=np.float64)
    wl_nm_a = np.array(wl_norm_diff, dtype=np.float64)

    # Compute slope (pts per restricted cross-set opening strictly within active leave!)
    slope_nt = float(np.dot(wl_dnt_a, wl_dv_a) / max(np.dot(wl_dnt_a, wl_dnt_a), 1e-12))

    # 3B: Jez's exact S-vs-T check (both S=19 and T=20 in leave, S-hook opens while T unchanged, and vice versa!)
    S_ID, T_ID = 19, 20
    both_st = in_lv_np[:, S_ID] & in_lv_np[:, T_ID]
    s_opens = both_st & (np.abs(d_nt[:, S_ID]) >= 1.0) & (np.abs(d_nt[:, T_ID]) < 0.5)
    t_opens = both_st & (np.abs(d_nt[:, T_ID]) >= 1.0) & (np.abs(d_nt[:, S_ID]) < 0.5)
    # Also broader: S in leave + any non-S letter L2 in leave where |d_nt[S]| >= 1 and d_nt[L2] == 0!
    s_vs_other_dv, s_vs_other_norm = [], []
    for p in range(n_p):
        if in_lv_np[p, S_ID] and abs(d_nt[p, S_ID]) >= 1.0:
            sgn = 1.0 if d_nt[p, S_ID] > 0 else -1.0
            others = [l for l in range(1, ALPHABET_SIZE) if l != S_ID and in_lv_np[p, l] and abs(d_nt[p, l]) < 0.5]
            if others:
                other_dv = float(np.mean(dv_unit[p, others]))
                other_nm = float(np.mean(dtile_spec_act_norm_l10[p, others]))
                s_vs_other_dv.append(sgn * (float(dv_unit[p, S_ID]) - other_dv))
                s_vs_other_norm.append(float(dtile_spec_act_norm_l10[p, S_ID]) - other_nm)

    def _pair_stat(mask, target_id, ctrl_id):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return {"n": 0}
        sgn = np.sign(d_nt[idx, target_id])
        diff_dv = sgn * (dv_unit[idx, target_id] - dv_unit[idx, ctrl_id])
        target_dv = sgn * dv_unit[idx, target_id]
        ctrl_dv = sgn * dv_unit[idx, ctrl_id]
        se = float(np.std(diff_dv, ddof=1) / np.sqrt(max(len(idx), 1))) if len(idx) > 1 else 0.0
        return {
            "n": int(len(idx)),
            "mean_signed_target_dv": round(float(np.mean(target_dv)), 4),
            "mean_signed_ctrl_dv": round(float(np.mean(ctrl_dv)), 4),
            "mean_signed_target_minus_ctrl_dv": round(float(np.mean(diff_dv)), 4),
            "se_diff": round(se, 4),
            "z_stat": round(float(np.mean(diff_dv) / max(se, 1e-9)), 2) if se > 0 else None,
            "frac_target_gt_ctrl": round(float(np.mean(diff_dv > 0)), 4),
        }

    s_vs_other_arr = np.array(s_vs_other_dv, dtype=np.float64)
    s_other_se = float(np.std(s_vs_other_arr, ddof=1) / np.sqrt(max(len(s_vs_other_arr), 1))) if len(s_vs_other_arr) > 1 else 0.0

    # Generic any-letter hook vs bystander letter inside same active leave!
    any_hook_diff_dv, any_hook_target_dv, any_hook_bystander_dv = [], [], []
    for p in range(n_p):
        ls = [l for l in range(1, ALPHABET_SIZE) if in_lv_np[p, l]]
        if len(ls) < 2:
            continue
        changed = [l for l in ls if abs(d_nt[p, l]) >= 1.0]
        bystanders = [l for l in ls if abs(d_nt[p, l]) < 0.5]
        if not changed or not bystanders:
            continue
        by_dv = float(np.mean(dv_unit[p, bystanders]))
        for l in changed:
            sgn = 1.0 if d_nt[p, l] > 0 else -1.0
            any_hook_target_dv.append(sgn * float(dv_unit[p, l]))
            any_hook_bystander_dv.append(sgn * by_dv)
            any_hook_diff_dv.append(sgn * (float(dv_unit[p, l]) - by_dv))
    ah_arr = np.array(any_hook_diff_dv, dtype=np.float64)
    ah_se = float(np.std(ah_arr, ddof=1) / np.sqrt(max(len(ah_arr), 1))) if len(ah_arr) > 1 else 0.0

    hook_specificity = {
        "within_active_leave_all26_letters": {
            "n_active_letter_obs": int(len(wl_dnt_a)),
            "corr_demeaned_restricted_cs_vs_demeaned_dv_unit": round(_corr(wl_dnt_a, wl_dv_a), 4),
            "corr_demeaned_all_anchor_cs_vs_demeaned_dv_unit": round(_corr(wl_daa_a, wl_dv_a), 4),
            "corr_demeaned_abs_cs_vs_demeaned_spec_norm": round(_corr(wl_abs_a, wl_nm_a), 4),
            "within_leave_slope_pts_per_restricted_cs_opening": round(slope_nt, 4),
        },
        "s_vs_t_exact_both_in_leave": {
            "n_pairs_both_S_and_T_in_leave": int(both_st.sum()),
            "S_hook_opens_T_unchanged": _pair_stat(s_opens, S_ID, T_ID),
            "T_hook_opens_S_unchanged": _pair_stat(t_opens, T_ID, S_ID),
        },
        "S_hook_vs_unchanged_active_leave_bystanders": {
            "n_pairs": int(len(s_vs_other_arr)),
            "mean_signed_S_minus_bystander_dv": round(float(np.mean(s_vs_other_arr)), 4) if len(s_vs_other_arr) else None,
            "se": round(s_other_se, 4),
            "z_stat": round(float(np.mean(s_vs_other_arr) / max(s_other_se, 1e-9)), 2) if s_other_se > 0 else None,
            "frac_S_gt_bystander": round(float(np.mean(s_vs_other_arr > 0)), 4) if len(s_vs_other_arr) else None,
        },
        "any_letter_hook_vs_unchanged_active_bystanders": {
            "n_obs": int(len(ah_arr)),
            "mean_signed_hook_letter_dv": round(float(np.mean(any_hook_target_dv)), 4) if len(ah_arr) else None,
            "mean_signed_bystander_dv": round(float(np.mean(any_hook_bystander_dv)), 4) if len(ah_arr) else None,
            "mean_signed_hook_minus_bystander_dv": round(float(np.mean(ah_arr)), 4) if len(ah_arr) else None,
            "se": round(ah_se, 4),
            "z_stat": round(float(np.mean(ah_arr) / max(ah_se, 1e-9)), 2) if ah_se > 0 else None,
            "frac_hook_gt_bystander": round(float(np.mean(ah_arr > 0)), 4) if len(ah_arr) else None,
        },
    }

    return {
        "layer_within_active_decomp": layer_summary,
        "l10_readout_scalar_decomp": readout_scalar_decomp,
        "hook_specificity_within_active_leave": hook_specificity,
        "_d_nt": d_nt,
        "_in_lv": in_lv_np,
    }


@torch.inference_mode()
def run_counterfactual_partner_swap(
    model: ZeroBerryASNet,
    pack: dict[str, np.ndarray],
    d_nt: np.ndarray,
    device: torch.device,
) -> dict[str, object]:
    """Test 4: Counterfactual Partner-Swap Test on S-hook opening boards!

    Takes up to 200 Slice A board pairs where Move A opens >= 1 more restricted S-hook than
    Move B (d_nt[S] != 0, oriented so d_nt[S] > 0) while T's restricted cross-sets are unchanged
    (d_nt[T] == 0). Runs the EXACT SAME board pairs with TWO synthetic 2-tile leaves:
      - Condition 1: leave = {S, T}  (both S and T active, c_S=1, c_T=1)
      - Condition 2: leave = {M, T}  (S removed & replaced by bystander M where d_nt[M]==0, c_M=1, c_T=1)
      - Condition 3: leave = {S}     (only S active)
    Measures:
      1) Under leave={S, T}: Δv_unit[S] vs Δv_unit[T] (does S jump more than T?)
      2) Under leave={S, T} vs {M, T}: how much does Δv_unit[T] (bystander T!) jump when S is
         present vs absent in the leave?! That EXACTLY measures holistic active-leave-only
         broadcasting of S's board value into bystander active slot T!
      3) Also compares Δv_unit[S] when S is active ({S, T}) vs when S is INACTIVE ({M, T})!
    """
    n_p = int(pack["n_pairs"])
    S_ID, T_ID, M_ID = 19, 20, 13
    cand = np.where((np.abs(d_nt[:, S_ID]) >= 1.0) & (np.abs(d_nt[:, T_ID]) < 0.5) & (np.abs(d_nt[:, M_ID]) < 0.5))[0]
    sel = cand[:200]
    m = len(sel)
    if m == 0:
        return {"n_pairs": 0}

    # Orient each pair so slot A has MORE S-hooks than slot B (d_nt[S] > 0)
    flip = d_nt[sel, S_ID] < 0
    idx_a = np.where(flip, n_p + sel, sel)
    idx_b = np.where(flip, sel, n_p + sel)
    idx_ab = np.concatenate([idx_a, idx_b])

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    bt = _t(pack["bt"][idx_ab]); bb = _t(pack["bb"][idx_ab])
    cs = _t(pack["cs"][idx_ab]); csc = _t(pack["csc"][idx_ab])
    anc = _t(pack["anc"][idx_ab]); npm = _t(pack["npm"][idx_ab])
    un = _t(pack["un"][idx_ab])
    sc = _t(pack["sc"][idx_ab]); mt = _t(pack["mt"][idx_ab])
    ms = _t(pack["ms"][idx_ab]); tp = _t(pack["tp"][idx_ab]); bg = _t(pack["bg"][idx_ab])

    results = {}
    for cond_name, letters in [("leave_ST", [S_ID, T_ID]), ("leave_MT", [M_ID, T_ID]), ("leave_S_only", [S_ID])]:
        lv_syn = np.zeros((2 * m, ALPHABET_SIZE), dtype=np.uint8)
        for l in letters:
            lv_syn[:, l] = 1
        lv_t = _t(lv_syn)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            emb = embed_decomposed(model, bt, bb, cs, csc, anc, npm, lv_t, un, sc, mt, ms, tp, bg)
            board_tok = emb["emb_static"] + emb["emb_tile_id"] + emb["emb_np"] + emb["emb_base_cs"] + emb["emb_playable_cs"]
            x = torch.cat([emb["cls_tok"], board_tok, emb["tile_tok"]], dim=1)
            for blk in model.blocks:
                x = blk(x)
            xf = model.trunk_ln(x)

            lv_f = emb["leave_f"].float()
            np_m = emb["np_mask"]
            w_lv = lv_f / lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            cls_c = xf[:, 0, :]
            sq_c = xf[:, 1 : 1 + BOARD_SQUARES, :]
            ti_c = xf[:, 1 + BOARD_SQUARES :, :]
            lp_c = torch.bmm(w_lv.to(ti_c.dtype).unsqueeze(1), ti_c).squeeze(1)
            np_c = torch.bmm(np_m.unsqueeze(1), sq_c).squeeze(1) / np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v_c, _, _ = _readout_from_pools(model, cls_c, lp_c, np_c)
            v_a, v_b = v_c[:m], v_c[m:]
            d_ti = ti_c[:m].float() - ti_c[m:].float()  # [m, 27, d]

            eff = {}
            for lname, lid in [("S", S_ID), ("T", T_ID), ("M", M_ID)]:
                d_l = d_ti[:, lid, :].to(lp_c.dtype)
                vp_l, _, _ = _readout_from_pools(model, cls_c, lp_c + torch.cat([-d_l, d_l], dim=0), np_c)
                e = (0.5 * ((vp_l[m:] - v_b) + (v_a - vp_l[:m]))).cpu().numpy()
                eff[lname] = e

            # Also all-27 mean shift effect
            d_sh = d_ti.mean(dim=1).to(lp_c.dtype)
            vp_sh, _, _ = _readout_from_pools(model, cls_c, lp_c + torch.cat([-d_sh, d_sh], dim=0), np_c)
            e_sh = (0.5 * ((vp_sh[m:] - v_b) + (v_a - vp_sh[:m]))).cpu().numpy()

            # Cosine between Δtile_out[S] and Δtile_out[T]
            dS = d_ti[:, S_ID, :]
            dT = d_ti[:, T_ID, :]
            cos_ST = (dS * dT).sum(dim=-1) / (torch.linalg.norm(dS, dim=-1) * torch.linalg.norm(dT, dim=-1)).clamp(min=1e-8)

            results[cond_name] = {
                "mean_total_dv": round(float((v_a - v_b).mean().item()), 4),
                "mean_dv_unit_S": round(float(eff["S"].mean()), 4),
                "mean_dv_unit_T": round(float(eff["T"].mean()), 4),
                "mean_dv_unit_M": round(float(eff["M"].mean()), 4),
                "mean_dv_unit_all27_mean": round(float(e_sh.mean()), 4),
                "mean_S_minus_T_dv": round(float((eff["S"] - eff["T"]).mean()), 4),
                "se_S_minus_T": round(float(np.std(eff["S"] - eff["T"], ddof=1) / np.sqrt(m)), 4),
                "mean_cos_dS_dT": round(float(cos_ST.mean().item()), 4),
                "_raw_eff": eff,
                "_raw_total_dv": (v_a - v_b).cpu().numpy(),
            }

    # Exact decomposition of the S-hook effect between leave={S,T} and leave={M,T}!
    # Total extra value of having S vs M in leave on S-hook boards:
    d_total_S_vs_M = results["leave_ST"]["_raw_total_dv"] - results["leave_MT"]["_raw_total_dv"]
    # How much of T's slot shifted purely because S replaced M (holistic active-leave broadcast into bystander T!):
    d_T_broadcast = results["leave_ST"]["_raw_eff"]["T"] - results["leave_MT"]["_raw_eff"]["T"]
    # How much of S's slot shifted beyond T under {S, T} (pure within-leave letter specificity of S vs T!):
    d_S_over_T_in_ST = results["leave_ST"]["_raw_eff"]["S"] - results["leave_ST"]["_raw_eff"]["T"]
    # How much did S's slot already know when S was INACTIVE ({M, T}) vs ACTIVE ({S, T})!
    d_S_active_vs_inactive = results["leave_ST"]["_raw_eff"]["S"] - results["leave_MT"]["_raw_eff"]["S"]

    def _m_se(arr):
        return {
            "mean": round(float(np.mean(arr)), 4),
            "se": round(float(np.std(arr, ddof=1) / np.sqrt(len(arr))), 4),
            "z": round(float(np.mean(arr) / max(np.std(arr, ddof=1) / np.sqrt(len(arr)), 1e-9)), 2),
        }

    # Strip private raw arrays before JSON serialization
    clean_conds = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    return {
        "n_pairs": m,
        "mean_d_nt_S": round(float(np.abs(d_nt[sel, S_ID]).mean()), 3),
        "conditions": clean_conds,
        "causal_contrasts": {
            "total_dv_gain_leave_ST_minus_leave_MT": _m_se(d_total_S_vs_M),
            "within_leave_S_minus_T_in_leave_ST": _m_se(d_S_over_T_in_ST),
            "bystander_T_shift_when_S_added_ST_minus_MT": _m_se(d_T_broadcast),
            "S_slot_shift_when_S_active_ST_minus_inactive_MT": _m_se(d_S_active_vs_inactive),
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading VAL Slice A dataset and ZeroBerry AS-a...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_sa = dict(np.load(PILOT_TMP / "train_slice_a.npz"))
    va_sa = dict(np.load(PILOT_TMP / "val_slice_a.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)
    c16_va = (va_rm["R_mid"] @ w16).astype(np.float64)

    va_i, va_j = va_sa["pair_i"], va_sa["pair_j"]
    y_va_sa = (va_sa["delta_sp"] - va_sa["delta_score"]).astype(np.float64)
    r16_va_sa = y_va_sa - (c16_va[va_i] - c16_va[va_j])
    sel_va = _select_stratified_eq0_pairs(va_sa, r16_va_sa, 1024, seed=2002)

    with GameContext() as ctx:
        pl = torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=False)
        model = ZeroBerryASNet(
            AfterstateModelConfig.from_dict(pl["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        )
        model.load_state_dict(pl["model_state_dict"])
        model = model.to(device).eval()

        pack_sa = _prepare_pair_tensors(ctx, va_ds, va_i[sel_va], va_j[sel_va], transpose=False)
        res_disp = run_active_leave_dispersion(model, pack_sa, device)
        res_swap = run_counterfactual_partner_swap(model, pack_sa, res_disp["_d_nt"], device)

    # Strip private arrays
    d_nt_clean = {k: v for k, v in res_disp.items() if not k.startswith("_")}

    print("\n=== TEST 1: WITHIN-ACTIVE-LEAVE VARIANCE & COSINE DECOMPOSITION (SLICE A, >=2 DISTINCT LETTERS) ===")
    for L in ("L5", "L6", "L7", "L10"):
        d = d_nt_clean["layer_within_active_decomp"][L]
        print(
            f"  {L:3s} (n={d['n_ge2_distinct_leave_pairs']}): "
            f"active_var={d['total_active_var']:.2f} = shared_act({d['shared_active_frac']*100:4.1f}%) + within_act({d['within_active_frac']*100:4.1f}%) | "
            f"all27_var={d['all27_shared_var']:.2f}, act-all27_var={d['active_minus_all27_var']:.2f} | "
            f"cos(act,act)={d['cos_active_vs_active']:+.3f}, cos(act,inact)={d['cos_active_vs_inactive']:+.3f}, cos(inact,inact)={d['cos_inactive_vs_inactive']:+.3f} | "
            f"||act||={d['mean_l2_active']:.2f} vs ||inact||={d['mean_l2_inactive']:.2f}"
        )

    sc = d_nt_clean["l10_readout_scalar_decomp"]
    print(
        f"\n=== TEST 2: L10 READOUT SCALAR Δv_unit[l] DECOMPOSITION (n={sc['n_ge2']}) ===\n"
        f"  total_msq={sc['total_active_scalar_msq']:.4f} = shared_act({sc['shared_active_scalar_frac']*100:4.1f}%) + within_act({sc['within_active_scalar_frac']*100:4.1f}%) | "
        f"all27_mean_msq={sc['all27_mean_scalar_msq']:.4f}, (act-all27)_msq={sc['active_minus_all27_scalar_msq']:.4f}"
    )

    hs = d_nt_clean["hook_specificity_within_active_leave"]
    print("\n=== TEST 3: WITHIN-ACTIVE-LEAVE HOOK SPECIFICITY ===")
    print("  All 26 letters (within-leave demeaned):", json.dumps(hs["within_active_leave_all26_letters"]))
    print("  Exact S vs T (both in leave):", json.dumps(hs["s_vs_t_exact_both_in_leave"]))
    print("  S-hook vs unchanged active bystanders:", json.dumps(hs["S_hook_vs_unchanged_active_leave_bystanders"]))
    print("  Any-letter hook vs unchanged active bystanders:", json.dumps(hs["any_letter_hook_vs_unchanged_active_bystanders"]))

    print(f"\n=== TEST 4: COUNTERFACTUAL PARTNER-SWAP ON S-HOOK BOARDS (n={res_swap['n_pairs']}, mean |ΔS-hooks|={res_swap.get('mean_d_nt_S')}) ===")
    for cname, cv in res_swap.get("conditions", {}).items():
        print(f"  {cname:13s}: total_dv={cv['mean_total_dv']:+.3f} | dv_S={cv['mean_dv_unit_S']:+.3f}, dv_T={cv['mean_dv_unit_T']:+.3f}, dv_M={cv['mean_dv_unit_M']:+.3f}, dv_all27={cv['mean_dv_unit_all27_mean']:+.3f} | S-T={cv['mean_S_minus_T_dv']:+.3f}±{cv['se_S_minus_T']:.3f} | cos(dS,dT)={cv['mean_cos_dS_dT']:+.3f}")
    print("  Causal contrasts:", json.dumps(res_swap.get("causal_contrasts", {}), indent=2))

    out = {
        "active_leave_dispersion": d_nt_clean,
        "counterfactual_partner_swap": res_swap,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage2d_active_leave_dispersion.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
