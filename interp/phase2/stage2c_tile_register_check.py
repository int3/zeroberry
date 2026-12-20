#!/usr/bin/env python3
"""Phase 2 Stage 2C: Jez's `ro_leave_pool` Register-Smuggling vs. True Letter-Specific Pricing Test.

Tests whether `tile_out[0..26]` at Layers 5, 6, 7, and 10 (readout) genuinely encodes
letter-specific board-conditioned values `tile_spec[l]` vs. moonlighting as a second `[CLS]`
global register `tile_shared = mean_{k=0..26} tile_out[k]`.

Runs 3 exact checks strictly on VAL (NEVER touches TEST_SEED = 42):
  1. Slice A Split Patching (1,024 exact-score VAL pairs, Layers 5, 6, 7, 10):
     - Patch ONLY `Δtile_shared` (added equally to all 27 tile tokens / `leave_pool`)
     - Patch ONLY `Δtile_spec[l] = Δtile_out[l] - Δtile_shared` (zero-mean across the 27 letters!)
     Report exact fraction of total `y`, `q_opp`, and `y_beyond_opp` transferred by each!
  2. Wrong-Leave / Permuted-Leave Patch Control & Variance Ratio on Slice A:
     - Patch `Δtile_out` ONLY on letters IN the player's leave vs. ONLY on letters NOT in the leave!
     - At L10 readout, pool `Δtile_out` with unweighted mean (1/27) vs. true leave weights `c_l` vs.
       random wrong-leave weights `c_wrong`!
     - Variance ratio: `||Δtile_shared||^2` vs. `mean_l ||Δtile_spec[l]||^2` across all 27 letters
       and across kept-leave letters!
  3. Same 3-Way Decomposition on `diff_leave_h24` (2,500 VAL pairs — the 38.4% bucket!):
     Exact algebraic identity for `Δleave_pool = lp(A) - lp(B)` where `lp = sum_l w_l * tile_out[l]`
     and `w_l = c_l / max(1, sum c)`:
       Δleave_pool = (1) Shared board shift:        (shared_A - shared_B)
                   + (2) Static/mean-board letter:  sum_l (w_A,l - w_B,l) * 0.5*(spec_A,l + spec_B,l)
                   + (3) Dynamic board x letter:    sum_l 0.5*(w_A,l + w_B,l) * (spec_A,l - spec_B,l)
     Note: (1) + (2) + (3) == Δleave_pool EXACTLY!
     Patch EACH of the 3 terms individually at L10 readout (bidirectional) AND regress `r_129`
     and `r_post_lex` on each!
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types
from interp.phase2.stage0c_paired_patching import (
    _partial_r2_of_patch,
    _prepare_pair_tensors,
    _readout_from_pools,
    _select_stratified_eq0_pairs,
    embed_decomposed,
    run_from_layer,
)

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")
OUT_DIR = Path("runs/interp-phase2")


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - p) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)


@torch.inference_mode()
def run_slice_a_split_checks(
    model: ZeroBerryASNet,
    pack: dict[str, np.ndarray],
    y_clean_ref: np.ndarray,
    ybey_ref: np.ndarray,
    device: torch.device,
    batch_pairs: int = 128,
) -> dict[str, object]:
    """Checks 1 & 2 on exact-score Slice A pairs (L = 5, 6, 7, and L10 readout)."""
    n_p = int(pack["n_pairs"])
    target_layers = [5, 6, 7, 10]
    patch_names = [
        "tile_full",
        "tile_shared_only",
        "tile_spec_only",
        "tile_in_leave_only",
        "tile_not_in_leave_only",
    ]
    eff_v = {L: {k: np.zeros(n_p, dtype=np.float32) for k in patch_names} for L in target_layers}
    eff_o = {L: {k: np.zeros(n_p, dtype=np.float32) for k in patch_names} for L in target_layers}

    # Additional L10 readout pooling controls (true leave vs uniform 1/27 vs wrong-leave perm)
    ro_ctrl_names = ["ro_true_leave", "ro_shared_unif27", "ro_spec_true_leave", "ro_spec_wrong_leave"]
    ro_eff_v = {k: np.zeros(n_p, dtype=np.float32) for k in ro_ctrl_names}
    ro_eff_o = {k: np.zeros(n_p, dtype=np.float32) for k in ro_ctrl_names}

    # Variance decomposition across L = 5, 6, 7, 10
    var_shared = {L: 0.0 for L in target_layers}
    var_spec_all27 = {L: 0.0 for L in target_layers}
    var_spec_in_lv = {L: 0.0 for L in target_layers}
    var_spec_not_lv = {L: 0.0 for L in target_layers}
    cnt_pairs = 0

    clean_v = np.zeros((2, n_p), dtype=np.float32)
    clean_o = np.zeros((2, n_p), dtype=np.float32)

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    rng = np.random.default_rng(4242)
    # Fixed cyclic derangement of 27 letters for wrong-leave control
    wrong_perm = torch.from_numpy(np.roll(np.arange(ALPHABET_SIZE), 7)).to(device)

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
            states = {0: x}
            for L_idx, blk in enumerate(model.blocks, start=1):
                x = blk(x)
                if L_idx in (5, 6, 7, 10):
                    states[L_idx] = x
            x_fin = model.trunk_ln(x)
            states["final"] = x_fin

            lv_f = emb["leave_f"]  # [2b, 27]
            np_m = emb["np_mask"]
            lv_den = lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            np_den = np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            w_lv = lv_f / lv_den  # [2b, 27], normalized leave weights (sum=1 if non-empty)
            in_lv = (lv_f > 0.5)  # [2b, 27] bool

            cls_c = x_fin[:, 0, :]
            sq_c = x_fin[:, 1 : 1 + BOARD_SQUARES, :]
            ti_c = x_fin[:, 1 + BOARD_SQUARES :, :]
            lp_c = torch.bmm(w_lv.unsqueeze(1), ti_c).squeeze(1)
            np_c = torch.bmm(np_m.unsqueeze(1), sq_c).squeeze(1) / np_den
            v_c, o_c, _ = _readout_from_pools(model, cls_c, lp_c, np_c)

            v_a, v_b = v_c[:b], v_c[b:]
            o_a, o_b = o_c[:b], o_c[b:]
            clean_v[0, p0:p1] = v_a.cpu().numpy(); clean_v[1, p0:p1] = v_b.cpu().numpy()
            clean_o[0, p0:p1] = o_a.cpu().numpy(); clean_o[1, p0:p1] = o_b.cpu().numpy()

            def _sym(vp, op):
                pv = 0.5 * ((vp[b:] - v_b) + (v_a - vp[:b]))
                po = 0.5 * ((o_b - op[b:]) + (op[:b] - o_a))
                return pv.cpu().numpy(), po.cpu().numpy()

            def _sw(t):
                return torch.cat([t[b:], t[:b]], dim=0)

            # Variance ratio & layer patching at L = 5, 6, 7, 10
            for L in target_layers:
                st = states["final"] if L == 10 else states[L]
                ti = st[:, 1 + BOARD_SQUARES :, :]  # [2b, 27, d]
                ti_a, ti_b = ti[:b].float(), ti[b:].float()
                d_ti = ti_a - ti_b  # [b, 27, d]
                d_sh = d_ti.mean(dim=1, keepdim=True)  # [b, 1, d]
                d_sp = d_ti - d_sh                     # [b, 27, d]

                var_shared[L] += float((d_sh.squeeze(1) ** 2).sum(dim=-1).sum().item())
                sp_sq = (d_sp ** 2).sum(dim=-1)  # [b, 27]
                var_spec_all27[L] += float(sp_sq.mean(dim=1).sum().item())
                in_m = in_lv[:b].float()
                not_m = (~in_lv[:b]).float()
                var_spec_in_lv[L] += float(((sp_sq * in_m).sum(dim=1) / in_m.sum(dim=1).clamp(min=1.0)).sum().item())
                var_spec_not_lv[L] += float(((sp_sq * not_m).sum(dim=1) / not_m.sum(dim=1).clamp(min=1.0)).sum().item())

                # Bidirectional deltas: for [:b] (A<-B) add -d, for [b:] (B<-A) add +d
                delta_full = _sw(ti) - ti  # [2b, 27, d]
                delta_sh = delta_full.mean(dim=1, keepdim=True).expand_as(delta_full)
                delta_sp = delta_full - delta_sh
                delta_in = torch.where(in_lv.unsqueeze(-1), delta_full, torch.zeros_like(delta_full))
                delta_not = torch.where(~in_lv.unsqueeze(-1), delta_full, torch.zeros_like(delta_full))

                for pname, d_add in [
                    ("tile_full", delta_full),
                    ("tile_shared_only", delta_sh),
                    ("tile_spec_only", delta_sp),
                    ("tile_in_leave_only", delta_in),
                    ("tile_not_in_leave_only", delta_not),
                ]:
                    if L == 10:
                        ti_mod = ti + d_add
                        lp_mod = torch.bmm(w_lv.unsqueeze(1), ti_mod).squeeze(1)
                        vp, op, _ = _readout_from_pools(model, cls_c, lp_mod, np_c)
                    else:
                        x_mod = st.clone()
                        x_mod[:, 1 + BOARD_SQUARES :, :] = ti + d_add
                        vp, op, _ = run_from_layer(model, x_mod, L, lv_f, np_m)
                    pv, po = _sym(vp, op)
                    eff_v[L][pname][p0:p1] = pv
                    eff_o[L][pname][p0:p1] = po

            # L10 readout wrong-leave pooling control!
            ti_sw = _sw(ti_c)
            d_ti_c = ti_sw - ti_c  # [2b, 27, d]
            d_sh_c = d_ti_c.mean(dim=1)  # [2b, d]
            d_sp_c = d_ti_c - d_sh_c.unsqueeze(1)  # [2b, 27, d]

            w_wrong = w_lv[:, wrong_perm]  # permuted wrong-letter weights (same sum=1, different letters!)
            for rname, d_lp in [
                ("ro_true_leave", torch.bmm(w_lv.unsqueeze(1), d_ti_c).squeeze(1)),
                ("ro_shared_unif27", d_sh_c),
                ("ro_spec_true_leave", torch.bmm(w_lv.unsqueeze(1), d_sp_c).squeeze(1)),
                ("ro_spec_wrong_leave", torch.bmm(w_wrong.unsqueeze(1), d_sp_c).squeeze(1)),
            ]:
                vp, op, _ = _readout_from_pools(model, cls_c, lp_c + d_lp, np_c)
                pv, po = _sym(vp, op)
                ro_eff_v[rname][p0:p1] = pv
                ro_eff_o[rname][p0:p1] = po

            cnt_pairs += b

    y_c = (clean_v[0] - clean_v[1]).astype(np.float64)
    q_c = -(clean_o[0] - clean_o[1]).astype(np.float64)

    summary = {"variance_decomp": {}, "layer_split_patching": {}, "l10_wrong_leave_controls": {}}
    for L in target_layers:
        vs = var_shared[L] / cnt_pairs
        vsp = var_spec_all27[L] / cnt_pairs
        v_in = var_spec_in_lv[L] / cnt_pairs
        v_not = var_spec_not_lv[L] / cnt_pairs
        summary["variance_decomp"][f"L{L}"] = {
            "mean_sq_shared": round(vs, 4),
            "mean_sq_spec_all27": round(vsp, 4),
            "shared_frac_of_total": round(vs / max(vs + vsp, 1e-12), 4),
            "spec_frac_of_total": round(vsp / max(vs + vsp, 1e-12), 4),
            "mean_sq_spec_in_leave": round(v_in, 4),
            "mean_sq_spec_not_in_leave": round(v_not, 4),
            "in_vs_not_leave_spec_ratio": round(v_in / max(v_not, 1e-12), 3),
        }
        summary["layer_split_patching"][f"L{L}"] = {
            k: {
                "on_y": _partial_r2_of_patch(y_c, eff_v[L][k]),
                "on_q_opp": _partial_r2_of_patch(q_c, eff_o[L][k]),
                "on_ybey": _partial_r2_of_patch(ybey_ref, eff_v[L][k]),
            }
            for k in patch_names
        }
    for k in ro_ctrl_names:
        summary["l10_wrong_leave_controls"][k] = {
            "on_y": _partial_r2_of_patch(y_c, ro_eff_v[k]),
            "on_q_opp": _partial_r2_of_patch(q_c, ro_eff_o[k]),
            "on_ybey": _partial_r2_of_patch(ybey_ref, ro_eff_v[k]),
        }
    return summary


@torch.inference_mode()
def run_diff_leave_3way_check(
    ctx: GameContext,
    model: ZeroBerryASNet,
    va_ds: dict[str, np.ndarray],
    va_i: np.ndarray,
    va_j: np.ndarray,
    r129_va: np.ndarray,
    rlex_va: np.ndarray,
    device: torch.device,
    batch_pairs: int = 128,
) -> dict[str, object]:
    """Check 3 on `diff_leave_h24` (2,500 VAL pairs): exact 3-way algebraic decomposition of
    Δleave_pool = (1) shared board shift + (2) static/mean-board letter change + (3) dynamic board x letter!"""
    n_p = len(va_i)
    flat = np.concatenate([va_i, va_j])
    p_idx = va_ds["mv_pos_idx"][flat]
    mt = va_ds["mv_type"][flat]
    lv = va_ds["mv_leave"][flat]
    ms = va_ds["mv_score"][flat]
    tp = va_ds["mv_tplay"][flat]
    bg = va_ds["mv_bingo"][flat]
    pre_sc = va_ds["pos_scalars"][p_idx, :6].copy()
    un_after = va_ds["pos_unseen"][p_idx].copy()
    exm = mt == 1
    if np.any(exm):
        ret = va_ds["pos_my_rack"][p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
        un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)

    with AfterstatePool(ctx, num_threads=16, initial_capacity=len(flat)) as pool:
        asv = pool.compute(
            va_ds["pos_board_tiles"], va_ds["pos_board_is_blank"], p_idx,
            mt, va_ds["mv_row"][flat], va_ds["mv_col"][flat], va_ds["mv_dir"][flat],
            va_ds["mv_tlen"][flat], va_ds["mv_tiles"][flat], va_ds["mv_tblank"][flat], copy_output=True,
        )

    comp_names = ["full_lp", "c1_shared_board_shift", "c2_static_letter_weights", "c3_dynamic_board_x_letter", "ro_cls_ref"]
    eff_v = {k: np.zeros(n_p, dtype=np.float32) for k in comp_names}
    eff_o = {k: np.zeros(n_p, dtype=np.float32) for k in comp_names}
    d = model.config.d_model
    vecs = {k: np.zeros((n_p, d), dtype=np.float32) for k in ("c1_shared_board_shift", "c2_static_letter_weights", "c3_dynamic_board_x_letter")}
    clean_v = np.zeros((2, n_p), dtype=np.float32)
    clean_o = np.zeros((2, n_p), dtype=np.float32)
    max_decomp_err = 0.0

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    for p0 in range(0, n_p, batch_pairs):
        p1 = min(p0 + batch_pairs, n_p)
        b = p1 - p0
        idx_ab = np.concatenate([np.arange(p0, p1), n_p + np.arange(p0, p1)])

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            emb = embed_decomposed(
                model,
                _t(asv.board_tiles[idx_ab]), _t(asv.board_is_blank[idx_ab]),
                _t(asv.cross_sets[idx_ab].astype(np.int32, copy=False)), _t(asv.cross_scores[idx_ab]),
                _t(asv.anchors[idx_ab]), _t(asv.newly_placed[idx_ab]),
                _t(lv[idx_ab]), _t(un_after[idx_ab]), _t(pre_sc[idx_ab]),
                _t(mt[idx_ab]), _t(ms[idx_ab]), _t(tp[idx_ab]), _t(bg[idx_ab]),
            )
            board_tok = emb["emb_static"] + emb["emb_tile_id"] + emb["emb_np"] + emb["emb_base_cs"] + emb["emb_playable_cs"]
            x = torch.cat([emb["cls_tok"], board_tok, emb["tile_tok"]], dim=1)
            for blk in model.blocks:
                x = blk(x)
            xf = model.trunk_ln(x)

            lv_f = emb["leave_f"].float()
            np_m = emb["np_mask"]
            w_lv = lv_f / lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)  # [2b, 27]
            cls_c = xf[:, 0, :]
            sq_c = xf[:, 1 : 1 + BOARD_SQUARES, :]
            ti_c = xf[:, 1 + BOARD_SQUARES :, :].float()  # [2b, 27, d]
            lp_c = torch.bmm(w_lv.unsqueeze(1), ti_c).squeeze(1).to(cls_c.dtype)
            np_c = torch.bmm(np_m.unsqueeze(1), sq_c).squeeze(1) / np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v_c, o_c, _ = _readout_from_pools(model, cls_c, lp_c, np_c)

            v_a, v_b = v_c[:b], v_c[b:]
            o_a, o_b = o_c[:b], o_c[b:]
            clean_v[0, p0:p1] = v_a.cpu().numpy(); clean_v[1, p0:p1] = v_b.cpu().numpy()
            clean_o[0, p0:p1] = o_a.cpu().numpy(); clean_o[1, p0:p1] = o_b.cpu().numpy()

            # Exact 3-way decomposition on A - B (note: handles empty leaves cleanly too!)
            w_a, w_b = w_lv[:b], w_lv[b:]           # [b, 27]
            ti_a, ti_b = ti_c[:b], ti_c[b:]         # [b, 27, d]
            sh_a = ti_a.mean(dim=1)                 # [b, d]
            sh_b = ti_b.mean(dim=1)                 # [b, d]
            sp_a = ti_a - sh_a.unsqueeze(1)         # [b, 27, d]
            sp_b = ti_b - sh_b.unsqueeze(1)         # [b, 27, d]
            # Exact sum of weights (1 for non-empty leave, 0 for 7-tile bingo empty leave!)
            sa_sum = w_a.sum(dim=1, keepdim=True)   # [b, 1]
            sb_sum = w_b.sum(dim=1, keepdim=True)   # [b, 1]

            # Full exact identity:
            # lp_A = sa_sum * sh_A + sum_l w_A,l * sp_A,l
            # lp_A - lp_B = [0.5*(sa+sb)*(sh_A - sh_B)]
            #             + [(sa - sb)*0.5*(sh_A + sh_B) + sum_l (w_A - w_B)*0.5*(sp_A + sp_B)]
            #             + [sum_l 0.5*(w_A + w_B)*(sp_A - sp_B)]
            c1 = 0.5 * (sa_sum + sb_sum) * (sh_a - sh_b)
            c2 = (sa_sum - sb_sum) * 0.5 * (sh_a + sh_b) + torch.bmm((w_a - w_b).unsqueeze(1), 0.5 * (sp_a + sp_b)).squeeze(1)
            c3 = torch.bmm(0.5 * (w_a + w_b).unsqueeze(1), (sp_a - sp_b)).squeeze(1)
            dl_full = lp_c[:b].float() - lp_c[b:].float()
            max_decomp_err = max(max_decomp_err, float((dl_full - (c1 + c2 + c3)).abs().max().item()))

            vecs["c1_shared_board_shift"][p0:p1] = c1.float().cpu().numpy()
            vecs["c2_static_letter_weights"][p0:p1] = c2.float().cpu().numpy()
            vecs["c3_dynamic_board_x_letter"][p0:p1] = c3.float().cpu().numpy()

            def _sym(vp, op):
                pv = 0.5 * ((vp[b:] - v_b) + (v_a - vp[:b]))
                po = 0.5 * ((o_b - op[b:]) + (op[:b] - o_a))
                return pv.cpu().numpy(), po.cpu().numpy()

            # Bidirectional readout patch: B <- B + delta, A <- A - delta
            for cname, d_ab in [
                ("full_lp", dl_full),
                ("c1_shared_board_shift", c1),
                ("c2_static_letter_weights", c2),
                ("c3_dynamic_board_x_letter", c3),
            ]:
                d_cat = torch.cat([-d_ab, d_ab], dim=0).to(lp_c.dtype)
                vp, op, _ = _readout_from_pools(model, cls_c, lp_c + d_cat, np_c)
                pv, po = _sym(vp, op)
                eff_v[cname][p0:p1] = pv
                eff_o[cname][p0:p1] = po

            # Reference ro_cls swap
            cls_sw = torch.cat([cls_c[b:], cls_c[:b]], dim=0)
            vp, op, _ = _readout_from_pools(model, cls_sw, lp_c, np_c)
            pv, po = _sym(vp, op)
            eff_v["ro_cls_ref"][p0:p1] = pv
            eff_o["ro_cls_ref"][p0:p1] = po

    y_v = (clean_v[0] - clean_v[1]).astype(np.float64)
    q_c = -(clean_o[0] - clean_o[1]).astype(np.float64)
    # 5-fold split-half regression of r_129 and r_post_lex on each vector component!
    mid = n_p // 2
    reg_r2 = {}
    for k in ("c1_shared_board_shift", "c2_static_letter_weights", "c3_dynamic_board_x_letter"):
        X = vecs[k]
        r2_129 = _r2(r129_va[mid:], Ridge(alpha=50.0).fit(X[:mid], r129_va[:mid]).predict(X[mid:]))
        r2_lex = _r2(rlex_va[mid:], Ridge(alpha=50.0).fit(X[:mid], rlex_va[:mid]).predict(X[mid:]))
        reg_r2[k] = {
            "mean_l2_norm": round(float(np.linalg.norm(X, axis=1).mean()), 3),
            "cv_r2_on_r129": round(r2_129, 4),
            "cv_r2_on_r_post_lex": round(r2_lex, 4),
        }

    return {
        "n_pairs": n_p,
        "max_exact_identity_err": round(max_decomp_err, 6),
        "patch_effects": {
            k: {
                "on_dv_res": _partial_r2_of_patch(y_v, eff_v[k]),
                "on_r129": _partial_r2_of_patch(r129_va, eff_v[k]),
                "on_r_post_lex": _partial_r2_of_patch(rlex_va, eff_v[k]),
                "on_q_opp": _partial_r2_of_patch(q_c, eff_o[k]),
            }
            for k in comp_names
        },
        "component_vector_regression": reg_r2,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading VAL datasets, Stage 1A cache, primitives, and Cyborg-16...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_sa = dict(np.load(PILOT_TMP / "train_slice_a.npz"))
    va_sa = dict(np.load(PILOT_TMP / "val_slice_a.npz"))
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

    # 1) Exact-score Slice A targets (same 1,024 VAL pairs as Stage 0C!)
    tr_i, tr_j = tr_sa["pair_i"], tr_sa["pair_j"]
    va_i, va_j = va_sa["pair_i"], va_sa["pair_j"]
    y_tr_sa = (tr_sa["delta_sp"] - tr_sa["delta_score"]).astype(np.float64)
    y_va_sa = (va_sa["delta_sp"] - va_sa["delta_score"]).astype(np.float64)
    q_tr_sa = -(tr_ds["mv_as_opp"][tr_i] - tr_ds["mv_as_opp"][tr_j]).astype(np.float64)
    q_va_sa = -(va_ds["mv_as_opp"][va_i] - va_ds["mv_as_opp"][va_j]).astype(np.float64)
    m3a = Ridge(alpha=100.0).fit(np.column_stack([(tr_fv["X"][tr_i] - tr_fv["X"][tr_j]), q_tr_sa]), y_tr_sa)
    ybey_va_all = y_va_sa - m3a.predict(np.column_stack([(va_fv["X"][va_i] - va_fv["X"][va_j]), q_va_sa]))
    r16_va_sa = y_va_sa - (c16_va[va_i] - c16_va[va_j])
    sel_va = _select_stratified_eq0_pairs(va_sa, r16_va_sa, 1024, seed=2002)

    # 2) diff_leave_h24 targets (all 2,500 Stage 1A VAL pairs)
    dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
    dl_ti, dl_tj = lex["dl_tr_i"][dl_v_tr], lex["dl_tr_j"][dl_v_tr]
    dl_vi, dl_vj = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
    y_dl_tr = (tr_ds["mv_as_sp"][dl_ti] - tr_ds["mv_as_sp"][dl_tj]).astype(np.float64) - (tr_ds["mv_eq"][dl_ti] - tr_ds["mv_eq"][dl_tj]).astype(np.float64)
    y_dl_va = (va_ds["mv_as_sp"][dl_vi] - va_ds["mv_as_sp"][dl_vj]).astype(np.float64) - (va_ds["mv_eq"][dl_vi] - va_ds["mv_eq"][dl_vj]).astype(np.float64)
    dX_dl_tr = (tr_fv["X"][dl_ti] - tr_fv["X"][dl_tj]).astype(np.float32)
    dX_dl_va = (va_fv["X"][dl_vi] - va_fv["X"][dl_vj]).astype(np.float32)
    m129_dl = Ridge(alpha=200.0).fit(dX_dl_tr, y_dl_tr)
    mlex_dl = Ridge(alpha=200.0).fit(np.hstack([dX_dl_tr, lex["dl_L_tr"][dl_v_tr]]), y_dl_tr)
    r129_dl_va = y_dl_va - m129_dl.predict(dX_dl_va)
    rlex_dl_va = y_dl_va - mlex_dl.predict(np.hstack([dX_dl_va, lex["dl_L_va"][dl_v_va]]))

    with GameContext() as ctx:
        pl = torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=False)
        model = ZeroBerryASNet(
            AfterstateModelConfig.from_dict(pl["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        )
        model.load_state_dict(pl["model_state_dict"])
        model = model.to(device).eval()

        print("Running Checks 1 & 2 (Slice A shared vs letter-specific patching + wrong-leave control)...", flush=True)
        pack_sa = _prepare_pair_tensors(ctx, va_ds, va_i[sel_va], va_j[sel_va], transpose=False)
        res_sa = run_slice_a_split_checks(model, pack_sa, y_va_sa[sel_va], ybey_va_all[sel_va], device)

        print("Running Check 3 (diff_leave_h24 exact 3-way decomposition of Δleave_pool)...", flush=True)
        res_dl = run_diff_leave_3way_check(ctx, model, va_ds, dl_vi, dl_vj, r129_dl_va, rlex_dl_va, device)

    print("\n=== CHECK 1 & 2: SLICE A SHARED [CLS]-SMUGGLING VS LETTER-SPECIFIC PRICING ===", flush=True)
    for L in ("L5", "L6", "L7", "L10"):
        vd = res_sa["variance_decomp"][L]
        sp = res_sa["layer_split_patching"][L]
        print(
            f"  {L:3s} | Var share: shared={vd['shared_frac_of_total']*100:4.1f}% spec={vd['spec_frac_of_total']*100:4.1f}% (in/not ratio={vd['in_vs_not_leave_spec_ratio']:.2f}x) | "
            f"Patch ybey: full={sp['tile_full']['on_ybey']['proj_share']:+.3f} = shared({sp['tile_shared_only']['on_ybey']['proj_share']:+.3f}) + spec({sp['tile_spec_only']['on_ybey']['proj_share']:+.3f}) | "
            f"in_lv={sp['tile_in_leave_only']['on_ybey']['proj_share']:+.3f} vs not_lv={sp['tile_not_in_leave_only']['on_ybey']['proj_share']:+.3f}"
        )
    print("  L10 Readout Wrong-Leave Controls (on y_beyond_opp / on total y):")
    for k, v in res_sa["l10_wrong_leave_controls"].items():
        print(f"    {k:22s}: y_proj={v['on_y']['proj_share']:+.3f} | q_opp={v['on_q_opp']['proj_share']:+.3f} | ybey={v['on_ybey']['proj_share']:+.3f}")

    print(f"\n=== CHECK 3: DIFF_LEAVE_H24 EXACT 3-WAY DECOMPOSITION (n={res_dl['n_pairs']}, max_err={res_dl['max_exact_identity_err']:.6f}) ===", flush=True)
    for k, v in res_dl["patch_effects"].items():
        print(
            f"  {k:28s}: dV_res={v['on_dv_res']['proj_share']:+.3f} (r={v['on_dv_res']['corr']:+.3f}) | "
            f"r_129={v['on_r129']['proj_share']:+.3f} | r_post_lex={v['on_r_post_lex']['proj_share']:+.3f} | q_opp={v['on_q_opp']['proj_share']:+.3f}"
        )
    print("  Component vector CV R2 (r_129 / r_post_lex):", json.dumps(res_dl["component_vector_regression"], indent=2))

    out = {"slice_a_register_check": res_sa, "diff_leave_3way_check": res_dl, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    out_p = OUT_DIR / "stage2c_tile_register_check.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
