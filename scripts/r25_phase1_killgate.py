#!/usr/bin/env python3
"""Rung 25 Phase 1 Kill Gate — Martingale Residual, Unbiased Sibling-Diff MSE & Residual Model Gate.

Joint Fable + Astra 6.3 kill gate on the shared-prefix pure-terminal + waypoint dataset
BEFORE committing full Gen-13 training compute:
  1. Martingale residual audit: E[z_term - y] (game-clustered 2*SE) across bag_bin x lead_bin
     for y in {root_as12, l2, l4, l6, q11_4ply}.
  2. Unbiased split-half absolute WP MSE and sibling-difference MSE:
       MSE_D(y) = E[(D_y - D_z^(1)) * (D_y - D_z^(2))]
     comparing C0 (q11_4ply) vs C1 (l4, AS4+preserve) vs l2/l6/root_as12, plus exact
     within-root across-world correlation rho(D_Y, D_L4) for Astra's multi-fidelity formula.
  3. Fable's Residual Model Kill Gate (r_hat(s,a) vs Platt-only per-stratum constant offset):
     Trains a zero-init 4L160 afterstate residual model r_hat(s,a) on train shards (w0..w6)
     to predict (z_term - l4) and (z_term - root_as12) by MSE, early-stopped on held-out w7,
     and checks whether r_hat beats Platt-only on BOTH held-out WP MSE AND unbiased split-half
     sibling-difference MSE (where constant offsets cancel identically!).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from zeroberry.env import AfterstatePool, GameContext  # noqa: E402
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet  # noqa: E402
from zeroberry.models.qnet import encode_bonus_types  # noqa: E402


def _bag_bin_arr(bag: np.ndarray) -> np.ndarray:
    out = np.empty(bag.shape[0], dtype=object)
    out[bag <= 14] = "bag_1_14"
    out[(bag >= 15) & (bag <= 28)] = "bag_15_28"
    out[(bag >= 29) & (bag <= 49)] = "bag_29_49"
    out[bag >= 50] = "bag_50_plus"
    return out


def _lead_bin_arr(lead: np.ndarray) -> np.ndarray:
    out = np.empty(lead.shape[0], dtype=object)
    out[lead < -25] = "behind_lt_m25"
    out[(lead >= -25) & (lead <= 25)] = "close_m25_p25"
    out[lead > 25] = "ahead_gt_p25"
    return out


def _game_clustered_mean_se(gids: np.ndarray, vals: np.ndarray) -> tuple[float, float, float]:
    """Mean and game-clustered SE over roots (vals[N])."""
    if vals.size == 0:
        return 0.0, 0.0, 0.0
    uniq, inv = np.unique(gids, return_inverse=True)
    g_sum = np.bincount(inv, weights=vals)
    g_cnt = np.bincount(inv).astype(np.float64)
    mean = float(vals.mean())
    if uniq.size < 2:
        return mean, 0.0, 0.0
    # Ratio-estimator clustered SE: var(sum_g (S_g - mean * n_g)) / (sum n_g)^2
    resid = g_sum - mean * g_cnt
    g_n = uniq.size
    se = math.sqrt(float(np.sum(resid * resid)) * (g_n / (g_n - 1.0))) / float(vals.size)
    z = mean / se if se > 1e-12 else 0.0
    return mean, se, z


def _wdl_to_wp(wdl: np.ndarray) -> np.ndarray:
    return wdl[..., 2].astype(np.float64) + 0.5 * wdl[..., 1].astype(np.float64)


def _eval_predictors_on_shard(
    d: dict[str, np.ndarray],
    preds: dict[str, np.ndarray],  # name -> [N, K] WP prediction
    mask_roots: np.ndarray | None = None,
) -> dict[str, Any]:
    N, K = d["num_cands"].shape[0], d["move_type"].shape[1]
    if mask_roots is None:
        mask_roots = np.ones(N, dtype=bool)
    idx = np.flatnonzero(mask_roots)
    if idx.size == 0:
        return {}
    gids = d["game_id"][idx]
    nc = d["num_cands"][idx]
    wp_w = d["wp_term_worlds"][idx].astype(np.float64)  # [M, K, R]
    R = wp_w.shape[2]
    half = R // 2
    z1 = wp_w[:, :, :half].mean(axis=2)  # [M, K]
    z2 = wp_w[:, :, half : 2 * half].mean(axis=2)  # [M, K]
    z_all = wp_w.mean(axis=2)

    valid = np.arange(K)[None, :] < nc[:, None]  # [M, K]
    out: dict[str, Any] = {"n_roots": int(idx.size), "n_games": int(np.unique(gids).size)}
    for name, y_full in preds.items():
        y = y_full[idx].astype(np.float64)
        # Per-root averages over valid candidates
        res_root = np.zeros(idx.size, dtype=np.float64)
        unb_abs_mse = np.zeros(idx.size, dtype=np.float64)
        unb_sib_mse = np.zeros(idx.size, dtype=np.float64)
        raw_abs_mse = np.zeros(idx.size, dtype=np.float64)
        for i in range(idx.size):
            c = int(nc[i])
            if c < 2:
                continue
            yi = y[i, :c]
            z1i = z1[i, :c]
            z2i = z2[i, :c]
            zai = z_all[i, :c]
            res_root[i] = float(np.mean(zai - yi))
            raw_abs_mse[i] = float(np.mean((yi - zai) ** 2))
            unb_abs_mse[i] = float(np.mean((yi - z1i) * (yi - z2i)))
            # Sibling differences vs cand 0 (or all pairs: mean_{a!=b} (d_y - d_z1)*(d_y - d_z2))
            dy = yi[:, None] - yi[None, :]
            dz1 = z1i[:, None] - z1i[None, :]
            dz2 = z2i[:, None] - z2i[None, :]
            off = ~np.eye(c, dtype=bool)
            unb_sib_mse[i] = float(np.mean((dy[off] - dz1[off]) * (dy[off] - dz2[off])))

        rm, rse, rz = _game_clustered_mean_se(gids, res_root)
        am, ase, _ = _game_clustered_mean_se(gids, unb_abs_mse)
        sm, sse, _ = _game_clustered_mean_se(gids, unb_sib_mse)
        out[name] = {
            "martingale_z_minus_y_bps": round(rm * 1e4, 2),
            "martingale_se_bps": round(rse * 1e4, 2),
            "martingale_z": round(rz, 2),
            "unb_abs_mse_x1e4": round(am * 1e4, 4),
            "unb_abs_se_x1e4": round(ase * 1e4, 4),
            "unb_sib_mse_x1e4": round(sm * 1e4, 4),
            "unb_sib_se_x1e4": round(sse * 1e4, 4),
            "unb_sib_rmse_bps": round(math.sqrt(max(sm, 0.0)) * 1e4, 2),
        }
    return out


def _within_root_cov_stats(d: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, float]:
    """Measure within-root across-world variance & correlation of sibling diffs (D_Y vs D_L4)."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {}
    nc = d["num_cands"][idx]
    wt = d["wp_term_worlds"][idx].astype(np.float64)  # [M, K, R]
    wl = d["wp_l4_worlds"][idx].astype(np.float64)
    var_y_list, var_l_list, cov_yl_list = [], [], []
    for i in range(idx.size):
        c = int(nc[i])
        if c < 2:
            continue
        # Differences relative to cand 0 across R worlds
        dy = wt[i, 1:c, :] - wt[i, 0:1, :]  # [c-1, R]
        dl = wl[i, 1:c, :] - wl[i, 0:1, :]
        dy_c = dy - dy.mean(axis=1, keepdims=True)
        dl_c = dl - dl.mean(axis=1, keepdims=True)
        R = dy.shape[1]
        var_y_list.append(float(np.mean(np.sum(dy_c * dy_c, axis=1) / max(R - 1, 1))))
        var_l_list.append(float(np.mean(np.sum(dl_c * dl_c, axis=1) / max(R - 1, 1))))
        cov_yl_list.append(float(np.mean(np.sum(dy_c * dl_c, axis=1) / max(R - 1, 1))))
    vy = float(np.mean(var_y_list))
    vl = float(np.mean(var_l_list))
    cyl = float(np.mean(cov_yl_list))
    rho = cyl / math.sqrt(max(vy * vl, 1e-12))
    beta_star = cyl / max(vl, 1e-12)
    return {
        "n_roots": int(idx.size),
        "within_var_dy": round(vy, 6),
        "within_sd_dy_bps": round(math.sqrt(max(vy, 0.0)) * 1e4, 1),
        "within_var_dl4": round(vl, 6),
        "within_sd_dl4_bps": round(math.sqrt(max(vl, 0.0)) * 1e4, 1),
        "within_rho_dy_dl4": round(rho, 4),
        "beta_star": round(beta_star, 4),
        "var_reduction_frac": round(rho * rho, 4),
    }


def _train_residual_model_gate(
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    target_mode: str,  # "z_minus_l4" or "z_minus_root"
    device: torch.device,
    epochs: int = 3,
    batch_roots: int = 64,
    lr: float = 3e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train a 4L160 zero-init afterstate residual model r_hat(s,a) by pure MSE, return val preds [N_val, K]."""
    ctx = GameContext()
    pool = AfterstatePool(ctx, num_threads=16)
    bonus = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    # Warm-start trunk from 4L160 AS model, replace final head with zero-init scalar residual!
    ckpt = torch.load(
        str(ROOT / "artifacts/weights/v1.5/nwl23/zeroberry-as-4l160-1.3m.pt"),
        map_location="cpu",
        weights_only=False,
    )
    mcfg = AfterstateModelConfig.from_dict(ckpt["model_config"])
    model = ZeroBerryASNet(
        config=mcfg,
        bonus_types=bonus,
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    # Attach a clean zero-init residual linear head on top of spread head input (or reuse spread_head zero-init!)
    # Exact zero-init: zero out spread_head's final linear layer so step-0 residual == 0.0 everywhere!
    # We use spread_head's raw output (without residual lead_after) by overriding forward? Easier:
    # Wrap ZeroBerryASNet with a tiny residual MLP reading (wdl_logits, spread_pred, opp_reply_pred)? NO —
    # we want FULL representation learning across all 4 layers! Zero-init wdl_head -> take [:, 0] as r_hat!
    nn.init.zeros_(model.wdl_head.weight)
    nn.init.zeros_(model.wdl_head.bias)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def _build_batch(d: dict[str, np.ndarray], r_idx: np.ndarray) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        B = int(r_idx.size)
        K = int(d["move_type"].shape[1])
        nc = d["num_cands"][r_idx]
        p_idx_list, j_idx_list = [], []
        for bi in range(B):
            c = int(nc[bi])
            for j in range(c):
                p_idx_list.append(bi)
                j_idx_list.append(j)
        p_arr = np.asarray(p_idx_list, dtype=np.int32)
        j_arr = np.asarray(j_idx_list, dtype=np.int32)
        M = p_arr.size

        pre_bt = d["board_tiles"][r_idx]
        pre_bb = d["board_is_blank"][r_idx]
        mt = d["move_type"][r_idx][p_arr, j_arr]
        rw = d["row"][r_idx][p_arr, j_arr]
        cl = d["col"][r_idx][p_arr, j_arr]
        dr = d["dir"][r_idx][p_arr, j_arr]
        tl = d["tiles_length"][r_idx][p_arr, j_arr]
        ti = d["tiles"][r_idx][p_arr, j_arr]
        tb = d["tile_is_blank"][r_idx][p_arr, j_arr]

        as_v = pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=p_arr,
            move_type=mt,
            row=rw,
            col=cl,
            direction=dr,
            tiles_length=tl,
            tiles=ti,
            tile_is_blank=tb,
            copy_output=False,
        )
        # Compute exact post-move public scalars & unseen counts
        # scalars layout: [0=my_score, 1=opp_score, 2=bag_size, 3=opp_rack_size, 4=consec_scoreless, 5=turn_number]
        sc_pre = d["scalars"][r_idx][p_arr]
        ms = d["score"][r_idx][p_arr, j_arr].astype(np.int32)
        tp = d["tiles_played"][r_idx][p_arr, j_arr].astype(np.int32)
        bg_flag = d["is_bingo"][r_idx][p_arr, j_arr].astype(np.int32)
        lv = d["leave_counts"][r_idx][p_arr, j_arr]
        unseen = d["unseen_counts"][r_idx][p_arr].copy()
        rack = d["my_rack"][r_idx][p_arr]
        ex_m = mt == 1
        if np.any(ex_m):
            ret = rack[ex_m].astype(np.int16) - lv[ex_m].astype(np.int16)
            unseen[ex_m] = np.clip(unseen[ex_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

        # Target residual: z_term - base_pred
        z_wp = _wdl_to_wp(d["sim_wdl"][r_idx][p_arr, j_arr])
        if target_mode == "z_minus_l4":
            b_wp = _wdl_to_wp(d["sim_wdl_l4"][r_idx][p_arr, j_arr])
        else:
            b_wp = d["root_as12_wp"][r_idx][p_arr, j_arr].astype(np.float64)
        targ = (z_wp - b_wp).astype(np.float32)

        tensors = {
            "board_tiles": torch.from_numpy(as_v.board_tiles.copy()).to(device=device, dtype=torch.long),
            "board_is_blank": torch.from_numpy(as_v.board_is_blank.copy()).to(device=device, dtype=torch.float32),
            "newly_placed": torch.from_numpy(as_v.newly_placed.copy()).to(device=device, dtype=torch.float32),
            "cross_sets": torch.from_numpy(as_v.cross_sets.copy()).to(device=device, dtype=torch.int32),
            "cross_scores": torch.from_numpy(as_v.cross_scores.copy()).to(device=device, dtype=torch.float32),
            "anchors": torch.from_numpy(as_v.anchors.copy()).to(device=device, dtype=torch.float32),
            "leave_counts": torch.from_numpy(lv.copy()).to(device=device, dtype=torch.float32),
            "unseen_counts": torch.from_numpy(unseen.copy()).to(device=device, dtype=torch.float32),
            "pre_scalars": torch.from_numpy(sc_pre.astype(np.float32)).to(device),
            "move_type": torch.from_numpy(mt.astype(np.int64)).to(device),
            "move_score": torch.from_numpy(ms.astype(np.float32)).to(device),
            "tiles_played": torch.from_numpy(tp.astype(np.float32)).to(device),
            "is_bingo": torch.from_numpy(bg_flag.astype(np.float32)).to(device),
        }
        return tensors, torch.from_numpy(targ).to(device), torch.from_numpy(b_wp.astype(np.float32)).to(device), p_arr, j_arr

    @torch.no_grad()
    def _eval_val() -> tuple[np.ndarray, float]:
        model.eval()
        N_v, K_v = val_data["num_cands"].shape[0], val_data["move_type"].shape[1]
        out_r = np.zeros((N_v, K_v), dtype=np.float32)
        tot_sq = 0.0
        tot_n = 0
        for st in range(0, N_v, batch_roots):
            r_idx = np.arange(st, min(st + batch_roots, N_v), dtype=np.int64)
            tens, targ, _, p_arr, j_arr = _build_batch(val_data, r_idx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wdl_l, _, _ = model(**tens)
            r_hat = wdl_l[:, 0].float()
            tot_sq += float(torch.sum((r_hat - targ) ** 2).item())
            tot_n += int(targ.numel())
            out_r[r_idx[p_arr], j_arr] = r_hat.cpu().numpy()
        return out_r, tot_sq / max(tot_n, 1)

    N_tr = train_data["num_cands"].shape[0]
    rng = np.random.default_rng(2026)
    best_val_mse = 1e9
    best_preds = np.zeros((val_data["num_cands"].shape[0], val_data["move_type"].shape[1]), dtype=np.float32)
    hist = []

    _, mse0 = _eval_val()
    hist.append({"epoch": 0, "val_mse_x1e4": round(mse0 * 1e4, 4)})
    best_val_mse = mse0

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(N_tr)
        for st in range(0, N_tr, batch_roots):
            r_idx = perm[st : st + batch_roots]
            tens, targ, _, _, _ = _build_batch(train_data, r_idx)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                wdl_l, _, _ = model(**tens)
                r_hat = wdl_l[:, 0].float()
                loss = F.mse_loss(r_hat, targ)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vp, vmse = _eval_val()
        hist.append({"epoch": ep, "val_mse_x1e4": round(vmse * 1e4, 4)})
        if vmse < best_val_mse:
            best_val_mse = vmse
            best_preds = vp.copy()
        print(f"  [r_hat {target_mode}] ep={ep} val_mse_x1e4={vmse*1e4:.4f} (best={best_val_mse*1e4:.4f})", flush=True)

    return best_preds, {"history": hist, "best_val_mse_x1e4": round(best_val_mse * 1e4, 4)}


def _load_concat(paths: list[str]) -> dict[str, np.ndarray]:
    arrs: dict[str, list[np.ndarray]] = {}
    for p in paths:
        with np.load(p) as z:
            for k in z.files:
                if k.startswith("meta_"):
                    continue
                arrs.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v, axis=0) for k, v in arrs.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="artifacts/selfplay_data/r25_shared_prefix_pilot")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", type=str, default="runs/r25-midgame-autopsy/phase1_killgate.json")
    args = ap.parse_args()

    shards = sorted(glob.glob(f"{args.data_dir}/r25_shared_w*.npz"))
    assert len(shards) >= 2, f"Need >=2 shards, got {shards}"
    train_shards = shards[:-1]
    val_shards = shards[-1:]
    print(f"Train shards ({len(train_shards)}): {train_shards[0]}..{train_shards[-1]}")
    print(f"Val shard (100% game-disjoint): {val_shards[0]}")

    t0 = time.perf_counter()
    tr = _load_concat(train_shards)
    va = _load_concat(val_shards)
    # Verify strict game disjointness!
    overlap = np.intersect1d(tr["game_id"], va["game_id"])
    assert overlap.size == 0, f"Game ID leak between train and val: {overlap.size}"
    print(f"Loaded train={tr['num_cands'].shape[0]:,} roots, val={va['num_cands'].shape[0]:,} roots (0 game overlap)")

    # Fit Platt-only per-(bag_bin, lead_bin) constant offset on TRAIN ONLY
    tr_bag = tr["scalars"][:, 2].astype(np.int32)
    tr_lead = tr["scalars"][:, 0].astype(np.int32) - tr["scalars"][:, 1].astype(np.int32)
    va_bag = va["scalars"][:, 2].astype(np.int32)
    va_lead = va["scalars"][:, 0].astype(np.int32) - va["scalars"][:, 1].astype(np.int32)
    tr_bb = _bag_bin_arr(tr_bag)
    tr_lb = _lead_bin_arr(tr_lead)
    va_bb = _bag_bin_arr(va_bag)
    va_lb = _lead_bin_arr(va_lead)

    z_tr = _wdl_to_wp(tr["sim_wdl"])
    l4_tr = _wdl_to_wp(tr["sim_wdl_l4"])
    r0_tr = tr["root_as12_wp"].astype(np.float64)
    nc_tr = tr["num_cands"]

    l4_va = _wdl_to_wp(va["sim_wdl_l4"])
    l2_va = _wdl_to_wp(va["sim_wdl_l2"])
    l6_va = _wdl_to_wp(va["sim_wdl_l6"])
    q11_va = _wdl_to_wp(va["sim_wdl_q11"])
    r0_va = va["root_as12_wp"].astype(np.float64)

    platt_l4_va = l4_va.copy()
    platt_r0_va = r0_va.copy()
    offsets: dict[str, dict[str, float]] = {}
    for bb in ("bag_1_14", "bag_15_28", "bag_29_49", "bag_50_plus"):
        for lb in ("behind_lt_m25", "close_m25_p25", "ahead_gt_p25"):
            m_tr = (tr_bb == bb) & (tr_lb == lb)
            m_va = (va_bb == bb) & (va_lb == lb)
            if not np.any(m_tr):
                continue
            v_tr = np.arange(z_tr.shape[1])[None, :] < nc_tr[m_tr, None]
            off_l4 = float(np.mean((z_tr[m_tr] - l4_tr[m_tr])[v_tr]))
            off_r0 = float(np.mean((z_tr[m_tr] - r0_tr[m_tr])[v_tr]))
            offsets[f"{bb}__{lb}"] = {"z_m_l4_bps": round(off_l4 * 1e4, 1), "z_m_root_bps": round(off_r0 * 1e4, 1)}
            platt_l4_va[m_va] = np.clip(l4_va[m_va] + off_l4, 0.0, 1.0)
            platt_r0_va[m_va] = np.clip(r0_va[m_va] + off_r0, 0.0, 1.0)

    # Train Fable's zero-init residual models r_hat(s,a) on GPU 0
    device = torch.device("cuda:0")
    print("\n--- Training r_hat(s,a) on z_term - l4 ---")
    rhat_l4_va, rhat_l4_info = _train_residual_model_gate(tr, va, "z_minus_l4", device, epochs=args.epochs)
    print("\n--- Training r_hat(s,a) on z_term - root_as12 ---")
    rhat_r0_va, rhat_r0_info = _train_residual_model_gate(tr, va, "z_minus_root", device, epochs=args.epochs)

    preds = {
        "root_as12": r0_va,
        "root_platt": platt_r0_va,
        "root_plus_rhat": np.clip(r0_va + rhat_r0_va, 0.0, 1.0),
        "c0_q11_4ply": q11_va,
        "c1_as4_l2": l2_va,
        "c1_as4_l4": l4_va,
        "c1_as4_l6": l6_va,
        "l4_platt": platt_l4_va,
        "l4_plus_rhat": np.clip(l4_va + rhat_l4_va, 0.0, 1.0),
    }

    report: dict[str, Any] = {
        "wall_sec": round(time.perf_counter() - t0, 1),
        "train_roots": int(tr["num_cands"].shape[0]),
        "val_roots": int(va["num_cands"].shape[0]),
        "train_platt_offsets": offsets,
        "rhat_l4_train": rhat_l4_info,
        "rhat_root_train": rhat_r0_info,
        "slices": {},
        "within_root_cov": {},
    }

    slices = {
        "ALL": np.ones(va["num_cands"].shape[0], dtype=bool),
        "mid_ge15": va_bag >= 15,
        "bag_1_14": va_bb == "bag_1_14",
        "bag_15_28": va_bb == "bag_15_28",
        "bag_29_49": va_bb == "bag_29_49",
        "bag_50_plus": va_bb == "bag_50_plus",
        "mid_ahead_gt_p25": (va_bag >= 15) & (va_lb == "ahead_gt_p25"),
        "mid_close_m25_p25": (va_bag >= 15) & (va_lb == "close_m25_p25"),
        "mid_behind_lt_m25": (va_bag >= 15) & (va_lb == "behind_lt_m25"),
    }
    for sname, smask in slices.items():
        report["slices"][sname] = _eval_predictors_on_shard(va, preds, smask)
        report["within_root_cov"][sname] = _within_root_cov_stats(va, smask)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))

    print(f"\n=== KILL GATE COMPLETE in {report['wall_sec']:.1f}s -> {out_p} ===")
    for sname in ("mid_ge15", "bag_15_28", "bag_29_49", "bag_50_plus", "mid_ahead_gt_p25", "mid_behind_lt_m25", "bag_1_14"):
        sl = report["slices"][sname]
        cov = report["within_root_cov"][sname]
        print(f"\n--- {sname} (n_roots={sl['n_roots']}, rho_dy_dl4={cov.get('within_rho_dy_dl4', 0):.3f}) ---")
        for pname in ("root_as12", "root_platt", "root_plus_rhat", "c0_q11_4ply", "c1_as4_l2", "c1_as4_l4", "c1_as4_l6", "l4_platt", "l4_plus_rhat"):
            st = sl[pname]
            print(
                f"  {pname:15s} | E[z-y]={st['martingale_z_minus_y_bps']:+6.1f}±{2*st['martingale_se_bps']:4.1f} (z={st['martingale_z']:+5.1f}) | "
                f"unb_abs_MSE={st['unb_abs_mse_x1e4']:7.3f} | unb_sib_MSE={st['unb_sib_mse_x1e4']:7.3f}±{2*st['unb_sib_se_x1e4']:5.3f} (RMSE={st['unb_sib_rmse_bps']:5.1f} bps)"
            )


if __name__ == "__main__":
    main()
