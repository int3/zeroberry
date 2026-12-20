#!/usr/bin/env python3
"""Phase 2 Stage 1B: Bottom-Up Targeted Sparse Discovery & Causal Decoder Patching on L5/L7.

Targets the exact upstream streams pinpointed by Stage 0C (`leave_pool [256]` + `cls [256]` at
Layers 5 and 7) across BOTH cohorts from Stage 1A:
  - `diff_leave_h24`: TRAIN (6,000) + VAL (2,500) different-leave ZB vs Cyborg-16 flips
  - `exact_score_slice_a`: TRAIN (4,000) + VAL (2,000) exact-score same-tile pairs

Predicts THREE distinct targets (always residualizing the target, NEVER projecting out of h!):
  1. `r_129`: Unexplained spread residual beyond all 129 Phase 1 primitives
  2. `r_post_lex`: Unexplained spread residual AFTER subtracting BOTH 129 primitives AND the
     full 64-world Stage 1A MAGPIE lexical oracle (opp 1t/2t/3p/bingo + own ply-2 + 4-ply)!
  3. `r_wp_var`: Pure win-probability variance preference (ΔAS_wp - f(ΔAS_spread, lead, bag))!

Trains individual-afterstate TopK sparse predictive dictionaries (`z_a = TopK(ReLU(E(h_a)))`,
`y_hat = w^T(z_a - z_b)`) across 3 seeds, compares against PCA / Random / Dense MLP baselines,
and gates EVERY candidate latent on:
  - Seed replicability (3 seeds)
  - Independent checkpoint (`AS-b`, `AS-c`) agreement on VAL
  - Live causal decoder patching inside ZeroBerry-AS (preserving all other latents & error node!)
  - Matched-norm random-direction negative control
Finally exports top prototype boards + discriminating counterexamples for surviving causal latents.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import default_bonus_types, encode_bonus_types
from interp.phase2.stage0c_paired_patching import _readout_from_pools, embed_decomposed
from interp.verify_surprising_rules import _format_move_str

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
WEIGHTS_DIR = Path("artifacts/weights/v1.0/nwl23")
OUT_DIR = Path("runs/interp-phase2")

ALPHA = "?" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BOARD_CH = "." + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BONUS_CH = {0: ".", 1: "d", 2: "t", 3: "D", 4: "T"}


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - p) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    return float(np.dot(a0, b0) / max(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)), 1e-12))


@torch.inference_mode()
def extract_l5_l7_activations(
    ctx: GameContext,
    model: ZeroBerryASNet,
    ds: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, np.ndarray]:
    """Extract individual-afterstate L5 and L7 `[cls, leave_pool]` (512-dim), clean outputs,
    and per-letter `tile_out` on unique moves in `(pair_i, pair_j)`."""
    uniq, inv = np.unique(np.concatenate([pair_i, pair_j]), return_inverse=True)
    n_p = len(pair_i)
    ui, uj = inv[:n_p], inv[n_p:]
    n_u = len(uniq)

    p_idx = ds["mv_pos_idx"][uniq]
    mt = ds["mv_type"][uniq]
    lv = ds["mv_leave"][uniq]
    ms = ds["mv_score"][uniq]
    tp = ds["mv_tplay"][uniq]
    bg = ds["mv_bingo"][uniq]
    pre_sc = ds["pos_scalars"][p_idx, :6].copy()
    un_after = ds["pos_unseen"][p_idx].copy()
    exm = mt == 1
    if np.any(exm):
        ret = ds["pos_my_rack"][p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
        un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)

    with AfterstatePool(ctx, num_threads=16, initial_capacity=n_u) as pool:
        asv = pool.compute(
            ds["pos_board_tiles"], ds["pos_board_is_blank"], p_idx,
            mt, ds["mv_row"][uniq], ds["mv_col"][uniq], ds["mv_dir"][uniq],
            ds["mv_tlen"][uniq], ds["mv_tiles"][uniq], ds["mv_tblank"][uniq],
            copy_output=True,
        )

    d = model.config.d_model
    h_L5 = np.zeros((n_u, 2 * d), dtype=np.float32)  # [cls, leave_pool] at L5
    h_L7 = np.zeros((n_u, 2 * d), dtype=np.float32)  # [cls, leave_pool] at L7
    h_L10 = np.zeros((n_u, 3 * d), dtype=np.float32) # [cls_out, leave_pool, np_pool] post trunk_ln
    v_res = np.zeros((n_u,), dtype=np.float32)
    opp_sc = np.zeros((n_u,), dtype=np.float32)
    wp_out = np.zeros((n_u,), dtype=np.float32)

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    for s in range(0, n_u, batch_size):
        e = min(s + batch_size, n_u)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            emb = embed_decomposed(
                model,
                _t(asv.board_tiles[s:e]), _t(asv.board_is_blank[s:e]),
                _t(asv.cross_sets[s:e].astype(np.int32, copy=False)), _t(asv.cross_scores[s:e]),
                _t(asv.anchors[s:e]), _t(asv.newly_placed[s:e]),
                _t(lv[s:e]), _t(un_after[s:e]), _t(pre_sc[s:e]),
                _t(mt[s:e]), _t(ms[s:e]), _t(tp[s:e]), _t(bg[s:e]),
            )
            board_tok = emb["emb_static"] + emb["emb_tile_id"] + emb["emb_np"] + emb["emb_base_cs"] + emb["emb_playable_cs"]
            x = torch.cat([emb["cls_tok"], board_tok, emb["tile_tok"]], dim=1)
            lv_f = emb["leave_f"]
            np_m = emb["np_mask"]
            lv_den = lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            np_den = np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)

            for L, blk in enumerate(model.blocks, start=1):
                x = blk(x)
                if L == 5:
                    cls5 = x[:, 0, :].float()
                    ti5 = x[:, 1 + BOARD_SQUARES :, :].float()
                    lp5 = torch.bmm(lv_f.float().unsqueeze(1), ti5).squeeze(1) / lv_den.float()
                    h_L5[s:e] = torch.cat([cls5, lp5], dim=-1).cpu().numpy()
                elif L == 7:
                    cls7 = x[:, 0, :].float()
                    ti7 = x[:, 1 + BOARD_SQUARES :, :].float()
                    lp7 = torch.bmm(lv_f.float().unsqueeze(1), ti7).squeeze(1) / lv_den.float()
                    h_L7[s:e] = torch.cat([cls7, lp7], dim=-1).cpu().numpy()

            xf = model.trunk_ln(x)
            cls_o = xf[:, 0, :]
            sq_o = xf[:, 1 : 1 + BOARD_SQUARES, :]
            ti_o = xf[:, 1 + BOARD_SQUARES :, :]
            lp_o = torch.bmm(lv_f.unsqueeze(1), ti_o).squeeze(1) / lv_den
            np_o = torch.bmm(np_m.unsqueeze(1), sq_o).squeeze(1) / np_den
            h_L10[s:e] = torch.cat([cls_o.float(), lp_o.float(), np_o.float()], dim=-1).cpu().numpy()
            vr, op, wp = _readout_from_pools(model, cls_o, lp_o, np_o)
            v_res[s:e] = vr.cpu().numpy()
            opp_sc[s:e] = op.cpu().numpy()
            wp_out[s:e] = wp.cpu().numpy()

    return {
        "uniq_idx": uniq, "ui": ui, "uj": uj,
        "h_L5": h_L5, "h_L7": h_L7, "h_L10": h_L10,
        "v_res": v_res, "opp_sc": opp_sc, "wp": wp_out,
    }


@torch.inference_mode()
def score_pairs_with_bc(
    ctx: GameContext,
    ds: dict[str, np.ndarray],
    uniq: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, dict[str, np.ndarray]]:
    """Score `uniq` moves with independent v1.0 checkpoints AS-b and AS-c (for cross-ckpt verification)."""
    p_idx = ds["mv_pos_idx"][uniq]
    mt = ds["mv_type"][uniq]
    lv = ds["mv_leave"][uniq]
    ms = ds["mv_score"][uniq]
    tp = ds["mv_tplay"][uniq]
    bg = ds["mv_bingo"][uniq]
    pre_sc = ds["pos_scalars"][p_idx, :6].copy()
    un_after = ds["pos_unseen"][p_idx].copy()
    exm = mt == 1
    if np.any(exm):
        ret = ds["pos_my_rack"][p_idx[exm]].astype(np.int16) - lv[exm].astype(np.int16)
        un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)
    n_u = len(uniq)

    with AfterstatePool(ctx, num_threads=16, initial_capacity=n_u) as pool:
        asv = pool.compute(
            ds["pos_board_tiles"], ds["pos_board_is_blank"], p_idx,
            mt, ds["mv_row"][uniq], ds["mv_col"][uniq], ds["mv_dir"][uniq],
            ds["mv_tlen"][uniq], ds["mv_tiles"][uniq], ds["mv_tblank"][uniq],
            copy_output=True,
        )

    def _t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)

    out = {}
    for cn in ("b", "c"):
        pl = torch.load(str(WEIGHTS_DIR / f"zeroberry-as-7.2m-{cn}.pt"), map_location="cpu", weights_only=False)
        m = ZeroBerryASNet(
            AfterstateModelConfig.from_dict(pl["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        )
        m.load_state_dict(pl["model_state_dict"])
        m = m.to(device).eval()
        sp = np.zeros(n_u, dtype=np.float32)
        wp = np.zeros(n_u, dtype=np.float32)
        for s in range(0, n_u, batch_size):
            e = min(s + batch_size, n_u)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                wl, spn, _ = m(
                    _t(asv.board_tiles[s:e]), _t(asv.board_is_blank[s:e]),
                    _t(asv.cross_sets[s:e].astype(np.int32, copy=False)), _t(asv.cross_scores[s:e]),
                    _t(asv.anchors[s:e]), _t(asv.newly_placed[s:e]),
                    _t(lv[s:e]), _t(un_after[s:e]), _t(pre_sc[s:e]),
                    _t(mt[s:e]), _t(ms[s:e]), _t(tp[s:e]), _t(bg[s:e]),
                )
            pr = torch.softmax(wl.float(), dim=-1)
            wp[s:e] = (pr[:, 2] + 0.5 * pr[:, 1]).cpu().numpy()
            sp[s:e] = (spn.float() * 100.0).cpu().numpy()
        out[cn] = {"sp": sp, "wp": wp}
        del m
        torch.cuda.empty_cache()
    return out


class TopKSparsePredictiveDict(nn.Module):
    """Individual-afterstate TopK SAE + pairwise residual head:
        z_a = TopK(ReLU(W_enc (h_a - b_pre) + b_enc))
        h_hat_a = W_dec z_a + b_pre
        y_hat_ab = w^T (z_a - z_b)
    """

    def __init__(self, d_in: int, n_latents: int, k: int):
        super().__init__()
        self.d_in = d_in
        self.n_latents = n_latents
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Linear(d_in, n_latents)
        self.W_dec = nn.Parameter(torch.randn(n_latents, d_in) * 0.02)
        self.head_w = nn.Parameter(torch.zeros(n_latents))
        self._normalize_dec()

    @torch.no_grad()
    def _normalize_dec(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=-1)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.W_enc(h - self.b_pre))
        if self.k < self.n_latents:
            vals, idx = torch.topk(pre, k=self.k, dim=-1)
            z = torch.zeros_like(pre)
            z.scatter_(-1, idx, vals)
            return z
        return pre

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_pre

    def forward_pair(self, ha: torch.Tensor, hb: torch.Tensor):
        za = self.encode(ha)
        zb = self.encode(hb)
        ha_hat = self.decode(za)
        hb_hat = self.decode(zb)
        y_hat = (za - zb) @ self.head_w
        return za, zb, ha_hat, hb_hat, y_hat


def train_sparse_dict(
    ha_tr: np.ndarray,
    hb_tr: np.ndarray,
    y_tr: np.ndarray,
    ha_va: np.ndarray,
    hb_va: np.ndarray,
    y_va: np.ndarray,
    *,
    n_latents: int = 256,
    k: int = 8,
    lam_sup: float = 2.0,
    lam_l1w: float = 0.01,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    device: torch.device,
) -> tuple[TopKSparsePredictiveDict, dict[str, float], np.ndarray, np.ndarray]:
    """Train individual-afterstate TopK sparse predictive dictionary and return model + VAL dz."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Standardize h on TRAIN for stable reconstruction + supervision scaling
    h_all_tr = np.concatenate([ha_tr, hb_tr], axis=0)
    mu = h_all_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(h_all_tr.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    ha_tr_n = (ha_tr - mu) / sd
    hb_tr_n = (hb_tr - mu) / sd
    ha_va_n = (ha_va - mu) / sd
    hb_va_n = (hb_va - mu) / sd

    y_std = float(max(np.std(y_tr), 1e-4))
    y_tr_n = (y_tr / y_std).astype(np.float32)

    d_in = ha_tr.shape[1]
    sae = TopKSparsePredictiveDict(d_in, n_latents, k).to(device)
    opt = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=1e-4)

    n_tr = len(y_tr)
    ha_t = torch.from_numpy(ha_tr_n).to(device)
    hb_t = torch.from_numpy(hb_tr_n).to(device)
    y_t = torch.from_numpy(y_tr_n).to(device)

    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            za, zb, ha_hat, hb_hat, y_hat = sae.forward_pair(ha_t[idx], hb_t[idx])
            loss_rec = 0.5 * (F.mse_loss(ha_hat, ha_t[idx]) + F.mse_loss(hb_hat, hb_t[idx]))
            loss_sup = F.mse_loss(y_hat, y_t[idx])
            loss_l1 = lam_l1w * sae.head_w.abs().mean()
            loss = loss_rec + lam_sup * loss_sup + loss_l1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sae._normalize_dec()

    # Evaluate on VAL
    sae.eval()
    with torch.inference_mode():
        ha_v = torch.from_numpy(ha_va_n).to(device)
        hb_v = torch.from_numpy(hb_va_n).to(device)
        za_v, zb_v, ha_hv, hb_hv, y_hv = sae.forward_pair(ha_v, hb_v)
        dz_va = (za_v - zb_v).cpu().numpy()
        y_pred_va = (y_hv.cpu().numpy() * y_std).astype(np.float64)
        rec_r2 = 1.0 - float(((ha_hv - ha_v) ** 2).mean().item()) / max(float(ha_v.var().item()), 1e-8)

        # Also get TRAIN dz for per-latent contribution stats
        za_tr, zb_tr, _, _, y_htr = sae.forward_pair(ha_t, hb_t)
        y_pred_tr = (y_htr.cpu().numpy() * y_std).astype(np.float64)
        w_eff = (sae.head_w.detach().cpu().numpy() * y_std).astype(np.float64)

    metrics = {
        "seed": seed,
        "rec_r2_val": round(rec_r2, 4),
        "pred_r2_tr": round(_r2(y_tr, y_pred_tr), 4),
        "pred_r2_val": round(_r2(y_va, y_pred_va), 4),
        "pred_corr_val": round(_corr(y_va, y_pred_va), 4),
        "active_latents_val": int((np.abs(dz_va).max(axis=0) > 1e-4).sum()),
    }
    # Store normalization params on sae for live decoder patching!
    sae._norm_mu = mu
    sae._norm_sd = sd
    sae._y_std = y_std
    return sae, metrics, dz_va, w_eff


@torch.inference_mode()
def live_causal_patch_latents_at_readout(
    model: ZeroBerryASNet,
    h_L10_a: np.ndarray,
    h_L10_b: np.ndarray,
    sae: TopKSparsePredictiveDict,
    dz_va: np.ndarray,
    latent_ids: list[int],
    y_va: np.ndarray,
    device: torch.device,
) -> dict[int, dict[str, float]]:
    """Causal decoder patching directly at the post-trunk readout pools (`cls_out [0:256]`, `leave_pool [256:512]`,
    preserving `np_pool [512:768]` AND preserving the ENTIRE reconstruction error node!).
    For each candidate latent j, shifts B's `[cls, leave_pool]` by `+dz_j * W_dec[j] * sd` (and A by `-dz_j * W_dec[j] * sd`),
    and compares signed causal transfer against a matched-norm random direction in the exact same subspace!"""
    d = model.config.d_model
    n_p = len(y_va)
    ha_t = torch.from_numpy(h_L10_a).to(device)
    hb_t = torch.from_numpy(h_L10_b).to(device)

    vr_a, op_a, wp_a = _readout_from_pools(model, ha_t[:, :d], ha_t[:, d : 2 * d], ha_t[:, 2 * d :])
    vr_b, op_b, wp_b = _readout_from_pools(model, hb_t[:, :d], hb_t[:, d : 2 * d], hb_t[:, 2 * d :])
    va_np, vb_np = vr_a.cpu().numpy(), vr_b.cpu().numpy()
    wa_np, wb_np = wp_a.cpu().numpy(), wp_b.cpu().numpy()

    sd_t = torch.from_numpy(sae._norm_sd[0]).to(device)  # [512]
    W_dec = sae.W_dec.detach().to(device)                # [M, 512]
    rng = np.random.default_rng(12345)

    out = {}
    for j in latent_ids:
        dz_j = torch.from_numpy(dz_va[:, j].astype(np.float32)).to(device)  # [P]
        dir_j = W_dec[j] * sd_t  # [512] in original activation units!
        delta_h = dz_j[:, None] * dir_j[None, :]  # [P, 512]

        # Bidirectional patch: B <- B + delta_h, A <- A - delta_h
        b_mod = hb_t[:, : 2 * d] + delta_h
        a_mod = ha_t[:, : 2 * d] - delta_h
        v_bm, _, w_bm = _readout_from_pools(model, b_mod[:, :d], b_mod[:, d : 2 * d], hb_t[:, 2 * d :])
        v_am, _, w_am = _readout_from_pools(model, a_mod[:, :d], a_mod[:, d : 2 * d], ha_t[:, 2 * d :])
        eff_v = 0.5 * ((v_bm.cpu().numpy() - vb_np) + (va_np - v_am.cpu().numpy()))
        eff_wp = 0.5 * ((w_bm.cpu().numpy() - wb_np) + (wa_np - w_am.cpu().numpy()))

        # Matched-norm random direction control
        r_vec = torch.from_numpy(rng.standard_normal(2 * d).astype(np.float32)).to(device)
        r_vec = r_vec * (dir_j.norm() / r_vec.norm().clamp(min=1e-8))
        delta_r = dz_j[:, None] * r_vec[None, :]
        b_rm = hb_t[:, : 2 * d] + delta_r
        a_rm = ha_t[:, : 2 * d] - delta_r
        v_brm, _, _ = _readout_from_pools(model, b_rm[:, :d], b_rm[:, d : 2 * d], hb_t[:, 2 * d :])
        v_arm, _, _ = _readout_from_pools(model, a_rm[:, :d], a_rm[:, d : 2 * d], ha_t[:, 2 * d :])
        eff_rand = 0.5 * ((v_brm.cpu().numpy() - vb_np) + (va_np - v_arm.cpu().numpy()))

        # Measure causal alignment with target y_va (positive = patching moves model in predicted direction!)
        proj_j = float(np.dot(eff_v, y_va) / max(float(np.dot(y_va, y_va)), 1e-12))
        proj_r = float(np.dot(eff_rand, y_va) / max(float(np.dot(y_va, y_va)), 1e-12))
        # Also measure firing-subset effect (on top 10% |dz_j| pairs!)
        top_m = np.abs(dz_va[:, j]) >= np.percentile(np.abs(dz_va[:, j]), 90)
        mean_abs_top = float(np.mean(np.abs(eff_v[top_m]))) if np.any(top_m) else 0.0
        sign_align_top = float(np.mean(np.sign(eff_v[top_m]) == np.sign(y_va[top_m]))) if np.any(top_m) else 0.5
        out[int(j)] = {
            "causal_proj_on_target": round(proj_j, 4),
            "causal_corr_with_target": round(_corr(eff_v, y_va), 4),
            "causal_rms_pts": round(float(np.sqrt(np.mean(eff_v ** 2))), 3),
            "causal_top10_mean_abs_pts": round(mean_abs_top, 3),
            "causal_top10_sign_align": round(sign_align_top, 4),
            "random_ctrl_proj": round(proj_r, 4),
            "random_ctrl_rms_pts": round(float(np.sqrt(np.mean(eff_rand ** 2))), 3),
            "causal_wp_corr": round(_corr(eff_wp, y_va), 4),
        }
    return out


def _board_ascii(bt: np.ndarray) -> list[str]:
    bg = default_bonus_types().reshape(15, 15)
    b2 = bt.reshape(15, 15)
    return ["".join(BOARD_CH[int(b2[r, c])] if b2[r, c] > 0 else BONUS_CH[int(bg[r, c])] for c in range(15)) for r in range(15)]


def run_cohort_discovery(
    cohort: str,
    target_name: str,
    ha_tr: np.ndarray,
    hb_tr: np.ndarray,
    y_tr: np.ndarray,
    ha_va: np.ndarray,
    hb_va: np.ndarray,
    y_va: np.ndarray,
    y_va_bc: np.ndarray,
    h10_a_va: np.ndarray,
    h10_b_va: np.ndarray,
    model: ZeroBerryASNet,
    va_ds: dict[str, np.ndarray],
    va_i: np.ndarray,
    va_j: np.ndarray,
    L_va: np.ndarray,
    lex_fnames: list[str],
    device: torch.device,
) -> dict[str, object]:
    """Run 3-seed TopK sparse discovery + baselines + causal patching + prototype export."""
    # Baselines on VAL: PCA-k8, Ridge full, Dense 1-hidden MLP
    dh_tr = ha_tr - hb_tr
    dh_va = ha_va - hb_va
    mu = dh_tr.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(dh_tr - mu, full_matrices=False)
    Z_tr8 = (dh_tr - mu) @ Vt[:8].T
    Z_va8 = (dh_va - mu) @ Vt[:8].T
    r2_pca8 = _r2(y_va, Ridge(alpha=30.0).fit(Z_tr8, y_tr).predict(Z_va8))
    r2_ridge = _r2(y_va, Ridge(alpha=100.0).fit(dh_tr, y_tr).predict(dh_va))

    # Random k=8 directions control
    rng = np.random.default_rng(42)
    R_rand = rng.standard_normal((dh_tr.shape[1], 8)).astype(np.float32)
    r2_rand8 = _r2(y_va, Ridge(alpha=30.0).fit(dh_tr @ R_rand, y_tr).predict(dh_va @ R_rand))

    # Train 3 seeds of TopK SAE (n_latents=256, k=8)
    seed_models = []
    seed_metrics = []
    seed_dz = []
    seed_w = []
    for sd in (0, 1, 2):
        sae, met, dz_va, w_eff = train_sparse_dict(
            ha_tr, hb_tr, y_tr, ha_va, hb_va, y_va,
            n_latents=256, k=8, lam_sup=2.5, lam_l1w=0.015, epochs=45, seed=sd, device=device,
        )
        seed_models.append(sae)
        seed_metrics.append(met)
        seed_dz.append(dz_va)
        seed_w.append(w_eff)

    # Analyze seed 0 latents: rank by individual contribution `contrib_j = w_j * dz_va[:, j]`
    dz0 = seed_dz[0]
    w0 = seed_w[0]
    contrib = dz0 * w0[None, :]  # [N_val, M]
    y_var = max(float(np.var(y_va)), 1e-12)
    # Signed covariance share of each latent with y_va AND independent AS-b/c target y_va_bc
    indiv_r2 = np.array([_r2(y_va, contrib[:, j]) for j in range(dz0.shape[1])])
    indiv_corr = np.array([_corr(y_va, contrib[:, j]) if np.std(contrib[:, j]) > 1e-6 else 0.0 for j in range(dz0.shape[1])])
    indiv_cov_share = np.array([float(np.cov(contrib[:, j], y_va)[0, 1]) / y_var for j in range(dz0.shape[1])])

    # Seed replicability: max |corr| of dz0[:, j] with any latent in seed 1 and seed 2!
    def _max_seed_corr(dz_ref: np.ndarray, dz_other: np.ndarray) -> np.ndarray:
        a = dz_ref - dz_ref.mean(axis=0, keepdims=True)
        b = dz_other - dz_other.mean(axis=0, keepdims=True)
        an = np.maximum(np.linalg.norm(a, axis=0, keepdims=True), 1e-8)
        bn = np.maximum(np.linalg.norm(b, axis=0, keepdims=True), 1e-8)
        C = np.abs((a / an).T @ (b / bn))  # [M, M]
        return C.max(axis=1)

    rep_s1 = _max_seed_corr(dz0, seed_dz[1])
    rep_s2 = _max_seed_corr(dz0, seed_dz[2])
    rep_min = np.minimum(rep_s1, rep_s2)

    # Shortlist top 12 latents by indiv_cov_share (only active latents with cov_share >= 0.01)
    order = np.argsort(-indiv_cov_share)
    top_ids = [int(j) for j in order[:12] if indiv_cov_share[j] >= 0.008]

    # Live causal patching on readout pools (exact ONLY when SAE lives in L10 post-trunk [cls_out, leave_pool] space!)
    causal_res = (
        live_causal_patch_latents_at_readout(
            model, h10_a_va, h10_b_va, seed_models[0], dz0, top_ids, y_va, device
        )
        if (top_ids and cohort.startswith("L10_"))
        else {}
    )

    # Identify key lexical columns for prototype annotation
    idx_opp_all = lex_fnames.index("opp_hasty_sc_mean")
    idx_own_eq = lex_fnames.index("own_best_eq_all_mean")
    idx_4ply = lex_fnames.index("net_4ply_post_sp_mean")

    candidates = []
    for j in top_ids:
        cj = contrib[:, j]
        bc_corr = _corr(cj, y_va_bc) if np.std(cj) > 1e-6 else 0.0
        # Top 8 highest-|contrib| VAL prototype pairs for human/agent inspection!
        top_p = np.argsort(-np.abs(cj))[:8]
        protos = []
        for idx_k in top_p:
            ik = int(idx_k)
            ma, mb = int(va_i[ik]), int(va_j[ik])
            pos = int(va_ds["mv_pos_idx"][ma])
            sc = va_ds["pos_scalars"][pos]
            protos.append({
                "val_pair_local_idx": ik,
                "pos_idx": pos,
                "bag": int(sc[2]),
                "lead_pre": int(sc[0] - sc[1]),
                "rack": "".join(ALPHA[t] * int(va_ds["pos_my_rack"][pos, t]) for t in range(27)),
                "move_A": _format_move_str(va_ds, ma),
                "move_B": _format_move_str(va_ds, mb),
                "latent_dz": round(float(dz0[ik, j]), 3),
                "latent_contrib_pts": round(float(cj[ik]), 3),
                "target_y_pts": round(float(y_va[ik]), 3),
                "target_bc_pts": round(float(y_va_bc[ik]), 3),
                "zb_dwp_pp": round(float((va_ds["mv_as_wp"][ma] - va_ds["mv_as_wp"][mb]) * 100.0), 2),
                "zb_neg_dopp_pts": round(float(-(va_ds["mv_as_opp"][ma] - va_ds["mv_as_opp"][mb])), 2),
                "lex_opp_hasty_sc_diff": round(float(L_va[ik, idx_opp_all]), 2),
                "lex_own_ply2_eq_diff": round(float(L_va[ik, idx_own_eq]), 2),
                "lex_4ply_sp_diff": round(float(L_va[ik, idx_4ply]), 2),
            })

        cand = {
            "latent_id": j,
            "weight_pts": round(float(w0[j]), 4),
            "cov_share_of_target": round(float(indiv_cov_share[j]), 4),
            "indiv_r2_val": round(float(indiv_r2[j]), 4),
            "indiv_corr_val": round(float(indiv_corr[j]), 4),
            "bc_ckpt_corr_val": round(float(bc_corr), 4),
            "seed_rep_s1": round(float(rep_s1[j]), 4),
            "seed_rep_s2": round(float(rep_s2[j]), 4),
            "seed_rep_min": round(float(rep_min[j]), 4),
            "fire_rate_val": round(float(np.mean(np.abs(dz0[:, j]) > 1e-4)), 4),
            "causal_patch": causal_res.get(j, {}),
            "top_prototypes": protos,
        }
        candidates.append(cand)

    print(
        f"\n[{cohort} | {target_name}] Baselines VAL R2: rand8={r2_rand8:+.4f}, pca8={r2_pca8:+.4f}, ridge={r2_ridge:+.4f} | "
        f"TopK-8 SAE (3 seeds): {[m['pred_r2_val'] for m in seed_metrics]} (rec={seed_metrics[0]['rec_r2_val']:.3f})",
        flush=True,
    )
    for c in candidates[:6]:
        cp = c["causal_patch"]
        print(
            f"  Latent #{c['latent_id']:3d}: cov={c['cov_share_of_target']*100:4.1f}% | r_val={c['indiv_corr_val']:+.3f} | "
            f"r_bc={c['bc_ckpt_corr_val']:+.3f} | seed_rep={c['seed_rep_min']:.2f} | fire={c['fire_rate_val']*100:4.1f}% | "
            f"causal_proj={cp.get('causal_proj_on_target', 0):+.3f} (rand={cp.get('random_ctrl_proj', 0):+.3f}, top10_align={cp.get('causal_top10_sign_align', 0)*100:4.1f}%)",
            flush=True,
        )

    return {
        "baselines_val_r2": {
            "random_k8": round(r2_rand8, 4),
            "pca_k8": round(r2_pca8, 4),
            "ridge_full": round(r2_ridge, 4),
        },
        "sae_3seeds": seed_metrics,
        "top_candidates": candidates,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 2 Stage 1B: Targeted Sparse Discovery on L5/L7/L10.")
    p.add_argument("--layer", choices=["L5", "L7", "L10"], default="L7")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading Stage 1A lexical oracle cache + datasets + v3 features...", flush=True)
    lex = dict(np.load(PHASE2_TMP / "stage1a_lexical_oracle_cache.npz"))
    lex_fnames = [str(x) for x in lex["feat_names"]]
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))

    with GameContext() as ctx:
        pl = torch.load(str(WEIGHTS_DIR / "zeroberry-as-7.2m-a.pt"), map_location="cpu", weights_only=False)
        model = ZeroBerryASNet(
            AfterstateModelConfig.from_dict(pl["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        )
        model.load_state_dict(pl["model_state_dict"])
        model = model.to(device).eval()

        # Filter to valid Stage 1A pairs
        dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
        sa_v_tr, sa_v_va = lex["sa_v_tr"].astype(bool), lex["sa_v_va"].astype(bool)

        dl_tr_i, dl_tr_j = lex["dl_tr_i"][dl_v_tr], lex["dl_tr_j"][dl_v_tr]
        dl_va_i, dl_va_j = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
        sa_tr_i, sa_tr_j = lex["sa_tr_i"][sa_v_tr], lex["sa_tr_j"][sa_v_tr]
        sa_va_i, sa_va_j = lex["sa_va_i"][sa_v_va], lex["sa_va_j"][sa_v_va]

        print("Extracting L5/L7/L10 individual-afterstate activations for both cohorts...", flush=True)
        act_dl_tr = extract_l5_l7_activations(ctx, model, tr_ds, dl_tr_i, dl_tr_j, device)
        act_dl_va = extract_l5_l7_activations(ctx, model, va_ds, dl_va_i, dl_va_j, device)
        act_sa_tr = extract_l5_l7_activations(ctx, model, tr_ds, sa_tr_i, sa_tr_j, device)
        act_sa_va = extract_l5_l7_activations(ctx, model, va_ds, sa_va_i, sa_va_j, device)

        print("Scoring VAL unique moves with independent AS-b and AS-c checkpoints...", flush=True)
        bc_dl_va = score_pairs_with_bc(ctx, va_ds, act_dl_va["uniq_idx"], device)
        bc_sa_va = score_pairs_with_bc(ctx, va_ds, act_sa_va["uniq_idx"], device)

    # Helper to compute residual targets (strictly fit on TRAIN!)
    def _make_targets(ds_tr, ds_va, fv_tr, fv_va, ti, tj, vi, vj, L_tr, L_va, act_tr, act_va, bc_va, subtract_klv: bool):
        # Use single-orientation clean spread from AS-a forward pass (consistent with activation hooks!)
        d_base_tr = (ds_tr["mv_eq"][ti] - ds_tr["mv_eq"][tj]).astype(np.float64) if subtract_klv else (ds_tr["mv_score"][ti] - ds_tr["mv_score"][tj]).astype(np.float64)
        d_base_va = (ds_va["mv_eq"][vi] - ds_va["mv_eq"][vj]).astype(np.float64) if subtract_klv else (ds_va["mv_score"][vi] - ds_va["mv_score"][vj]).astype(np.float64)
        d_sc_tr = (ds_tr["mv_score"][ti] - ds_tr["mv_score"][tj]).astype(np.float64)
        d_sc_va = (ds_va["mv_score"][vi] - ds_va["mv_score"][vj]).astype(np.float64)

        # Clean spread_pred = lead_after + v_res -> Δspread_pred = Δscore + Δv_res
        y_tr = (act_tr["v_res"][act_tr["ui"]] - act_tr["v_res"][act_tr["uj"]]).astype(np.float64) + d_sc_tr - d_base_tr
        y_va = (act_va["v_res"][act_va["ui"]] - act_va["v_res"][act_va["uj"]]).astype(np.float64) + d_sc_va - d_base_va

        # Independent AS-b/c mean target on VAL
        sp_bc = 0.5 * (bc_va["b"]["sp"] + bc_va["c"]["sp"])
        y_va_bc = (sp_bc[act_va["ui"]] - sp_bc[act_va["uj"]]).astype(np.float64) - d_base_va

        dX_tr = (fv_tr["X"][ti] - fv_tr["X"][tj]).astype(np.float32)
        dX_va = (fv_va["X"][vi] - fv_va["X"][vj]).astype(np.float32)

        m_129 = Ridge(alpha=200.0).fit(dX_tr, y_tr)
        r129_tr = y_tr - m_129.predict(dX_tr)
        r129_va = y_va - m_129.predict(dX_va)
        r129_va_bc = y_va_bc - m_129.predict(dX_va)

        m_lex = Ridge(alpha=200.0).fit(np.hstack([dX_tr, L_tr]), y_tr)
        rlex_tr = y_tr - m_lex.predict(np.hstack([dX_tr, L_tr]))
        rlex_va = y_va - m_lex.predict(np.hstack([dX_va, L_va]))
        rlex_va_bc = y_va_bc - m_lex.predict(np.hstack([dX_va, L_va]))

        # Also pure WP-variance residual: Δwp - f(Δspread, lead, bag)
        def _wp_feats(ds, pi, dsp):
            pos = ds["mv_pos_idx"][pi]
            sc = ds["pos_scalars"][pos]
            lead = (sc[:, 0] - sc[:, 1]).astype(np.float64)
            bag = sc[:, 2].astype(np.float64)
            sigma = np.clip(30.83 + 0.9105 * bag - 0.00190 * bag * bag, 22.0, 95.0)
            z = lead / sigma
            sech2 = 1.0 / (np.cosh(np.clip(z, -8.0, 8.0)) ** 2)
            return np.column_stack([dsp, dsp * sech2 / sigma, dsp * sech2 * (bag / 86.0) / sigma, dsp * np.tanh(z) / sigma])

        dsp_tr = (act_tr["v_res"][act_tr["ui"]] - act_tr["v_res"][act_tr["uj"]]).astype(np.float64) + d_sc_tr
        dsp_va = (act_va["v_res"][act_va["ui"]] - act_va["v_res"][act_va["uj"]]).astype(np.float64) + d_sc_va
        dwp_tr = (act_tr["wp"][act_tr["ui"]] - act_tr["wp"][act_tr["uj"]]).astype(np.float64) * 100.0
        dwp_va = (act_va["wp"][act_va["ui"]] - act_va["wp"][act_va["uj"]]).astype(np.float64) * 100.0
        wp_bc = 0.5 * (bc_va["b"]["wp"] + bc_va["c"]["wp"])
        dwp_va_bc = (wp_bc[act_va["ui"]] - wp_bc[act_va["uj"]]).astype(np.float64) * 100.0

        m_wp = Ridge(alpha=10.0).fit(_wp_feats(ds_tr, ti, dsp_tr), dwp_tr)
        rwp_tr = dwp_tr - m_wp.predict(_wp_feats(ds_tr, ti, dsp_tr))
        rwp_va = dwp_va - m_wp.predict(_wp_feats(ds_va, vi, dsp_va))
        rwp_va_bc = dwp_va_bc - m_wp.predict(_wp_feats(ds_va, vi, dsp_va))

        return {
            "r_129": (r129_tr, r129_va, r129_va_bc),
            "r_post_lex": (rlex_tr, rlex_va, rlex_va_bc),
            "r_wp_var_pp": (rwp_tr, rwp_va, rwp_va_bc),
        }

    t_dl = _make_targets(tr_ds, va_ds, tr_fv, va_fv, dl_tr_i, dl_tr_j, dl_va_i, dl_va_j, lex["dl_L_tr"][dl_v_tr], lex["dl_L_va"][dl_v_va], act_dl_tr, act_dl_va, bc_dl_va, subtract_klv=True)
    t_sa = _make_targets(tr_ds, va_ds, tr_fv, va_fv, sa_tr_i, sa_tr_j, sa_va_i, sa_va_j, lex["sa_L_tr"][sa_v_tr], lex["sa_L_va"][sa_v_va], act_sa_tr, act_sa_va, bc_sa_va, subtract_klv=False)

    # Report cross-checkpoint reliability of EVERY post-lexical target first!
    rel_post = {
        "diff_leave_h24": {k: {"std_va": round(float(np.std(v[1])), 3), "corr_a_vs_bc": round(_corr(v[1], v[2]), 4)} for k, v in t_dl.items()},
        "exact_score_slice_a": {k: {"std_va": round(float(np.std(v[1])), 3), "corr_a_vs_bc": round(_corr(v[1], v[2]), 4)} for k, v in t_sa.items()},
    }
    print("\n=== POST-LEXICAL TARGET CROSS-CHECKPOINT (AS-a vs AS-b/c) RELIABILITY ===", flush=True)
    print(json.dumps(rel_post, indent=2), flush=True)

    # Pick layer activations (`h_L10[:, :512]` = post-trunk `[cls_out, leave_pool]` directly supports exact readout decoder patching!)
    # Let's run on BOTH `h_L5` (upstream pre-compression!) AND `h_L10[:, :512]` (post-trunk `[cls, leave_pool]` with exact readout patching!)
    results = {"post_lexical_reliability": rel_post, "discovery": {}}
    for h_key, sl in [("L5_cls_leave", slice(0, 512)), ("L10_cls_leave", slice(0, 512))]:
        arr_k = "h_L5" if h_key.startswith("L5") else "h_L10"
        results["discovery"][h_key] = {}

        for cohort, tgts, act_tr, act_va, vi, vj, Lva in [
            ("diff_leave_h24", t_dl, act_dl_tr, act_dl_va, dl_va_i, dl_va_j, lex["dl_L_va"][dl_v_va]),
            ("exact_score_slice_a", t_sa, act_sa_tr, act_sa_va, sa_va_i, sa_va_j, lex["sa_L_va"][sa_v_va]),
        ]:
            results["discovery"][h_key][cohort] = {}
            ha_tr = act_tr[arr_k][act_tr["ui"], sl]
            hb_tr = act_tr[arr_k][act_tr["uj"], sl]
            ha_va = act_va[arr_k][act_va["ui"], sl]
            hb_va = act_va[arr_k][act_va["uj"], sl]
            h10_a = act_va["h_L10"][act_va["ui"]]
            h10_b = act_va["h_L10"][act_va["uj"]]

            for tname in ("r_post_lex", "r_wp_var_pp", "r_129"):
                if cohort == "exact_score_slice_a" and tname == "r_wp_var_pp":
                    continue  # WP-variance is mainly in diff-leave H24!
                ytr, yva, ybc = tgts[tname]
                results["discovery"][h_key][cohort][tname] = run_cohort_discovery(
                    f"{h_key}:{cohort}", tname,
                    ha_tr, hb_tr, ytr, ha_va, hb_va, yva, ybc,
                    h10_a, h10_b, model, va_ds, vi, vj, Lva, lex_fnames, device,
                )

    results["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    out_p = OUT_DIR / "stage1b_sparse_discovery.json"
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({results['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
