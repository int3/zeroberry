#!/usr/bin/env python3
"""Phase 2 Stage 0C: Paired Bidirectional Activation Patching & Upstream Rank Probe.

Runs strictly on exact-equal-score Slice A pairs from TRAIN (2,048 discovery) and VAL (1,024 replication).
NEVER touches TEST_SEED = 42.

Because exact-score Slice A pairs share the exact same pre-move board, tiles played, kept leave,
unseen pool, and immediate move score:
  - Initial `cls_tok` (1 token) and `tile_tok` (27 tokens) are IDENTICAL between move A and move B!
  - Therefore, ANY mid-layer causal effect from patching `tile_tokens` is 100% pure board->leave
    computation acquired inside the Transformer!

Measures simultaneously on THREE targets:
  (1) `r_16` = y - ΔC_16 (Cyborg-16 unexplained residual)
  (2) `q_opp` = -Δopp_reply (Chunk 1: amortized 1-ply opponent reply)
  (3) `y_beyond_opp` = y - M3b(129 primitives + opp_reply) (Chunk 2: beyond-1-ply residual!)

Experiments:
  - 0C-1: Paired input-channel donor swaps (`playable_cs`, `base_cs`, `tile_id`, `newly_placed`, `all_lexical`, `all_board`)
  - 0C-2: Layer-by-layer (L=0..10) disjoint token-group bidirectional patching (`cls`, `tile_tokens`,
          `changed_occ`, `changed_cs_empty`, `same_rowcol_other`, `remote_other`, `random_matched`)
          + readout-slot swaps (`cls_out`, `leave_pool`, `np_pool`, `np_mask_only`)
          + tile × changed_cs synergy `I_{G,H}` + transpose-orientation replication!
  - 0C-3: Layer-wise Reduced-Rank Regression (rank k = 1, 2, 4, 8, 16, 32, full) on upstream pools
          predicting `r_129` and `y_beyond_opp` (Fable's low-rank vs high-rank soup gate!).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES
from zeroberry.env import AfterstatePool, GameContext
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types, get_transpose_sq_perm

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")
OUT_DIR = Path("runs/interp-phase2")


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _partial_r2_of_patch(target: np.ndarray, patch_eff: np.ndarray) -> dict[str, float]:
    """Compute held-out / direct alignment stats of symmetrized patch effect P_G on target."""
    # Both uncalibrated R2 (exact causal transfer share) and slope-calibrated R2 (predictive alignment)
    denom = float(np.dot(patch_eff, patch_eff))
    slope = float(np.dot(patch_eff, target)) / max(denom, 1e-12)
    r2_raw = _r2(target, patch_eff)
    r2_cal = _r2(target, slope * patch_eff)
    corr = float(np.dot(target - target.mean(), patch_eff - patch_eff.mean()) / max(
        np.sqrt(np.sum((target - target.mean()) ** 2) * np.sum((patch_eff - patch_eff.mean()) ** 2)), 1e-12
    ))
    mean_ratio_proj = float(np.dot(patch_eff, target) / max(float(np.dot(target, target)), 1e-12))
    return {
        "proj_share": round(mean_ratio_proj, 4),
        "corr": round(corr, 4),
        "r2_raw": round(r2_raw, 4),
        "r2_cal": round(r2_cal, 4),
    }


def _select_stratified_eq0_pairs(
    sa: dict[str, np.ndarray],
    r16_all: np.ndarray,
    n_pairs: int,
    seed: int,
) -> np.ndarray:
    """Select `n_pairs` exact-score (delta_score == 0) Slice A pairs, 50% uniform + 50% large |r_16|."""
    rng = np.random.default_rng(seed)
    eq0 = np.nonzero(sa["delta_score"] == 0)[0]
    n_half = n_pairs // 2
    large = eq0[np.abs(r16_all[eq0]) >= 3.0]
    pick_large = rng.choice(large, size=min(n_half, len(large)), replace=False)
    rem = np.setdiff1d(eq0, pick_large, assume_unique=True)
    pick_unif = rng.choice(rem, size=min(n_pairs - len(pick_large), len(rem)), replace=False)
    sel = np.sort(np.concatenate([pick_large, pick_unif]))
    return sel


def _prepare_pair_tensors(
    ctx: GameContext,
    ds: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    transpose: bool = False,
) -> dict[str, np.ndarray]:
    """Compute MAGPIE afterstates for pairs (A=pair_i, B=pair_j) stacked as [2*P, ...]."""
    n_p = len(pair_i)
    flat = np.concatenate([pair_i, pair_j])
    p_idx = ds["mv_pos_idx"][flat]
    mt = ds["mv_type"][flat]
    lv = ds["mv_leave"][flat]
    ms = ds["mv_score"][flat]
    tp = ds["mv_tplay"][flat]
    bg = ds["mv_bingo"][flat]
    pre_sc = ds["pos_scalars"][p_idx, :6].copy()
    un_after = ds["pos_unseen"][p_idx].copy()

    with AfterstatePool(ctx, num_threads=16, initial_capacity=len(flat)) as pool:
        asv = pool.compute(
            ds["pos_board_tiles"],
            ds["pos_board_is_blank"],
            p_idx,
            mt,
            ds["mv_row"][flat],
            ds["mv_col"][flat],
            ds["mv_dir"][flat],
            ds["mv_tlen"][flat],
            ds["mv_tiles"][flat],
            ds["mv_tblank"][flat],
            copy_output=True,
        )

    bt = asv.board_tiles.copy()
    bb = asv.board_is_blank.copy()
    cs = asv.cross_sets.astype(np.int32, copy=True)
    csc = asv.cross_scores.copy()
    anc = asv.anchors.copy()
    npm = asv.newly_placed.copy()

    if transpose:
        perm = get_transpose_sq_perm().numpy()
        bt = np.ascontiguousarray(bt[:, perm])
        bb = np.ascontiguousarray(bb[:, perm])
        cs = np.ascontiguousarray(cs[:, perm, ::-1])
        csc = np.ascontiguousarray(csc[:, perm, ::-1])
        anc = np.ascontiguousarray(anc[:, perm, ::-1])
        npm = np.ascontiguousarray(npm[:, perm])

    # Split into A [P, ...] and B [P, ...]
    def _ab(x: np.ndarray):
        return x[:n_p], x[n_p:]

    bt_a, bt_b = _ab(bt)
    cs_a, cs_b = _ab(cs)
    csc_a, csc_b = _ab(csc)
    np_a, np_b = _ab(npm)

    # Disjoint spatial partition on 225 squares per pair:
    # 1) changed_occ: union of newly_placed_A or newly_placed_B (or board_tiles diff)
    changed_occ = (np_a > 0) | (np_b > 0) | (bt_a != bt_b)  # [P, 225]
    # 2) changed_cs_empty: NOT changed_occ, empty in both, cross_sets or cross_scores changed
    both_empty = (bt_a == 0) & (bt_b == 0) & (~changed_occ)
    cs_diff = np.any(cs_a != cs_b, axis=-1) | np.any(csc_a != csc_b, axis=-1)
    changed_cs_empty = both_empty & cs_diff  # [P, 225]
    # 3) same_rowcol_other: NOT changed_occ and NOT changed_cs_empty, sharing row or col with changed_occ
    co_2d = changed_occ.reshape(n_p, BOARD_DIM, BOARD_DIM)
    row_hit = np.any(co_2d, axis=2, keepdims=True)  # [P, 15, 1]
    col_hit = np.any(co_2d, axis=1, keepdims=True)  # [P, 1, 15]
    same_rc = (row_hit | col_hit).reshape(n_p, BOARD_SQUARES)
    same_rowcol_other = same_rc & (~changed_occ) & (~changed_cs_empty)
    # 4) remote_other: everything else on the 225-square board
    remote_other = (~changed_occ) & (~changed_cs_empty) & (~same_rowcol_other)
    # Sanity check exact disjoint partition
    assert np.all((changed_occ.astype(int) + changed_cs_empty.astype(int) + same_rowcol_other.astype(int) + remote_other.astype(int)) == 1)

    # 5) random_matched: random subset of (~changed_occ) with same count as changed_cs_empty per pair
    rng = np.random.default_rng(777)
    random_matched = np.zeros_like(changed_cs_empty)
    for i in range(n_p):
        k = int(changed_cs_empty[i].sum())
        pool_sq = np.nonzero(~changed_occ[i])[0]
        if k > 0 and pool_sq.size >= k:
            random_matched[i, rng.choice(pool_sq, size=k, replace=False)] = True

    return {
        "n_pairs": n_p,
        "bt": bt, "bb": bb, "cs": cs, "csc": csc, "anc": anc, "npm": npm,
        "lv": lv, "un": un_after, "sc": pre_sc, "mt": mt, "ms": ms, "tp": tp, "bg": bg,
        "m_changed_occ": changed_occ,
        "m_changed_cs_empty": changed_cs_empty,
        "m_same_rowcol_other": same_rowcol_other,
        "m_remote_other": remote_other,
        "m_random_matched": random_matched,
    }


@torch.inference_mode()
def embed_decomposed(
    model: ZeroBerryASNet,
    bt: torch.Tensor,
    bb: torch.Tensor,
    cs: torch.Tensor,
    csc: torch.Tensor,
    anc: torch.Tensor,
    npm: torch.Tensor,
    lv: torch.Tensor,
    un: torch.Tensor,
    pre_sc: torch.Tensor,
    mt: torch.Tensor,
    ms: torch.Tensor,
    tp: torch.Tensor,
    bg: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Exact decomposition of ZeroBerryASNet input embeddings into swappable additive components."""
    n = bt.shape[0]
    dtype = model.cls_base.dtype
    bt_l = bt.reshape(n, BOARD_SQUARES).long()
    bb_f = bb.reshape(n, BOARD_SQUARES).to(dtype)
    np_mask = npm.reshape(n, BOARD_SQUARES).to(dtype)
    cs_i = cs.reshape(n, BOARD_SQUARES, 2).to(torch.int32)
    csc_f = csc.reshape(n, BOARD_SQUARES, 2).to(dtype) / 30.0
    anc_f = anc.reshape(n, BOARD_SQUARES, 2).to(dtype)
    leave_f = lv.reshape(n, ALPHABET_SIZE).to(dtype)
    unseen_f = un.reshape(n, ALPHABET_SIZE).to(dtype)

    sc = pre_sc[:, :6].to(torch.float32)
    my_sc_pre, opp_sc_pre, bag_pre, opp_rack_sz, consec_pre, turn_pre = (
        sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3], sc[:, 4], sc[:, 5]
    )
    mt_l = mt.reshape(n).long()
    is_place = mt_l == 0
    is_exch = mt_l == 1
    is_pass = mt_l == 2
    m_score = ms.reshape(n).to(torch.float32)
    t_played = tp.reshape(n).to(torch.float32)
    bingo_f = bg.reshape(n).to(torch.float32)

    my_sc_after = my_sc_pre + m_score
    lead_after = my_sc_after - opp_sc_pre
    tiles_drawn = torch.where(is_place, torch.minimum(bag_pre, t_played), torch.where(is_exch, t_played, torch.zeros_like(t_played)))
    bag_after = torch.where(is_place, (bag_pre - tiles_drawn).clamp(min=0.0), bag_pre)
    leave_total = leave_f.to(torch.float32).sum(dim=-1)
    is_going_out = (is_place & (bag_pre <= 0.5) & (leave_total <= 0.5)).to(torch.float32)
    consec_after = torch.where(is_place, torch.zeros_like(consec_pre), consec_pre + 1.0)
    is_6_zeros = (consec_after >= 6.0).to(torch.float32)
    unseen_pts_bag0 = torch.where(
        bag_pre <= 0.5,
        (unseen_f.to(torch.float32) * model.tile_scores_raw.unsqueeze(0)).sum(dim=-1) / 50.0,
        torch.zeros_like(bag_pre),
    )

    global_feats = torch.stack([
        my_sc_after / 400.0, opp_sc_pre / 400.0, lead_after / 100.0, m_score / 50.0,
        bag_pre / 86.0, bag_after / 86.0, (bag_after <= 0.5).to(torch.float32),
        (bag_after >= 7.0).to(torch.float32), tiles_drawn / 7.0, opp_rack_sz / 7.0,
        leave_total / 7.0, consec_after / 6.0, is_going_out, is_6_zeros,
        is_exch.to(torch.float32), is_pass.to(torch.float32), bingo_f,
        unseen_pts_bag0, (turn_pre + 1.0) / 30.0,
    ], dim=-1).to(dtype)
    cls_tok = model.cls_base.expand(n, -1, -1) + model.scalar_proj(global_feats).unsqueeze(1)

    cs_bits = ((cs_i.unsqueeze(-1) >> model.bit_shifts) & 1).to(dtype)
    cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0
    cs_bits_flat = cs_bits.reshape(n, BOARD_SQUARES, 54)
    occupied = (bt_l > 0).to(dtype)

    # Split sq_feat_proj linearly into: bias + tile_flags(0:2) + newly_placed(2:3) + base_cs(3:63)
    W_sq = model.sq_feat_proj.weight  # [d, 63]
    b_sq = model.sq_feat_proj.bias    # [d]
    f_tile = torch.cat([bb_f.unsqueeze(-1), occupied.unsqueeze(-1)], dim=-1)  # [N, 225, 2]
    f_np = np_mask.unsqueeze(-1)  # [N, 225, 1]
    f_bcs = torch.cat([anc_f, csc_f, cs_bits_flat, cs_pop], dim=-1)  # [N, 225, 60]

    emb_static = (
        model.bonus_emb(model.bonus_types).unsqueeze(0)
        + model.row_emb(model.sq_rows).unsqueeze(0)
        + model.col_emb(model.sq_cols).unsqueeze(0)
        + model.sq_pos_emb
        + b_sq.view(1, 1, -1)
    ).expand(n, -1, -1)
    emb_tile_id = model.board_tile_emb(bt_l) + F.linear(f_tile, W_sq[:, 0:2])
    emb_np = F.linear(f_np, W_sq[:, 2:3])
    emb_base_cs = F.linear(f_bcs, W_sq[:, 3:63])

    assert model.playable_cs_proj is not None
    empty_sq = (bt_l == 0).to(dtype).view(n, BOARD_SQUARES, 1, 1)
    cs_letters = cs_bits[:, :, :, 1:] * empty_sq
    cs_any = (cs_letters.sum(dim=-1) > 0.5).to(dtype)
    tile_sc_26 = model.tile_scores_norm[1:].to(dtype).view(1, 1, 1, 26)
    opp_has_bl = (unseen_f[:, 0:1] > 0.5).to(dtype)
    opp_let_av = (unseen_f[:, 1:] > 0.5).to(dtype)
    opp_av_26 = torch.maximum(opp_let_av, opp_has_bl).view(n, 1, 1, 26)
    opp_play_cs = (cs_letters * opp_av_26).reshape(n, BOARD_SQUARES, 52)
    opp_fit_cnt = (cs_letters * unseen_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1) + cs_any * unseen_f[:, 0].view(n, 1, 1)
    opp_fit_frac = opp_fit_cnt / unseen_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
    opp_fit_norm = opp_fit_cnt / 20.0
    opp_hook_dead = ((cs_any > 0.5) & (opp_fit_cnt <= 0.5)).to(dtype)
    opp_max_sc = (cs_letters * opp_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)
    my_let_av = (leave_f[:, 1:] > 0.5).to(dtype)
    my_fit_cnt = (cs_letters * leave_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1) + cs_any * leave_f[:, 0].view(n, 1, 1)
    my_fit_frac = my_fit_cnt / leave_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
    my_has_fit = (my_fit_cnt > 0.5).to(dtype)
    my_max_sc = (cs_letters * my_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)
    pcs_feats = torch.cat([
        opp_play_cs, opp_fit_frac, opp_fit_norm, opp_hook_dead, opp_max_sc,
        my_fit_frac, my_has_fit, my_max_sc,
    ], dim=-1)
    emb_playable_cs = model.playable_cs_proj(pcs_feats)

    init_c = model.tile_init_counts.to(dtype).unsqueeze(0).expand(n, -1)
    t_score = model.tile_scores_norm.to(dtype).unsqueeze(0).expand(n, -1)
    tile_stats = torch.stack([
        leave_f / 7.0, (leave_f > 0).to(dtype), (leave_f >= 2).to(dtype),
        unseen_f / init_c.clamp(min=1.0), unseen_f / 12.0, t_score, init_c / 12.0,
    ], dim=-1)
    tile_tok = model.tile_token_emb.expand(n, -1, -1) + model.tile_stat_proj(tile_stats)

    return {
        "cls_tok": cls_tok,
        "tile_tok": tile_tok,
        "emb_static": emb_static,
        "emb_tile_id": emb_tile_id,
        "emb_np": emb_np,
        "emb_base_cs": emb_base_cs,
        "emb_playable_cs": emb_playable_cs,
        "leave_f": leave_f,
        "np_mask": np_mask,
    }


@torch.inference_mode()
def run_from_layer(
    model: ZeroBerryASNet,
    x: torch.Tensor,
    start_layer: int,
    leave_f: torch.Tensor,
    np_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run blocks[start_layer:] + trunk_ln + readout -> (v_res_pts [N], opp_pts [N], wp [N])."""
    for blk in model.blocks[start_layer:]:
        x = blk(x)
    x = model.trunk_ln(x)
    cls_out = x[:, 0, :]
    sq_out = x[:, 1 : 1 + BOARD_SQUARES, :]
    tile_out = x[:, 1 + BOARD_SQUARES :, :]
    leave_denom = leave_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    leave_pool = torch.bmm(leave_f.unsqueeze(1), tile_out).squeeze(1) / leave_denom
    np_denom = np_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    np_pool = torch.bmm(np_mask.unsqueeze(1), sq_out).squeeze(1) / np_denom
    return _readout_from_pools(model, cls_out, leave_pool, np_pool)


@torch.inference_mode()
def _readout_from_pools(
    model: ZeroBerryASNet,
    cls_out: torch.Tensor,
    leave_pool: torch.Tensor,
    np_pool: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = torch.cat([cls_out, leave_pool, np_pool], dim=-1)
    h = F.gelu(model.head_ln1(model.head_fc1(h)))
    h = F.gelu(model.head_ln2(model.head_fc2(h)))
    h32 = h.float()
    with torch.amp.autocast(device_type=h32.device.type, enabled=False):
        wdl = F.linear(h32, model.wdl_head.weight.float(), model.wdl_head.bias.float())
        pr = torch.softmax(wdl, dim=-1)
        wp = pr[:, 2] + 0.5 * pr[:, 1]
        v_res_pts = F.linear(h32, model.spread_head.weight.float(), model.spread_head.bias.float()).squeeze(-1) * 100.0
        assert model.opp_reply_score_head is not None
        opp_pts = F.linear(h32, model.opp_reply_score_head.weight.float(), model.opp_reply_score_head.bias.float()).squeeze(-1) * 50.0
    return v_res_pts, opp_pts, wp


@torch.inference_mode()
def run_patching_suite(
    model: ZeroBerryASNet,
    pack: dict[str, np.ndarray],
    device: torch.device,
    batch_pairs: int = 128,
    save_layer_pools: bool = False,
) -> dict[str, object]:
    """Run exact bidirectional patching (0C-1 input channels, 0C-2 layers 0..10 + readout + synergy)."""
    n_p = int(pack["n_pairs"])
    n_layers = len(model.blocks)

    ch_names = ["ch_playable_cs", "ch_base_cs", "ch_tile_id", "ch_newly_placed", "ch_all_lexical", "ch_all_board"]
    tok_groups = ["cls", "tile_tokens", "changed_occ", "changed_cs_empty", "same_rowcol_other", "remote_other", "random_matched"]
    synergy_layers = [2, 4, 6, 8]
    readout_slots = ["ro_cls", "ro_leave_pool", "ro_np_pool", "ro_np_mask_only"]

    clean_v = np.zeros((2, n_p), dtype=np.float32)    # [0=A, 1=B]
    clean_opp = np.zeros((2, n_p), dtype=np.float32)
    clean_wp = np.zeros((2, n_p), dtype=np.float32)

    ch_eff_v = {k: np.zeros(n_p, dtype=np.float32) for k in ch_names}
    ch_eff_opp = {k: np.zeros(n_p, dtype=np.float32) for k in ch_names}

    lay_eff_v = {g: np.zeros((n_layers + 1, n_p), dtype=np.float32) for g in tok_groups}
    lay_eff_opp = {g: np.zeros((n_layers + 1, n_p), dtype=np.float32) for g in tok_groups}
    syn_joint_v = {L: np.zeros(n_p, dtype=np.float32) for L in synergy_layers}
    syn_joint_opp = {L: np.zeros(n_p, dtype=np.float32) for L in synergy_layers}

    ro_eff_v = {k: np.zeros(n_p, dtype=np.float32) for k in readout_slots}
    ro_eff_opp = {k: np.zeros(n_p, dtype=np.float32) for k in readout_slots}

    # Optional layer-wise diff pools for Stage 0C-3 Reduced-Rank Regression!
    d_model = model.config.d_model
    pool_diffs = (
        {
            "cls": np.zeros((n_layers + 1, n_p, d_model), dtype=np.float16),
            "leave_pool": np.zeros((n_layers + 1, n_p, d_model), dtype=np.float16),
            "changed_occ_mean": np.zeros((n_layers + 1, n_p, d_model), dtype=np.float16),
            "changed_cs_mean": np.zeros((n_layers + 1, n_p, d_model), dtype=np.float16),
        }
        if save_layer_pools
        else None
    )

    max_cls_init_diff = 0.0
    max_tile_init_diff = 0.0
    max_parity_diff = 0.0

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    for p0 in range(0, n_p, batch_pairs):
        p1 = min(p0 + batch_pairs, n_p)
        b = p1 - p0
        idx_ab = np.concatenate([np.arange(p0, p1), n_p + np.arange(p0, p1)])

        bt = _t(pack["bt"][idx_ab])
        bb = _t(pack["bb"][idx_ab])
        cs = _t(pack["cs"][idx_ab])
        csc = _t(pack["csc"][idx_ab])
        anc = _t(pack["anc"][idx_ab])
        npm = _t(pack["npm"][idx_ab])
        lv = _t(pack["lv"][idx_ab])
        un = _t(pack["un"][idx_ab])
        sc = _t(pack["sc"][idx_ab])
        mt = _t(pack["mt"][idx_ab])
        ms = _t(pack["ms"][idx_ab])
        tp = _t(pack["tp"][idx_ab])
        bg = _t(pack["bg"][idx_ab])

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            emb = embed_decomposed(model, bt, bb, cs, csc, anc, npm, lv, un, sc, mt, ms, tp, bg)
            board_tok = emb["emb_static"] + emb["emb_tile_id"] + emb["emb_np"] + emb["emb_base_cs"] + emb["emb_playable_cs"]
            x0 = torch.cat([emb["cls_tok"], board_tok, emb["tile_tok"]], dim=1)  # [2b, 253, d]

            # Exact-score Slice A initial invariance check
            max_cls_init_diff = max(max_cls_init_diff, float((emb["cls_tok"][:b] - emb["cls_tok"][b:]).abs().max().item()))
            max_tile_init_diff = max(max_tile_init_diff, float((emb["tile_tok"][:b] - emb["tile_tok"][b:]).abs().max().item()))

            # Capture all layer boundary states h_L [2b, 253, d] for L = 0..10
            states = [x0]
            xc = x0
            for blk in model.blocks:
                xc = blk(xc)
                states.append(xc)
            x_final = model.trunk_ln(xc)

            # Clean readout
            cls_c = x_final[:, 0, :]
            sq_c = x_final[:, 1 : 1 + BOARD_SQUARES, :]
            tile_c = x_final[:, 1 + BOARD_SQUARES :, :]
            lv_f = emb["leave_f"]
            np_m = emb["np_mask"]
            lv_denom = lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            lv_pool_c = torch.bmm(lv_f.unsqueeze(1), tile_c).squeeze(1) / lv_denom
            np_denom = np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
            np_pool_c = torch.bmm(np_m.unsqueeze(1), sq_c).squeeze(1) / np_denom
            v_c, opp_c, wp_c = _readout_from_pools(model, cls_c, lv_pool_c, np_pool_c)

            # Parity check on first batch against official model.forward
            if p0 == 0:
                _, sp_ref, _ = model(bt, bb, cs, csc, anc, npm, lv, un, sc, mt, ms, tp, bg)
                lead_after = (sc[:, 0].float() + ms.float() - sc[:, 1].float())
                v_ref = sp_ref.float() * 100.0 - lead_after
                max_parity_diff = float((v_c - v_ref).abs().max().item())

            v_a, v_b = v_c[:b], v_c[b:]
            o_a, o_b = opp_c[:b], opp_c[b:]
            clean_v[0, p0:p1] = v_a.cpu().numpy()
            clean_v[1, p0:p1] = v_b.cpu().numpy()
            clean_opp[0, p0:p1] = o_a.cpu().numpy()
            clean_opp[1, p0:p1] = o_b.cpu().numpy()
            clean_wp[0, p0:p1] = wp_c[:b].cpu().numpy()
            clean_wp[1, p0:p1] = wp_c[b:].cpu().numpy()

            # Helper: given [2b] outputs where [:b] is A<-B and [b:] is B<-A, compute symmetrized P_G
            def _sym_eff(v_ab: torch.Tensor, o_ab: torch.Tensor):
                # P_G = 0.5 * [ (f(B<-A) - f(B)) + (f(A) - f(A<-B)) ]
                pv = 0.5 * ((v_ab[b:] - v_b) + (v_a - v_ab[:b]))
                # For opponent reply q = -opp, P_G_q = 0.5 * [ ((-o(B<-A)) - (-o_b)) + ((-o_a) - (-o(A<-B))) ]
                po = 0.5 * ((o_b - o_ab[b:]) + (o_ab[:b] - o_a))
                return pv.cpu().numpy(), po.cpu().numpy()

            def _swap_halves(t: torch.Tensor) -> torch.Tensor:
                return torch.cat([t[b:], t[:b]], dim=0)

            # Save layer-wise pool diffs for 0C-3 RRR
            if pool_diffs is not None:
                m_occ_t = _t(pack["m_changed_occ"][p0:p1].astype(np.float32))  # [b, 225]
                m_cs_t = _t(pack["m_changed_cs_empty"][p0:p1].astype(np.float32))
                occ_den = m_occ_t.sum(dim=1, keepdim=True).clamp(min=1.0)
                cs_den = m_cs_t.sum(dim=1, keepdim=True).clamp(min=1.0)
                lv_a = lv_f[:b].float()
                lv_a_den = lv_a.sum(dim=1, keepdim=True).clamp(min=1.0)
                for L in range(n_layers + 1):
                    st_f = states[L].float()
                    da_cls = st_f[:b, 0, :] - st_f[b:, 0, :]
                    da_sq = st_f[:b, 1 : 1 + BOARD_SQUARES, :] - st_f[b:, 1 : 1 + BOARD_SQUARES, :]
                    da_ti = st_f[:b, 1 + BOARD_SQUARES :, :] - st_f[b:, 1 + BOARD_SQUARES :, :]
                    pool_diffs["cls"][L, p0:p1] = da_cls.half().cpu().numpy()
                    pool_diffs["leave_pool"][L, p0:p1] = (torch.bmm(lv_a.unsqueeze(1), da_ti).squeeze(1) / lv_a_den).half().cpu().numpy()
                    pool_diffs["changed_occ_mean"][L, p0:p1] = (torch.bmm(m_occ_t.unsqueeze(1), da_sq).squeeze(1) / occ_den).half().cpu().numpy()
                    pool_diffs["changed_cs_mean"][L, p0:p1] = (torch.bmm(m_cs_t.unsqueeze(1), da_sq).squeeze(1) / cs_den).half().cpu().numpy()

            # --- 0C-1: Paired Input-Channel Donor Swaps ---
            for cname in ch_names:
                bt_mod = board_tok.clone()
                np_m_mod = np_m
                if cname == "ch_playable_cs":
                    bt_mod = bt_mod - emb["emb_playable_cs"] + _swap_halves(emb["emb_playable_cs"])
                elif cname == "ch_base_cs":
                    bt_mod = bt_mod - emb["emb_base_cs"] + _swap_halves(emb["emb_base_cs"])
                elif cname == "ch_tile_id":
                    bt_mod = bt_mod - emb["emb_tile_id"] + _swap_halves(emb["emb_tile_id"])
                elif cname == "ch_newly_placed":
                    bt_mod = bt_mod - emb["emb_np"] + _swap_halves(emb["emb_np"])
                    np_m_mod = _swap_halves(np_m)
                elif cname == "ch_all_lexical":
                    lex = emb["emb_playable_cs"] + emb["emb_base_cs"]
                    bt_mod = bt_mod - lex + _swap_halves(lex)
                elif cname == "ch_all_board":
                    bt_mod = _swap_halves(board_tok)
                    np_m_mod = _swap_halves(np_m)
                x_mod = torch.cat([emb["cls_tok"], bt_mod, emb["tile_tok"]], dim=1)
                vp, op, _ = run_from_layer(model, x_mod, 0, lv_f, np_m_mod)
                pv, po = _sym_eff(vp, op)
                ch_eff_v[cname][p0:p1] = pv
                ch_eff_opp[cname][p0:p1] = po

            # --- 0C-2a: Readout-slot swaps (post trunk_ln) ---
            for rname in readout_slots:
                if rname == "ro_cls":
                    vp, op, _ = _readout_from_pools(model, _swap_halves(cls_c), lv_pool_c, np_pool_c)
                elif rname == "ro_leave_pool":
                    vp, op, _ = _readout_from_pools(model, cls_c, _swap_halves(lv_pool_c), np_pool_c)
                elif rname == "ro_np_pool":
                    vp, op, _ = _readout_from_pools(model, cls_c, lv_pool_c, _swap_halves(np_pool_c))
                elif rname == "ro_np_mask_only":
                    np_sw = _swap_halves(np_m)
                    np_pool_sw = torch.bmm(np_sw.unsqueeze(1), sq_c).squeeze(1) / np_sw.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    vp, op, _ = _readout_from_pools(model, cls_c, lv_pool_c, np_pool_sw)
                pv, po = _sym_eff(vp, op)
                ro_eff_v[rname][p0:p1] = pv
                ro_eff_opp[rname][p0:p1] = po

            # --- 0C-2b: Layer-by-layer disjoint token-group patching (L = 0..10) ---
            # Prebuild [2b, 253, 1] boolean masks for all 7 token groups
            group_masks: dict[str, torch.Tensor] = {}
            for g in tok_groups:
                m = torch.zeros((2 * b, 1 + BOARD_SQUARES + ALPHABET_SIZE, 1), dtype=torch.bool, device=device)
                if g == "cls":
                    m[:, 0, 0] = True
                elif g == "tile_tokens":
                    m[:, 1 + BOARD_SQUARES :, 0] = True
                else:
                    sq_m = _t(pack[f"m_{g}"][p0:p1])  # [b, 225] bool
                    sq_m2 = torch.cat([sq_m, sq_m], dim=0)
                    m[:, 1 : 1 + BOARD_SQUARES, 0] = sq_m2
                group_masks[g] = m

            joint_tile_cs_mask = group_masks["tile_tokens"] | group_masks["changed_cs_empty"]

            for L in range(n_layers + 1):
                st = states[L]
                st_sw = _swap_halves(st)
                for g in tok_groups:
                    x_mod = torch.where(group_masks[g], st_sw, st)
                    vp, op, _ = run_from_layer(model, x_mod, L, lv_f, np_m)
                    pv, po = _sym_eff(vp, op)
                    lay_eff_v[g][L, p0:p1] = pv
                    lay_eff_opp[g][L, p0:p1] = po
                if L in synergy_layers:
                    x_mod = torch.where(joint_tile_cs_mask, st_sw, st)
                    vp, op, _ = run_from_layer(model, x_mod, L, lv_f, np_m)
                    pv, po = _sym_eff(vp, op)
                    syn_joint_v[L][p0:p1] = pv
                    syn_joint_opp[L][p0:p1] = po

    return {
        "max_cls_init_diff": max_cls_init_diff,
        "max_tile_init_diff": max_tile_init_diff,
        "max_parity_diff": max_parity_diff,
        "clean_y": clean_v[0] - clean_v[1],
        "clean_q_opp": -(clean_opp[0] - clean_opp[1]),
        "clean_dwp": clean_wp[0] - clean_wp[1],
        "ch_eff_v": ch_eff_v,
        "ch_eff_opp": ch_eff_opp,
        "ro_eff_v": ro_eff_v,
        "ro_eff_opp": ro_eff_opp,
        "lay_eff_v": lay_eff_v,
        "lay_eff_opp": lay_eff_opp,
        "syn_joint_v": syn_joint_v,
        "syn_joint_opp": syn_joint_opp,
        "pool_diffs": pool_diffs,
    }


def _fit_rrr_val_curve(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    ranks: list[int],
    ridge_alpha: float = 30.0,
) -> dict[str, float]:
    """Check effective linear dimensionality via PCA-ordered Ridge & exact rank-1/full Ridge.
    Note: for scalar target y, exact rank-1 linear regression IS full linear regression!
    So to test whether the *representation* supporting the residual is low-dimensional across
    a multi-target / unsupervised basis, we test PCA top-k subspaces of Δh (k=1,2,4,8,16,32,64,full)
    predicting `y` out-of-sample on VAL!"""
    # Standardize / center on TRAIN
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = (X_tr - mu).astype(np.float64)
    Xc_va = (X_va - mu).astype(np.float64)
    # SVD on TRAIN
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    Z_tr = Xc_tr @ Vt.T
    Z_va = Xc_va @ Vt.T
    out = {}
    for k in ranks:
        kk = min(k, Z_tr.shape[1])
        reg = Ridge(alpha=ridge_alpha).fit(Z_tr[:, :kk], y_tr)
        out[f"pca_k{k}"] = round(_r2(y_va, reg.predict(Z_va[:, :kk])), 4)
    reg_full = Ridge(alpha=ridge_alpha).fit(Xc_tr, y_tr)
    out["full_linear"] = round(_r2(y_va, reg_full.predict(Xc_va)), 4)
    return out


def _multi_target_rrr_curve(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    ranks: list[int],
    ridge_alpha: float = 30.0,
) -> dict[str, list[float]]:
    """True Reduced-Rank Regression predicting multi-target Y = [y_beyond_opp, q_opp, r_129, dwp*100]
    AND also top-k SVD of the per-sample gradient/covariance spectrum."""
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = (X_tr - mu).astype(np.float64)
    Xc_va = (X_va - mu).astype(np.float64)
    B = Ridge(alpha=ridge_alpha).fit(Xc_tr, Y_tr).coef_.T  # [D, T]
    Yhat_tr = Xc_tr @ B
    _, s_vals, _ = np.linalg.svd(Yhat_tr, full_matrices=False)
    var_frac = (s_vals ** 2) / max(float(np.sum(s_vals ** 2)), 1e-12)
    return {"singular_var_frac": [round(float(x), 4) for x in var_frac]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 2 Stage 0C: Paired Bidirectional Activation Patching.")
    p.add_argument("--train-pairs", type=int, default=2048)
    p.add_argument("--val-pairs", type=int, default=1024)
    p.add_argument("--batch-pairs", type=int, default=128)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_TMP.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading datasets, primitives, Cyborg-16, and Stage 0A ensemble cache...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_sa = dict(np.load(PILOT_TMP / "train_slice_a.npz"))
    va_sa = dict(np.load(PILOT_TMP / "val_slice_a.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)

    tr_i, tr_j = tr_sa["pair_i"], tr_sa["pair_j"]
    va_i, va_j = va_sa["pair_i"], va_sa["pair_j"]
    y_tr_all = (tr_sa["delta_sp"] - tr_sa["delta_score"]).astype(np.float64)
    y_va_all = (va_sa["delta_sp"] - va_sa["delta_score"]).astype(np.float64)
    dc16_tr_all = (tr_rm["R_mid"] @ w16)[tr_i] - (tr_rm["R_mid"] @ w16)[tr_j]
    dc16_va_all = (va_rm["R_mid"] @ w16)[va_i] - (va_rm["R_mid"] @ w16)[va_j]
    r16_tr_all = y_tr_all - dc16_tr_all
    r16_va_all = y_va_all - dc16_va_all

    # Fit M1a (129 primitives) and M3a (129 + opp_reply) on TRAIN Slice A to define r_129 and y_beyond_opp!
    dX_tr_all = (tr_fv["X"][tr_i] - tr_fv["X"][tr_j]).astype(np.float32)
    dX_va_all = (va_fv["X"][va_i] - va_fv["X"][va_j]).astype(np.float32)
    q_tr_all = -(tr_ds["mv_as_opp"][tr_i] - tr_ds["mv_as_opp"][tr_j]).astype(np.float64)
    q_va_all = -(va_ds["mv_as_opp"][va_i] - va_ds["mv_as_opp"][va_j]).astype(np.float64)

    m1a = Ridge(alpha=100.0).fit(dX_tr_all, y_tr_all)
    m3a = Ridge(alpha=100.0).fit(np.column_stack([dX_tr_all, q_tr_all]), y_tr_all)
    r129_tr_all = y_tr_all - m1a.predict(dX_tr_all)
    r129_va_all = y_va_all - m1a.predict(dX_va_all)
    ybey_tr_all = y_tr_all - m3a.predict(np.column_stack([dX_tr_all, q_tr_all]))
    ybey_va_all = y_va_all - m3a.predict(np.column_stack([dX_va_all, q_va_all]))

    # Also check cross-checkpoint reliability of Chunk 2 (y_beyond_opp) on ALL 21,711 exact-score VAL pairs!
    ens_p = PHASE2_TMP / "val_slice_a_ensemble_scores.npz"
    chunk2_reliability = {}
    if ens_p.exists():
        ens = dict(np.load(ens_p))
        uniq_va, inv_va = np.unique(np.concatenate([va_i, va_j]), return_inverse=True)
        ui, uj = inv_va[: len(va_i)], inv_va[len(va_i) :]
        eq0_va = va_sa["delta_score"] == 0
        # Compute y_beyond_opp separately for each checkpoint AS-a, AS-b, AS-c using its own opp head AND using shared opp_bc
        ys_c = {c: (ens[f"{c}:sp_tta"][ui] - ens[f"{c}:sp_tta"][uj]).astype(np.float64) - va_sa["delta_score"] for c in ("a", "b", "c")}
        qs_c = {c: -(ens[f"{c}:opp_tta"][ui] - ens[f"{c}:opp_tta"][uj]).astype(np.float64) for c in ("a", "b", "c")}
        bey_own = {c: ys_c[c] - m3a.predict(np.column_stack([dX_va_all, qs_c[c]])) for c in ("a", "b", "c")}
        q_mean = (qs_c["a"] + qs_c["b"] + qs_c["c"]) / 3.0
        bey_shr = {c: ys_c[c] - m3a.predict(np.column_stack([dX_va_all, q_mean])) for c in ("a", "b", "c")}

        def _c(u, v):
            u, v = u[eq0_va], v[eq0_va]
            return round(float(np.corrcoef(u, v)[0, 1]), 4)

        chunk2_reliability = {
            "n_eq0_val": int(eq0_va.sum()),
            "std_ybey_pts": round(float(np.std(bey_own["a"][eq0_va])), 3),
            "own_opp_corr_ab": _c(bey_own["a"], bey_own["b"]),
            "own_opp_corr_ac": _c(bey_own["a"], bey_own["c"]),
            "own_opp_corr_bc": _c(bey_own["b"], bey_own["c"]),
            "shared_opp_corr_ab": _c(bey_shr["a"], bey_shr["b"]),
            "shared_opp_corr_ac": _c(bey_shr["a"], bey_shr["c"]),
            "shared_opp_corr_bc": _c(bey_shr["b"], bey_shr["c"]),
            "opp_head_corr_ab": _c(qs_c["a"], qs_c["b"]),
            "opp_head_corr_ac": _c(qs_c["a"], qs_c["c"]),
            "opp_head_corr_bc": _c(qs_c["b"], qs_c["c"]),
        }
        print("=== CHUNK 2 (BEYOND-1-PLY) & OPP-HEAD CROSS-CHECKPOINT RELIABILITY ===", flush=True)
        print(json.dumps(chunk2_reliability, indent=2), flush=True)

    # Select stratified exact-score Slice A discovery (TRAIN) and replication (VAL) pairs
    sel_tr = _select_stratified_eq0_pairs(tr_sa, r16_tr_all, args.train_pairs, seed=1001)
    sel_va = _select_stratified_eq0_pairs(va_sa, r16_va_all, args.val_pairs, seed=2002)

    with GameContext() as ctx:
        payload = torch.load(str(WEIGHTS_PATH), map_location="cpu", weights_only=False)
        cfg = AfterstateModelConfig.from_dict(payload["model_config"])
        model = ZeroBerryASNet(
            config=cfg,
            bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        )
        model.load_state_dict(payload["model_state_dict"])
        model = model.to(device).eval()

        print(f"\nPreparing exact-score pairs: TRAIN={len(sel_tr)} (orig), VAL={len(sel_va)} (orig + trans)...", flush=True)
        pack_tr = _prepare_pair_tensors(ctx, tr_ds, tr_i[sel_tr], tr_j[sel_tr], transpose=False)
        pack_va = _prepare_pair_tensors(ctx, va_ds, va_i[sel_va], va_j[sel_va], transpose=False)
        pack_va_t = _prepare_pair_tensors(ctx, va_ds, va_i[sel_va], va_j[sel_va], transpose=True)

        # Print spatial partition average square counts
        sq_stats = {
            k: round(float(pack_va[f"m_{k}"].sum(axis=1).mean()), 2)
            for k in ("changed_occ", "changed_cs_empty", "same_rowcol_other", "remote_other", "random_matched")
        }
        print("Mean squares per disjoint partition (VAL):", sq_stats, flush=True)

        t_p = time.perf_counter()
        print("Running bidirectional patching on TRAIN discovery pairs...", flush=True)
        res_tr = run_patching_suite(model, pack_tr, device, batch_pairs=args.batch_pairs, save_layer_pools=True)
        print(f"  TRAIN patching done in {time.perf_counter() - t_p:.1f}s | parity={res_tr['max_parity_diff']:.5f} | cls_init_diff={res_tr['max_cls_init_diff']:.6f} | tile_init_diff={res_tr['max_tile_init_diff']:.6f}", flush=True)

        t_p = time.perf_counter()
        print("Running bidirectional patching on VAL replication pairs (orig + transpose)...", flush=True)
        res_va = run_patching_suite(model, pack_va, device, batch_pairs=args.batch_pairs, save_layer_pools=True)
        res_va_t = run_patching_suite(model, pack_va_t, device, batch_pairs=args.batch_pairs, save_layer_pools=False)
        print(f"  VAL patching (orig + trans) done in {time.perf_counter() - t_p:.1f}s", flush=True)

    # Summarize patching results cleanly on single-orientation targets (consistent with forward pass!)
    def _summarize_split(res, sel_idx, dc16_all, m1a_pred, m3a_pred):
        y_clean = res["clean_y"].astype(np.float64)
        q_clean = res["clean_q_opp"].astype(np.float64)
        # Orientation-consistent residuals for this exact forward pass
        r16 = y_clean - dc16_all[sel_idx]
        r129 = y_clean - m1a_pred[sel_idx]
        ybey = y_clean - m3a_pred[sel_idx]
        # Note: for opp_reply head, also define q_resid = q_clean - Ridge(129 -> q)
        # Here we score directly against total y_clean, r16, r129, q_clean, and ybey!
        large = np.abs(r16) >= 3.0

        def _eval_eff(eff_v: np.ndarray, eff_opp: np.ndarray) -> dict[str, object]:
            # Reversal rate on large |r16| >= 3pt: does patching flip sign of clean_y?
            # If clean_y > 0 (prefers A), patching B<-A or A<-B reduces gap; specifically eff_v > 0.5 * y_clean flips preference!
            rev_rate = float(np.mean((eff_v[large] * np.sign(y_clean[large])) > 0.5 * np.abs(y_clean[large]))) if np.any(large) else 0.0
            return {
                "on_total_y": _partial_r2_of_patch(y_clean, eff_v),
                "on_r16": _partial_r2_of_patch(r16, eff_v),
                "on_r129": _partial_r2_of_patch(r129, eff_v),
                "on_ybey_chunk2": _partial_r2_of_patch(ybey, eff_v),
                "on_q_opp_chunk1": _partial_r2_of_patch(q_clean, eff_opp),
                "large_r16_flip_rate": round(rev_rate, 4),
            }

        out_s = {
            "parity_max_diff": round(res["max_parity_diff"], 6),
            "cls_init_max_diff": round(res["max_cls_init_diff"], 6),
            "tile_init_max_diff": round(res["max_tile_init_diff"], 6),
            "input_channels": {k: _eval_eff(res["ch_eff_v"][k], res["ch_eff_opp"][k]) for k in res["ch_eff_v"]},
            "readout_slots": {k: _eval_eff(res["ro_eff_v"][k], res["ro_eff_opp"][k]) for k in res["ro_eff_v"]},
            "layers": {},
            "tile_x_cs_synergy": {},
        }
        n_L = next(iter(res["lay_eff_v"].values())).shape[0]
        for g in res["lay_eff_v"]:
            out_s["layers"][g] = [
                _eval_eff(res["lay_eff_v"][g][L], res["lay_eff_opp"][g][L]) for L in range(n_L)
            ]
        for L, jv in res["syn_joint_v"].items():
            iv = jv - res["lay_eff_v"]["tile_tokens"][L] - res["lay_eff_v"]["changed_cs_empty"][L]
            io = res["syn_joint_opp"][L] - res["lay_eff_opp"]["tile_tokens"][L] - res["lay_eff_opp"]["changed_cs_empty"][L]
            out_s["tile_x_cs_synergy"][str(L)] = {
                "joint": _eval_eff(jv, res["syn_joint_opp"][L]),
                "synergy_I": {
                    "rms_pts": round(float(np.sqrt(np.mean(iv ** 2))), 3),
                    "proj_on_y": round(float(np.dot(iv, y_clean) / max(float(np.dot(y_clean, y_clean)), 1e-12)), 4),
                    "proj_on_ybey": round(float(np.dot(iv, ybey) / max(float(np.dot(ybey, ybey)), 1e-12)), 4),
                    "proj_on_q_opp": round(float(np.dot(io, q_clean) / max(float(np.dot(q_clean, q_clean)), 1e-12)), 4),
                },
            }
        return out_s

    m1a_tr_p = m1a.predict(dX_tr_all)
    m1a_va_p = m1a.predict(dX_va_all)
    m3a_tr_p = m3a.predict(np.column_stack([dX_tr_all, q_tr_all]))
    m3a_va_p = m3a.predict(np.column_stack([dX_va_all, q_va_all]))

    sum_tr = _summarize_split(res_tr, sel_tr, dc16_tr_all, m1a_tr_p, m3a_tr_p)
    sum_va = _summarize_split(res_va, sel_va, dc16_va_all, m1a_va_p, m3a_va_p)
    sum_va_t = _summarize_split(res_va_t, sel_va, dc16_va_all, m1a_va_p, m3a_va_p)

    # --- 0C-3: Layer-wise PCA-subspace & Full Linear Dimensionality Probe on Upstream Pools ---
    print("\nRunning Stage 0C-3 layer-wise dimensionality probe (TRAIN -> VAL)...", flush=True)
    y_tr_c = res_tr["clean_y"].astype(np.float64)
    y_va_c = res_va["clean_y"].astype(np.float64)
    r129_tr_s = y_tr_c - m1a_tr_p[sel_tr]
    r129_va_s = y_va_c - m1a_va_p[sel_va]
    ybey_tr_s = y_tr_c - m3a_tr_p[sel_tr]
    ybey_va_s = y_va_c - m3a_va_p[sel_va]

    dim_probe = {}
    ranks = [1, 2, 4, 8, 16, 32, 64]
    for slot in ("cls", "leave_pool", "changed_occ_mean", "changed_cs_mean"):
        dim_probe[slot] = {"on_r129": {}, "on_ybey_chunk2": {}}
        for L in [1, 3, 5, 7, 9, 10]:
            Xtr = res_tr["pool_diffs"][slot][L].astype(np.float64)
            Xva = res_va["pool_diffs"][slot][L].astype(np.float64)
            dim_probe[slot]["on_r129"][f"L{L}"] = _fit_rrr_val_curve(Xtr, r129_tr_s, Xva, r129_va_s, ranks)
            dim_probe[slot]["on_ybey_chunk2"][f"L{L}"] = _fit_rrr_val_curve(Xtr, ybey_tr_s, Xva, ybey_va_s, ranks)

    # Also concat of all 4 slots at L=5, 7, 9, 10
    dim_probe["concat_all4"] = {"on_r129": {}, "on_ybey_chunk2": {}}
    for L in [5, 7, 9, 10]:
        Xtr = np.hstack([res_tr["pool_diffs"][s][L].astype(np.float64) for s in ("cls", "leave_pool", "changed_occ_mean", "changed_cs_mean")])
        Xva = np.hstack([res_va["pool_diffs"][s][L].astype(np.float64) for s in ("cls", "leave_pool", "changed_occ_mean", "changed_cs_mean")])
        dim_probe["concat_all4"]["on_r129"][f"L{L}"] = _fit_rrr_val_curve(Xtr, r129_tr_s, Xva, r129_va_s, ranks, ridge_alpha=100.0)
        dim_probe["concat_all4"]["on_ybey_chunk2"][f"L{L}"] = _fit_rrr_val_curve(Xtr, ybey_tr_s, Xva, ybey_va_s, ranks, ridge_alpha=100.0)

    # Print crisp console summary
    print("\n=== STAGE 0C-1: INPUT CHANNEL DONOR SWAPS (VAL, n=1024 exact-score) ===", flush=True)
    for k, v in sum_va["input_channels"].items():
        print(
            f"  {k:16s} | y_proj={v['on_total_y']['proj_share']:+.3f} (r={v['on_total_y']['corr']:+.3f}) | "
            f"q_opp_proj={v['on_q_opp_chunk1']['proj_share']:+.3f} | ybey_proj={v['on_ybey_chunk2']['proj_share']:+.3f} | flip={v['large_r16_flip_rate']*100:4.1f}%"
        )

    print("\n=== STAGE 0C-2a: READOUT SLOT SWAPS (VAL, post trunk_ln) ===", flush=True)
    for k, v in sum_va["readout_slots"].items():
        print(
            f"  {k:16s} | y_proj={v['on_total_y']['proj_share']:+.3f} (r={v['on_total_y']['corr']:+.3f}) | "
            f"q_opp_proj={v['on_q_opp_chunk1']['proj_share']:+.3f} | ybey_proj={v['on_ybey_chunk2']['proj_share']:+.3f} | flip={v['large_r16_flip_rate']*100:4.1f}%"
        )

    print("\n=== STAGE 0C-2b: LAYER-BY-LAYER TOKEN-GROUP PROJ SHARE ON TOTAL y / y_beyond_opp (VAL) ===", flush=True)
    hdr = "Layer | " + " | ".join(f"{g[:11]:11s}" for g in sum_va["layers"])
    print(hdr)
    for L in range(11):
        row_y = f"L{L:2d} y | " + " | ".join(f"{sum_va['layers'][g][L]['on_total_y']['proj_share']:+11.3f}" for g in sum_va["layers"])
        print(row_y)
    print("--- Same on Chunk 2 (y_beyond_opp) ---")
    for L in range(11):
        row_b = f"L{L:2d} b | " + " | ".join(f"{sum_va['layers'][g][L]['on_ybey_chunk2']['proj_share']:+11.3f}" for g in sum_va["layers"])
        print(row_b)

    print("\n=== STAGE 0C-3: UPSTREAM PCA-SUBSPACE VAL R2 ON r_129 & y_beyond_opp ===", flush=True)
    for slot in ("cls", "leave_pool", "changed_occ_mean", "changed_cs_mean", "concat_all4"):
        for tgt in ("on_r129", "on_ybey_chunk2"):
            L_key = "L9" if "L9" in dim_probe[slot][tgt] else "L10"
            d9 = dim_probe[slot][tgt][L_key]
            print(f"  {slot:16s} {tgt:14s} ({L_key}): k4={d9['pca_k4']:+.3f} k8={d9['pca_k8']:+.3f} k16={d9['pca_k16']:+.3f} k32={d9['pca_k32']:+.3f} k64={d9['pca_k64']:+.3f} full={d9['full_linear']:+.3f}")

    out = {
        "n_train_pairs": int(len(sel_tr)),
        "n_val_pairs": int(len(sel_va)),
        "mean_squares_per_partition_val": sq_stats,
        "chunk2_reliability_val_eq0": chunk2_reliability,
        "train_patching": sum_tr,
        "val_patching_orig": sum_va,
        "val_patching_transpose": sum_va_t,
        "dim_probe_train_to_val": dim_probe,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage0c_paired_patching.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
