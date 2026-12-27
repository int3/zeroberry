#!/usr/bin/env python3
"""Rung 21 Gate 0 (Step 3) — Comprehensive Evaluation of All 5 Matched Arms + 1-Ply Lookahead + ALLETEN.

Evaluates:
  1. Cell-level `bag == 0` accuracy, WP-BCE, and Δ-MAE on held-out `dev` split (stratified by pivotal
     score-margin & `movegens_ply0` quartile!).
  2. Marginalized `bag == 1` (n=200) and `bag == 2` (n=200) WP regret, Top-1 match, and pairwise
     candidate-difference error `ε_{a,c}` on fresh untouched `VAL_R21` (`artifacts/tmp/r21_val_bank.jsonl.gz`),
     comparing:
       - `v1.5` baselines: `Q11`, `AS-4L160`, `AS-10L (3x ens)`
       - Gate 0 Arm 1: `blind_as4_wdl` (matched-data blind control)
       - Gate 0 Arm 2: `eg0_as4_wdl` (open-hands 4L WDL)
       - Gate 0 Arm 3: `eg0_as4_delta` (open-hands 4L Δ-dist -> exact external WP)
       - Gate 0 Arm 4: `eg0_as4_delta_half` (50% data curve)
       - Gate 0 Arm 5: `eg0_as10_delta` (open-hands 10L Δ-dist) + `eg0_as10_delta_tta` (2x transpose TTA)
       - 1-ply exact opponent-reply lookahead (`eg0_as4_delta_1ply_K8`, `eg0_as10_delta_1ply_K8`, `eg0_as10_delta_1ply_K16`)
  3. Read-only `ALLETEN` Ply 23 (200 racks after `B6.ALLEE`) recall on ALL racks & `8K.*` tactical killer racks.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r21_gate0_train_eg0 import _make_split, _prep_blind_batch, _prep_eg0_batch, _wp_bce  # noqa: E402
from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES  # noqa: E402
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet  # noqa: E402
from zeroberry.models.eg0 import (  # noqa: E402
    EG0ModelConfig,
    ZeroBerryEG0Net,
    delta_logits_to_expected_delta,
    delta_logits_to_mover_wp,
    transpose_eg0_board_tensors,
    wdl_logits_to_mover_wp,
)
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.qnet import get_transpose_sq_perm  # noqa: E402
from zeroberry.search import _compute_bag2_ordered_probs  # noqa: E402


def _load_ckpt_model(path: Path, device: torch.device) -> tuple[torch.nn.Module, str]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mtype = ck.get("model_type", "eg0")
    if mtype == "as_blind":
        m = ZeroBerryASNet(AfterstateModelConfig.from_dict(ck["model_config"])).to(device)
        m.load_state_dict(ck["model_state_dict"], strict=True)
        m.eval()
        return m, "blind"
    cfg = EG0ModelConfig.from_dict(ck["model_config"])
    m = ZeroBerryEG0Net(cfg).to(device)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m.eval()
    return m, cfg.mode


def _eval_part1_dev_cells(
    cache_path: Path,
    ckpt_dir: Path,
    weights_dir: str,
    device: torch.device,
) -> dict[str, Any]:
    z = np.load(cache_path)
    data = {k: z[k] for k in z.files}
    _, dv_all = _make_split(data["game_seed"], train_frac=1.0, dev_frac=0.10)
    dv_idx = dv_all[data["parent_bag"][dv_all] > 0]  # matched parent_bag ∈ {1, 2} transitions

    cur_lead_m = data["my_score"][dv_idx].astype(np.int32) - data["opp_score"][dv_idx].astype(np.int32)
    ed_t = data["exact_delta"][dv_idx].astype(np.int32)
    fin_m = cur_lead_m + ed_t
    pivotal = np.abs(fin_m) <= 20
    mg = data["movegens_ply0"][dv_idx]
    q25, q75 = np.percentile(mg, [25, 75])
    easy_q1 = mg <= q25
    hard_q4 = mg >= q75

    rel = load_release_defaults(weights_dir, preset="search")
    ck_v15 = torch.load(rel["rollout_as_checkpoint"], map_location="cpu", weights_only=False)
    v15_as4 = ZeroBerryASNet(AfterstateModelConfig.from_dict(ck_v15["model_config"])).to(device)
    v15_as4.load_state_dict(ck_v15["model_state_dict"], strict=True)
    v15_as4.eval()

    arms: list[tuple[str, torch.nn.Module, str]] = [("v1.5_as4_blind", v15_as4, "blind")]
    for name in ("blind_as4_wdl", "eg0_as4_wdl", "eg0_as4_delta", "eg0_as4_delta_half", "eg0_as10_delta"):
        p = ckpt_dir / f"{name}.pt"
        if p.exists():
            m, mode = _load_ckpt_model(p, device)
            arms.append((name, m, mode))

    print(f"\n=== PART 1: Held-Out bag==0 Cell Diagnostics (dev parent_bag∈{{1,2}}, N={len(dv_idx):,}, pivotal={100*pivotal.mean():.1f}%, mg Q1<={int(q25)} Q4>={int(q75)}) ===")
    print(f"{'Model':<20} | {'All BCE':>7} {'All Acc':>7} {'Δ MAE':>6} | {'Piv BCE':>7} {'Piv Acc':>7} | {'Q1 Acc':>7} {'Q4 Acc':>7}")
    print("-" * 88)
    out: dict[str, Any] = {}
    with torch.inference_mode():
        for name, m, mode in arms:
            bces, accs, maes = [], [], []
            for off in range(0, len(dv_idx), 512):
                sub = dv_idx[off : off + 512]
                if mode == "blind":
                    inp, _, wp_tgt = _prep_blind_batch(data, sub, device, None, False)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        wdl_l, _, _ = m(**inp)
                    wp_p = wdl_logits_to_mover_wp(wdl_l)
                    mae_b = torch.zeros_like(wp_p)
                else:
                    inp, _, cur_l, wp_tgt = _prep_eg0_batch(data, sub, device, None, False, mode)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = m(**inp)
                    if mode == "delta":
                        wp_p = delta_logits_to_mover_wp(logits, cur_l)
                        ed_p = delta_logits_to_expected_delta(logits)
                        ed_sub = torch.from_numpy(data["exact_delta"][sub].astype(np.float32)).to(device)
                        mae_b = (ed_p - ed_sub).abs()
                    else:
                        wp_p = wdl_logits_to_mover_wp(logits)
                        mae_b = torch.zeros_like(wp_p)
                bces.append(_wp_bce(wp_p, wp_tgt).cpu().numpy())
                accs.append(((wp_p > 0.5) == (wp_tgt > 0.5)).float().cpu().numpy())
                maes.append(mae_b.cpu().numpy())
            bce_a = np.concatenate(bces)
            acc_a = np.concatenate(accs)
            mae_a = np.concatenate(maes)
            res = {
                "all_bce": round(float(bce_a.mean()), 4),
                "all_acc": round(100.0 * float(acc_a.mean()), 2),
                "delta_mae": round(float(mae_a.mean()), 2),
                "piv_bce": round(float(bce_a[pivotal].mean()), 4),
                "piv_acc": round(100.0 * float(acc_a[pivotal].mean()), 2),
                "q1_acc": round(100.0 * float(acc_a[easy_q1].mean()), 2),
                "q4_acc": round(100.0 * float(acc_a[hard_q4].mean()), 2),
            }
            out[name] = res
            mae_s = f"{res['delta_mae']:6.2f}" if mode == "delta" else "   n/a"
            print(f"{name:<20} | {res['all_bce']:7.4f} {res['all_acc']:6.2f}% {mae_s} | {res['piv_bce']:7.4f} {res['piv_acc']:6.2f}% | {res['q1_acc']:6.2f}% {res['q4_acc']:6.2f}%")
    return out


@torch.inference_mode()
def _score_eg0_0ply_state(
    model: ZeroBerryEG0Net,
    mode: str,
    as_bt: torch.Tensor,         # [M, 225]
    as_bb: torch.Tensor,         # [M, 225]
    as_cs: torch.Tensor,         # [M, 225, 2]
    as_csc: torch.Tensor,        # [M, 225, 2]
    as_anc: torch.Tensor,        # [M, 225, 2]
    leave_m: np.ndarray,         # [M, 27] uint8
    unseen_u: np.ndarray,        # [27] uint8
    w_t0: np.ndarray,            # [W] uint8
    w_t1: np.ndarray,            # [W] uint8
    w_probs: np.ndarray,         # [W] float64
    bag: int,
    my_sc_after: np.ndarray,     # [M] int32 (root mover score after move)
    opp_sc: int,                 # root opponent score
    turn_next: int,
    device: torch.device,
    sq_perm: torch.Tensor | None = None,
    tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Score ALL M × W open-hands cells in one batched GPU forward and return `(wp_us [M], cell_wp_us [M, W])`."""
    M = int(as_bt.shape[0])
    W = int(w_probs.shape[0])
    N = M * W

    # Build [W, 27] drawn counts -> mover_rack[W, 27] = unseen - drawn, opp_rack[M, W, 27] = leave + drawn
    drawn_c = np.zeros((W, ALPHABET_SIZE), dtype=np.int16)
    for wi in range(W):
        drawn_c[wi, int(w_t0[wi])] += 1
        if bag == 2:
            drawn_c[wi, int(w_t1[wi])] += 1
    mover_w = (unseen_u.astype(np.int16)[None, :] - drawn_c).astype(np.uint8)  # [W, 27]
    mover_mw = np.broadcast_to(mover_w[None, :, :], (M, W, ALPHABET_SIZE)).reshape(N, ALPHABET_SIZE).copy()
    opp_mw = (leave_m[:, None, :].astype(np.int16) + drawn_c[None, :, :]).astype(np.uint8).reshape(N, ALPHABET_SIZE)

    # Expand board tensors [M, ...] -> [M*W, ...]
    bt = as_bt.unsqueeze(1).expand(M, W, BOARD_SQUARES).reshape(N, BOARD_SQUARES)
    bb = as_bb.unsqueeze(1).expand(M, W, BOARD_SQUARES).reshape(N, BOARD_SQUARES)
    cs = as_cs.unsqueeze(1).expand(M, W, BOARD_SQUARES, 2).reshape(N, BOARD_SQUARES, 2)
    csc = as_csc.unsqueeze(1).expand(M, W, BOARD_SQUARES, 2).reshape(N, BOARD_SQUARES, 2)
    anc = as_anc.unsqueeze(1).expand(M, W, BOARD_SQUARES, 2).reshape(N, BOARD_SQUARES, 2)
    mr = torch.from_numpy(mover_mw).to(device)
    or_ = torch.from_numpy(opp_mw).to(device)
    consec = torch.zeros((N,), device=device, dtype=torch.int16)
    turn = torch.full((N,), turn_next, device=device, dtype=torch.int16)

    # Opponent-to-move's score = opp_sc; waiting player (us)'s score = my_sc_after
    my_sc_opp = torch.full((N,), opp_sc, device=device, dtype=torch.int16)
    opp_sc_us = torch.from_numpy(np.repeat(my_sc_after.astype(np.int16), W)).to(device)
    cur_lead_opp = my_sc_opp.int() - opp_sc_us.int()

    def _run_fwd(b_t, b_b, c_s, c_sc, a_nc) -> torch.Tensor:
        outs = []
        for off in range(0, N, 512):
            sl = slice(off, off + 512)
            kw: dict[str, Any] = {
                "board_tiles": b_t[sl], "board_is_blank": b_b[sl],
                "cross_sets": c_s[sl], "cross_scores": c_sc[sl], "anchors": a_nc[sl],
                "mover_rack": mr[sl], "opp_rack": or_[sl],
                "consec": consec[sl], "turn": turn[sl],
            }
            if mode == "wdl":
                kw["my_score"] = my_sc_opp[sl]
                kw["opp_score"] = opp_sc_us[sl]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(model(**kw).float())
        return torch.cat(outs, dim=0)

    logits = _run_fwd(bt, bb, cs, csc, anc)
    if tta and sq_perm is not None:
        bt_t, bb_t, cs_t, csc_t, anc_t = transpose_eg0_board_tensors(bt, bb, cs, csc, anc, sq_perm)
        logits = 0.5 * (logits + _run_fwd(bt_t, bb_t, cs_t, csc_t, anc_t))

    if mode == "delta":
        wp_opp = delta_logits_to_mover_wp(logits, cur_lead_opp)
    else:
        wp_opp = wdl_logits_to_mover_wp(logits)
    wp_us_mw = (1.0 - wp_opp).reshape(M, W).cpu().numpy()
    wp_us_m = wp_us_mw @ w_probs
    return wp_us_m, wp_us_mw


def _build_afterstates_from_csr(
    pool: AfterstatePool,
    obs: Any,
    csr: Any,
    env_indices: np.ndarray,
    local_indices: np.ndarray,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Compute exact post-move afterstates + `(leave_counts, unseen_counts)` from `(obs, csr)`."""
    e_i = np.asarray(env_indices, dtype=np.int32)
    l_i = np.asarray(local_indices, dtype=np.int32)
    g_i = csr.move_offsets[e_i] + l_i
    as_v = pool.compute(
        obs.board_tiles,
        obs.board_is_blank,
        e_i,
        csr.move_type[g_i],
        csr.row[g_i],
        csr.col[g_i],
        csr.dir[g_i],
        csr.tiles_length[g_i],
        csr.tiles[g_i],
        csr.tile_is_blank[g_i],
        copy_output=False,
    )
    return as_v, csr.leave_counts[g_i].copy(), obs.unseen_counts[e_i].copy()


@torch.inference_mode()
def _score_eg0_1ply_state(
    model: ZeroBerryEG0Net,
    v1: VecGameEnv,
    sv: VecGameEnv,
    pool: AfterstatePool,
    q11: NeuralQPolicy,
    obs_root: Any,
    cands: list[int],
    after_lead_us: np.ndarray,
    w_t0: np.ndarray,
    w_t1: np.ndarray,
    w_probs: np.ndarray,
    bag: int,
    turn_next: int,
    k_opp: int,
    device: torch.device,
) -> np.ndarray:
    """1-ply exact opponent-reply minimax using `ZeroBerryEG0Net` (mode='delta') at our reply turn (`ply_in_eg=1`).

    For each `(candidate a, world w)` cell:
      - Generates opponent's legal moves at `bag == 0` in C.
      - Takes exact terminal outcomes for any going-out move (`leave == 0`).
      - Selects opponent's top `k_opp` non-going-out replies (union of `Q11` top `k_opp` + top-2 raw score, capped at `k_opp`).
      - Builds all post-reply afterstates in C via `AfterstatePool.build_batch`, evaluates ALL of them
        in one batched GPU pass of `ZeroBerryEG0Net` (now OUR turn at `bag == 0`!), and picks opponent's
        minimax reply `min_r WP_us(r)` (tie-broken by `min_r (lead_us_after_r + E[Δ_us(r)])`).
    """
    M = len(cands)
    W = len(w_probs)
    S = sv.batch_size
    pairs_mw = [(mi, wi) for mi in range(M) for wi in range(W)]
    cell_wp_us = np.zeros((M, W), dtype=np.float64)
    tile_pts = model.tile_scores_raw.cpu().numpy()

    src_b = np.full((S,), -1, dtype=np.int32)
    cnd_b = np.zeros((S,), dtype=np.int32)
    t0_b = np.zeros((S,), dtype=np.uint8)
    t1_b = np.zeros((S,), dtype=np.uint8)

    for off in range(0, len(pairs_mw), S):
        ch = pairs_mw[off : off + S]
        nu = len(ch)
        src_b[:nu] = 0
        if nu < S:
            src_b[nu:] = -1
        for k_i, (mi, wi) in enumerate(ch):
            cnd_b[k_i] = cands[mi]
            t0_b[k_i] = w_t0[wi]
            t1_b[k_i] = w_t1[wi]
        if bag == 1:
            obs_f, csr_f = sv.fork_bag1_exact_csr(v1, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False)
        else:
            obs_f, csr_f = sv.fork_bag2_exact_csr(v1, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False)

        # Score opponent's moves with Q11 in one batched pass across all `nu` slots
        live_slots = np.arange(nu, dtype=np.int32)
        _, wq_all, _, _, _, _ = q11._score_csr_tensors_with_probs(
            obs_f, csr_f, live_slots, use_coarse_filter=False
        )
        wq_np = wq_all.cpu().numpy()
        slot_off = csr_f.move_offsets[: nu + 1] - csr_f.move_offsets[0]

        # Select top k_opp replies per slot + check exact going-out moves immediately!
        eval_envs: list[int] = []
        eval_locs: list[int] = []
        eval_meta: list[tuple[int, int, int, int]] = []  # (k_i, mi, wi, lead_us_after_r)
        best_term_wp: dict[int, tuple[float, float]] = {}  # k_i -> (min_wp_us, min_fin_us)

        for k_i, (mi, wi) in enumerate(ch):
            lo, hi = int(csr_f.move_offsets[k_i]), int(csr_f.move_offsets[k_i + 1])
            n_leg = hi - lo
            if n_leg == 0:
                best_term_wp[k_i] = (1.0 if after_lead_us[mi] > 0 else (0.5 if after_lead_us[mi] == 0 else 0.0), float(after_lead_us[mi]))
                continue
            opp_rk_sz = int(obs_f.my_rack[k_i].sum())
            us_rk_pts = int(np.dot(obs_f.unseen_counts[k_i].astype(np.float32), tile_pts))
            mt = csr_f.move_type[lo:hi]
            tp = csr_f.tiles_played[lo:hi]
            sc = csr_f.score[lo:hi]

            # Exact going-out moves (bag==0 & place & tiles_played == opp_rk_sz): opponent gets +2 * us_rk_pts!
            go_mask = (mt == 0) & (tp == opp_rk_sz)
            if np.any(go_mask):
                max_go_sc = int(sc[go_mask].max())
                fin_us = int(after_lead_us[mi]) - max_go_sc - 2 * us_rk_pts
                wp_go = 1.0 if fin_us > 0 else (0.5 if fin_us == 0 else 0.0)
                best_term_wp[k_i] = (wp_go, float(fin_us))
                if wp_go == 0.0:
                    # Opponent has a forced 1-ply going-out win -> exact 0.0 WP for us!
                    continue

            # Select non-going-out top replies: Q11 top-(k_opp-2) ∪ raw score top-2
            q_lo, q_hi = int(slot_off[k_i]), int(slot_off[k_i + 1])
            wq_sl = wq_np[q_lo:q_hi]
            ord_q = np.argsort(-wq_sl, kind="stable")
            ord_sc = np.argsort(-sc, kind="stable")
            chosen_r: list[int] = []
            seen_r: set[int] = set()
            for r in ord_q:
                ri = int(r)
                if not go_mask[ri] and ri not in seen_r:
                    seen_r.add(ri); chosen_r.append(ri)
                    if len(chosen_r) >= max(1, k_opp - 2):
                        break
            for r in ord_sc:
                ri = int(r)
                if not go_mask[ri] and ri not in seen_r:
                    seen_r.add(ri); chosen_r.append(ri)
                    if len(chosen_r) >= k_opp:
                        break
            for ri in chosen_r:
                eval_envs.append(k_i)
                eval_locs.append(ri)
                eval_meta.append((k_i, mi, wi, int(after_lead_us[mi]) - int(sc[ri])))

        # Batch-build ALL opponent-reply afterstates in C & evaluate with ZeroBerryEG0Net (now OUR turn!)
        slot_best: dict[int, tuple[float, float]] = dict(best_term_wp)
        if eval_envs:
            as_v, rep_leave, rep_unseen = _build_afterstates_from_csr(
                pool,
                obs_f,
                csr_f,
                np.asarray(eval_envs, dtype=np.int32),
                np.asarray(eval_locs, dtype=np.int32),
            )
            n_ev = len(eval_envs)
            bt = torch.from_numpy(as_v.board_tiles[:n_ev].reshape(n_ev, BOARD_SQUARES)).to(device)
            bb = torch.from_numpy(as_v.board_is_blank[:n_ev].reshape(n_ev, BOARD_SQUARES)).to(device)
            cs = torch.from_numpy(as_v.cross_sets[:n_ev].reshape(n_ev, BOARD_SQUARES, 2).astype(np.int32)).to(device)
            csc = torch.from_numpy(as_v.cross_scores[:n_ev].reshape(n_ev, BOARD_SQUARES, 2)).to(device)
            anc = torch.from_numpy(as_v.anchors[:n_ev].reshape(n_ev, BOARD_SQUARES, 2)).to(device)
            # After opponent plays r: OUR rack is rep_unseen (mover-to-move!), opponent's remaining rack is rep_leave!
            mr = torch.from_numpy(rep_unseen).to(device)
            or_ = torch.from_numpy(rep_leave).to(device)
            consec = torch.zeros((n_ev,), device=device, dtype=torch.int16)
            turn = torch.full((n_ev,), turn_next + 1, device=device, dtype=torch.int16)
            leads_us = torch.tensor([m[3] for m in eval_meta], device=device, dtype=torch.int32)

            logits_l = []
            for e_off in range(0, n_ev, 512):
                sl = slice(e_off, e_off + 512)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits_l.append(
                        model(
                            board_tiles=bt[sl], board_is_blank=bb[sl], cross_sets=cs[sl],
                            cross_scores=csc[sl], anchors=anc[sl], mover_rack=mr[sl], opp_rack=or_[sl],
                            consec=consec[sl], turn=turn[sl],
                        ).float()
                    )
            logits_all = torch.cat(logits_l, dim=0)
            wp_us_r = delta_logits_to_mover_wp(logits_all, leads_us).cpu().numpy()
            ed_us_r = delta_logits_to_expected_delta(logits_all).cpu().numpy()

            for ei, (k_i, _mi, _wi, l_us) in enumerate(eval_meta):
                cand_key = (float(wp_us_r[ei]), float(l_us) + float(ed_us_r[ei]))
                if k_i not in slot_best or cand_key < slot_best[k_i]:
                    slot_best[k_i] = cand_key

        for k_i, (mi, wi) in enumerate(ch):
            cell_wp_us[mi, wi] = slot_best[k_i][0]

    return cell_wp_us @ w_probs


def _summarize_regret(
    name: str,
    regrets: np.ndarray,
    ref_regrets: np.ndarray,
    top1: np.ndarray,
    eps_diff: np.ndarray,
    easy_mask: np.ndarray,
    hard_mask: np.ndarray,
) -> dict[str, Any]:
    diff = regrets - ref_regrets
    ci = 1.96 * float(np.std(diff, ddof=1)) / np.sqrt(max(1, len(diff)))
    return {
        "regret_pct": round(100.0 * float(regrets.mean()), 2),
        "vs_as10_pct": round(100.0 * float(diff.mean()), 2),
        "vs_as10_ci": round(100.0 * ci, 2),
        "top1_pct": round(100.0 * float(top1.mean()), 1),
        "eps_top2_pct": round(100.0 * float(eps_diff.mean()), 2),
        "easy_reg_pct": round(100.0 * float(regrets[easy_mask].mean()), 2),
        "hard_reg_pct": round(100.0 * float(regrets[hard_mask].mean()), 2),
    }


def _eval_part2_val_bank(
    val_bank_path: Path,
    ckpt_dir: Path,
    weights_dir: str,
    device: torch.device,
    run_1ply: bool = True,
) -> dict[str, Any]:
    with gzip.open(val_bank_path, "rt") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    print(f"\n=== PART 2: Fresh Untouched VAL_R21 Marginalized Bank (N={len(rows)}: {sum(r['bag']==1 for r in rows)} b1 + {sum(r['bag']==2 for r in rows)} b2) ===", flush=True)

    sq_perm = get_transpose_sq_perm(device)
    rel = load_release_defaults(weights_dir, preset="search")

    # Load all trained Gate 0 checkpoints
    blind_m, _ = _load_ckpt_model(ckpt_dir / "blind_as4_wdl.pt", device)
    eg0_models: dict[str, tuple[ZeroBerryEG0Net, str]] = {}
    for nm in ("eg0_as4_wdl", "eg0_as4_delta", "eg0_as4_delta_half", "eg0_as10_delta"):
        p = ckpt_dir / f"{nm}.pt"
        if p.exists():
            m, md = _load_ckpt_model(p, device)
            eg0_models[nm] = (m, md)  # type: ignore[assignment]

    methods = [
        "v1.5_Q11", "v1.5_AS4", "v1.5_AS10", "blind_as4_wdl",
        "eg0_as4_wdl", "eg0_as4_delta", "eg0_as4_delta_half", "eg0_as10_delta", "eg0_as10_delta_tta",
    ]
    if run_1ply:
        methods.extend(["eg0_as4_delta_1ply_K8", "eg0_as10_delta_1ply_K8", "eg0_as10_delta_1ply_K16"])

    # Per-bag accumulators
    res_store: dict[int, dict[str, dict[str, list[float]]]] = {
        bg: {m: {"reg": [], "top1": [], "eps": [], "ms": []} for m in methods} for bg in (1, 2)
    }
    hard_mg: dict[int, list[float]] = {1: [], 2: []}

    t0 = time.perf_counter()
    with GameContext() as ctx:
        q11 = NeuralQPolicy.from_checkpoint(
            rel["agent"], device=str(device), use_bf16=True, compile_model=False,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=int(rel.get("coarse_q_k", 64)),
        )
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v1, \
             VecGameEnv(ctx, batch_size=64, num_threads=8, include_diagnostics=False) as sv, \
             AfterstatePool(ctx, num_threads=8, initial_capacity=4096) as pool:

            for idx, r in enumerate(rows):
                bg = int(r["bag"])
                cands = [int(x) for x in r["cands"]]
                M = len(cands)
                after_lead_us = np.asarray(r["after_lead_us"], dtype=np.int32)
                w_t0 = np.asarray(r["w_t0"], dtype=np.uint8)
                w_t1 = np.asarray(r["w_t1"], dtype=np.uint8)
                w_probs = np.asarray(r["w_probs"], dtype=np.float64)
                ed_opp = np.asarray(r["exact_delta_opp"], dtype=np.int32)  # [M, W]
                mg_p0 = np.asarray(r["mg_ply0"], dtype=np.float64)
                hard_mg[bg].append(float(mg_p0.mean()))

                # Exact marginalized ground truth WP [M]
                al_col = after_lead_us[:, None]
                true_cell_wp = (ed_opp < al_col).astype(np.float64) + 0.5 * (ed_opp == al_col).astype(np.float64)
                true_wp = true_cell_wp @ w_probs
                best_wp = float(true_wp.max())
                ord_true = np.argsort(-true_wp, kind="stable")
                t_i0, t_i1 = int(ord_true[0]), int(ord_true[1])
                true_gap_01 = float(true_wp[t_i0] - true_wp[t_i1])

                v1.load_cgp(r["cgp"], slot=0, turn_number=int(r["turn"]))
                obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                lo = int(csr.move_offsets[0])

                # Build post-move afterstates ONCE in C for all M candidates!
                as_v, leave_m, _ = _build_afterstates_from_csr(
                    pool, obs, csr, np.zeros((M,), dtype=np.int32), np.asarray(cands, dtype=np.int32)
                )
                as_bt = torch.from_numpy(as_v.board_tiles[:M].reshape(M, BOARD_SQUARES)).to(device)
                as_bb = torch.from_numpy(as_v.board_is_blank[:M].reshape(M, BOARD_SQUARES)).to(device)
                as_cs = torch.from_numpy(as_v.cross_sets[:M].reshape(M, BOARD_SQUARES, 2).astype(np.int32)).to(device)
                as_csc = torch.from_numpy(as_v.cross_scores[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
                as_anc = torch.from_numpy(as_v.anchors[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
                as_np = torch.from_numpy(as_v.newly_placed[:M].reshape(M, BOARD_SQUARES)).to(device)
                unseen_u = obs.unseen_counts[0].copy()
                my_sc_pre = int(obs.my_score[0])
                opp_sc_pre = int(obs.opp_score[0])
                move_sc = np.asarray([int(csr.score[lo + c]) for c in cands], dtype=np.int32)
                my_sc_after = my_sc_pre + move_sc

                preds: dict[str, tuple[np.ndarray, float]] = {
                    "v1.5_Q11": (np.asarray(r["q11_wp"], dtype=np.float64), 0.0),
                    "v1.5_AS4": (np.asarray(r["as4_wp"], dtype=np.float64), 0.0),
                    "v1.5_AS10": (np.asarray(r["as10_wp"], dtype=np.float64), 0.0),
                }

                # Blind control
                t_b = time.perf_counter()
                pre_sc = np.tile(obs.scalars[0, :6].astype(np.int32), (M, 1))
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    wdl_b, _, _ = blind_m(
                        board_tiles=as_bt, board_is_blank=as_bb, cross_sets=as_cs,
                        cross_scores=as_csc, anchors=as_anc, newly_placed=as_np,
                        leave_counts=torch.from_numpy(leave_m).to(device),
                        unseen_counts=torch.from_numpy(np.tile(unseen_u, (M, 1))).to(device),
                        pre_scalars=torch.from_numpy(pre_sc).to(device),
                        move_type=torch.from_numpy(np.asarray([csr.move_type[lo + c] for c in cands], dtype=np.uint8)).to(device),
                        move_score=torch.from_numpy(move_sc).to(device),
                        tiles_played=torch.from_numpy(np.asarray([csr.tiles_played[lo + c] for c in cands], dtype=np.uint8)).to(device),
                        is_bingo=torch.from_numpy(np.asarray([int(csr.tiles_played[lo + c] >= 7) for c in cands], dtype=np.uint8)).to(device),
                    )
                    wp_blind = wdl_logits_to_mover_wp(wdl_b).cpu().numpy()
                preds["blind_as4_wdl"] = (wp_blind, (time.perf_counter() - t_b) * 1000.0)

                # Open-hands 0-ply arms
                for nm, (m_eg, md) in eg0_models.items():
                    t_s = time.perf_counter()
                    wp_m, _ = _score_eg0_0ply_state(
                        m_eg, md, as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u,
                        w_t0, w_t1, w_probs, bg, my_sc_after, opp_sc_pre, int(r["turn"]) + 1, device,
                    )
                    preds[nm] = (wp_m, (time.perf_counter() - t_s) * 1000.0)
                    if nm == "eg0_as10_delta":
                        t_s = time.perf_counter()
                        wp_t, _ = _score_eg0_0ply_state(
                            m_eg, md, as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u,
                            w_t0, w_t1, w_probs, bg, my_sc_after, opp_sc_pre, int(r["turn"]) + 1, device,
                            sq_perm=sq_perm, tta=True,
                        )
                        preds["eg0_as10_delta_tta"] = (wp_t, (time.perf_counter() - t_s) * 1000.0)

                # 1-ply exact opponent-reply lookahead
                if run_1ply:
                    for tag, base_nm, k_opp in (
                        ("eg0_as4_delta_1ply_K8", "eg0_as4_delta", 8),
                        ("eg0_as10_delta_1ply_K8", "eg0_as10_delta", 8),
                        ("eg0_as10_delta_1ply_K16", "eg0_as10_delta", 16),
                    ):
                        m_eg, _ = eg0_models[base_nm]
                        t_s = time.perf_counter()
                        wp_1p = _score_eg0_1ply_state(
                            m_eg, v1, sv, pool, q11, obs, cands, after_lead_us,
                            w_t0, w_t1, w_probs, bg, int(r["turn"]) + 1, k_opp, device,
                        )
                        preds[tag] = (wp_1p, (time.perf_counter() - t_s) * 1000.0)

                # Record metrics
                for nm, (wp_arr, ms_v) in preds.items():
                    pick = int(np.argmax(wp_arr))
                    reg = max(0.0, best_wp - float(true_wp[pick]))
                    is_opt = 1.0 if reg <= 1e-9 else 0.0
                    pred_gap_01 = float(wp_arr[t_i0] - wp_arr[t_i1])
                    res_store[bg][nm]["reg"].append(reg)
                    res_store[bg][nm]["top1"].append(is_opt)
                    res_store[bg][nm]["eps"].append(abs(pred_gap_01 - true_gap_01))
                    res_store[bg][nm]["ms"].append(ms_v)

                if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                    print(f"  evaluated {idx+1}/{len(rows)} states ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary: dict[str, Any] = {}
    for bg in (1, 2):
        mg_arr = np.asarray(hard_mg[bg], dtype=np.float64)
        med_mg = float(np.median(mg_arr))
        easy_m = mg_arr <= med_mg
        hard_m = mg_arr > med_mg
        ref_reg = np.asarray(res_store[bg]["v1.5_AS10"]["reg"], dtype=np.float64)
        print(f"\n--- VAL_R21 bag == {bg} (N={len(mg_arr)}, median mean_mg={int(med_mg)}) ---")
        print(f"{'Method':<24} | {'Regret':>7} | {'Δ vs AS10 (95% CI)':>20} | {'Top1':>6} | {'ε_top2':>6} | {'Easy':>6} {'Hard':>6} | {'ms/st':>6}")
        print("-" * 102)
        summary[f"bag{bg}"] = {}
        for nm in methods:
            reg = np.asarray(res_store[bg][nm]["reg"], dtype=np.float64)
            t1 = np.asarray(res_store[bg][nm]["top1"], dtype=np.float64)
            ep = np.asarray(res_store[bg][nm]["eps"], dtype=np.float64)
            ms = float(np.mean(res_store[bg][nm]["ms"]))
            s = _summarize_regret(nm, reg, ref_reg, t1, ep, easy_m, hard_m)
            s["ms_per_state"] = round(ms, 1)
            summary[f"bag{bg}"][nm] = s
            print(
                f"{nm:<24} | {s['regret_pct']:6.2f}% | {s['vs_as10_pct']:+6.2f}% ± {s['vs_as10_ci']:5.2f}%   | "
                f"{s['top1_pct']:5.1f}% | {s['eps_top2_pct']:5.2f}% | {s['easy_reg_pct']:5.2f}% {s['hard_reg_pct']:5.2f}% | {ms:6.1f}"
            )
    return summary


def _eval_part3_alleten(ckpt_dir: Path, weights_dir: str, device: torch.device, run_1ply: bool = True) -> dict[str, Any]:
    """Read-only ALLETEN Ply 23 (bag==2 after B6.ALLEE) 200-rack tactical killer diagnostic."""
    print("\n=== PART 3: Read-Only ALLETEN Ply 23 (bag==2 after B6.ALLEE, 200 racks) ===", flush=True)
    gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    stop_idx = next(i for i, ln in enumerate(gcg_lines) if "ALLETEN -EELLT" in ln)
    pub = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_idx]), "ALLETEN"), hist_len=12)
    pre = np.load(ROOT_DIR / "artifacts/tmp/r19_ply23_search_replies.npz", allow_pickle=True)
    racks_7, reply_mls, reply_sius = pre["racks_7"], pre["reply_mls"][:, 0], pre["reply_sius"][:, 0]

    rel = load_release_defaults(weights_dir, preset="search")
    eg4, _ = _load_ckpt_model(ckpt_dir / "eg0_as4_delta.pt", device)
    eg10, _ = _load_ckpt_model(ckpt_dir / "eg0_as10_delta.pt", device)
    blind4, _ = _load_ckpt_model(ckpt_dir / "blind_as4_wdl.pt", device)

    idxs = np.linspace(0, len(racks_7) - 1, 200, dtype=int)
    eval_names = ["v1.5_Q11", "blind_as4_wdl", "eg0_as4_delta", "eg0_as10_delta"]
    if run_1ply:
        eval_names.extend(["eg0_as4_delta_1ply_K8", "eg0_as10_delta_1ply_K8"])
    ranks: dict[str, list[int]] = {k: [] for k in eval_names}
    is_8k: list[bool] = []

    with GameContext() as ctx:
        q11 = NeuralQPolicy.from_checkpoint(rel["agent"], device=str(device), use_bf16=True, compile_model=False)
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as rv, \
             VecGameEnv(ctx, batch_size=1, num_threads=2) as v1, \
             VecGameEnv(ctx, batch_size=64, num_threads=8) as sv, \
             AfterstatePool(ctx, num_threads=8, initial_capacity=4096) as pool:
            rv.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
            obs0, csr0 = rv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            bt2 = obs0.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
            bb2 = obs0.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
            lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
            ml_allee = {csr_move_to_siu(bt2, bb2, csr0, lo0 + k): k for k in range(hi0 - lo0)}["B6.ALLEE"]

            for ri in idxs:
                obs_s, csr_s = v1.fork_crn_opp_leave_csr(
                    rv, np.array([0], dtype=np.int32), np.array([ml_allee], dtype=np.int32),
                    np.array([777000 + int(ri)], dtype=np.uint64), racks_7[ri][None, :], None,
                    sort_by_equity=False, sort_moves=False,
                )
                lo, hi = int(csr_s.move_offsets[0]), int(csr_s.move_offsets[1])
                n_leg = hi - lo
                tgt = int(reply_mls[ri])
                is_8k.append(str(reply_sius[ri]).startswith("8K."))

                with torch.inference_mode():
                    _, wq, _, _, _, _ = q11._score_csr_tensors_with_probs(obs_s, csr_s, np.array([0], dtype=np.int32), use_coarse_filter=False)
                wq_np = wq[:n_leg].cpu().numpy()
                ranks["v1.5_Q11"].append(int(np.where(np.argsort(-wq_np, kind="stable") == tgt)[0][0]) + 1)

                # Evaluate over Q11 top-24 bag-emptying moves + tgt (covers exact pool cleanly!)
                mt = csr_s.move_type[lo:hi]; tp = csr_s.tiles_played[lo:hi]
                is_emp = (mt == 0) & (tp >= 2)
                cands = [int(x) for x in np.argsort(-wq_np, kind="stable") if is_emp[int(x)]][:24]
                if tgt not in cands:
                    cands.append(tgt)
                M = len(cands)
                tgt_pos = cands.index(tgt)

                # Unordered worlds for bag==2
                unseen_u = obs_s.unseen_counts[0].copy()
                u_let, p_ord = _compute_bag2_ordered_probs(unseen_u, opp_posterior=None)
                U = int(u_let.size)
                t0_l, t1_l, p_l = [], [], []
                for a in range(U):
                    for b in range(a, U):
                        pu = float(p_ord[a, b]) if a == b else float(p_ord[a, b] + p_ord[b, a])
                        if pu > 0.0:
                            t0_l.append(int(u_let[a])); t1_l.append(int(u_let[b])); p_l.append(pu)
                w_probs = np.asarray(p_l, dtype=np.float64)
                w_probs /= max(1e-12, float(w_probs.sum()))
                w_t0 = np.asarray(t0_l, dtype=np.uint8)
                w_t1 = np.asarray(t1_l, dtype=np.uint8)

                as_v, leave_m, _ = _build_afterstates_from_csr(
                    pool, obs_s, csr_s, np.zeros((M,), dtype=np.int32), np.asarray(cands, dtype=np.int32)
                )
                as_bt = torch.from_numpy(as_v.board_tiles[:M].reshape(M, BOARD_SQUARES)).to(device)
                as_bb = torch.from_numpy(as_v.board_is_blank[:M].reshape(M, BOARD_SQUARES)).to(device)
                as_cs = torch.from_numpy(as_v.cross_sets[:M].reshape(M, BOARD_SQUARES, 2).astype(np.int32)).to(device)
                as_csc = torch.from_numpy(as_v.cross_scores[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
                as_anc = torch.from_numpy(as_v.anchors[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
                as_np = torch.from_numpy(as_v.newly_placed[:M].reshape(M, BOARD_SQUARES)).to(device)
                move_sc = np.asarray([int(csr_s.score[lo + c]) for c in cands], dtype=np.int32)
                my_sc_pre = int(obs_s.my_score[0]); opp_sc_pre = int(obs_s.opp_score[0])
                my_sc_after = my_sc_pre + move_sc
                after_lead_us = my_sc_after - opp_sc_pre

                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    wdl_b, _, _ = blind4(
                        board_tiles=as_bt, board_is_blank=as_bb, cross_sets=as_cs,
                        cross_scores=as_csc, anchors=as_anc, newly_placed=as_np,
                        leave_counts=torch.from_numpy(leave_m).to(device),
                        unseen_counts=torch.from_numpy(np.tile(unseen_u, (M, 1))).to(device),
                        pre_scalars=torch.from_numpy(np.tile(obs_s.scalars[0, :6].astype(np.int32), (M, 1))).to(device),
                        move_type=torch.from_numpy(np.asarray([csr_s.move_type[lo + c] for c in cands], dtype=np.uint8)).to(device),
                        move_score=torch.from_numpy(move_sc).to(device),
                        tiles_played=torch.from_numpy(np.asarray([csr_s.tiles_played[lo + c] for c in cands], dtype=np.uint8)).to(device),
                        is_bingo=torch.from_numpy(np.asarray([int(csr_s.tiles_played[lo + c] >= 7) for c in cands], dtype=np.uint8)).to(device),
                    )
                    wp_b = wdl_logits_to_mover_wp(wdl_b).cpu().numpy()
                ranks["blind_as4_wdl"].append(int(np.where(np.argsort(-wp_b, kind="stable") == tgt_pos)[0][0]) + 1)

                for nm, m_eg in (("eg0_as4_delta", eg4), ("eg0_as10_delta", eg10)):
                    wp_m, _ = _score_eg0_0ply_state(
                        m_eg, "delta", as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u,
                        w_t0, w_t1, w_probs, 2, my_sc_after, opp_sc_pre, int(obs_s.turn_number[0]) + 1, device,
                    )
                    ranks[nm].append(int(np.where(np.argsort(-wp_m, kind="stable") == tgt_pos)[0][0]) + 1)

                if run_1ply:
                    for nm, m_eg in (("eg0_as4_delta_1ply_K8", eg4), ("eg0_as10_delta_1ply_K8", eg10)):
                        wp_1p = _score_eg0_1ply_state(
                            m_eg, v1, sv, pool, q11, obs_s, cands, after_lead_us,
                            w_t0, w_t1, w_probs, 2, int(obs_s.turn_number[0]) + 1, 8, device,
                        )
                        ranks[nm].append(int(np.where(np.argsort(-wp_1p, kind="stable") == tgt_pos)[0][0]) + 1)

    is_8k_arr = np.asarray(is_8k, dtype=bool)
    out: dict[str, Any] = {}
    for label, mask in (("ALL_200", np.ones(len(idxs), dtype=bool)), (f"8K_racks (n={int(is_8k_arr.sum())})", is_8k_arr)):
        print(f"\n  [{label}]")
        out[label] = {}
        for nm in eval_names:
            a = np.asarray(ranks[nm])[mask]
            s = {
                "top1_pct": round(100.0 * float(np.mean(a == 1)), 1),
                "top4_pct": round(100.0 * float(np.mean(a <= 4)), 1),
                "top8_pct": round(100.0 * float(np.mean(a <= 8)), 1),
                "med_rank": round(float(np.median(a)), 1),
            }
            out[label][nm] = s
            print(f"    {nm:<24} top1={s['top1_pct']:5.1f}%  top4={s['top4_pct']:5.1f}%  top8={s['top8_pct']:5.1f}%  med_rank={s['med_rank']:.1f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-path", default="artifacts/tmp/r21_gate0_eg0_cache.npz")
    ap.add_argument("--val-bank", default="artifacts/tmp/r21_val_bank.jsonl.gz")
    ap.add_argument("--ckpt-dir", default="artifacts/tmp/r21_gate0_ckpts")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--skip-1ply", action="store_true")
    ap.add_argument("--out", default="runs/r21-pre-endgame/gate0_eval.json")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    ckpt_dir = ROOT_DIR / args.ckpt_dir
    t0 = time.perf_counter()

    p1 = _eval_part1_dev_cells(ROOT_DIR / args.cache_path, ckpt_dir, args.weights_dir, device)
    p2 = _eval_part2_val_bank(ROOT_DIR / args.val_bank, ckpt_dir, args.weights_dir, device, run_1ply=not args.skip_1ply)
    p3 = _eval_part3_alleten(ckpt_dir, args.weights_dir, device, run_1ply=not args.skip_1ply)

    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump({"part1_dev_cells": p1, "part2_val_r21": p2, "part3_alleten_ply23": p3, "elapsed_s": round(time.perf_counter() - t0, 1)}, f, indent=2)
    print(f"\n[R21 Gate 0 Eval] COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
