#!/usr/bin/env python3
"""Rung 20 Gate 1 (Step 3) — Evaluate Trained bag ∈ {1, 2} Specialists on Untouched VAL Census + Audit + ALLETEN.

Evaluates ALL trained Gate 1 specialists strictly out-of-sample on:
  1. `N = 1,200` untouched fresh VAL inner `bag ∈ {1, 2}` states from `r20_gate0a_harvest.json.gz` (offset 300k),
     with 100% unpruned exact `bag 1/2` WP regret and pair-clustered 95% CIs across:
       - `v15_prod` (`Q11-S K=4 -> AS-4L160`)
       - `v15_all_AS10` (`all-legal AS-10L`)
       - `Qhead_b12_K{4,8} -> AS4_b12`
       - `Qfull_b12_K{4,8,16} -> AS4_b12`
       - `Q11_K4 -> AS4_b12` (isolates AS4 specialist alone!)
       - `Qfull_b12_K4 -> AS4_v15` (isolates Q specialist alone!)
       - `all_legal -> AS4_b12` & `all_legal -> AS4_b12_half` (50% vs 100% data scaling curve!)
       - `Qfull_b12_K{4,8,16} -> AS10_b12` & `all_legal -> AS10_b12` (capacity probe!)
  2. `200`-state uncensored ALL-LEGAL `bag == 2` audit comparing `M = 28` truncation regret of:
       - `AS-10L (v1.5)` vs `AS-10L_b12` vs `AS-4L160_b12`!
  3. Read-only `ALLETEN` Ply 23 (`200` racks after `B6.ALLEE`) rank & WP-regret check (ZERO training on ALLETEN!).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r20_gate0a_census import _eval_unpruned_exact, _pair_clustered_stats  # noqa: E402
from zeroberry._lib import BOARD_DIM  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.models.qnet import CoarseQHead  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402

EVAL_ARMS = (
    "v15_prod",
    "v15_all_AS10",
    "Q11_K4_AS4b12",
    "Qb12full_K4_AS4v15",
    "Qb12head_K4_AS4b12",
    "Qb12head_K8_AS4b12",
    "Qb12full_K4_AS4b12",
    "Qb12full_K8_AS4b12",
    "Qb12full_K16_AS4b12",
    "all_AS4b12_half",
    "all_AS4b12_full",
    "Qb12full_K4_AS10b12",
    "Qb12full_K8_AS10b12",
    "Qb12full_K16_AS10b12",
    "all_AS10b12_full",
)


def _score_q_head(q_pol: NeuralQPolicy, head: CoarseQHead, obs: Any, csr: Any, n_leg: int, device: torch.device) -> np.ndarray:
    def _t(a): return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)
    bt = _t(obs.board_tiles[:1]).reshape(1, 225)
    bb = _t(obs.board_is_blank[:1]).reshape(1, 225)
    cs = _t(obs.cross_sets[:1].astype(np.int32, copy=False)).reshape(1, 225, 2)
    csc = _t(obs.cross_scores[:1]).reshape(1, 225, 2)
    anc = _t(obs.anchors[:1]).reshape(1, 225, 2)
    rk = _t(obs.my_rack[:1])
    un = _t(obs.unseen_counts[:1])
    sca = _t(obs.scalars[:1, :6])
    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
    ei = torch.zeros((n_leg,), device=device, dtype=torch.int32)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        cls_h, sq_q, tile_ctx, _, _ = q_pol.model.encode_board_with_perim(bt, bb, cs, csc, anc, rk, un, sca)
        sc = head(
            cls_h, sq_q, tile_ctx, ei,
            _t(csr.move_type[lo:hi]), _t(csr.row[lo:hi]), _t(csr.col[lo:hi]), _t(csr.dir[lo:hi]),
            _t(csr.tiles_length[lo:hi]), _t(csr.tiles_played[lo:hi]),
            _t(csr.tiles[lo:hi]), _t(csr.tile_is_blank[lo:hi]),
            _t(csr.score[lo:hi]), _t(csr.leave_counts[lo:hi]), _t(csr.is_bingo[lo:hi]),
        )
    return sc.float().cpu().numpy()


def _worker(
    gpu_id: int,
    weights_dir: str,
    ckpts: dict[str, str],
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(gpu_id)

    try:
        rel = load_release_defaults(weights_dir, preset="search")
        live1 = np.array([True], dtype=np.bool_)
        with GameContext() as ctx:
            q11 = NeuralQPolicy.from_checkpoint(
                rel["agent"], device=str(device), use_bf16=True, compile_model=False,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            qb12_full = NeuralQPolicy.from_checkpoint(
                ckpts["q_full"], device=str(device), use_bf16=True, compile_model=False,
            )
            h_pl = torch.load(ckpts["q_head"], map_location="cpu", weights_only=False)
            qb12_head = CoarseQHead(d_q_hidden=int(h_pl["d_q_hidden"]), n_lv=int(h_pl["n_lv"])).to(device)
            qb12_head.load_state_dict(h_pl["state_dict"], strict=True)
            qb12_head.eval()

            as10_v15 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=512, device=str(device), use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as4_v15 = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11,
                as_ckpt=rel["rollout_as_checkpoint"],
                top_k=512, device=str(device), use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as4_b12_full = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11,
                as_ckpt=ckpts["as4_full"],
                top_k=512, device=str(device), use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as4_b12_half = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11,
                as_ckpt=ckpts["as4_half"],
                top_k=512, device=str(device), use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )
            as10_b12_full = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11,
                as_ckpt=ckpts["as10_full"],
                top_k=512, device=str(device), use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2,
            )

            base_kw = dict(
                prop_k=24, search_m=18, worlds_r1=160, halve_m2=6, worlds_r2=256,
                leaf_mode="as_ply2_k1", stage1_leaf_mode="as_ply2_k1", leaf_fast_single=True,
                rollout_as_min_bag=3, opp_as_k=2, late_bag_thresh=14, late_rollout_as_k=4,
                use_endgame_solver=True, eg_plies=15, eg_movegen_budget=256000,
                eg_close_fw_margin=20, eg_close_fw_exact_only=True, eg_margin=0,
                late_eg_solve=True, late_eg_max_bag=14, late_eg_movegen_budget=8000,
                late_eg_retry=True, late_eg_no_trunc_fw=True, bag12_eg_no_trunc_fw=False,
                use_exact_bag1=True, bag1_m=48, bag1_eg_movegen_budget=32000,
                use_exact_bag2=True, bag2_m=28, bag2_eg_movegen_budget=32000,
                bag12_no_decided_skip=True, num_threads=12, seed=20261226 + gpu_id * 1051,
            )
            srch_bnb = OnlineASSearchPolicy(ctx=ctx, as_policy=as10_v15, rollout_as_policy=as4_v15, cfg=SearchConfig(**base_kw, bag12_branch_and_bound=True))
            srch_unp = OnlineASSearchPolicy(ctx=ctx, as_policy=as10_v15, rollout_as_policy=as4_v15, cfg=SearchConfig(**base_kw, bag12_branch_and_bound=False))
            srch_unp._exact_bnb_pruning = False

            def _all_scores(as_pol: AfterStateRerankerPolicy, obs, csr, n_leg: int, fast: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                _, cl, wp, sp, nc = as_pol.score_top_k(obs, csr, live1, top_k=n_leg, fast_single=fast, use_coarse_filter=False)
                n_s = int(nc[0])
                w_arr = np.full((n_leg,), -1e9, dtype=np.float64)
                s_arr = np.zeros((n_leg,), dtype=np.float64)
                for k_i in range(n_s):
                    ml = int(cl[0, k_i])
                    w_arr[ml] = float(wp[0, k_i])
                    s_arr[ml] = float(sp[0, k_i])
                return cl[0, :n_s].astype(np.int32), w_arr, s_arr

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec:
                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    sid = int(task["sid"])
                    vec.load_cgp(task["cgp"], slot=0, turn_number=20)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    bag_sz = int(obs.bag_size[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_leg = hi - lo
                    if bag_sz not in (1, 2) or n_leg <= 1:
                        res_q.put(("ok", {"sid": sid, "skip": True}))
                        continue

                    with torch.inference_mode():
                        _, q11_c, _, _, _, _ = q11._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=True)
                        q11_coarse = q11_c[:n_leg].cpu().numpy().astype(np.float64)
                        _, qb_f, _, _, _, _ = qb12_full._score_csr_tensors_with_probs(obs, csr, np.array([0], dtype=np.int32), use_coarse_filter=False)
                        qb_full_wp = qb_f[:n_leg].cpu().numpy().astype(np.float64)
                    qb_head_sc = _score_q_head(q11, qb12_head, obs, csr, n_leg, device)

                    ord_q11c = np.argsort(-q11_coarse)
                    ord_qbf = np.argsort(-qb_full_wp)
                    ord_qbh = np.argsort(-qb_head_sc)

                    cl_a10v, a10v_wp, a10v_sp = _all_scores(as10_v15, obs, csr, n_leg, fast=False)
                    _, a4v_wp, _ = _all_scores(as4_v15, obs, csr, n_leg, fast=True)
                    cl_a4f, a4f_wp, _ = _all_scores(as4_b12_full, obs, csr, n_leg, fast=True)
                    _, a4h_wp, _ = _all_scores(as4_b12_half, obs, csr, n_leg, fast=True)
                    cl_a10f, a10f_wp, a10f_sp = _all_scores(as10_b12_full, obs, csr, n_leg, fast=True)

                    def _pk(cands, sc): return int(cands[int(np.argmax(sc[cands]))])
                    picks = {
                        "v15_prod": _pk(ord_q11c[:min(4, n_leg)], a4v_wp),
                        "v15_all_AS10": int(cl_a10v[0]),
                        "Q11_K4_AS4b12": _pk(ord_q11c[:min(4, n_leg)], a4f_wp),
                        "Qb12full_K4_AS4v15": _pk(ord_qbf[:min(4, n_leg)], a4v_wp),
                        "Qb12head_K4_AS4b12": _pk(ord_qbh[:min(4, n_leg)], a4f_wp),
                        "Qb12head_K8_AS4b12": _pk(ord_qbh[:min(8, n_leg)], a4f_wp),
                        "Qb12full_K4_AS4b12": _pk(ord_qbf[:min(4, n_leg)], a4f_wp),
                        "Qb12full_K8_AS4b12": _pk(ord_qbf[:min(8, n_leg)], a4f_wp),
                        "Qb12full_K16_AS4b12": _pk(ord_qbf[:min(16, n_leg)], a4f_wp),
                        "all_AS4b12_half": int(np.argmax(a4h_wp)),
                        "all_AS4b12_full": int(cl_a4f[0]),
                        "Qb12full_K4_AS10b12": _pk(ord_qbf[:min(4, n_leg)], a10f_wp),
                        "Qb12full_K8_AS10b12": _pk(ord_qbf[:min(8, n_leg)], a10f_wp),
                        "Qb12full_K16_AS10b12": _pk(ord_qbf[:min(16, n_leg)], a10f_wp),
                        "all_AS10b12_full": int(cl_a10f[0]),
                    }

                    # Reference exact solver: union of top-M from v15_AS10 + top-M from AS10_b12 + all picks!
                    m_short = 48 if bag_sz == 1 else 28
                    cand_set = list(dict.fromkeys(
                        [int(x) for x in cl_a10v[:min(m_short, cl_a10v.size)]]
                        + [int(x) for x in cl_a10f[:min(m_short, cl_a10f.size)]]
                        + list(picks.values())
                    ))
                    c_arr = np.asarray(cand_set, dtype=np.int32)
                    bnb_out: dict[str, Any] = {}
                    if bag_sz == 1:
                        best_ml = srch_bnb._solve_bag1_exact(
                            vec, obs, int(obs.player_on_turn[0]), c_arr, a10f_wp[c_arr].astype(np.float32), a10f_sp[c_arr].astype(np.float32),
                            out_exact_wp=bnb_out, all_legal=(c_arr.size >= n_leg), cand0_first=False,
                        )
                    else:
                        best_ml = srch_bnb._solve_bag2_exact(
                            vec, obs, csr, int(obs.player_on_turn[0]), c_arr, a10f_wp[c_arr].astype(np.float32), a10f_sp[c_arr].astype(np.float32),
                            out_exact_wp=bnb_out, all_legal=(c_arr.size >= n_leg), cand0_first=False,
                        )
                    v_star = float(bnb_out["exact_wp"][int(np.where(bnb_out["cand_locals"] == best_ml)[0][0])])

                    eval_u = np.asarray(sorted(set(picks.values()) | {int(best_ml)}), dtype=np.int32)
                    ex_map = _eval_unpruned_exact(srch_unp, vec, obs, csr, bag_sz, eval_u)
                    v_star = max(v_star, max(ex_map.values()))
                    arm_regs = {an: max(0.0, v_star - ex_map[picks[an]]) for an in EVAL_ARMS}

                    # Uncensored ALL-LEGAL bag==2 audit comparing M=28 truncation of v15_AS10 vs AS10_b12 vs AS4_b12!
                    audit_res = None
                    if bool(task["do_audit"]) and bag_sz == 2:
                        if n_leg > m_short:
                            all_arr = cl_a10f.astype(np.int32)
                            all_out: dict[str, Any] = {}
                            best_all = srch_bnb._solve_bag2_exact(
                                vec, obs, csr, int(obs.player_on_turn[0]), all_arr,
                                a10f_wp[all_arr].astype(np.float32), a10f_sp[all_arr].astype(np.float32),
                                out_exact_wp=all_out, all_legal=True, cand0_first=False,
                            )
                            # Compare exact best inside each model's top-28 shortlist!
                            s_v15 = cl_a10v[:min(28, cl_a10v.size)].astype(np.int32)
                            s_a10b = cl_a10f[:min(28, cl_a10f.size)].astype(np.int32)
                            s_a4b = cl_a4f[:min(28, cl_a4f.size)].astype(np.int32)
                            best_v15 = srch_bnb._solve_bag2_exact(vec, obs, csr, int(obs.player_on_turn[0]), s_v15, a10v_wp[s_v15].astype(np.float32), a10v_sp[s_v15].astype(np.float32), all_legal=False, cand0_first=False)
                            best_a10b = srch_bnb._solve_bag2_exact(vec, obs, csr, int(obs.player_on_turn[0]), s_a10b, a10f_wp[s_a10b].astype(np.float32), a10f_sp[s_a10b].astype(np.float32), all_legal=False, cand0_first=False)
                            best_a4b = srch_bnb._solve_bag2_exact(vec, obs, csr, int(obs.player_on_turn[0]), s_a4b, a4f_wp[s_a4b].astype(np.float32), np.zeros_like(s_a4b, dtype=np.float32), all_legal=False, cand0_first=False)
                            u_aud = np.asarray(sorted({int(best_all), int(best_v15), int(best_a10b), int(best_a4b)}), dtype=np.int32)
                            ex_aud = _eval_unpruned_exact(srch_unp, vec, obs, csr, 2, u_aud)
                            va = ex_aud[int(best_all)]
                            audit_res = {
                                "v15_AS10_trunc": max(0.0, va - ex_aud[int(best_v15)]),
                                "b12_AS10_trunc": max(0.0, va - ex_aud[int(best_a10b)]),
                                "b12_AS4_trunc": max(0.0, va - ex_aud[int(best_a4b)]),
                            }
                        else:
                            audit_res = {"v15_AS10_trunc": 0.0, "b12_AS10_trunc": 0.0, "b12_AS4_trunc": 0.0}

                    res_q.put(("ok", {"sid": sid, "skip": False, "bag_sz": bag_sz, "arm_regs": arm_regs, "audit": audit_res}))

            srch_bnb.close(); srch_unp.close(); as10_b12_full.close(); as4_b12_half.close(); as4_b12_full.close(); as4_v15.close(); as10_v15.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def _alleten_readonly_check(weights_dir: str, ckpts: dict[str, str]) -> dict[str, Any]:
    """Read-only ALLETEN Ply 23 (bag==2 after B6.ALLEE) 200-rack rank check (zero training on ALLETEN!)."""
    device = torch.device("cuda:0")
    gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    stop_idx = next(i for i, ln in enumerate(gcg_lines) if "ALLETEN -EELLT" in ln)
    pub = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_idx]), "ALLETEN"), hist_len=12)
    pre = np.load(ROOT_DIR / "artifacts/tmp/r19_ply23_search_replies.npz", allow_pickle=True)
    racks_7, reply_mls, reply_sius = pre["racks_7"], pre["reply_mls"][:, 0], pre["reply_sius"][:, 0]

    rel = load_release_defaults(weights_dir, preset="search")
    live1 = np.array([True], dtype=np.bool_)
    with GameContext() as ctx:
        q11 = NeuralQPolicy.from_checkpoint(rel["agent"], device="cuda:0", use_bf16=True, compile_model=False)
        qb_f = NeuralQPolicy.from_checkpoint(ckpts["q_full"], device="cuda:0", use_bf16=True, compile_model=False)
        as4_b = AfterStateRerankerPolicy.from_checkpoints(ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=ckpts["as4_full"], top_k=512, device="cuda:0", use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2)
        as10_b = AfterStateRerankerPolicy.from_checkpoints(ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q11, as_ckpt=ckpts["as10_full"], top_k=512, device="cuda:0", use_bf16=True, rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=2)
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as rv, VecGameEnv(ctx, batch_size=1, num_threads=2) as sv:
            rv.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
            obs0, csr0 = rv.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            bt2 = obs0.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM); bb2 = obs0.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
            lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
            ml_allee = {csr_move_to_siu(bt2, bb2, csr0, lo0 + k): k for k in range(hi0 - lo0)}["B6.ALLEE"]
            idxs = np.linspace(0, len(racks_7) - 1, 200, dtype=int)
            rks = {k: [] for k in ("q11", "qb12_full", "as4_b12", "as10_b12")}
            is_8k = []
            for ri in idxs:
                obs_s, csr_s = sv.fork_crn_opp_leave_csr(rv, np.array([0], dtype=np.int32), np.array([ml_allee], dtype=np.int32), np.array([777000 + int(ri)], dtype=np.uint64), racks_7[ri][None, :], None, sort_by_equity=False, sort_moves=False)
                lo, hi = int(csr_s.move_offsets[0]), int(csr_s.move_offsets[1]); n_leg = hi - lo; tgt = int(reply_mls[ri])
                with torch.inference_mode():
                    _, w1, _, _, _, _ = q11._score_csr_tensors_with_probs(obs_s, csr_s, np.array([0], dtype=np.int32), use_coarse_filter=False)
                    _, w2, _, _, _, _ = qb_f._score_csr_tensors_with_probs(obs_s, csr_s, np.array([0], dtype=np.int32), use_coarse_filter=False)
                rks["q11"].append(int(np.where(np.argsort(-w1[:n_leg].cpu().numpy()) == tgt)[0][0]) + 1)
                rks["qb12_full"].append(int(np.where(np.argsort(-w2[:n_leg].cpu().numpy()) == tgt)[0][0]) + 1)
                _, cl4, _, _, nc4 = as4_b.score_top_k(obs_s, csr_s, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                rks["as4_b12"].append(int(np.where(cl4[0, :int(nc4[0])] == tgt)[0][0]) + 1)
                _, cl10, _, _, nc10 = as10_b.score_top_k(obs_s, csr_s, live1, top_k=n_leg, fast_single=True, use_coarse_filter=False)
                rks["as10_b12"].append(int(np.where(cl10[0, :int(nc10[0])] == tgt)[0][0]) + 1)
                is_8k.append(str(reply_sius[ri]).startswith("8K."))
        as10_b.close(); as4_b.close()
    is_8k_arr = np.array(is_8k)
    out = {}
    for label, m in [("ALL_200", np.ones(200, dtype=bool)), ("8K_racks", is_8k_arr)]:
        out[label] = {}
        for k, arr_l in rks.items():
            a = np.array(arr_l)[m]
            out[label][k] = {"top1_pct": round(100*float(np.mean(a==1)), 1), "top4_pct": round(100*float(np.mean(a<=4)), 1), "top8_pct": round(100*float(np.mean(a<=8)), 1), "med_rank": round(float(np.median(a)), 1)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harvest", default="artifacts/tmp/r20_gate0a_harvest.json.gz")
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.5/nwl23")
    ap.add_argument("--as4-full", required=True)
    ap.add_argument("--as4-half", required=True)
    ap.add_argument("--as10-full", required=True)
    ap.add_argument("--q-full", required=True)
    ap.add_argument("--q-head", required=True)
    ap.add_argument("--n-states", type=int, default=1200)
    ap.add_argument("--n-audit-b2", type=int, default=150)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ckpts = {"as4_full": args.as4_full, "as4_half": args.as4_half, "as10_full": args.as10_full, "q_full": args.q_full, "q_head": args.q_head}
    with gzip.open(ROOT_DIR / args.harvest, "rt") as f:
        harv = json.load(f)

    rng = np.random.default_rng(20261226)
    w_res = harv["worker_reservoirs"]
    tot_v = sum(int(w["total_visits"]) for w in w_res)
    sampled = []
    for w in w_res:
        items = w["items"]
        if not items or int(w["total_visits"]) <= 0:
            continue
        k_w = min(len(items), int(round(args.n_states * float(w["total_visits"]) / float(tot_v))))
        if k_w > 0:
            for i in rng.choice(len(items), size=k_w, replace=False):
                sampled.append(items[int(i)])
    rng.shuffle(sampled)
    sampled = sampled[: args.n_states]
    b2_idx = [i for i, s in enumerate(sampled) if int(s["inner_bag"]) == 2]
    audit_set = set(b2_idx[: args.n_audit_b2])

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue(); res_q: mp.Queue = ctx_mp.Queue()
    for sid, it in enumerate(sampled):
        task_q.put({"sid": sid, "cgp": it["cgp"], "do_audit": sid in audit_set})
    for _ in range(args.workers):
        task_q.put(None)

    print(f"[R20 Gate 1 Eval] Evaluating all trained specialists on {len(sampled)} untouched VAL states (+ {len(audit_set)} uncensored bag==2 audits)...", flush=True)
    procs = [ctx_mp.Process(target=_worker, args=(wid % 8, args.weights_dir, ckpts, task_q, res_q)) for wid in range(args.workers)]
    for pr in procs: pr.start()

    res_list: list[Any] = [None] * len(sampled)
    for done_i in range(1, len(sampled) + 1):
        kind, pl = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive(): pr.terminate()
            raise RuntimeError(f"Eval worker failed:\n{pl}")
        res_list[int(pl["sid"])] = pl
        if done_i % 200 == 0 or done_i == len(sampled):
            print(f"  done {done_i}/{len(sampled)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs: pr.join()

    valid = [(sampled[i], res_list[i]) for i in range(len(sampled)) if res_list[i] and not res_list[i].get("skip")]
    pairs_a = np.array([s["pair_idx"] for s, _ in valid], dtype=np.int32)
    ib_a = np.array([s["inner_bag"] for s, _ in valid], dtype=np.int32)

    report: dict[str, Any] = {"elapsed_sec": round(time.perf_counter() - t0, 1), "n_valid": len(valid), "strata": {}, "bag2_m28_audit": {}, "alleten_readonly": {}}
    print(f"\n=== R20 GATE 1 SPECIALIST EVAL ON UNTOUCHED VAL (n={len(valid)}, {time.perf_counter()-t0:.1f}s) ===")
    for sname, m in [("ALL", np.ones(len(valid), dtype=bool)), ("inner_bag1", ib_a == 1), ("inner_bag2", ib_a == 2)]:
        report["strata"][sname] = {"n": int(m.sum()), "arms": {}}
        print(f"\n--- {sname} (n={int(m.sum())}) ---")
        base_vals = np.array([r["arm_regs"]["v15_prod"] for _, r in valid], dtype=np.float64)[m]
        for an in EVAL_ARMS:
            vals = np.array([r["arm_regs"][an] for _, r in valid], dtype=np.float64)[m]
            mu, ci, _ = _pair_clustered_stats(vals, pairs_a[m])
            d_mu, d_ci, _ = _pair_clustered_stats(base_vals - vals, pairs_a[m])
            rec = float(np.mean(vals <= 1e-6))
            report["strata"][sname]["arms"][an] = {
                "wp_regret_pct": round(100*mu, 3), "ci95_pct": round(100*ci, 3),
                "gain_vs_prod_pct": round(100*d_mu, 3), "gain_ci95_pct": round(100*d_ci, 3),
                "opt_recall_pct": round(100*rec, 2),
            }
            print(f"  {an:22s}: WP_reg={100*mu:5.3f}%±{100*ci:5.3f}% | gain_vs_prod={100*d_mu:+5.3f}%±{100*d_ci:5.3f}% | recall={100*rec:5.1f}%")

    # Uncensored bag==2 M=28 audit
    aud_rows = [(s, r["audit"]) for s, r in valid if r["audit"] is not None]
    if aud_rows:
        ps = np.array([s["pair_idx"] for s, _ in aud_rows], dtype=np.int32)
        print(f"\n=== Uncensored ALL-LEGAL bag==2 M=28 Audit (n={len(aud_rows)}) ===")
        for ak in ("v15_AS10_trunc", "b12_AS10_trunc", "b12_AS4_trunc"):
            vs = np.array([a[ak] for _, a in aud_rows], dtype=np.float64)
            mu, ci, _ = _pair_clustered_stats(vs, ps)
            rec = float(np.mean(vs <= 1e-6))
            report["bag2_m28_audit"][ak] = {"trunc_regret_pct": round(100*mu, 4), "ci95_pct": round(100*ci, 4), "recall_pct": round(100*rec, 2)}
            print(f"  {ak:16s}: trunc_regret={100*mu:.4f}% ± {100*ci:.4f}% | recall={100*rec:.2f}%")

    # Read-only ALLETEN sanity check
    report["alleten_readonly"] = _alleten_readonly_check(args.weights_dir, ckpts)
    print("\n=== Read-Only ALLETEN Ply 23 (bag==2 after B6.ALLEE) 200-Rack Check ===")
    print(json.dumps(report["alleten_readonly"], indent=2))

    out_p = ROOT_DIR / "runs/r20-bag12-rollout/gate1_specialist_eval.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
