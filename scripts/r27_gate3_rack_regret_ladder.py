#!/usr/bin/env python3
"""Rung 27 Gate 3 (R27.3) — Paired EXACT-UNIF Per-Ply Ledger & Unselected Rack-Knowledge Regret Ladder.

Decisive ~12-minute 8xH100 diagnostic synthesizing Fable's and Astra 6.3's post-R27.2 recommendations
before deciding whether to launch matched 4-ply `preserve_opp_leave=True` Gen-13 distillation:

  Part A — All 833 Frozen Midgame Disagreements (`PRES` vs `UNIF` at K=256, matched CRN seeds):
    1. Paired `EXACT_LV - UNIF_RK` per-ply spread ledger (`ply 0, 1, 2, 3..11, 12+, end_adj`)
       isolating ply-1 opponent reply vs ply-2 refill vs ply-3+ persistence.
    2. `PRES` horizon ladder (`H in {2, 4, 6, 8, 12, inf_nb, inf_bl}` with AS10-a & AS11-10L leaves)
       verifying whether 4-ply UNIF-trained leaves remain unbiased under `PRES`, plus exact `k == 0` control.
    3. Exact debiased retained-leave variance decomposition (`Var_between(L|x)` vs `Var_within(D|x,L)`).

  Part B — All 1,708 Unselected `mv=0` Midgame Roots (Rao-Blackwellized Rack-Knowledge Regret Ladder):
    - Pure Stage-0 top-8 candidate set (`AS10-a` reranking `Q11-S` top-24; zero Macondo selection!).
    - Selection arms (`R_sel = 128` CRN worlds on split A, strictly disjoint from judging worlds):
        * `S0_static`: static AS10-a argmax
        * `UNIF_H2` / `UNIF_H4`: 2-ply / 4-ply AS4 + AS10-a leaf under UNIF_RK
        * `MARG_H2` / `MARG_H4`: 2-ply / 4-ply under leave-one-pair-out k-stratified pool-feasible
          real strong-player kept leaves + uniform replacement draws (direct test of marginal prior!)
        * `deployed_v16_NML2`: actual deployed v1.6 move (`M2_2x` + `v1.5 NML2`) recorded in Stage 0
        * `PRES_H2` / `PRES_H4` / `PRES_TERM`: Oracle-PRES at 2-ply, 4-ply, and terminal (isolates
          ply-1 reply vs multi-ply persistence pathway!)
    - Disjoint `V_PRES` judging (`K_as4 = 256`, `K_hasty = 512`) over the union of moves selected by
      any arm (exact 0.0 when arms agree; 100-root `k == 0` placebo verification).
    - Primary endpoint: `G(arm) = V_PRES(a*_arm) - V_PRES(a*_UNIF_H2)` across all 1,708 unselected
      `mv=0` roots (96-pair clustered CI95, normalized by 192 ZB games).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from scripts.r25_gate0_midgame_autopsy import _run_as4_blood_to_end, _run_hasty_to_end  # noqa: E402
from scripts.r27_gate2_teacher_decomp import (  # noqa: E402
    HORIZONS,
    V16_DIR,
    _dseed,
    _fill_dummy_opp_rack,
    _paired_ci95_sum,
    _run_horizon_ladder,
    _str_to_counts,
)
from zeroberry._lib import ALPHABET_SIZE  # noqa: E402
from zeroberry.env import VecGameEnv  # noqa: E402
from zeroberry.eval import VAL_SEED  # noqa: E402
from zeroberry.macondo_bridge import siu_move_to_csr_idx  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.web_server import LocalZeroberryEngine  # noqa: E402

_NWL_INIT_ARR = np.array(
    [2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1],
    dtype=np.int32,
)


def _unseen_counts_from_cgp(cgp_nolm: str) -> np.ndarray:
    parts = cgp_nolm.split()
    rem = _NWL_INIT_ARR.copy()
    for ch in parts[0]:
        if "A" <= ch <= "Z":
            rem[ord(ch) - ord("A") + 1] -= 1
        elif "a" <= ch <= "z":
            rem[0] -= 1
    for ch in parts[1].split("/")[0]:
        if ch == "?":
            rem[0] -= 1
        elif "A" <= ch <= "Z":
            rem[ord(ch) - ord("A") + 1] -= 1
    return rem


def _compute_marg_bits_vs_unif(mv0_roots: list[dict[str, Any]]) -> dict[str, Any]:
    """Leave-one-pair-out empirical tile-frequency log-likelihood gain (bits/leave) of k-stratified MARG over UNIF."""
    # Exact multiset hypergeometric vs tilted-multinomial (Wallenius/independent-tile approximation
    # on per-tile empirical enrichment weights w_t = p_leave(t) / p_unif(t) estimated leave-one-pair-out).
    by_pair_tile: dict[int, np.ndarray] = {}
    by_pair_unseen: dict[int, np.ndarray] = {}
    for r in mv0_roots:
        lv = r["opp_true_leave"]
        if not lv:
            continue
        pi = int(r["pair_idx"])
        c = _str_to_counts(lv).astype(np.float64)
        u = _unseen_counts_from_cgp(r["cgp_nolm"]).astype(np.float64)
        by_pair_tile[pi] = by_pair_tile.get(pi, np.zeros(ALPHABET_SIZE)) + c
        by_pair_unseen[pi] = by_pair_unseen.get(pi, np.zeros(ALPHABET_SIZE)) + (u / max(u.sum(), 1.0)) * c.sum()

    tot_tile = sum(by_pair_tile.values(), np.zeros(ALPHABET_SIZE))
    tot_unseen = sum(by_pair_unseen.values(), np.zeros(ALPHABET_SIZE))

    # Leave-one-pair-out log-likelihood ratio per tile (exact sequential without-replacement with empirical weights)
    bits_by_k: dict[int, list[float]] = defaultdict(list)
    all_bits: list[float] = []
    for r in mv0_roots:
        lv = r["opp_true_leave"]
        k = len(lv)
        if k == 0:
            continue
        pi = int(r["pair_idx"])
        l_tr = tot_tile - by_pair_tile.get(pi, 0.0)
        u_tr = tot_unseen - by_pair_unseen.get(pi, 0.0)
        # Laplace-smoothed empirical tilt w_t = (l_tr + 1) / (u_tr + 1)
        w = (l_tr + 1.0) / np.maximum(u_tr + 1.0, 1.0)
        u = _unseen_counts_from_cgp(r["cgp_nolm"]).astype(np.float64)
        c = _str_to_counts(lv).astype(np.int32)
        # Exact multiset probability under uniform vs tilted draws without replacement (order-invariant approximation via tile counts)
        # Compute exact sum log(p_marg(t) / p_unif(t)) sequentially in canonical order (actually order-invariant only for with-replacement;
        # use exact conditional pool probabilities with-replacement for clean closed-form lower bound)
        p_u = u / max(u.sum(), 1.0)
        p_m = (u * w) / max(float((u * w).sum()), 1e-12)
        llr = 0.0
        for tid in range(ALPHABET_SIZE):
            if c[tid] > 0:
                llr += int(c[tid]) * math.log2(max(p_m[tid], 1e-12) / max(p_u[tid], 1e-12))
        bits_by_k[k].append(llr)
        all_bits.append(llr)

    return {
        "n_k_ge1": len(all_bits),
        "mean_bits_per_leave": float(np.mean(all_bits)) if all_bits else 0.0,
        "by_k": {str(k): {"n": len(v), "mean_bits": float(np.mean(v))} for k, v in sorted(bits_by_k.items())},
    }


def _stage_worker(
    gpu_id: int,
    dis_roots: list[dict[str, Any]],
    mv0_roots: list[dict[str, Any]],
    marg_bank: dict[int, list[tuple[int, np.ndarray]]],
    k_dis: int,
    r_sel: int,
    k_judge_as4: int,
    k_judge_hasty: int,
    cand_k: int,
    search_threads: int,
    out_q: Any,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(2)

    eng = LocalZeroberryEngine(V16_DIR, device="cuda:0", num_threads=search_threads)
    ctx = eng.ctx
    as10_pol = eng.as_ens3
    q_pol = as10_pol.proposal_policy
    as4_pol = eng.rollout_as
    blood = eng.search_full._blood_solver
    assert as4_pol is not None and blood is not None

    as11_ckpt = str(Path(V16_DIR) / "zeroberry-as-7.2m-c.pt")
    as11_pol = AfterStateRerankerPolicy.from_checkpoints(
        proposal_ckpt="",
        as_ckpt=as11_ckpt,
        ctx=ctx,
        top_k=24,
        device="cuda:0",
        use_bf16=True,
        compile_models=False,
        proposal_policy=q_pol,
        num_threads=2,
    )

    vec = VecGameEnv(ctx, batch_size=1, num_threads=1)
    max_slots = max(2 * k_dis, cand_k * r_sel, 9 * k_judge_as4, 64)
    # Cap judge batch size cleanly by chunking if > 1024; 8*128 = 1024 fits easily!
    sim_main = VecGameEnv(ctx, batch_size=max(2 * k_dis, cand_k * r_sel, 1024), num_threads=search_threads)
    sim_hasty = VecGameEnv(ctx, batch_size=max(2 * k_judge_hasty, 1024), num_threads=search_threads)

    # ---- PART A: 833 frozen disagreements under PRES (`EXACT_LV`) with matched R27.2 seeds ----
    partA_meta: list[dict[str, Any]] = []
    partA_arr: dict[str, list[np.ndarray]] = {
        "pres_nb": [],
        "pres_bl": [],
        "pres_ply_sp": [],
    }
    for h in HORIZONS:
        partA_arr[f"pres_as10_h{h}"] = []
        partA_arr[f"pres_as11_h{h}"] = []

    t0 = time.perf_counter()
    try:
        for ri, r in enumerate(dis_roots):
            p_idx = int(r["pair_idx"])
            start_seat = int(r["start_seat"])
            ply = int(r["ply"])
            vec.load_cgp(_fill_dummy_opp_rack(r["cgp_nolm"]), slot=0, turn_number=ply)
            obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            assert int(obs.bag_size[0]) == int(r["bag"]) and int(obs.opp_rack_size[0]) == 7
            lo = int(csr.move_offsets[0])
            bd, bl = obs.board_tiles[0], obs.board_is_blank[0]
            a_zb = siu_move_to_csr_idx(r["zb_siu"], bd, bl, csr, 0) - lo
            a_mac = siu_move_to_csr_idx(r["mac_siu"], bd, bl, csr, 0) - lo
            rm = int(obs.player_on_turn[0])

            # Match exact R27.2 `seed_u` for maximum paired precision on `PRES - UNIF`!
            seed_u = _dseed("r27g2_unif", VAL_SEED, p_idx, start_seat, ply)
            n2 = 2 * k_dis
            Bm = sim_main.batch_size
            src2 = np.full(Bm, -1, dtype=np.int32); src2[:n2] = 0
            cnd2 = np.zeros(Bm, dtype=np.int32); cnd2[0:n2:2] = a_zb; cnd2[1:n2:2] = a_mac
            ws2 = np.ones(Bm, dtype=np.uint64)
            for k in range(k_dis):
                ws2[2 * k] = ws2[2 * k + 1] = np.uint64(seed_u + k)

            j_lv = _str_to_counts(r["opp_true_leave"]) if r["opp_true_leave"] else None
            j_ex = _str_to_counts(r["opp_true_exch"]) if r["opp_true_exch"] else None
            if j_lv is not None and int(j_lv.sum()) > 0:
                ol = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8); ol[:n2] = j_lv[None, :]
                ox = None
                if j_ex is not None and int(j_ex.sum()) > 0:
                    ox = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8); ox[:n2] = j_ex[None, :]
                oa, ca = sim_main.fork_crn_opp_leave_csr(
                    vec, src2, cnd2, ws2, ol, opp_exchanged=ox, sort_by_equity=False, sort_moves=False
                )
            else:
                oa, ca = sim_main.fork_crn_csr(vec, src2, cnd2, ws2, sort_by_equity=False, sort_moves=False)

            res_p = _run_horizon_ladder(
                sim_main, oa, ca, policy_kind="as4",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=blood,
                root_mover=rm, n_used=n2, nt=search_threads,
                eval_as11_leaf=True, eval_as10_leaf=True, record_ply_spread=True,
            )

            p_ps = np.mean(res_p["ply_sp"][0:n2:2] - res_p["ply_sp"][1:n2:2], axis=0).astype(np.float32)
            p_ps[0] = float(r["zb_sc"] - r["mac_sc"])
            p_fin_dsp = float(np.mean(res_p["sp_term"][0:n2:2] - res_p["sp_term"][1:n2:2]))
            if abs(float(p_ps.sum()) - p_fin_dsp) > 1e-2:
                raise RuntimeError(f"PRES per-ply spread identity mismatch: {float(p_ps.sum()):.4f} vs {p_fin_dsp:.4f}")

            partA_arr["pres_nb"].append((res_p["wp_term"][0:n2:2] - res_p["wp_term"][1:n2:2]).astype(np.float32))
            partA_arr["pres_bl"].append((res_p["wp_blood"][0:n2:2] - res_p["wp_blood"][1:n2:2]).astype(np.float32))
            partA_arr["pres_ply_sp"].append(p_ps)
            for h in HORIZONS:
                partA_arr[f"pres_as10_h{h}"].append((res_p[f"wp_as10_h{h}"][0:n2:2] - res_p[f"wp_as10_h{h}"][1:n2:2]).astype(np.float32))
                partA_arr[f"pres_as11_h{h}"].append((res_p[f"wp_as11_h{h}"][0:n2:2] - res_p[f"wp_as11_h{h}"][1:n2:2]).astype(np.float32))

            partA_meta.append({
                "pair_idx": p_idx, "start_seat": start_seat, "ply": ply,
                "mover": int(r["mover"]), "bag": int(r["bag"]),
                "zb_sc": int(r["zb_sc"]), "mac_sc": int(r["mac_sc"]),
                "lv_len": len(r["opp_true_leave"]),
            })
            if (ri + 1) % 35 == 0 or (ri + 1) == len(dis_roots):
                print(f"  [R27.3-PartA gpu {gpu_id}] {ri+1}/{len(dis_roots)} ({time.perf_counter()-t0:.0f}s)", flush=True)

        # ---- PART B: Unselected `mv=0` Rack-Knowledge Regret Ladder ----
        partB_recs: list[dict[str, Any]] = []
        t1 = time.perf_counter()
        Bm = sim_main.batch_size
        Bh = sim_hasty.batch_size

        for ui, r in enumerate(mv0_roots):
            p_idx = int(r["pair_idx"])
            start_seat = int(r["start_seat"])
            ply = int(r["ply"])
            lv_str = r["opp_true_leave"]
            k_lv = len(lv_str)
            is_placebo = bool(r.get("_k0_placebo", False))

            vec.load_cgp(_fill_dummy_opp_rack(r["cgp_nolm"]), slot=0, turn_number=ply)
            obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            assert int(obs.bag_size[0]) == int(r["bag"]) and int(obs.opp_rack_size[0]) == 7
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            n_leg = hi - lo
            rm = int(obs.player_on_turn[0])
            bd, bl = obs.board_tiles[0], obs.board_is_blank[0]
            a_deployed = siu_move_to_csr_idx(r["zb_siu"], bd, bl, csr, 0) - lo

            if n_leg < 2 or (k_lv == 0 and not is_placebo):
                partB_recs.append({
                    "pair_idx": p_idx, "start_seat": start_seat, "ply": ply,
                    "bag": int(r["bag"]), "lv_len": k_lv, "disagree": int(r["disagree"]),
                    "k0_placebo": int(is_placebo), "skipped_exact0": 1,
                    "gains_as4": {}, "gains_hasty": {}, "flips": {},
                })
                continue

            # Pure Stage-0 top-K candidates (zero Macondo selection!)
            live1 = np.array([True], dtype=bool)
            _, top_loc, _, _, top_nc = as10_pol.score_top_k(obs, csr, live1, top_k=24, fast_single=True)
            nc = min(cand_k, int(top_nc[0]))
            if nc < 2:
                partB_recs.append({
                    "pair_idx": p_idx, "start_seat": start_seat, "ply": ply,
                    "bag": int(r["bag"]), "lv_len": k_lv, "disagree": int(r["disagree"]),
                    "k0_placebo": int(is_placebo), "skipped_exact0": 1,
                    "gains_as4": {}, "gains_hasty": {}, "flips": {},
                })
                continue
            cands = [int(top_loc[0, j]) for j in range(nc)]

            # Build shared CRN selection grid: r_sel worlds x nc candidates
            nu = nc * r_sel
            src_u = np.full(Bm, -1, dtype=np.int32); src_u[:nu] = 0
            cnd_u = np.zeros(Bm, dtype=np.int32)
            ws_u = np.ones(Bm, dtype=np.uint64)
            seed_sel = _dseed("r27g3_sel", VAL_SEED, p_idx, start_seat, ply)
            for w in range(r_sel):
                ws = np.uint64(seed_sel + w)
                base = w * nc
                for j in range(nc):
                    cnd_u[base + j] = cands[j]
                    ws_u[base + j] = ws

            # Arm 1 & 2: UNIF_H2 and UNIF_H4 (single 4-ply pass)
            ou, cu = sim_main.fork_crn_csr(vec, src_u, cnd_u, ws_u, sort_by_equity=False, sort_moves=False)
            res_u = _run_horizon_ladder(
                sim_main, ou, cu, policy_kind="as4",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=None,
                root_mover=rm, n_used=nu, nt=search_threads,
                eval_as11_leaf=False, eval_as10_leaf=True, record_ply_spread=False,
                horizons=(2, 4), max_plies=4,
            )
            a_unif_h2 = cands[int(np.argmax(res_u["wp_as10_h2"].reshape(r_sel, nc).mean(axis=0)))]
            a_unif_h4 = cands[int(np.argmax(res_u["wp_as10_h4"].reshape(r_sel, nc).mean(axis=0)))]

            # Arm 3 & 4: MARG_H2 and MARG_H4 (leave-one-pair-out pool-feasible k-stratified leaves!)
            if k_lv > 0:
                u_cnt = _unseen_counts_from_cgp(r["cgp_nolm"])
                feas = [cnt for (pi_b, cnt) in marg_bank[k_lv] if pi_b != p_idx and np.all(cnt <= u_cnt)]
                rng_m = np.random.default_rng(_dseed("r27g3_marg_samp", VAL_SEED, p_idx, start_seat, ply))
                pick_idx = rng_m.integers(0, len(feas), size=r_sel)
                ol_m = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8)
                for w in range(r_sel):
                    lv_w = feas[int(pick_idx[w])]
                    ol_m[w * nc : (w + 1) * nc] = lv_w[None, :]
                om, cm = sim_main.fork_crn_opp_leave_csr(
                    vec, src_u, cnd_u, ws_u, ol_m, opp_exchanged=None, sort_by_equity=False, sort_moves=False
                )
                res_m = _run_horizon_ladder(
                    sim_main, om, cm, policy_kind="as4",
                    q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=None,
                    root_mover=rm, n_used=nu, nt=search_threads,
                    eval_as11_leaf=False, eval_as10_leaf=True, record_ply_spread=False,
                    horizons=(2, 4), max_plies=4,
                )
                a_marg_h2 = cands[int(np.argmax(res_m["wp_as10_h2"].reshape(r_sel, nc).mean(axis=0)))]
                a_marg_h4 = cands[int(np.argmax(res_m["wp_as10_h4"].reshape(r_sel, nc).mean(axis=0)))]
            else:
                # k == 0 placebo: use independent UNIF seed to verify 0.00 bias!
                ws_m0 = ws_u + np.uint64(10_000)
                om, cm = sim_main.fork_crn_csr(vec, src_u, cnd_u, ws_m0, sort_by_equity=False, sort_moves=False)
                res_m = _run_horizon_ladder(
                    sim_main, om, cm, policy_kind="as4",
                    q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=None,
                    root_mover=rm, n_used=nu, nt=search_threads,
                    eval_as11_leaf=False, eval_as10_leaf=True, record_ply_spread=False,
                    horizons=(2, 4), max_plies=4,
                )
                a_marg_h2 = cands[int(np.argmax(res_m["wp_as10_h2"].reshape(r_sel, nc).mean(axis=0)))]
                a_marg_h4 = cands[int(np.argmax(res_m["wp_as10_h4"].reshape(r_sel, nc).mean(axis=0)))]

            # Arm 5, 6, 7: PRES_H2, PRES_H4, PRES_TERM (single terminal pass given exact leave L!)
            j_lv = _str_to_counts(lv_str) if k_lv > 0 else None
            j_ex = _str_to_counts(r["opp_true_exch"]) if r["opp_true_exch"] else None
            if j_lv is not None and int(j_lv.sum()) > 0:
                ol_p = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8); ol_p[:nu] = j_lv[None, :]
                ox_p = None
                if j_ex is not None and int(j_ex.sum()) > 0:
                    ox_p = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8); ox_p[:nu] = j_ex[None, :]
                op, cp = sim_main.fork_crn_opp_leave_csr(
                    vec, src_u, cnd_u, ws_u, ol_p, opp_exchanged=ox_p, sort_by_equity=False, sort_moves=False
                )
            else:
                op, cp = sim_main.fork_crn_csr(vec, src_u, cnd_u, ws_u, sort_by_equity=False, sort_moves=False)
            res_pr = _run_horizon_ladder(
                sim_main, op, cp, policy_kind="as4",
                q_pol=q_pol, as4_pol=as4_pol, as10_pol=as10_pol, as11_pol=as11_pol, blood=blood,
                root_mover=rm, n_used=nu, nt=search_threads,
                eval_as11_leaf=False, eval_as10_leaf=True, record_ply_spread=False,
                horizons=(2, 4), max_plies=64,
            )
            a_pres_h2 = cands[int(np.argmax(res_pr["wp_as10_h2"].reshape(r_sel, nc).mean(axis=0)))]
            a_pres_h4 = cands[int(np.argmax(res_pr["wp_as10_h4"].reshape(r_sel, nc).mean(axis=0)))]
            a_pres_term = cands[int(np.argmax(res_pr["wp_blood"].reshape(r_sel, nc).mean(axis=0)))]

            arm_moves = {
                "S0_static": cands[0],
                "UNIF_H2": a_unif_h2,
                "UNIF_H4": a_unif_h4,
                "MARG_H2": a_marg_h2,
                "MARG_H4": a_marg_h4,
                "deployed_v16_NML2": a_deployed,
                "PRES_H2": a_pres_h2,
                "PRES_H4": a_pres_h4,
                "PRES_TERM": a_pres_term,
            }

            uniq_mvs = list(dict.fromkeys(arm_moves.values()))
            gains_as4: dict[str, float] = {}
            gains_hasty: dict[str, float] = {}
            flips = {k: int(v != a_unif_h2) for k, v in arm_moves.items()}

            if len(uniq_mvs) == 1:
                for k in arm_moves:
                    gains_as4[k] = 0.0
                    gains_hasty[k] = 0.0
            else:
                # Strictly disjoint judging worlds under PRES (`fork_crn_opp_leave_csr`)
                m_u = len(uniq_mvs)
                # Judge 1: AS4+Blood (chunked if m_u * k_judge_as4 > Bm)
                seed_ja = _dseed("r27g3_judge_as4", VAL_SEED, p_idx, start_seat, ply)
                wp_ja_sum = np.zeros(m_u, dtype=np.float64)
                w_per_chunk = max(1, Bm // m_u)
                w_done = 0
                while w_done < k_judge_as4:
                    wc = min(w_per_chunk, k_judge_as4 - w_done)
                    nj = wc * m_u
                    sj = np.full(Bm, -1, dtype=np.int32); sj[:nj] = 0
                    cj = np.zeros(Bm, dtype=np.int32)
                    wsj = np.ones(Bm, dtype=np.uint64)
                    for wi in range(wc):
                        ws = np.uint64(seed_ja + w_done + wi)
                        for mi in range(m_u):
                            cj[wi * m_u + mi] = uniq_mvs[mi]
                            wsj[wi * m_u + mi] = ws
                    if j_lv is not None and int(j_lv.sum()) > 0:
                        olj = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8); olj[:nj] = j_lv[None, :]
                        oxj = None
                        if j_ex is not None and int(j_ex.sum()) > 0:
                            oxj = np.zeros((Bm, ALPHABET_SIZE), dtype=np.uint8); oxj[:nj] = j_ex[None, :]
                        oj, cjr = sim_main.fork_crn_opp_leave_csr(
                            vec, sj, cj, wsj, olj, opp_exchanged=oxj, sort_by_equity=False, sort_moves=False
                        )
                    else:
                        oj, cjr = sim_main.fork_crn_csr(vec, sj, cj, wsj, sort_by_equity=False, sort_moves=False)
                    wpj, _, _ = _run_as4_blood_to_end(
                        sim_main, oj, cjr, as4_pol, np.full(Bm, rm, dtype=np.int32), nj, blood, nt=search_threads, top_k=4
                    )
                    wp_ja_sum += wpj[:nj].reshape(wc, m_u).sum(axis=0)
                    w_done += wc
                wp_ja = wp_ja_sum / float(k_judge_as4)

                # Judge 2: Cross-lineage HASTY (chunked)
                seed_jh = _dseed("r27g3_judge_hasty", VAL_SEED, p_idx, start_seat, ply)
                wp_jh_sum = np.zeros(m_u, dtype=np.float64)
                wh_per_chunk = max(1, Bh // m_u)
                wh_done = 0
                while wh_done < k_judge_hasty:
                    wc = min(wh_per_chunk, k_judge_hasty - wh_done)
                    nj = wc * m_u
                    sj = np.full(Bh, -1, dtype=np.int32); sj[:nj] = 0
                    cj = np.zeros(Bh, dtype=np.int32)
                    wsj = np.ones(Bh, dtype=np.uint64)
                    for wi in range(wc):
                        ws = np.uint64(seed_jh + wh_done + wi)
                        for mi in range(m_u):
                            cj[wi * m_u + mi] = uniq_mvs[mi]
                            wsj[wi * m_u + mi] = ws
                    if j_lv is not None and int(j_lv.sum()) > 0:
                        olj = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); olj[:nj] = j_lv[None, :]
                        oxj = None
                        if j_ex is not None and int(j_ex.sum()) > 0:
                            oxj = np.zeros((Bh, ALPHABET_SIZE), dtype=np.uint8); oxj[:nj] = j_ex[None, :]
                        sim_hasty.fork_crn_opp_leave_csr(
                            vec, sj, cj, wsj, olj, opp_exchanged=oxj, sort_by_equity=False, sort_moves=False
                        )
                    else:
                        sim_hasty.fork_crn_csr(vec, sj, cj, wsj, sort_by_equity=False, sort_moves=False)
                    wph, _ = _run_hasty_to_end(sim_hasty, np.full(Bh, rm, dtype=np.int32), nj)
                    wp_jh_sum += wph[:nj].reshape(wc, m_u).sum(axis=0)
                    wh_done += wc
                wp_jh = wp_jh_sum / float(k_judge_hasty)

                mv_to_pos = {mv: idx for idx, mv in enumerate(uniq_mvs)}
                base_pos = mv_to_pos[a_unif_h2]
                for k, mv in arm_moves.items():
                    pos = mv_to_pos[mv]
                    gains_as4[k] = float(wp_ja[pos] - wp_ja[base_pos])
                    gains_hasty[k] = float(wp_jh[pos] - wp_jh[base_pos])

            partB_recs.append({
                "pair_idx": p_idx, "start_seat": start_seat, "ply": ply,
                "bag": int(r["bag"]), "lv_len": k_lv, "disagree": int(r["disagree"]),
                "k0_placebo": int(is_placebo), "skipped_exact0": 0,
                "n_uniq_mvs": len(uniq_mvs),
                "arm_moves": arm_moves,
                "gains_as4": gains_as4, "gains_hasty": gains_hasty, "flips": flips,
            })

            if (ui + 1) % 35 == 0 or (ui + 1) == len(mv0_roots):
                print(f"  [R27.3-PartB gpu {gpu_id}] {ui+1}/{len(mv0_roots)} ({time.perf_counter()-t1:.0f}s)", flush=True)
    finally:
        sim_main.close()
        sim_hasty.close()
        vec.close()
        eng.close()

    stacked_A = {k: (np.stack(v, axis=0) if v else np.zeros((0,), dtype=np.float32)) for k, v in partA_arr.items()}
    out_q.put((gpu_id, partA_meta, stacked_A, partB_recs))


def _aggregate(
    partA_meta: list[dict[str, Any]],
    partA_arr: dict[str, np.ndarray],
    r27g2_arr: dict[str, np.ndarray],
    partB_recs: list[dict[str, Any]],
    marg_bits: dict[str, Any],
    n_pairs: int,
) -> dict[str, Any]:
    denom_games = float(2 * n_pairs)

    # ---- PART A Analysis ----
    NA = len(partA_meta)
    pairs_a = np.array([r["pair_idx"] for r in partA_meta], dtype=np.int32)
    movers_a = np.array([r["mover"] for r in partA_meta], dtype=np.int32)
    bags_a = np.array([r["bag"] for r in partA_meta], dtype=np.int32)
    dsc_a = np.array([r["zb_sc"] - r["mac_sc"] for r in partA_meta], dtype=np.int32)
    lvl_a = np.array([r["lv_len"] for r in partA_meta], dtype=np.int32)

    def _sum_p(vals: np.ndarray, mask: np.ndarray, p_arr: np.ndarray) -> np.ndarray:
        out = np.zeros(n_pairs, dtype=np.float64)
        idx = np.flatnonzero(mask)
        if idx.size > 0:
            np.add.at(out, p_arr[idx], vals[idx])
        return out

    slices_a = {
        "all_mid": np.ones(NA, dtype=bool),
        "zb_gt_mac": dsc_a > 0,
        "zb_gt_mac_1_9": (dsc_a >= 1) & (dsc_a <= 9),
        "zb_gt_mac_10p": dsc_a >= 10,
        "mac_gt_zb": dsc_a < 0,
        "mv_0_zb": movers_a == 0,
        "mv_1_mac": movers_a == 1,
        "k_eq_0_placebo": lvl_a == 0,
        "k_ge_2": lvl_a >= 2,
    }

    # 1. Paired EXACT - UNIF Per-Ply Spread Ledger!
    pres_ps = partA_arr["pres_ply_sp"].astype(np.float64)  # [NA, 14]
    unif_ps = r27g2_arr["as4_ply_sp"].astype(np.float64)   # [NA, 14]
    diff_ps = pres_ps - unif_ps                            # [NA, 14]: PRES - UNIF (pts/root, ZB - MAC)

    paired_ply_ledger: dict[str, Any] = {}
    for sn, m in slices_a.items():
        if int(m.sum()) == 0:
            continue
        dp = diff_ps[m]  # [n, 14]
        # Pair-clustered SE on per-root mean for key buckets: ply1 (opp), ply2 (own), ply3 (opp), ply4..11, ply12+, end_adj, total
        def _pt_stats(col_vals: np.ndarray) -> dict[str, float]:
            n_m = float(m.sum())
            mean_pt = float(col_vals.mean())
            # Pair-clustered delta SE on ratio-of-means
            ps = np.zeros(n_pairs); pc = np.zeros(n_pairs)
            idx = np.flatnonzero(m)
            np.add.at(ps, pairs_a[idx], col_vals)
            np.add.at(pc, pairs_a[idx], 1.0)
            resid = ps - mean_pt * pc
            se = math.sqrt((n_pairs / max(n_pairs - 1.0, 1.0)) * float(np.sum(resid * resid))) / max(n_m, 1.0)
            return {"pts_root": mean_pt, "ci95": 1.959963984540054 * se, "z": mean_pt / (se + 1e-12)}

        paired_ply_ledger[sn] = {
            "n_roots": int(m.sum()),
            "ply1_opp": _pt_stats(dp[:, 1]),
            "ply2_own": _pt_stats(dp[:, 2]),
            "ply3_opp": _pt_stats(dp[:, 3]),
            "ply4_own": _pt_stats(dp[:, 4]),
            "plies_5_11": _pt_stats(dp[:, 5:12].sum(axis=1)),
            "ply_12_plus": _pt_stats(dp[:, 12]),
            "end_adj": _pt_stats(dp[:, 13]),
            "opp_plies_1_3_5_11": _pt_stats(dp[:, [1, 3, 5, 7, 9, 11]].sum(axis=1)),
            "own_plies_2_4_6_10": _pt_stats(dp[:, [2, 4, 6, 8, 10]].sum(axis=1)),
            "total_EXACT_minus_UNIF": _pt_stats(dp.sum(axis=1)),
            "by_ply_1_to_11": [float(dp[:, t].mean()) for t in range(1, 12)],
        }

    # 2. PRES Horizon Ladder (`T_H^{PRES}` vs `T_inf^{PRES}`) & k==0 placebo check
    v_P_inf = partA_arr["pres_bl"].mean(axis=1).astype(np.float64)
    v_U_inf = r27g2_arr["as4_bl"].mean(axis=1).astype(np.float64)
    pres_horizon: dict[str, Any] = {}
    for arm_name, mat_p, mat_u in [
        ("as4_as10_h2", partA_arr["pres_as10_h2"], r27g2_arr["as4_as10_h2"]),
        ("as4_as10_h4", partA_arr["pres_as10_h4"], r27g2_arr["as4_as10_h4"]),
        ("as4_as10_h6", partA_arr["pres_as10_h6"], r27g2_arr["as4_as10_h6"]),
        ("as4_as10_h8", partA_arr["pres_as10_h8"], r27g2_arr["as4_as10_h8"]),
        ("as4_as10_h12", partA_arr["pres_as10_h12"], r27g2_arr["as4_as10_h12"]),
        ("as4_as11_h4", partA_arr["pres_as11_h4"], r27g2_arr["as4_as11_h4"]),
        ("as4_nb", partA_arr["pres_nb"], r27g2_arr["as4_nb"]),
        ("as4_bl", partA_arr["pres_bl"], r27g2_arr["as4_bl"]),
    ]:
        k_w = mat_p.shape[1]
        mat_u_w = mat_u[:, :k_w]
        mp = mat_p.mean(axis=1).astype(np.float64)
        mu = mat_u_w.mean(axis=1).astype(np.float64)
        entry_h: dict[str, Any] = {}
        for sn in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "k_eq_0_placebo", "k_ge_2"):
            m = slices_a[sn]
            entry_h[sn] = {
                "PRES": _paired_ci95_sum(_sum_p(mp, m, pairs_a), denom_games),
                "UNIF": _paired_ci95_sum(_sum_p(mu, m, pairs_a), denom_games),
                "PRES_minus_UNIF": _paired_ci95_sum(_sum_p(mp - mu, m, pairs_a), denom_games),
                "PRES_bias_vs_inf": _paired_ci95_sum(_sum_p(mp - v_P_inf, m, pairs_a), denom_games),
            }
        # Exact debiased variance decomposition for preserve_opp_leave=True (Astra diagnostic #3)
        h2 = k_w // 2
        var_within_p = float(np.mean(np.var(mat_p[slices_a["k_ge_2"]].astype(np.float64), axis=1, ddof=1)))
        var_within_u = float(np.mean(np.var(mat_u_w[slices_a["k_ge_2"]].astype(np.float64), axis=1, ddof=1)))
        # Debiased E[(Delta_P - Delta_U)^2] = E[(d_a)(d_b)] across independent split halves A & B!
        da = mat_p[slices_a["k_ge_2"], :h2].mean(axis=1) - mat_u_w[slices_a["k_ge_2"], :h2].mean(axis=1)
        db = mat_p[slices_a["k_ge_2"], h2:].mean(axis=1) - mat_u_w[slices_a["k_ge_2"], h2:].mean(axis=1)
        var_between_est = float(np.mean(da * db))  # E[ (E[d|L])^2 ] >= Var_between!
        entry_h["variance_decomp_k_ge_2"] = {
            "within_leave_sd_PRES_bps": math.sqrt(max(var_within_p, 0.0)) * 1e4,
            "within_leave_sd_UNIF_bps": math.sqrt(max(var_within_u, 0.0)) * 1e4,
            "between_leave_rms_bps": math.sqrt(max(var_between_est, 0.0)) * 1e4,
            "between_to_within_ratio": var_between_est / max(var_within_p, 1e-12),
            "equiv_worlds_K_star": var_within_p / max(var_between_est, 1e-12) if var_between_est > 1e-10 else None,
        }
        pres_horizon[arm_name] = entry_h

    # ---- PART B Analysis: Unselected `mv=0` Rack-Knowledge Regret Ladder ----
    NB = len(partB_recs)
    pairs_b = np.array([r["pair_idx"] for r in partB_recs], dtype=np.int32)
    bags_b = np.array([r["bag"] for r in partB_recs], dtype=np.int32)
    lvl_b = np.array([r["lv_len"] for r in partB_recs], dtype=np.int32)
    dis_b = np.array([r["disagree"] for r in partB_recs], dtype=np.int32)
    plac_b = np.array([r["k0_placebo"] for r in partB_recs], dtype=np.int32)

    arms = ["S0_static", "UNIF_H2", "UNIF_H4", "MARG_H2", "MARG_H4", "deployed_v16_NML2", "PRES_H2", "PRES_H4", "PRES_TERM"]
    slices_b = {
        "all_mv0": np.ones(NB, dtype=bool),
        "k_ge_1": lvl_b >= 1,
        "k_ge_2": lvl_b >= 2,
        "k_eq_1": lvl_b == 1,
        "k_eq_0_placebo": plac_b == 1,
        "bag_50_plus": bags_b >= 50,
        "bag_29_49": (bags_b >= 29) & (bags_b <= 49),
        "bag_15_28": (bags_b >= 15) & (bags_b <= 28),
        "agreements_only": dis_b == 0,
        "disagreements_only": dis_b == 1,
    }

    g_as4_mat = {a: np.array([r["gains_as4"].get(a, 0.0) for r in partB_recs], dtype=np.float64) for a in arms}
    g_has_mat = {a: np.array([r["gains_hasty"].get(a, 0.0) for r in partB_recs], dtype=np.float64) for a in arms}
    mv_mat = {a: np.array([r.get("arm_moves", {}).get(a, -1) for r in partB_recs], dtype=np.int32) for a in arms}

    # Pre-registered contrasts (including direct paired MARG_H4 - UNIF_H4 and PRES_H4 - PRES_H2!)
    contrasts = [
        ("S0_static", "UNIF_H2"),
        ("UNIF_H4", "UNIF_H2"),
        ("MARG_H2", "UNIF_H2"),
        ("MARG_H4", "UNIF_H2"),
        ("MARG_H4", "UNIF_H4"),
        ("deployed_v16_NML2", "UNIF_H2"),
        ("PRES_H2", "UNIF_H2"),
        ("PRES_H4", "UNIF_H2"),
        ("PRES_TERM", "UNIF_H2"),
        ("PRES_H4", "PRES_H2"),
        ("PRES_TERM", "PRES_H2"),
        ("PRES_TERM", "PRES_H4"),
    ]

    ladder_report: dict[str, Any] = {}
    for sn, m in slices_b.items():
        n_m = int(m.sum())
        entry_s: dict[str, Any] = {"n_roots": n_m}
        for a, b in contrasts:
            lbl = f"{a}_vs_{b}"
            diff_as4 = g_as4_mat[a] - g_as4_mat[b]
            diff_has = g_has_mat[a] - g_has_mat[b]
            n_flips = int(np.sum((mv_mat[a][m] != mv_mat[b][m]) & (mv_mat[a][m] >= 0)))
            entry_s[lbl] = {
                "flips": n_flips,
                "flip_pct": (100.0 * n_flips / max(n_m, 1)),
                "AS4B": _paired_ci95_sum(_sum_p(diff_as4, m, pairs_b), denom_games),
                "HASTY": _paired_ci95_sum(_sum_p(diff_has, m, pairs_b), denom_games),
            }
        ladder_report[sn] = entry_s

    return {
        "config": {"n_pairs": n_pairs, "n_games": int(denom_games), "n_dis": NA, "n_mv0_unsel": NB},
        "marg_bits_vs_unif": marg_bits,
        "paired_EXACT_minus_UNIF_ply_ledger": paired_ply_ledger,
        "pres_horizon_ladder": pres_horizon,
        "unselected_mv0_regret_ladder": ladder_report,
    }


def _print_summary(rep: dict[str, Any]) -> None:
    print("\n" + "=" * 98)
    print("R27.3 PAIRED EXACT-UNIF PER-PLY LEDGER & UNSELECTED RACK-KNOWLEDGE REGRET LADDER")
    print("=" * 98)

    mb = rep["marg_bits_vs_unif"]
    print(f"\n--- 0. Leave-One-Pair-Out k-Stratified MARG Information Gain Over UNIF (n={mb['n_k_ge1']}) ---")
    print(f"  Mean bits/leave = {mb['mean_bits_per_leave']:+.4f} bits  | by k: " +
          ", ".join(f"k={k}:{v['mean_bits']:+.3f}b" for k, v in mb["by_k"].items()))

    print("\n--- 1. Paired EXACT_LV - UNIF_RK Per-Ply Spread Ledger (AS4, pts/root, ZB - MAC) ---")
    print(f"{'Slice':15s} {'n':>4s} | {'ply1(opp)':>12s} {'ply2(own)':>12s} {'ply3(opp)':>12s} {'ply4(own)':>12s} {'ply5..11':>12s} {'end_adj':>10s} | {'TOTAL':>12s}")
    for sn in ("all_mid", "zb_gt_mac", "zb_gt_mac_1_9", "zb_gt_mac_10p", "mac_gt_zb", "mv_0_zb", "mv_1_mac", "k_eq_0_placebo", "k_ge_2"):
        if sn not in rep["paired_EXACT_minus_UNIF_ply_ledger"]:
            continue
        p = rep["paired_EXACT_minus_UNIF_ply_ledger"][sn]
        def _fp(d: dict[str, float]) -> str:
            return f"{d['pts_root']:+5.2f}±{d['ci95']:4.2f}"
        print(
            f"{sn:15s} {p['n_roots']:4d} | {_fp(p['ply1_opp']):>12s} {_fp(p['ply2_own']):>12s} "
            f"{_fp(p['ply3_opp']):>12s} {_fp(p['ply4_own']):>12s} {_fp(p['plies_5_11']):>12s} "
            f"{p['end_adj']['pts_root']:+5.2f}±{p['end_adj']['ci95']:3.2f} | {_fp(p['total_EXACT_minus_UNIF']):>12s}"
        )

    print("\n--- 2. PRES Horizon Ladder & Retained-Leave Variance Decomp (bps/pg over 192g; zb_gt_mac) ---")
    print(f"{'Arm':13s} | {'PRES(zb>)':>12s} {'P-U(zb>)':>12s} {'P-Pinf(zb>)':>13s} {'P-U(k=0)':>12s} | {'wSD_P':>6s} {'bRMS':>6s} {'b2/w2':>6s} {'K*':>6s}")
    for arm in ("as4_as10_h2", "as4_as10_h4", "as4_as11_h4", "as4_as10_h6", "as4_as10_h8", "as4_as10_h12", "as4_nb", "as4_bl"):
        h = rep["pres_horizon_ladder"][arm]
        z = h["zb_gt_mac"]
        k0 = h["k_eq_0_placebo"]
        vd = h["variance_decomp_k_ge_2"]
        k_star = f"{vd['equiv_worlds_K_star']:.1f}" if vd["equiv_worlds_K_star"] is not None else "inf"
        print(
            f"{arm:13s} | {z['PRES']['bps_pg']:+6.1f}±{z['PRES']['ci95']:4.1f} "
            f"{z['PRES_minus_UNIF']['bps_pg']:+6.1f}±{z['PRES_minus_UNIF']['ci95']:4.1f} "
            f"{z['PRES_bias_vs_inf']['bps_pg']:+6.1f}±{z['PRES_bias_vs_inf']['ci95']:4.1f} "
            f"{k0['PRES_minus_UNIF']['bps_pg']:+6.1f}±{k0['PRES_minus_UNIF']['ci95']:4.1f} | "
            f"{vd['within_leave_sd_PRES_bps']:6.0f} {vd['between_leave_rms_bps']:6.0f} "
            f"{vd['between_to_within_ratio']:6.3f} {k_star:>6s}"
        )

    print("\n--- 3. PRIMARY ENDPOINT: Unselected `mv=0` Rack-Knowledge Regret Ladder (bps/pg over 192 ZB games) ---")
    for sn in ("all_mv0", "k_ge_2", "k_eq_0_placebo", "bag_50_plus", "bag_29_49", "bag_15_28"):
        s = rep["unselected_mv0_regret_ladder"][sn]
        print(f"\n  [{sn}] (n_roots={s['n_roots']})")
        print(f"  {'Contrast':26s} | {'Flips':>10s} | {'AS4+Blood (z)':>19s} | {'HASTY (z)':>19s}")
        for k, v in s.items():
            if k == "n_roots":
                continue
            a = v["AS4B"]; h = v["HASTY"]
            print(
                f"  {k:26s} | {v['flips']:4d}({v['flip_pct']:4.1f}%) | "
                f"{a['bps_pg']:+6.1f}±{a['ci95']:4.1f} ({a['z']:+5.2f}) | "
                f"{h['bps_pg']:+6.1f}±{h['ci95']:4.1f} ({h['z']:+5.2f})"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="R27.3 Paired EXACT-UNIF Ledger & Unselected Rack-Knowledge Regret Ladder.")
    ap.add_argument("--pairs", type=int, default=96)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--search-threads", type=int, default=8)
    ap.add_argument("--k-dis", type=int, default=256)
    ap.add_argument("--r-sel", type=int, default=128)
    ap.add_argument("--k-judge-as4", type=int, default=256)
    ap.add_argument("--k-judge-hasty", type=int, default=512)
    ap.add_argument("--cand-k", type=int, default=8)
    ap.add_argument("--k0-placebo-n", type=int, default=100)
    ap.add_argument("--roots-cache", type=str, default="artifacts/tmp/r27_gate2_roots.jsonl")
    ap.add_argument("--r27g2-arrays", type=str, default="artifacts/tmp/r27_gate2_arrays.npz")
    ap.add_argument("--report-out", type=str, default="runs/r27-gate3-rack-regret-ladder/r27_gate3_report.json")
    args = ap.parse_args()

    t_all = time.perf_counter()
    mp.set_start_method("spawn", force=True)

    all_mid_full = [json.loads(line) for line in open(args.roots_cache, "r")]
    # Build leave-one-pair-out k-stratified real Macondo leave bank from the full 96-pair pool
    marg_bank: dict[int, list[tuple[int, np.ndarray]]] = defaultdict(list)
    for r in all_mid_full:
        if int(r["mover"]) == 0 and r["opp_true_leave"]:
            marg_bank[len(r["opp_true_leave"])].append((int(r["pair_idx"]), _str_to_counts(r["opp_true_leave"])))

    all_mid = [r for r in all_mid_full if int(r["pair_idx"]) < args.pairs]
    all_mid.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))

    dis_roots = [r for r in all_mid if int(r["disagree"]) == 1]
    mv0_roots = [r for r in all_mid if int(r["mover"]) == 0]

    # Mark deterministic subset of k==0 roots for placebo check
    k0_idx = [i for i, r in enumerate(mv0_roots) if len(r["opp_true_leave"]) == 0]
    rng_p = np.random.default_rng(273001)
    if len(k0_idx) > args.k0_placebo_n:
        pick_p = set(rng_p.choice(k0_idx, size=args.k0_placebo_n, replace=False).tolist())
    else:
        pick_p = set(k0_idx)
    for i, r in enumerate(mv0_roots):
        r["_k0_placebo"] = (i in pick_p)

    marg_bits = _compute_marg_bits_vs_unif(mv0_roots)

    print(
        f"[R27.3] Loaded {len(dis_roots)} dis roots (K={args.k_dis}) + {len(mv0_roots)} unselected mv=0 roots "
        f"(k>=1: {sum(len(r['opp_true_leave'])>0 for r in mv0_roots)}, k0_placebo: {len(pick_p)}, R_sel={args.r_sel}, K_j={args.k_judge_as4}/{args.k_judge_hasty})",
        flush=True,
    )

    n_gpus = min(args.gpus, max(1, len(mv0_roots)))
    dis_shards = [dis_roots[g::n_gpus] for g in range(n_gpus)]
    mv0_shards = [mv0_roots[g::n_gpus] for g in range(n_gpus)]

    q: mp.Queue = mp.Queue()
    procs = [
        mp.Process(
            target=_stage_worker,
            args=(
                g, dis_shards[g], mv0_shards[g], dict(marg_bank),
                args.k_dis, args.r_sel, args.k_judge_as4, args.k_judge_hasty, args.cand_k, args.search_threads, q,
            ),
        )
        for g in range(n_gpus)
    ]
    for p in procs:
        p.start()

    pA_meta_all: list[dict[str, Any]] = []
    pA_arr_parts: dict[str, list[np.ndarray]] = {}
    pB_recs_all: list[dict[str, Any]] = []
    got = 0
    while got < n_gpus:
        try:
            gid, mA, aA, rB = q.get(timeout=5.0)
            pA_meta_all.extend(mA)
            for k, v in aA.items():
                if v.size > 0:
                    pA_arr_parts.setdefault(k, []).append(v)
            pB_recs_all.extend(rB)
            got += 1
        except queue.Empty:
            if any(p.exitcode is not None and p.exitcode != 0 for p in procs):
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError("R27.3 worker crashed!")
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"R27.3 worker exited with {p.exitcode}")

    pA_arr_cat = {k: np.concatenate(v, axis=0) for k, v in pA_arr_parts.items()}
    ord_a = sorted(range(len(pA_meta_all)), key=lambda i: (pA_meta_all[i]["pair_idx"], pA_meta_all[i]["start_seat"], pA_meta_all[i]["ply"]))
    pA_meta_all = [pA_meta_all[i] for i in ord_a]
    pA_arr_cat = {k: v[ord_a] for k, v in pA_arr_cat.items()}
    pB_recs_all.sort(key=lambda r: (r["pair_idx"], r["start_seat"], r["ply"]))

    # Load R27.2 UNIF arrays (same order: sorted by pair_idx, start_seat, ply)
    r27g2_npz = np.load(args.r27g2_arrays)
    r27g2_arr = {k: r27g2_npz[k][: len(pA_meta_all)] for k in r27g2_npz.files}
    assert r27g2_arr["as4_bl"].shape[0] == len(pA_meta_all), (
        f"R27.2 array length {r27g2_arr['as4_bl'].shape[0]} != PartA length {len(pA_meta_all)}"
    )

    rep = _aggregate(pA_meta_all, pA_arr_cat, r27g2_arr, pB_recs_all, marg_bits, n_pairs=args.pairs)
    rep["wall_sec"] = round(time.perf_counter() - t_all, 1)

    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(rep, f, indent=2)

    _print_summary(rep)
    print(f"\n[R27.3] Wrote report -> {out_p} in {rep['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
