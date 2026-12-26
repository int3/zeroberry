#!/usr/bin/env python3
"""Rung 19 Stage 19C — Ply 19 (`N10 (Z)ONES +28` / `CONE +37`) Historical Prior Sensitivity & C-Exclusion Audit.

Evaluates ALL 301 distinct 3-tile Ply 19 Mike leaves `L_19` (compatible with placing `E,N,O,S`
on `N10 (Z)ONES +28` at `bag = 15`, 29 public hidden tiles):
  1. Exact 1-ply `ZeroBerry-Q`, 1-ply `AS-10L`, and `R = 32` split-half search-level (`2-ply CRN + AS-10L` leaf)
     regret of `N10 (Z)ONES` across all 301 racks (checking specifically whether racks with `C` had `CONE +37`
     or other big alternatives!).
  2. Exact combinatorial propagation of Ply 19 posteriors through Mike's 4-tile refill draw, Nigel's
     `O11 FUN +17` placement, and Nigel's `ALLETEN` rack -> exact `H1` prior over all 1,201 Ply 21
     leaves `L_21`, decomposing `P(C_retained_from_Ply19)` vs `P(C_newly_drawn_after_ONES)`!
"""

from __future__ import annotations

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

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import (  # noqa: E402
    rack_str_to_counts,
    reconstruct_public_state,
    redact_gcg_to_public_payload,
)
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import enumerate_multiset_leaves, log_hypergeom_leaves  # noqa: E402

ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LOG_FACT = np.array([math.lgamma(n + 1) for n in range(128)], dtype=np.float64)


def _log_comb_vec(n: np.ndarray, k: np.ndarray) -> np.ndarray:
    return _LOG_FACT[n] - _LOG_FACT[k] - _LOG_FACT[n - k]


def _worker(
    gpu_id: int,
    weights_dir: str,
    ply19_cgp: str,
    ply19_turn: int,
    ones_pub_move: Any,
    R: int,
    seed_base: int,
    task_q: mp.Queue,
    res_q: mp.Queue,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    try:
        rel = load_release_defaults(weights_dir, preset="search")
        S = 128
        half = R // 2
        with GameContext() as ctx:
            q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
            as_ens = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=16, device=device, use_bf16=True, rank_mode="wp",
                tta_transpose=False, compile_models=False, num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
            )
            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as base_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as rack_v, \
                 VecGameEnv(ctx, batch_size=S, num_threads=12, include_diagnostics=False) as sim_v:
                base_v.load_cgp(ply19_cgp, slot=0, turn_number=ply19_turn)
                base_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    li = int(task["li"])
                    rack_m = task["rack"]
                    obs_r, csr_r = rack_v.fork_set_mover_rack_csr(
                        base_v, np.array([0], dtype=np.int32), rack_m[None, :],
                        sort_by_equity=False, sort_moves=False,
                    )
                    root_mover = int(obs_r.player_on_turn[0])
                    bt2 = obs_r.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                    bb2 = obs_r.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
                    lo, hi = int(csr_r.move_offsets[0]), int(csr_r.move_offsets[1])
                    n_leg = hi - lo
                    ones_ml = _match_placement_in_csr(csr_r, lo, hi, ones_pub_move)
                    if ones_ml < 0:
                        res_q.put(("ok", {"li": li, "valid": False}))
                        continue

                    with torch.inference_mode():
                        _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                            obs_r, csr_r, np.array([0], dtype=np.int32), use_coarse_filter=False
                        )
                    q_wp_all = np.clip(q_wp_t[:n_leg].cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
                    q_sp_all = q_sp_t[:n_leg].cpu().numpy().astype(np.float64)

                    _, cl_as, cw_as, csp_as, nc_as = as_ens.score_top_k(obs_r, csr_r, np.array([True]), top_k=min(16, n_leg))
                    n_as = int(nc_as[0])
                    as_top_mls = [int(cl_as[0, k]) for k in range(n_as)]
                    as_wp_map = {int(cl_as[0, k]): float(cw_as[0, k]) for k in range(n_as)}
                    as_sp_map = {int(cl_as[0, k]): float(csp_as[0, k]) for k in range(n_as)}

                    cand_mls = [int(ones_ml)]
                    seen = {int(ones_ml)}
                    for ml in as_top_mls[:6]:
                        if ml not in seen:
                            cand_mls.append(ml); seen.add(ml)
                    for ml in np.argsort(-q_wp_all)[:2]:
                        iml = int(ml)
                        if iml not in seen:
                            cand_mls.append(iml); seen.add(iml)
                    for ml in np.argsort(-q_sp_all)[:2]:
                        iml = int(ml)
                        if iml not in seen:
                            cand_mls.append(iml); seen.add(iml)
                    if int(ones_ml) not in as_wp_map:
                        _, wdl_o, sp_o = as_ens.score_selected_moves(
                            obs_r, csr_r, np.array([True]), np.array([ones_ml], dtype=np.int32)
                        )
                        as_wp_map[int(ones_ml)] = float(wdl_o[0, 2] + 0.5 * wdl_o[0, 1])
                        as_sp_map[int(ones_ml)] = float(sp_o[0])

                    M = len(cand_mls)
                    cand_sius = [csr_move_to_siu(bt2, bb2, csr_r, lo + ml) for ml in cand_mls]
                    wp_a = np.zeros(M, dtype=np.float64); wp_b = np.zeros(M, dtype=np.float64)
                    sp_a = np.zeros(M, dtype=np.float64); sp_b = np.zeros(M, dtype=np.float64)

                    # 2-ply CRN lookahead + full 3-model AS-10L leaf (bag=15 -> 2-ply + AS-10L is fast & crisp!)
                    pairs = [(m_i, w_i) for m_i in range(M) for w_i in range(R)]
                    for start in range(0, len(pairs), S):
                        batch = pairs[start : start + S]
                        nu = len(batch)
                        bm = np.array([p[0] for p in batch], dtype=np.int32)
                        bw = np.array([p[1] for p in batch], dtype=np.int32)
                        src = np.full((S,), -1, dtype=np.int32); src[:nu] = 0
                        cm = np.zeros((S,), dtype=np.int32); cm[:nu] = [cand_mls[m_i] for m_i in bm]
                        sd = np.zeros((S,), dtype=np.uint64)
                        sd[:nu] = np.uint64(seed_base) + np.uint64(li) * np.uint64(R) + bw.astype(np.uint64)

                        obs_s, csr_s = sim_v.fork_crn_csr(
                            rack_v, src, cm, sd, sort_by_equity=False, sort_moves=False, preserve_opp_leave=False
                        )
                        active = np.zeros((S,), dtype=bool); active[:nu] = True
                        done = (~active) | (obs_s.game_over != 0)
                        w_res = np.full((S,), 0.5, dtype=np.float64)
                        sp_res = np.zeros((S,), dtype=np.float64)

                        # 2 plies (opp reply + our reply), then AS-10L leaf
                        for _ply in range(2):
                            rem = ~done
                            if not np.any(rem):
                                break
                            _, cl_r, _, _, _ = as_ens.score_top_k(obs_s, csr_s, rem, top_k=6)
                            acts = np.zeros((S,), dtype=np.int32)
                            for ri, si in enumerate(np.flatnonzero(rem)):
                                acts[int(si)] = int(cl_r[ri, 0])
                            obs_s, csr_s = sim_v.step_obs_gen_csr(
                                acts, Policy.NONE, env_mask=rem.astype(np.uint8),
                                sort_by_equity=False, sort_moves=False,
                            )
                            newly = rem & (obs_s.game_over != 0)
                            if np.any(newly):
                                sp = np.where(
                                    obs_s.player_on_turn[newly] == root_mover,
                                    obs_s.my_score[newly].astype(np.int32) - obs_s.opp_score[newly].astype(np.int32),
                                    obs_s.opp_score[newly].astype(np.int32) - obs_s.my_score[newly].astype(np.int32),
                                )
                                w_res[newly] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                                sp_res[newly] = sp.astype(np.float64)
                                done[newly] = True
                        if np.any(~done):
                            rem = ~done
                            _, _, cw_f, csp_f, _ = as_ens.score_top_k(obs_s, csr_s, rem, top_k=6)
                            mov = obs_s.player_on_turn[rem]
                            wp_m = cw_f[:, 0].astype(np.float64)
                            sp_m = csp_f[:, 0].astype(np.float64)
                            w_res[rem] = np.where(mov == root_mover, wp_m, 1.0 - wp_m)
                            sp_res[rem] = np.where(mov == root_mover, sp_m, -sp_m)

                        for k_i in range(nu):
                            mi, wi = int(bm[k_i]), int(bw[k_i])
                            if wi < half:
                                wp_a[mi] += float(w_res[k_i]); sp_a[mi] += float(sp_res[k_i])
                            else:
                                wp_b[mi] += float(w_res[k_i]); sp_b[mi] += float(sp_res[k_i])

                    wp_a /= float(half); wp_b /= float(R - half)
                    sp_a /= float(half); sp_b /= float(R - half)
                    wp_f = 0.5 * (wp_a + wp_b); sp_f = 0.5 * (sp_a + sp_b)
                    alt_a = 1 + int(np.argmax(wp_a[1:])) if M >= 2 else 0
                    alt_b = 1 + int(np.argmax(wp_b[1:])) if M >= 2 else 0
                    alt_f = 1 + int(np.argmax(wp_f[1:])) if M >= 2 else 0
                    reg_wp_oos = 0.5 * ((wp_b[alt_a] - wp_b[0]) + (wp_a[alt_b] - wp_a[0])) if M >= 2 else 0.0
                    salt_a = 1 + int(np.argmax(sp_a[1:])) if M >= 2 else 0
                    salt_b = 1 + int(np.argmax(sp_b[1:])) if M >= 2 else 0
                    reg_sp_oos = 0.5 * ((sp_b[salt_a] - sp_b[0]) + (sp_a[salt_b] - sp_a[0])) if M >= 2 else 0.0

                    res_q.put(("ok", {
                        "li": li, "valid": True, "best_alt": cand_sius[alt_f],
                        "wp_a": wp_a.tolist(), "wp_b": wp_b.tolist(),
                        "sp_a": sp_a.tolist(), "sp_b": sp_b.tolist(),
                        "reg_wp_oos": float(reg_wp_oos), "reg_wp_in": float(wp_f[alt_f] - wp_f[0]),
                        "reg_sp_oos": float(reg_sp_oos),
                        "q_sp_reg": float(np.max(q_sp_all) - q_sp_all[ones_ml]),
                        "as_wp_reg": float(max(as_wp_map.values()) - as_wp_map[ones_ml]),
                        "as_sp_reg": float(max(as_sp_map.values()) - as_sp_map[ones_ml]),
                    }))
            as_ens.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    t0 = time.perf_counter()
    weights_dir = "artifacts/weights/v1.5/nwl23"
    R = 32
    gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    stop_20 = next(i for i, ln in enumerate(gcg_lines) if "O11 FUN" in ln)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_20]), "FUNATEN"), hist_len=12)

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        vec.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number)
        obs_20, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        # 18 tiles unseen to Nigel at Ply 20 (already excludes Nigel's FUNATEN rack!)
        pool19_not_funaten = obs_20.unseen_counts[0].astype(np.int64).copy()

    leaves_19 = enumerate_multiset_leaves(pool19_not_funaten.astype(np.uint8), 3)
    n_l19 = int(leaves_19.shape[0])
    placed_ones = pub_20.last_public_opp_move.placed_counts.astype(np.uint8)
    racks_19 = leaves_19 + placed_ones[None, :]

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for li in range(n_l19):
        task_q.put({"li": li, "rack": racks_19[li]})
    for _ in range(8):
        task_q.put(None)

    print(f"[R19 Stage 19C] Evaluating ALL {n_l19} Ply 19 leaves (N10 .ONES, R={R} 2-ply CRN) across 8xH100...", flush=True)
    procs = []
    for g in range(8):
        pr = ctx_mp.Process(
            target=_worker,
            args=(g, weights_dir, pub_20.prev_opp_cgp, pub_20.prev_opp_turn_number, pub_20.last_public_opp_move, R, 990000, task_q, res_q),
        )
        pr.start()
        procs.append(pr)

    recs = [None] * n_l19
    for done_i in range(1, n_l19 + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Stage 19C worker failed:\n{payload}")
        recs[int(payload["li"])] = payload
    for pr in procs:
        pr.join()

    # Summarize C-rack vs non-C-rack regrets at Ply 19!
    has_c = leaves_19[:, ALPHA.index("C")] > 0
    reg_wp = np.array([r["reg_wp_oos"] for r in recs], dtype=np.float64)
    reg_sp = np.array([r["reg_sp_oos"] for r in recs], dtype=np.float64)
    q_reg = np.array([r["q_sp_reg"] for r in recs], dtype=np.float64)
    as_reg = np.array([r["as_sp_reg"] for r in recs], dtype=np.float64)

    print(f"\n=== Stage 19C Ply 19 (N10 .ONES) Summary ({time.perf_counter()-t0:.1f}s) ===")
    print(f"  With C    (n={int(has_c.sum()):3d}): search_WP_reg={100*reg_wp[has_c].mean():+5.2f}% | search_SP_reg={reg_sp[has_c].mean():+5.2f} | 1ply_Q_SP_reg={q_reg[has_c].mean():+5.2f} | 1ply_AS_SP_reg={as_reg[has_c].mean():+5.2f}")
    print(f"  Without C (n={int((~has_c).sum()):3d}): search_WP_reg={100*reg_wp[~has_c].mean():+5.2f}% | search_SP_reg={reg_sp[~has_c].mean():+5.2f} | 1ply_Q_SP_reg={q_reg[~has_c].mean():+5.2f} | 1ply_AS_SP_reg={as_reg[~has_c].mean():+5.2f}")

    # Propagate exact Ply 19 posterior -> Ply 21 prior over all 1,201 ALLETEN-compatible leaves!
    # Conditioning on Nigel's known private history: FUNATEN -> played FUN (kept ATEN), drew ELL -> ALLETEN!
    # Therefore at Ply 19 (after ONES), the 18 tiles NOT in Nigel's FUNATEN are: pub_rem_19 - FUNATEN!
    ell = rack_str_to_counts("ELL").astype(np.int64)
    placed_e = rack_str_to_counts("E").astype(np.int64)
    # pool19_not_funaten is already the exact 18 tiles not in Nigel's FUNATEN rack!
    pool_mike_21 = pool19_not_funaten - ell  # 15 tiles = ACDEEEIILNRSTTU (14 unseen at Ply 22 + E!)
    npz19a = np.load(ROOT_DIR / "artifacts/tmp/r19_stage19a_ply22_table.npz", allow_pickle=True)
    leaves_21 = npz19a["leaves_6"].astype(np.int64)  # [1201, 27]
    racks_21 = leaves_21 + placed_e[None, :]  # [1201, 27]

    # Exact transition P(R21 | L19, Nigel=FUNATEN->ALLETEN) proportional to prod_c C(R21[c], L19[c])?
    # Careful! Given L19 <= pool_mike_21, Mike draws 4 tiles from (pool19_not_funaten - L19) of size 15;
    # then Nigel draws ELL (3 tiles) from remaining 11 tiles. By exchangeability of drawing 4 then 3 without replacement,
    # conditional on Nigel drawing ELL, Mike's 4 drawn tiles D4 = R21 - L19 are drawn uniformly from (pool_mike_21 - L19) (size 12)!
    # Exact probability: P(D4 | L19, ELL) = prod_c C(pool_mike_21[c] - L19[c], D4[c]) / C(12, 4)!
    valid_l19 = np.all(leaves_19 <= pool_mike_21[None, :], axis=1)
    log_p0_19 = log_hypergeom_leaves(leaves_19[valid_l19], pool_mike_21.astype(np.uint8), 3)
    p0_19 = np.exp(log_p0_19 - float(np.max(log_p0_19)))
    p0_19 /= p0_19.sum()

    # Exact transition matrix M_19_to_21 [n_valid_19, 1201]
    l19_v = leaves_19[valid_l19].astype(np.int64)
    n_v19 = int(l19_v.shape[0])
    M_trans = np.zeros((n_v19, racks_21.shape[0]), dtype=np.float64)
    log_c12_4 = float(_LOG_FACT[12] - _LOG_FACT[4] - _LOG_FACT[8])
    for i19 in range(n_v19):
        rem12 = pool_mike_21 - l19_v[i19]  # sums to 12
        # R21 compatible iff l19_v[i19] <= R21
        ok21 = np.all(racks_21 >= l19_v[i19][None, :], axis=1)
        for j21 in np.flatnonzero(ok21):
            d4 = racks_21[j21] - l19_v[i19]  # sums to 4
            lp = float(np.sum(_LOG_FACT[rem12] - _LOG_FACT[d4] - _LOG_FACT[rem12 - d4])) - log_c12_4
            M_trans[i19, j21] = math.exp(lp)

    # Check exact conservation: under uniform p0_19, p0_19 @ M_trans should match uniform_rack_given_E!
    p21_from_unif19 = p0_19 @ M_trans
    p21_from_unif19 /= p21_from_unif19.sum()
    p21_direct_rackE = npz19a["p0_leave"] / (leaves_21[:, ALPHA.index("E")].astype(np.float64) + 1.0)
    p21_direct_rackE /= p21_direct_rackE.sum()
    max_diff_check = float(np.max(np.abs(p21_from_unif19 - p21_direct_rackE)))
    print(f"  Exact propagation sanity check ||p21(unif19) - p21(rack|E)||_inf = {max_diff_check:.2e} (must be ~0!)")

    # Compute H1 prior under Ply 19 search-level likelihood across beta_19 in {0, 0.1, 0.25, 0.5, 1.0, inf(perfect C-exclusion)}!
    # Also decompose P(C_retained) vs P(C_newly_drawn)!
    c_tid = ALPHA.index("C")
    l19_has_c = (l19_v[:, c_tid] > 0)
    reg_sp_v = reg_sp[valid_l19]
    q_reg_v = q_reg[valid_l19]
    h1_priors = {}
    for tag, w19_raw in [
        ("unif19", p0_19),
        ("p19_search_sp_b0.1", p0_19 * np.exp(-0.1 * np.maximum(0.0, reg_sp_v))),
        ("p19_search_sp_b0.25", p0_19 * np.exp(-0.25 * np.maximum(0.0, reg_sp_v))),
        ("p19_search_sp_b0.5", p0_19 * np.exp(-0.5 * np.maximum(0.0, reg_sp_v))),
        ("p19_search_sp_b1.0", p0_19 * np.exp(-1.0 * np.maximum(0.0, reg_sp_v))),
        ("p19_perfect_no_C", p0_19 * (~l19_has_c).astype(np.float64)),
    ]:
        w19 = w19_raw / w19_raw.sum()
        p21 = w19 @ M_trans
        p21 /= p21.sum()
        # Decompose C retained vs newly drawn (conditional on R21 containing E!)
        p21_c_ret = (w19 * l19_has_c) @ M_trans
        p21_c_new = (w19 * (~l19_has_c)) @ (M_trans * (leaves_21[:, c_tid] > 0)[None, :])
        z_tot = float((w19 @ M_trans).sum())
        c_ret = float(p21_c_ret.sum() / z_tot)
        c_new = float(p21_c_new.sum() / z_tot)
        c_tot = float(p21[leaves_21[:, c_tid] > 0].sum())
        h1_priors[tag] = {
            "P_C_6tile_total_pct": round(100.0 * c_tot, 2),
            "P_C_retained_from_ply19_pct": round(100.0 * c_ret, 2),
            "P_C_newly_drawn_after_ONES_pct": round(100.0 * c_new, 2),
            "p21": p21.tolist(),
        }
        print(f"  {tag:20s} -> Ply21 6-tile P(C)={100*c_tot:5.2f}% (retained={100*c_ret:5.2f}%, newly_drawn={100*c_new:5.2f}%)")

    out_p = ROOT_DIR / "artifacts/tmp/r19_stage19c_ply19_records.json"
    out_p.write_text(json.dumps({
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_leaves_19": n_l19,
        "max_diff_check": max_diff_check,
        "h1_priors": h1_priors,
        "records": recs,
    }))
    print(f"Saved {out_p} cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
