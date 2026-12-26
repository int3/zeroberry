#!/usr/bin/env python3
"""Rung 19 Kill Gate 1 — Search-Level Ply 21 Observer Audit Across All 1,201 Compatible Mike Racks.

Directly tests whether `B6.ALLEE` winning under `v1.5 NML2` / `Pure BMA` is an artifact of
1-ply `ZeroBerry-Q` observer misspecification (failing to rule out `C`/`U` and failing to model
full-lookahead play on `J11 (WO)E +6`), OR whether `J11 (WO)E` is genuinely dominated / off-path
even under true exact-`bag==0` search-level evaluation!

For EVERY ONE of the `1,201` Ply 21 Mike racks `m = L + E` compatible with Nigel holding `ALLETEN`:
  1. Scores ALL legal moves with `ZeroBerry-Q` (`q_wp`, `q_sp`) and top-16 with `ZeroBerry-AS-10L`.
  2. Forms an unbiased candidate set `A_cand(m)` containing `J11 (WO)E`, top-6 `AS-10L`, top-2 `Q`,
     plus any legal forced check moves (`10E (EXIT)S`, `6E (C)UE`, `14M U(S)`, `11E (r)UT`, `13H TIE`,
     `9G EE(K)`, `11E (r)USE`, `13F ETUI`).
  3. Evaluates EVERY move `a in A_cand(m)` via `R = 32` paired CRN exact `bag == 0` rollouts
     (`eg_budget = 64,000`, full 3-model `AS-10L` continuation), averaging over **Mike's true hidden
     view of Nigel's rack** (`fork_crn_csr(..., preserve_opp_leave=False)` from the 15 unseen tiles;
     NEVER giving Mike `ALLETEN`!).
  4. Splits `R = 32` cleanly into independent Half A (16 worlds) and Half B (16 worlds) so we report
     BOTH in-sample AND cross-fitted unbiased `Delta_search(m) = Q_M(m, a*) - Q_M(m, J11E)` in BOTH
     WP and spread units (eliminating selection bias in `max` per Fable + Astra!).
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
from zeroberry.rack_infer import enumerate_multiset_leaves  # noqa: E402

ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FORCED_CHECK_SIUS = {
    "J11.(WO)E",
    "10E.(EXIT)S",
    "6E.(C)UE",
    "14M.U(S)",
    "11E.(r)UT",
    "13H.TIE",
    "9G.EE(K)",
    "11E.(r)USE",
    "13F.ETUI",
}


def _worker(
    gpu_id: int,
    weights_dir: str,
    ply21_cgp: str,
    ply21_turn: int,
    j11_pub_move: Any,
    R: int,
    eg_budget: int,
    seed_base: int,
    num_threads: int,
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
        seeds_all = np.arange(seed_base, seed_base + R, dtype=np.uint64)

        with GameContext() as ctx:
            q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
            as_ens = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx,
                proposal_ckpt=rel["agent"],
                proposal_policy=q_pol,
                as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"],
                top_k=16,
                device=device,
                use_bf16=True,
                rank_mode="wp",
                tta_transpose=False,
                compile_models=False,
                num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=64,
            )

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as base_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as rack_v, \
                 VecGameEnv(ctx, batch_size=S, num_threads=num_threads, include_diagnostics=False) as sim_v:
                base_v.load_cgp(ply21_cgp, slot=0, turn_number=ply21_turn)
                base_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    li = int(task["li"])
                    rack_m = task["rack"]  # [27] uint8

                    obs_r, csr_r = rack_v.fork_set_mover_rack_csr(
                        base_v,
                        np.array([0], dtype=np.int32),
                        rack_m[None, :],
                        sort_by_equity=False,
                        sort_moves=False,
                    )
                    root_mover = int(obs_r.player_on_turn[0])
                    bt2 = obs_r.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                    bb2 = obs_r.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
                    lo, hi = int(csr_r.move_offsets[0]), int(csr_r.move_offsets[1])
                    n_leg = hi - lo

                    j11_ml = _match_placement_in_csr(csr_r, lo, hi, j11_pub_move)
                    if j11_ml < 0 or n_leg <= 0:
                        res_q.put(("ok", {"li": li, "valid": False}))
                        continue

                    # 1. Exact 1-ply Q across ALL legal moves (zero truncation!)
                    with torch.inference_mode():
                        _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(
                            obs_r, csr_r, np.array([0], dtype=np.int32), use_coarse_filter=False
                        )
                    q_wp_all = np.clip(q_wp_t[:n_leg].cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
                    q_sp_all = q_sp_t[:n_leg].cpu().numpy().astype(np.float64)

                    # 2. Top-16 1-ply AS-10L
                    _, cl_as, cw_as, csp_as, nc_as = as_ens.score_top_k(obs_r, csr_r, np.array([True]), top_k=min(16, n_leg))
                    n_as = int(nc_as[0])
                    as_top_mls = [int(cl_as[0, k]) for k in range(n_as)]
                    as_wp_map = {int(cl_as[0, k]): float(cw_as[0, k]) for k in range(n_as)}
                    as_sp_map = {int(cl_as[0, k]): float(csp_as[0, k]) for k in range(n_as)}

                    # Build unbiased candidate set A_cand(m): J11 + top-6 AS + top-2 Q + any forced check moves
                    cand_mls: list[int] = [int(j11_ml)]
                    seen_ml = {int(j11_ml)}
                    for ml in as_top_mls[:6]:
                        if ml not in seen_ml:
                            cand_mls.append(ml); seen_ml.add(ml)
                    for ml in np.argsort(-q_wp_all)[:2]:
                        iml = int(ml)
                        if iml not in seen_ml:
                            cand_mls.append(iml); seen_ml.add(iml)
                    for ml in np.argsort(-q_sp_all)[:2]:
                        iml = int(ml)
                        if iml not in seen_ml:
                            cand_mls.append(iml); seen_ml.add(iml)
                    # Check forced strategic moves if legal on this rack
                    for ml in range(n_leg):
                        if ml in seen_ml:
                            continue
                        # Fast filter: only check placements of 1..4 tiles or score >= 13
                        g = lo + ml
                        if int(csr_r.move_type[g]) == 0 and int(csr_r.tiles_played[g]) <= 4:
                            siu = csr_move_to_siu(bt2, bb2, csr_r, g)
                            if siu in FORCED_CHECK_SIUS:
                                cand_mls.append(ml); seen_ml.add(ml)

                    # Ensure J11 has exact 1-ply AS score too
                    if int(j11_ml) not in as_wp_map:
                        _, wdl_j, sp_j = as_ens.score_selected_moves(
                            obs_r, csr_r, np.array([True]), np.array([j11_ml], dtype=np.int32)
                        )
                        as_wp_map[int(j11_ml)] = float(wdl_j[0, 2] + 0.5 * wdl_j[0, 1])
                        as_sp_map[int(j11_ml)] = float(sp_j[0])

                    M = len(cand_mls)
                    cand_sius = [csr_move_to_siu(bt2, bb2, csr_r, lo + ml) for ml in cand_mls]
                    wp_mat = np.zeros((M, R), dtype=np.float64)
                    sp_mat = np.zeros((M, R), dtype=np.float64)
                    exact_cnt = 0
                    tot_cnt = M * R

                    # 3. Search-level exact bag==0 rollouts over Mike's true hidden Nigel rack!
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

                        # preserve_opp_leave=False -> draws Nigel's hidden rack uniformly from the 15 unseen tiles!
                        obs_s, csr_s = sim_v.fork_crn_csr(
                            rack_v, src, cm, sd, sort_by_equity=False, sort_moves=False, preserve_opp_leave=False
                        )
                        active = np.zeros((S,), dtype=bool); active[:nu] = True
                        done = ~active
                        w_res = np.zeros((S,), dtype=np.float64)
                        sp_res = np.zeros((S,), dtype=np.float64)
                        ex_b = np.zeros((S,), dtype=bool)

                        fin0 = active & (obs_s.game_over != 0)
                        if np.any(fin0):
                            sp = np.where(
                                obs_s.player_on_turn[fin0] == root_mover,
                                obs_s.my_score[fin0].astype(np.int32) - obs_s.opp_score[fin0].astype(np.int32),
                                obs_s.opp_score[fin0].astype(np.int32) - obs_s.my_score[fin0].astype(np.int32),
                            )
                            w_res[fin0] = np.where(sp > 0, 1.0, np.where(sp < 0, 0.0, 0.5))
                            sp_res[fin0] = sp.astype(np.float64)
                            ex_b[fin0] = True
                            done[fin0] = True

                        step_i = 0
                        while np.any(~done) and step_i < 24:
                            eg_m = (~done) & (obs_s.bag_size == 0)
                            if np.any(eg_m):
                                eb_i, eb_sp, _eb_d, eb_st = sim_v.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    plies=0, movegen_budget=eg_budget, first_win=True, return_stats=True,
                                )
                                ok = eg_m & (eb_i >= 0) & np.asarray(eb_st["is_exact"], dtype=bool)
                                if np.any(ok):
                                    lead_m = obs_s.my_score[ok].astype(np.int32) - obs_s.opp_score[ok].astype(np.int32)
                                    fin_m = lead_m + eb_sp[ok].astype(np.int32)
                                    rsp = np.where(obs_s.player_on_turn[ok] == root_mover, fin_m, -fin_m)
                                    w_res[ok] = np.where(rsp > 0, 1.0, np.where(rsp < 0, 0.0, 0.5))
                                    sp_res[ok] = rsp.astype(np.float64)
                                    ex_b[ok] = True
                                    done[ok] = True
                            rem = ~done
                            if not np.any(rem):
                                break
                            _, cl, _, _, _ = as_ens.score_top_k(obs_s, csr_s, rem, top_k=8)
                            acts = np.zeros((S,), dtype=np.int32)
                            for ri, si in enumerate(np.flatnonzero(rem)):
                                acts[int(si)] = int(cl[ri, 0])
                            obs_s, csr_s = sim_v.step_obs_gen_csr(
                                acts, auto_reply_policy=Policy.NONE, env_mask=rem.astype(np.uint8),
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
                                ex_b[newly] = True
                                done[newly] = True
                            step_i += 1

                        for k_i in range(nu):
                            mi, wi = int(bm[k_i]), int(bw[k_i])
                            wp_mat[mi, wi] = float(w_res[k_i])
                            sp_mat[mi, wi] = float(sp_res[k_i])
                            if ex_b[k_i]:
                                exact_cnt += 1

                    wp_a = wp_mat[:, :half].mean(axis=1)
                    wp_b = wp_mat[:, half:].mean(axis=1)
                    sp_a = sp_mat[:, :half].mean(axis=1)
                    sp_b = sp_mat[:, half:].mean(axis=1)
                    wp_f = 0.5 * (wp_a + wp_b)
                    sp_f = 0.5 * (sp_a + sp_b)

                    # Cross-fitted unbiased best-alternative regret + exact paired CRN SE (index 0 is ALWAYS J11!)
                    if M >= 2:
                        alt_a = 1 + int(np.argmax(wp_a[1:]))
                        alt_b = 1 + int(np.argmax(wp_b[1:]))
                        alt_f = 1 + int(np.argmax(wp_f[1:]))
                        d_wp_b_from_a = wp_mat[alt_a, half:] - wp_mat[0, half:]
                        d_wp_a_from_b = wp_mat[alt_b, :half] - wp_mat[0, :half]
                        reg_wp_oos = 0.5 * (float(d_wp_b_from_a.mean()) + float(d_wp_a_from_b.mean()))
                        se_wp_oos = 0.5 * math.sqrt(
                            float(np.var(d_wp_b_from_a, ddof=1)) / float(R - half)
                            + float(np.var(d_wp_a_from_b, ddof=1)) / float(half)
                        )
                        reg_wp_in = float(wp_f[alt_f] - wp_f[0])

                        salt_a = 1 + int(np.argmax(sp_a[1:]))
                        salt_b = 1 + int(np.argmax(sp_b[1:]))
                        salt_f = 1 + int(np.argmax(sp_f[1:]))
                        d_sp_b_from_a = sp_mat[salt_a, half:] - sp_mat[0, half:]
                        d_sp_a_from_b = sp_mat[salt_b, :half] - sp_mat[0, :half]
                        reg_sp_oos = 0.5 * (float(d_sp_b_from_a.mean()) + float(d_sp_a_from_b.mean()))
                        se_sp_oos = 0.5 * math.sqrt(
                            float(np.var(d_sp_b_from_a, ddof=1)) / float(R - half)
                            + float(np.var(d_sp_a_from_b, ddof=1)) / float(half)
                        )
                        reg_sp_in = float(sp_f[salt_f] - sp_f[0])
                        best_alt_siu = cand_sius[alt_f]
                    else:
                        reg_wp_oos = reg_wp_in = reg_sp_oos = reg_sp_in = 0.0
                        se_wp_oos = se_sp_oos = 0.0
                        best_alt_siu = ""

                    # Also record 1-ply Q and 1-ply AS regrets cleanly
                    q_sp_j = float(q_sp_all[j11_ml]); q_sp_best = float(np.max(q_sp_all))
                    q_wp_j = float(q_wp_all[j11_ml]); q_wp_best = float(np.max(q_wp_all))
                    as_wp_j = float(as_wp_map[j11_ml]); as_wp_best = max(as_wp_map.values())
                    as_sp_j = float(as_sp_map[j11_ml]); as_sp_best = max(as_sp_map.values())

                    res_q.put(("ok", {
                        "li": li,
                        "valid": True,
                        "n_legal": n_leg,
                        "n_cand": M,
                        "exact_cnt": exact_cnt,
                        "tot_cnt": tot_cnt,
                        "best_alt_siu": best_alt_siu,
                        "cand_sius": cand_sius,
                        "wp_a": wp_a.tolist(),
                        "wp_b": wp_b.tolist(),
                        "sp_a": sp_a.tolist(),
                        "sp_b": sp_b.tolist(),
                        "reg_wp_oos": float(reg_wp_oos),
                        "reg_wp_halfA": float(d_wp_a_from_b.mean()) if M >= 2 else 0.0,
                        "reg_wp_halfB": float(d_wp_b_from_a.mean()) if M >= 2 else 0.0,
                        "se_wp_oos": float(se_wp_oos),
                        "reg_wp_in": float(reg_wp_in),
                        "reg_sp_oos": float(reg_sp_oos),
                        "reg_sp_halfA": float(d_sp_a_from_b.mean()) if M >= 2 else 0.0,
                        "reg_sp_halfB": float(d_sp_b_from_a.mean()) if M >= 2 else 0.0,
                        "se_sp_oos": float(se_sp_oos),
                        "reg_sp_in": float(reg_sp_in),
                        "j11_wp_full": float(wp_f[0]),
                        "best_wp_full": float(np.max(wp_f)),
                        "best_alt_wp_oos": float(wp_f[0] + reg_wp_oos),
                        "q_sp_reg": float(q_sp_best - q_sp_j),
                        "q_wp_reg": float(q_wp_best - q_wp_j),
                        "as_wp_reg": float(as_wp_best - as_wp_j),
                        "as_sp_reg": float(as_sp_best - as_sp_j),
                    }))
            as_ens.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    t0 = time.perf_counter()
    weights_dir = "artifacts/weights/v1.5/nwl23"
    R = 32
    eg_budget = 64000
    seed_base = 950000

    gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    stop_22 = next(i for i, ln in enumerate(gcg_lines) if "ALLETEN -EELLT" in ln)
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_22]), "ALLETEN"), hist_len=12)

    npz19a = np.load(ROOT_DIR / "artifacts/tmp/r19_stage19a_ply22_table.npz", allow_pickle=True)
    leaves_6 = npz19a["leaves_6"]  # [1201, 27]
    n_l6 = int(leaves_6.shape[0])
    placed_e = pub_22.last_public_opp_move.placed_counts.astype(np.uint8)
    racks_21 = leaves_6 + placed_e[None, :]  # [1201, 27]

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for li in range(n_l6):
        task_q.put({"li": li, "rack": racks_21[li]})
    for _ in range(8):
        task_q.put(None)

    print(f"[R19 Gate 1] Full Search-Level Ply 21 Observer Audit across ALL {n_l6} ALLETEN-compatible Mike racks (R={R} split-half, eg={eg_budget}) across 8xH100 x 24 threads...", flush=True)
    procs = []
    for g in range(8):
        pr = ctx_mp.Process(
            target=_worker,
            args=(g, weights_dir, pub_22.prev_opp_cgp, pub_22.prev_opp_turn_number, pub_22.last_public_opp_move, R, eg_budget, seed_base, 24, task_q, res_q),
        )
        pr.start()
        procs.append(pr)

    records: list[dict[str, Any] | None] = [None] * n_l6
    tot_ex = tot_w = 0
    for done_i in range(1, n_l6 + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Gate 1 worker failed:\n{payload}")
        records[int(payload["li"])] = payload
        tot_ex += int(payload.get("exact_cnt", 0))
        tot_w += int(payload.get("tot_cnt", 0))
        if done_i % 150 == 0 or done_i == n_l6:
            print(f"  done {done_i}/{n_l6} racks ({time.perf_counter()-t0:.1f}s, exact={100.0*tot_ex/max(1,tot_w):.2f}%)", flush=True)
    for pr in procs:
        pr.join()

    out_p = ROOT_DIR / "artifacts/tmp/r19_gate1_ply21_search_records.json"
    out_p.write_text(json.dumps({
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_leaves": n_l6,
        "R": R,
        "eg_budget": eg_budget,
        "exact_pct": round(100.0 * tot_ex / max(1, tot_w), 4),
        "records": records,
    }))
    print(f"Saved {out_p} cleanly in {time.perf_counter()-t0:.1f}s (exact={100.0*tot_ex/max(1,tot_w):.2f}%).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
