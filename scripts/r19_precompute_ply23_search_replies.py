#!/usr/bin/env python3
"""Rung 19 — Precompute Mike's EXACT OnlineASSearchPolicy Ply 23 Reply for ALL 1,346 Post-Draw Racks.

Key structural insight:
  After Nigel plays a public Ply 22 move `b` in {B6.ALLEE (bag=2), ex.* (bag=7), 8K.(YE)NTE (bag=4)},
  Mike's public information state at Ply 23 (board, scores, bag_size, Mike's 7-tile rack `r`, and the
  public unseen multiset `unseen_22 + ALLETEN - tiles_placed(b) - r`) depends **ONLY on (r, b)** —
  it is 100% INDEPENDENT of which tiles Nigel drew or remain in the bag!

  Therefore, we only need to run `OnlineASSearchPolicy` (with exact `bag==2` solver after `B6.ALLEE`!)
  ONCE per `(r, b)` (1,346 x 3 = 4,038 calls total, ~7 minutes across 16 workers on 8xH100) rather than
  repeating it across every Monte Carlo draw seed `w`!
  Moreover, all 4 exchange sizes (`ex.EELLNT`, `ex.AEELLNT`, `ex.EELLT`, `ex.ELLT`) produce the EXACT
  same public Ply 23 board/scores/unseen tiles for Mike, so one `ex` solve covers all 4 exchanges!

Saves `artifacts/tmp/r19_ply23_search_replies.npz` containing exact `move_local` indices and SIU strings
for every one of the 1,346 racks under all 3 Ply 23 boards (`B6.ALLEE`, `ex_any`, `8K.(YE)NTE`).
"""

from __future__ import annotations

import hashlib
import json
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

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import (  # noqa: E402
    reconstruct_public_state,
    redact_gcg_to_public_payload,
)
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.vleaf import CachedVLeafEvaluator  # noqa: E402
from zeroberry.rack_infer import enumerate_multiset_leaves  # noqa: E402
from zeroberry.search import OnlineASSearchPolicy, SearchConfig  # noqa: E402

BOARD_MOVES = ("B6.ALLEE", "ex.EELLNT", "8K.(YE)NTE")  # ex.EELLNT represents ALL 4 exchanges!


def _det_seed(tag: str, ri: int) -> int:
    h = hashlib.blake2b(f"{tag}:{ri}".encode("ascii"), digest_size=8).digest()
    return max(1, int.from_bytes(h[:4], "little") & 0x7FFFFFFF)


def _worker(
    gpu_id: int,
    weights_dir: str,
    cgp: str,
    turn_num: int,
    board_mls: list[int],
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
        with GameContext() as ctx:
            as_ens = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
                extra_as_ckpts=rel["as_extra_checkpoints"], top_k=int(rel["as_top_k"]),
                device=device, use_bf16=True, rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=bool(rel["tta_transpose"]), compile_models=False, num_threads=2,
                coarse_head_ckpt=rel.get("coarse_q_checkpoint"),
                coarse_filter_k=int(rel.get("coarse_q_k", 64)),
            )
            as_ro = AfterStateRerankerPolicy.from_checkpoints(
                ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=as_ens.proposal_policy,
                as_ckpt=rel["rollout_as_checkpoint"], top_k=int(rel["as_top_k"]),
                device=device, use_bf16=True, rank_mode=str(rel["rank_mode"]),
                hybrid_bag_threshold=int(rel["hybrid_bag_threshold"]),
                tta_transpose=False, compile_models=False, num_threads=2,
            )
            cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
                rel["cached_vleaf_checkpoint"], ctx=ctx,
                base_as_ckpt=rel["cached_vleaf_base_as_checkpoint"],
                device=device, use_bf16=True, num_threads=2,
            )
            s_cfg = SearchConfig(
                prop_k=int(rel["as_top_k"]), search_m=int(rel["search_m"]),
                worlds_r1=int(rel["search_r1"]), halve_m2=int(rel["search_halve_m2"]),
                worlds_r2=int(rel["search_r2"]), halve_m3=int(rel["search_halve_m3"]),
                worlds_r3=int(rel["search_r3"]), leaf_mode=str(rel["search_leaf_mode"]),
                stage1_leaf_mode=str(rel["search_stage1_leaf_mode"]),
                stage3_leaf_mode=str(rel["search_stage3_leaf_mode"]),
                leaf_fast_single=True, rollout_as_min_bag=3,
                opp_as_k=int(rel["search_opp_as_k"]), late_bag_thresh=14, hybrid_bag_thresh=0,
                late_worlds_cap=int(rel["search_late_worlds_cap"]), late_include_stick=False,
                late_peg_v2=True, late_peg_all_legal=True, late_peg_prop_k=0,
                late_halve_m2=int(rel["search_late_halve_m2"]),
                late_worlds_r2=int(rel["search_late_worlds_r2"]),
                late_stage1_tau_wp=float(rel["search_late_stage1_tau_wp"]),
                late_search_m=int(rel["search_late_search_m"]),
                late_prior_tau_wp=-1.0, late_rollout_as_k=int(rel["search_late_rollout_as_k"]),
                prior_tau_wp=float(rel["search_tau_wp"]),
                calibrated_tau=tuple(rel["search_calibrated_tau"]),
                early_exit_wp_gap=0.08, prune_wp_gap=0.07, adaptive_halve_z=2.0,
                eoc_stop_eps=0.0002, eoc_chunk_worlds=96, eoc_prune_cands=True,
                late_eoc=True, late_eoc_chunk_worlds=64, use_endgame_solver=True,
                eg_plies=15, eg_movegen_budget=256000, eg_close_fw_margin=20,
                eg_close_fw_exact_only=True, eg_margin=0, late_eg_solve=True, late_eg_max_bag=14,
                late_eg_movegen_budget=8000, late_s1_eg_movegen_budget=2000,
                late_s1_eg_retry=False, late_eg_retry=True, late_eg_no_trunc_fw=True,
                bag12_eg_no_trunc_fw=False, use_exact_bag1=True, bag1_m=48,
                bag1_eg_movegen_budget=32000, use_exact_bag2=True, bag2_m=28,
                bag2_eg_movegen_budget=32000, bag12_branch_and_bound=True,
                num_threads=12, seed=20261226 + gpu_id * 1009,
            )
            search_pol = OnlineASSearchPolicy(
                ctx=ctx, as_policy=as_ens, cfg=s_cfg,
                cached_vleaf=cached_vleaf, rollout_as_policy=as_ro,
            )

            with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as root_v, \
                 VecGameEnv(ctx, batch_size=1, num_threads=12, include_diagnostics=False) as sim_v:
                root_v.load_cgp(cgp, slot=0, turn_number=turn_num)
                root_v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

                while True:
                    task = task_q.get()
                    if task is None:
                        break
                    ri = int(task["ri"])
                    rack_m = task["rack"]  # [27] uint8
                    sius_out = []
                    mls_out = []
                    for bi, bml in enumerate(board_mls):
                        # Any valid seed gives the exact same public Ply 23 state for Mike (same board, rack_m, unseen_counts!)
                        obs_s, csr_s = sim_v.fork_crn_opp_leave_csr(
                            root_v,
                            np.array([0], dtype=np.int32),
                            np.array([bml], dtype=np.int32),
                            np.array([777000 + ri], dtype=np.uint64),
                            rack_m[None, :],
                            None,
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        act = int(search_pol.choose_move(
                            sim_v, obs_s, csr_s, det_seed=_det_seed(BOARD_MOVES[bi], ri),
                        ))
                        bt_m = obs_s.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
                        bb_m = obs_s.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
                        lo_m = int(csr_s.move_offsets[0])
                        siu = csr_move_to_siu(bt_m, bb_m, csr_s, lo_m + act)
                        mls_out.append(act)
                        sius_out.append(siu)
                    res_q.put(("ok", {"ri": ri, "mls": mls_out, "sius": sius_out}))

            search_pol.close(); cached_vleaf.close(); as_ro.close(); as_ens.close()
    except Exception:
        import traceback
        res_q.put(("err", traceback.format_exc()))


def main() -> int:
    t0 = time.perf_counter()
    weights_dir = "artifacts/weights/v1.5/nwl23"
    gcg_lines = (ROOT_DIR / "web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    stop_idx = next(i for i, ln in enumerate(gcg_lines) if "ALLETEN -EELLT" in ln)
    pub = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(gcg_lines[:stop_idx]), "ALLETEN"), hist_len=12)

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        bt2 = obs.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
        bb2 = obs.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
        lo0, hi0 = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        siu_to_ml = {csr_move_to_siu(bt2, bb2, csr, lo0 + k): k for k in range(hi0 - lo0)}
        board_mls = [siu_to_ml[s] for s in BOARD_MOVES]
        unseen = obs.unseen_counts[0].copy()

    racks_7 = enumerate_multiset_leaves(unseen, 7)
    n_r7 = int(racks_7.shape[0])

    ctx_mp = mp.get_context("spawn")
    task_q: mp.Queue = ctx_mp.Queue()
    res_q: mp.Queue = ctx_mp.Queue()
    for ri in range(n_r7):
        task_q.put({"ri": ri, "rack": racks_7[ri]})
    n_workers = 16
    for _ in range(n_workers):
        task_q.put(None)

    print(f"[R19 Precompute] Solving Mike's EXACT Ply 23 OnlineASSearchPolicy reply for ALL {n_r7} racks x {len(BOARD_MOVES)} boards across {n_workers} workers...", flush=True)
    procs = []
    for wid in range(n_workers):
        pr = ctx_mp.Process(
            target=_worker,
            args=(wid % 8, weights_dir, pub.current_cgp, pub.turn_number, board_mls, task_q, res_q),
        )
        pr.start()
        procs.append(pr)

    reply_mls = np.zeros((n_r7, len(BOARD_MOVES)), dtype=np.int32)
    reply_sius = np.empty((n_r7, len(BOARD_MOVES)), dtype=object)
    for done_i in range(1, n_r7 + 1):
        kind, payload = res_q.get()
        if kind != "ok":
            for pr in procs:
                if pr.is_alive():
                    pr.terminate()
            raise RuntimeError(f"Precompute worker failed:\n{payload}")
        ri = int(payload["ri"])
        reply_mls[ri] = payload["mls"]
        for bi in range(len(BOARD_MOVES)):
            reply_sius[ri, bi] = payload["sius"][bi]
        if done_i % 200 == 0 or done_i == n_r7:
            print(f"  solved {done_i}/{n_r7} racks ({time.perf_counter()-t0:.1f}s)", flush=True)
    for pr in procs:
        pr.join()

    # Print top-10 most common Ply 23 search replies after B6.ALLEE!
    from collections import Counter
    for bi, bname in enumerate(BOARD_MOVES):
        top10 = Counter(reply_sius[:, bi].tolist()).most_common(10)
        print(f"  Top-10 Mike Ply 23 search replies after {bname}: {top10}")

    out_p = ROOT_DIR / "artifacts/tmp/r19_ply23_search_replies.npz"
    np.savez_compressed(
        out_p,
        racks_7=racks_7,
        board_moves=np.array(BOARD_MOVES),
        reply_mls=reply_mls,
        reply_sius=reply_sius.astype(str),
    )
    print(f"Saved {out_p} cleanly in {time.perf_counter()-t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
