#!/usr/bin/env python3
"""Rung 12 Gate 2 — Late-Game Information Ladder (`bag 3..7` & `bag 8..14`, 256 fresh VAL roots).

Fable pre-registered gate for Direction C-late (late-game multi-turn belief):
  - 256 fresh independent VAL games (`VAL_SEED + 45000..45255`):
      * First 128 games sample 1 qualifying (`k_keep >= 1`) root in `bag 3..7`
      * Next  128 games sample 1 qualifying (`k_keep >= 1`) root in `bag 8..14`
    Also counts EXACT natural qualifying turns per player-game in both strata across all 256
    games so per-decision bps converts to full-game pp without any guessed multiplier!
  - Four arms (exact R11-Fast late search, identical `det_seed`, randomized order):
      1. `no_belief`:  Uniform prior (`opp_posterior = None`)
      2. `base`:       Production `Belief v2` (`defensive_eps = 0.15`)
      3. `half_leave`: Partial-information oracle — each kept tile in `L_true` revealed
                       independently w.p. 1/2 (yielding `L_rev <= L_true`), filtering 8,192
                       `Belief v2` particles to `opp_leaves >= L_rev` (fallback: exact uniform
                       completion of the remaining `k_keep - |L_rev|` tiles from `unseen - L_rev`).
      4. `true_leave`: Full Retained-Leave Oracle (`L_true` exact, replenishment marginalized).
  - Non-circular Rao-Blackwellized adjudication (disagreements only):
      * `R_adj = 192` independent CRN worlds conditioned on `L_true` (unknown bag replenishment
        marginalized), played to terminal + `32k`-budget exact MAGPIE endgame solver!
  - Pre-registered gate: fund Direction C-late ONLY if `half_leave - base` converted to game-level
    pp (sum over `bag 3..7` and `bag 8..14` using measured qualifying turns/player-game) >= +0.8 pp!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import RackPosterior, extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _dseed(tag: str, seed: int, ply: int) -> int:
    h = hashlib.blake2b(f"{tag}:{seed}:{ply}".encode(), digest_size=4).digest()
    return max(1, int.from_bytes(h, "little") & 0x7FFFFFFF)


def _make_cfg(base_spec: dict[str, Any], ov: dict[str, Any]) -> SearchConfig:
    spec = dict(base_spec)
    spec.update(ov)
    return SearchConfig(
        prop_k=int(spec.get("as_top_k", 24)),
        search_m=int(spec.get("search_m", 18)),
        worlds_r1=int(spec.get("search_r1", 256)),
        halve_m2=int(spec.get("search_halve_m2", 6)),
        worlds_r2=int(spec.get("search_r2", 384)),
        halve_m3=int(spec.get("search_halve_m3", 3)),
        worlds_r3=int(spec.get("search_r3", 384)),
        leaf_mode=str(spec.get("search_leaf_mode", "as_ply2_k1")),
        stage1_leaf_mode=str(spec.get("search_stage1_leaf_mode", "cached_vleaf")),
        stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=bool(spec.get("search_leaf_fast_single", True)),
        rollout_as_min_bag=int(spec.get("search_rollout_as_min_bag", 3)),
        opp_as_k=int(spec.get("search_opp_as_k", 2)),
        late_bag_thresh=int(spec.get("search_late_bag", 14)),
        hybrid_bag_thresh=int(spec.get("search_hybrid_bag", 0)),
        late_worlds_cap=int(spec.get("search_late_worlds_cap", 160)),
        late_search_m=int(spec.get("search_late_search_m", 18)),
        late_halve_m2=int(spec.get("search_late_halve_m2", 6)),
        late_worlds_r2=int(spec.get("search_late_worlds_r2", 256)),
        late_max_plies=int(spec.get("search_late_max_plies", 20)),
        late_stage1_tau_wp=float(spec.get("search_late_stage1_tau_wp", 0.08)),
        late_prior_tau_wp=float(spec.get("search_late_tau_wp", -1.0)),
        late_rollout_as_k=int(spec.get("search_late_rollout_as_k", 4)),
        late_peg_v2=True,
        late_peg_all_legal=True,
        late_peg_prop_k=0,
        calibrated_tau=tuple(spec["search_calibrated_tau"]),
        prior_tau_wp=float(spec.get("search_tau_wp", 0.045)),
        early_exit_wp_gap=float(spec.get("search_early_gap", 0.08)),
        prune_wp_gap=float(spec.get("search_prune_gap", 0.07)),
        adaptive_halve_z=float(spec.get("search_adaptive_halve_z", 2.0)),
        eoc_stop_eps=float(spec.get("search_eoc_stop_eps", 2e-4)),
        eoc_chunk_worlds=int(spec.get("search_eoc_chunk_worlds", 96)),
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=int(spec.get("eg_movegen_budget", 256000)),
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=int(spec.get("search_late_eg_movegen_budget", 8000)),
        use_exact_bag1=True,
        bag1_m=48,
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=int(spec.get("search_bag2_eg_movegen_budget", 32000)),
        bag12_branch_and_bound=True,
        num_threads=2,
    )


def _build_half_leave_posterior(
    tl: np.ndarray,
    te: np.ndarray | None,
    unseen: np.ndarray,
    belief_post_big: RackPosterior | None,
    rng: np.random.Generator,
    n_out: int = 1024,
) -> tuple[RackPosterior, int, int]:
    """Reveal each kept tile in `tl` independently w.p. 1/2, then condition `Belief v2` particles on `L >= L_rev`."""
    tiles_list = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), tl.astype(np.int64))
    keep_mask = rng.random(tiles_list.size) < 0.5
    l_rev = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    for t in tiles_list[keep_mask]:
        l_rev[int(t)] += 1
    n_rev = int(l_rev.sum())
    k_keep = int(tl.sum())

    if n_rev == 0 and belief_post_big is not None:
        return belief_post_big, 0, int(belief_post_big.weights.size)

    if n_rev == k_keep:
        return RackPosterior(
            opp_leaves=tl[None, :].astype(np.uint8),
            opp_exchanged=(te[None, :].astype(np.uint8) if te is not None else None),
            weights=np.array([1.0], dtype=np.float64),
            prior_weights=np.array([1.0], dtype=np.float64),
            regrets=np.array([0.0], dtype=np.float64),
            ess=1.0,
        ), n_rev, 1

    # Filter Belief v2's 8,192-particle posterior to particles containing `l_rev`!
    n_surv = 0
    if belief_post_big is not None and belief_post_big.opp_leaves.shape[0] > 0:
        compat = np.all(belief_post_big.opp_leaves >= l_rev[None, :], axis=1)
        idx = np.flatnonzero(compat)
        n_surv = int(idx.size)
        if n_surv >= 32:
            w = belief_post_big.weights[idx].astype(np.float64)
            ws = float(w.sum())
            if ws > 0.0:
                w = w / ws
                ex = belief_post_big.opp_exchanged[idx] if belief_post_big.opp_exchanged is not None else None
                ess = float(1.0 / max(float(np.sum(w * w)), 1e-12))
                return RackPosterior(
                    opp_leaves=belief_post_big.opp_leaves[idx],
                    opp_exchanged=ex,
                    weights=w,
                    prior_weights=w.copy(),
                    regrets=np.zeros_like(w),
                    ess=ess,
                ), n_rev, n_surv

    # Fallback when fewer than 32 belief particles match: exact uniform completion of remaining k_keep - n_rev tiles
    rem_k = k_keep - n_rev
    rem_pool_counts = np.clip(unseen.astype(np.int64) - l_rev.astype(np.int64), 0, 255)
    pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), rem_pool_counts)
    leaves = np.repeat(l_rev[None, :], n_out, axis=0)
    if rem_k > 0 and pool.size >= rem_k:
        for i in range(n_out):
            pick = rng.choice(pool.size, size=rem_k, replace=False)
            np.add.at(leaves[i], pool[pick], 1)
    w = np.full((n_out,), 1.0 / float(n_out), dtype=np.float64)
    ex_arr = np.repeat(te[None, :], n_out, axis=0) if te is not None else None
    return RackPosterior(
        opp_leaves=leaves,
        opp_exchanged=ex_arr,
        weights=w,
        prior_weights=w.copy(),
        regrets=np.zeros_like(w),
        ess=float(n_out),
    ), n_rev, n_surv


def _worker(
    gpu_id: int,
    game_items: list[tuple[int, str]],  # (seed, "bag3_7" | "bag8_14")
    base_spec: dict[str, Any],
    adj_r: int,
    out_q: mp.Queue,
) -> None:
    try:
        torch.set_num_threads(2)
        device = f"cuda:{gpu_id}"
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx,
            proposal_ckpt=base_spec["agent"],
            as_ckpt=base_spec["as_checkpoint"],
            extra_as_ckpts=base_spec["as_extra_checkpoints"],
            top_k=24, device=device, use_bf16=True, rank_mode="wp",
            hybrid_bag_threshold=21, tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=base_spec.get("coarse_q_checkpoint"),
            coarse_filter_k=int(base_spec.get("coarse_q_k", 64)),
        )
        ro_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=base_spec["agent"], proposal_policy=as_pol.proposal_policy,
            as_ckpt=base_spec["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", hybrid_bag_threshold=21, tta_transpose=False, compile_models=False, num_threads=2,
        )
        cv_pol = CachedVLeafEvaluator.from_checkpoint(
            base_spec["cached_vleaf_checkpoint"], ctx=ctx,
            base_as_ckpt=base_spec["cached_vleaf_base_as_checkpoint"],
            device=device, use_bf16=True, num_threads=2,
        )
        belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
            base_spec["belief_checkpoint"], ctx=ctx, device=device,
            observer_q_ckpt=base_spec["belief_observer_q"], use_bf16=True,
            num_samples=1024, defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2, q_policy=as_pol.proposal_policy,
        )
        belief_pol_big = NeuralRackBeliefPolicy.from_checkpoint(
            base_spec["belief_checkpoint"], ctx=ctx, device=device,
            observer_q_ckpt=base_spec["belief_observer_q"], use_bf16=True,
            num_samples=8192, defensive_eps=0.15, logit_scale=1.0, max_bag=86, min_bag=1,
            num_threads=2, q_policy=as_pol.proposal_policy,
        )

        srch = OnlineASSearchPolicy(
            ctx, as_pol, _make_cfg(base_spec, {}), cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )
        ref_srch = OnlineASSearchPolicy(
            ctx, as_pol,
            _make_cfg(base_spec, {"search_late_eg_movegen_budget": 32000, "search_late_rollout_as_k": 6, "search_late_max_plies": 40}),
            cached_vleaf=cv_pol, rollout_as_policy=ro_pol,
        )

        records: list[dict[str, Any]] = []
        occ_counts = {"bag3_7": 0, "bag8_14": 0, "games": 0}
        with VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv0, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv1:
            pvs = [pv0, pv1]
            for gseed, target_stratum in game_items:
                occ_counts["games"] += 1
                rng_pick = np.random.default_rng(_dseed("g2_pick", gseed, 0))
                vec.reset_paired(np.array([gseed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = [PublicHistoryTracker(hist_len=int(belief_pol.model.config.hist_len)) for _ in range(2)]
                hp = [False, False]; lp = [None, None]; lb = [None, None]; ls = [0, 0]; lsp = [0, 0]
                last_true_leave: list[np.ndarray | None] = [None, None]
                last_true_exch: list[np.ndarray | None] = [None, None]

                # Collect qualifying turns for occupancy AND reservoir-sample 1 target turn!
                saved_snap: dict[str, Any] | None = None
                n_qual_target = 0
                snap_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
                snap_pv = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
                try:
                    for ply in range(50):
                        if int(obs.game_over[0]) == 1:
                            break
                        mover = int(obs.player_on_turn[0]); opp = 1 - mover; bag = int(obs.bag_size[0])
                        tl = last_true_leave[mover]
                        te = last_true_exch[mover]
                        qual = (
                            hp[mover]
                            and (lp[mover] is not None)
                            and (lb[mover] is not None)
                            and (tl is not None)
                            and (int(tl.sum()) >= 1)
                            and (int(csr.num_moves[0]) >= 3)
                        )
                        if qual and (3 <= bag <= 7):
                            occ_counts["bag3_7"] += 1
                        elif qual and (8 <= bag <= 14):
                            occ_counts["bag8_14"] += 1

                        in_target = (3 <= bag <= 7) if target_stratum == "bag3_7" else (8 <= bag <= 14)
                        if qual and in_target:
                            n_qual_target += 1
                            if rng_pick.random() < (1.0 / float(n_qual_target)):
                                snap_vec.copy_slot_from(vec, 0, 0)
                                snap_pv.copy_slot_from(pvs[mover], 0, 0)
                                saved_snap = {
                                    "ply": int(ply), "mover": int(mover), "bag": int(bag),
                                    "lb": lb[mover].copy(), "lp": lp[mover], "ls": int(ls[mover]),
                                    "ht_arr": ht[mover].copy_array(),
                                    "tl": tl.copy(), "te": (te.copy() if te is not None else None),
                                }

                        board_before = obs.board_tiles[0].copy()
                        spread_before = int(obs.my_score[0]) - int(obs.opp_score[0])
                        rack_before = obs.my_rack[0].copy()
                        _, loc_a, _, _, nc_a = as_pol.score_top_k(obs, csr, np.array([True]), top_k=24, fast_single=True)
                        act = int(loc_a[0, 0]) if int(nc_a[0]) > 0 else 0
                        midx = int(csr.move_offsets[0]) + act
                        pvs[opp].copy_slot_from(vec, 0, 0); lb[opp] = board_before
                        lp[opp] = extract_public_opp_move(board_before, bag, csr, midx)
                        ls[opp] = int(csr.score[midx]); lsp[opp] = spread_before; hp[opp] = True
                        lv_now = csr.leave_counts[midx].copy()
                        last_true_leave[opp] = lv_now
                        if int(csr.move_type[midx]) == 1:
                            last_true_exch[opp] = np.clip(rack_before.astype(np.int16) - lv_now.astype(np.int16), 0, 255).astype(np.uint8)
                        else:
                            last_true_exch[opp] = None
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([act], dtype=np.int32), auto_reply_policy=Policy.NONE,
                            sort_moves=False, sort_by_equity=False,
                        )
                        if lp[opp] is not None:
                            mt_o = int(lp[opp].move_type); ors = int(obs.opp_rack_size[0])
                            kk = max(0, ors - min(int(lp[opp].bag_before), int(lp[opp].tiles_played))) if mt_o == 0 else (max(0, 7 - int(lp[opp].tiles_played)) if mt_o == 1 else ors)
                            ht[opp].push(lp[opp], ls[opp], lsp[opp], kk)

                    if saved_snap is not None:
                        s_obs, s_csr = snap_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        ply = saved_snap["ply"]; mover = saved_snap["mover"]; bag = saved_snap["bag"]
                        tl = saved_snap["tl"]; te = saved_snap["te"]
                        opp_post = belief_pol.infer(
                            s_obs, snap_pv, saved_snap["lb"], saved_snap["lp"], saved_snap["ls"],
                            saved_snap["ht_arr"], np.random.default_rng(_dseed("g2_bel", gseed, ply)),
                        )
                        opp_post_big = belief_pol_big.infer(
                            s_obs, snap_pv, saved_snap["lb"], saved_snap["lp"], saved_snap["ls"],
                            saved_snap["ht_arr"], np.random.default_rng(_dseed("g2_bel_big", gseed, ply)),
                        )
                        half_post, n_rev, n_surv = _build_half_leave_posterior(
                            tl, te, s_obs.unseen_counts[0], opp_post_big,
                            np.random.default_rng(_dseed("g2_half", gseed, ply)),
                        )
                        tl_post = RackPosterior(
                            opp_leaves=tl[None, :].astype(np.uint8),
                            opp_exchanged=(te[None, :].astype(np.uint8) if te is not None else None),
                            weights=np.array([1.0], dtype=np.float64),
                            prior_weights=np.array([1.0], dtype=np.float64),
                            regrets=np.array([0.0], dtype=np.float64),
                            ess=1.0,
                        )
                        posts = {
                            "no_belief": None,
                            "base": opp_post,
                            "half_leave": half_post,
                            "true_leave": tl_post,
                        }
                        v_order = ["no_belief", "base", "half_leave", "true_leave"]
                        rng_pick.shuffle(v_order)
                        det_s = _dseed("g2_srch", gseed, ply)
                        choices: dict[str, int] = {}
                        for vn in v_order:
                            choices[vn] = int(srch.choose_move(snap_vec, s_obs, s_csr, opp_posterior=posts[vn], det_seed=det_s))

                        uniq_mvs = sorted(set(choices.values()))
                        rb_wp_map: dict[int, float] = {}
                        if len(uniq_mvs) > 1:
                            cand_arr = np.asarray(uniq_mvs, dtype=np.int32)
                            rng_a = np.random.default_rng(_dseed("g2_adj", gseed, ply))
                            seeds_a = rng_a.integers(1, (1 << 63) - 1, size=adj_r, dtype=np.uint64)
                            lv_a = np.repeat(tl[None, :], adj_r, axis=0)
                            ex_a = np.repeat(te[None, :], adj_r, axis=0) if te is not None else None
                            wp_a = ref_srch._eval_worlds_for_cands(
                                snap_vec, mover, bag, cand_arr, seeds_a,
                                leaf_mode_override="late_terminal", use_spread=False,
                                world_opp_leaves=lv_a, world_opp_exch=ex_a, parent_obs=s_obs, parent_csr=s_csr,
                            ).mean(axis=1)
                            for mi, wi in zip(uniq_mvs, wp_a.tolist()):
                                rb_wp_map[int(mi)] = float(wi)

                        records.append({
                            "seed": int(gseed), "ply": ply, "bag": bag, "stratum": target_stratum,
                            "k_keep": int(tl.sum()), "n_rev": n_rev, "n_surv": n_surv,
                            "n_qual_in_game": int(n_qual_target),
                            "choices": choices, "rb_wp": rb_wp_map,
                        })
                finally:
                    snap_vec.close(); snap_pv.close()

        srch.close(); ref_srch.close()
        as_pol.close(); ro_pol.close(); cv_pol.close(); belief_pol.close(); belief_pol_big.close()
        out_q.put({"ok": True, "records": records, "occ": occ_counts})
    except BaseException:
        import traceback
        out_q.put({"ok": False, "error": traceback.format_exc()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-spec", default="artifacts/tmp/r11_specs/r11_fast_final.json")
    ap.add_argument("--games-per-stratum", type=int, default=128)
    ap.add_argument("--seed-offset", type=int, default=45000)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--adj-r", type=int, default=192)
    ap.add_argument("--out", default="runs/r12-gates/gate2_late_info_ladder.json")
    args = ap.parse_args()

    base_spec = json.load(open(args.base_spec))
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]
    items = (
        [(int(VAL_SEED + args.seed_offset + i), "bag3_7") for i in range(args.games_per_stratum)]
        + [(int(VAL_SEED + args.seed_offset + args.games_per_stratum + i), "bag8_14") for i in range(args.games_per_stratum)]
    )
    shards = [items[i :: args.workers] for i in range(args.workers)]
    ctx_mp = mp.get_context("spawn")
    out_q = ctx_mp.Queue()
    t0 = time.perf_counter()
    print(f"[R12-Gate2] Late Info Ladder ({len(items)} fresh VAL games: {args.games_per_stratum} bag3_7 + {args.games_per_stratum} bag8_14, {args.workers} workers on GPUs {gpu_ids})...", flush=True)
    procs = [
        ctx_mp.Process(target=_worker, args=(gpu_ids[w % len(gpu_ids)], shards[w], base_spec, args.adj_r, out_q))
        for w in range(args.workers)
    ]
    for p in procs: p.start()
    records = []
    occ = {"bag3_7": 0, "bag8_14": 0, "games": 0}
    for _ in range(args.workers):
        res = out_q.get()
        if not res["ok"]:
            for p in procs:
                if p.is_alive(): p.terminate()
            raise RuntimeError(res["error"])
        records.extend(res["records"])
        for k in occ: occ[k] += res["occ"][k]
    for p in procs: p.join()
    elapsed = time.perf_counter() - t0

    # Natural qualifying decisions per player-game (= total qualifying turns / (2 * games))
    dec_per_pg = {
        "bag3_7": occ["bag3_7"] / max(1.0, 2.0 * occ["games"]),
        "bag8_14": occ["bag8_14"] / max(1.0, 2.0 * occ["games"]),
    }

    summary: dict[str, Any] = {
        "elapsed_sec": round(elapsed, 1),
        "n_roots": len(records),
        "decisions_per_player_game": {k: round(v, 3) for k, v in dec_per_pg.items()},
        "strata": {},
    }
    print(f"\n=== Rung 12 Gate 2: Late Information Ladder ({len(records)} fresh VAL roots in {elapsed:.1f}s) ===", flush=True)
    print(f"  Measured qualifying (k_keep>=1) decisions/player-game: bag3..7={dec_per_pg['bag3_7']:.3f}, bag8..14={dec_per_pg['bag8_14']:.3f}", flush=True)

    half_game_pp_total = 0.0
    true_game_pp_total = 0.0
    v2_game_pp_total = 0.0
    for st in ("bag3_7", "bag8_14"):
        sub = [r for r in records if r["stratum"] == st]
        # Natural-weighted mean (weight each reservoir-sampled root by n_qual_in_game so it's exact Horvitz-Thompson!)
        w_ht = np.array([float(r["n_qual_in_game"]) for r in sub], dtype=np.float64)
        w_ht_norm = w_ht / max(float(w_ht.sum()), 1e-12)
        summary["strata"][st] = {"n": len(sub), "arms_vs_base": {}}
        print(f"\n  [{st.upper()}: n={len(sub)} roots, {dec_per_pg[st]:.3f} dec/player-game]", flush=True)
        for vn in ("no_belief", "half_leave", "true_leave"):
            flips = np.array([int(r["choices"][vn] != r["choices"]["base"]) for r in sub])
            dt = np.array([
                (r["rb_wp"][r["choices"][vn]] - r["rb_wp"][r["choices"]["base"]]) if r["choices"][vn] != r["choices"]["base"] else 0.0
                for r in sub
            ], dtype=np.float64)
            # Unweighted & HT-weighted
            m_bps = float(np.sum(w_ht_norm * dt) * 1e4)
            # Bootstrap game-level 95% CI
            rng_b = np.random.default_rng(12345)
            boots = []
            for _ in range(2000):
                bi = rng_b.integers(0, len(sub), size=len(sub))
                wb = w_ht[bi]; wb = wb / max(float(wb.sum()), 1e-12)
                boots.append(float(np.sum(wb * dt[bi]) * 1e4))
            se_bps = float(np.std(boots, ddof=1))
            ci_bps = 1.96 * se_bps
            z = m_bps / se_bps if se_bps > 0 else 0.0
            game_pp = (m_bps / 100.0) * dec_per_pg[st]
            game_ci = (ci_bps / 100.0) * dec_per_pg[st]
            if vn == "half_leave": half_game_pp_total += game_pp
            if vn == "true_leave": true_game_pp_total += game_pp
            if vn == "no_belief": v2_game_pp_total -= game_pp
            summary["strata"][st]["arms_vs_base"][vn] = {
                "flip_pct": round(100.0 * float(flips.mean()), 2), "n_flips": int(flips.sum()),
                "ht_dWP_bps": round(m_bps, 2), "ci95_bps": round(ci_bps, 2), "z": round(z, 2),
                "est_game_pp": round(game_pp, 3), "est_game_ci_pp": round(game_ci, 3),
            }
            print(
                f"    {vn:11s} vs base: flip={100*flips.mean():5.1f}% ({int(flips.sum()):3d})  "
                f"dWP={m_bps:+6.1f} ± {ci_bps:5.1f} bps (z={z:+5.2f})  -> game={game_pp:+.3f} ± {game_ci:.3f} pp",
                flush=True,
            )

    summary["total_est_game_pp"] = {
        "belief_v2_vs_no_belief_pp": round(v2_game_pp_total, 3),
        "half_leave_vs_base_pp": round(half_game_pp_total, 3),
        "true_leave_vs_base_pp": round(true_game_pp_total, 3),
        "gate_pass_ge_0_8pp": bool(half_game_pp_total >= 0.8),
    }
    print(f"\n  TOTAL LATE (bag 3..14) GAME-LEVEL ESTIMATES:", flush=True)
    print(f"    Belief v2 vs no_belief : {v2_game_pp_total:+.3f} pp", flush=True)
    print(f"    half_leave vs base     : {half_game_pp_total:+.3f} pp  (PRE-REGISTERED GATE >= +0.80 pp: {'PASS -> FUND C-LATE!' if half_game_pp_total >= 0.8 else 'FAIL -> CLOSE C-LATE'})", flush=True)
    print(f"    true_leave vs base     : {true_game_pp_total:+.3f} pp", flush=True)

    out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "records": records}, out_p.open("w"), indent=2)
    print(f"[R12-Gate2] Saved to {out_p}", flush=True)


if __name__ == "__main__":
    main()
