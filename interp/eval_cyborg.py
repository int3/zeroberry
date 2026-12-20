#!/usr/bin/env python3
"""Step 2+: Fast multi-process paired-seed arena verifier for Cyborg-HastyBot vs vanilla HastyBot.

Evaluates:
    argmax_{a in Hasty top-K} [static_equity(a) + patch_score(s, a)]
against classic HastyBot (`Policy.HASTY`) on strictly paired seeds (`VAL_SEED = 100_000`
for screening/selection; `TEST_SEED = 42` ONLY once at the end with `--allow-test-once`).

Supports two modes:
  1. Weight dict over `interp.primitives.extract_primitives` (for Step 2 baseline & Step 3 sweeps).
  2. Explicit standalone rule module (`interp.rules.score_cyborg_rules`) for final verification.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np

from zeroberry._lib import BOARD_SQUARES, MoveType, Policy
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv
from zeroberry.eval import (
    TEST_SEED,
    VAL_SEED,
    BehaviorStats,
    PairedEvalSummary,
    summarize_paired_scores,
)
from zeroberry.models.qnet import encode_bonus_types
from interp.primitives import extract_primitives


def _worker_eval_shard(args: tuple[Any, ...]) -> dict[str, Any]:
    """Run one disjoint shard of paired seeds in an isolated worker process."""
    (
        seeds_shard,
        mode,
        weights_dict,
        rule_names,
        rule_weights,
        top_k,
        min_bag_apply,
        batch_size,
        num_threads,
        lexicon,
    ) = args

    n_pairs = int(seeds_shard.shape[0])
    p0_scores = np.zeros((n_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((n_pairs, 2), dtype=np.int32)
    total_turns = 0
    turns = placements = exchanges = passes = bingos = 0
    sum_tiles_all = sum_tiles_placed = sum_score = 0

    if mode == "rules":
        from interp.rules import eval_rule_set

    eff_batch = min(batch_size, n_pairs)
    with (
        GameContext(lexicon=lexicon) as ctx,
        VecGameEnv(ctx, batch_size=eff_batch, num_threads=num_threads, include_diagnostics=True) as vec,
        AfterstatePool(ctx, num_threads=num_threads, initial_capacity=max(2048, eff_batch * top_k)) as pool,
    ):
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        w_items = list(weights_dict.items()) if weights_dict else []

        for start_p in (0, 1):
            for offset in range(0, n_pairs, eff_batch):
                chunk = min(eff_batch, n_pairs - offset)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1

                chunk_seeds = np.zeros((eff_batch,), dtype=np.uint64)
                chunk_starts = np.full((eff_batch,), start_p, dtype=np.int32)
                chunk_seeds[:chunk] = seeds_shard[offset : offset + chunk]

                vec.reset_paired(chunk_seeds, chunk_starts, env_mask=active)
                if start_p == 1:
                    vec.play_policy(Policy.HASTY, env_mask=active)

                obs, csr = vec.observe_and_gen_csr(
                    env_mask=active,
                    sort_by_equity=True,
                    sort_moves=False,
                )

                while True:
                    live = (active == 1) & (obs.game_over == 0)
                    if not np.any(live):
                        break
                    live_envs = np.flatnonzero(live)
                    actions = np.full((eff_batch,), -1, dtype=np.int32)
                    offsets = csr.move_offsets
                    eq_all = csr.static_equity
                    assert eq_all is not None and csr.klv_leave_value is not None

                    # Partition live envs: those below min_bag_apply (or empty weights) use vanilla Hasty argmax
                    has_patch = (mode == "rules" and len(rule_names) > 0) or (mode == "primitives" and len(w_items) > 0)
                    patch_envs: list[int] = []
                    for env_i in live_envs:
                        lo = int(offsets[env_i])
                        hi = int(offsets[env_i + 1])
                        if hi <= lo:
                            continue
                        if (not has_patch) or (int(obs.bag_size[env_i]) < min_bag_apply) or (hi - lo == 1):
                            actions[env_i] = int(np.argmax(eq_all[lo:hi]))
                        else:
                            patch_envs.append(int(env_i))

                    if patch_envs:
                        pe = np.asarray(patch_envs, dtype=np.int32)
                        P = int(pe.size)
                        cand_flat_list: list[np.ndarray] = []
                        cand_local_list: list[np.ndarray] = []
                        cand_parent_ci: list[np.ndarray] = []
                        cand_counts = np.zeros((P,), dtype=np.int32)

                        for ci, env_i in enumerate(pe):
                            lo = int(offsets[env_i])
                            hi = int(offsets[env_i + 1])
                            n = hi - lo
                            eq_seg = eq_all[lo:hi]
                            if n <= top_k:
                                top_loc = np.arange(n, dtype=np.int32)
                            else:
                                top_loc = np.argpartition(eq_seg, n - top_k)[n - top_k :].astype(np.int32)
                            # Drop -inf moves (PASS) unless all moves are -inf
                            fin_loc = top_loc[np.isfinite(eq_seg[top_loc])]
                            if fin_loc.size > 0:
                                top_loc = fin_loc
                            cand_counts[ci] = top_loc.size
                            cand_local_list.append(top_loc)
                            cand_flat_list.append(lo + top_loc)
                            cand_parent_ci.append(np.full((top_loc.size,), ci, dtype=np.int32))

                        flat_idx = np.concatenate(cand_flat_list)
                        local_idx = np.concatenate(cand_local_list)
                        parent_ci = np.concatenate(cand_parent_ci)

                        pre_bt = obs.board_tiles[pe].reshape(P, BOARD_SQUARES)
                        pre_bb = obs.board_is_blank[pe].reshape(P, BOARD_SQUARES)
                        mt_arr = csr.move_type[flat_idx]
                        lv_arr = csr.leave_counts[flat_idx]
                        ms_arr = csr.score[flat_idx].astype(np.float32)
                        tp_arr = csr.tiles_played[flat_idx].astype(np.float32)
                        bg_arr = csr.is_bingo[flat_idx]
                        klv_arr = csr.klv_leave_value[flat_idx]
                        base_eq = eq_all[flat_idx]

                        as_view = pool.compute(
                            pre_board_tiles=pre_bt,
                            pre_board_is_blank=pre_bb,
                            parent_idx=parent_ci,
                            move_type=mt_arr,
                            row=csr.row[flat_idx],
                            col=csr.col[flat_idx],
                            direction=csr.dir[flat_idx],
                            tiles_length=csr.tiles_length[flat_idx],
                            tiles=csr.tiles[flat_idx],
                            tile_is_blank=csr.tile_is_blank[flat_idx],
                            copy_output=False,
                        )

                        # Exact post-move unseen counts (returned exchange tiles re-enter bag)
                        pre_un = obs.unseen_counts[pe]
                        pre_rk = obs.my_rack[pe]
                        un_after = pre_un[parent_ci].copy()
                        exch_m = mt_arr == 1
                        if np.any(exch_m):
                            ret = pre_rk[parent_ci[exch_m]].astype(np.int16) - lv_arr[exch_m].astype(np.int16)
                            un_after[exch_m] = np.clip(un_after[exch_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

                        lead_pre = (obs.my_score[pe] - obs.opp_score[pe]).astype(np.float32)[parent_ci]
                        bag_pre = obs.bag_size[pe].astype(np.float32)[parent_ci]

                        if mode == "primitives":
                            feats = extract_primitives(
                                as_view.board_tiles,
                                as_view.cross_sets,
                                as_view.cross_scores,
                                as_view.anchors,
                                as_view.newly_placed,
                                lv_arr,
                                un_after,
                                lead_pre,
                                bag_pre,
                                mt_arr,
                                ms_arr,
                                tp_arr,
                                bg_arr,
                                klv2_leave=klv_arr,
                                bonus_types=bonus_types,
                            )
                            patch = np.zeros((flat_idx.size,), dtype=np.float32)
                            for fname, w in w_items:
                                if w != 0.0:
                                    patch += float(w) * feats[fname]
                        else:
                            patch = eval_rule_set(
                                rule_names=rule_names,
                                rule_weights=rule_weights,
                                board_tiles=as_view.board_tiles,
                                cross_sets=as_view.cross_sets,
                                cross_scores=as_view.cross_scores,
                                anchors=as_view.anchors,
                                newly_placed=as_view.newly_placed,
                                leave_counts=lv_arr,
                                unseen_counts=un_after,
                                lead_pre=lead_pre,
                                bag_pre=bag_pre,
                                move_type=mt_arr,
                                move_score=ms_arr,
                                tiles_played=tp_arr,
                                is_bingo=bg_arr,
                                klv2_leave=klv_arr,
                                bonus_types=bonus_types,
                            )

                        total_sc = base_eq + patch
                        pos = 0
                        for ci, env_i in enumerate(pe):
                            cnt = int(cand_counts[ci])
                            best_j = int(np.argmax(total_sc[pos : pos + cnt]))
                            actions[env_i] = int(local_idx[pos + best_j])
                            pos += cnt

                    # Accumulate seat-0 behavioral stats
                    flat_chosen = offsets[live_envs] + actions[live_envs]
                    mt_c = csr.move_type[flat_chosen]
                    tp_c = csr.tiles_played[flat_chosen]
                    is_p = mt_c == int(MoveType.TILE_PLACEMENT)
                    turns += int(flat_chosen.size)
                    placements += int(np.sum(is_p))
                    exchanges += int(np.sum(mt_c == int(MoveType.EXCHANGE)))
                    passes += int(np.sum(mt_c == int(MoveType.PASS)))
                    bingos += int(np.sum(csr.is_bingo[flat_chosen] != 0))
                    sum_tiles_all += int(np.sum(tp_c, dtype=np.int64))
                    sum_tiles_placed += int(np.sum(tp_c[is_p], dtype=np.int64))
                    sum_score += int(np.sum(csr.score[flat_chosen], dtype=np.int64))

                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=actions,
                        auto_reply_policy=Policy.HASTY,
                        env_mask=live.astype(np.uint8),
                        sort_by_equity=True,
                        sort_moves=False,
                    )

                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    return {
        "p0_scores": p0_scores,
        "p1_scores": p1_scores,
        "total_turns": total_turns,
        "turns": turns,
        "placements": placements,
        "exchanges": exchanges,
        "passes": passes,
        "bingos": bingos,
        "sum_tiles_all": sum_tiles_all,
        "sum_tiles_placed": sum_tiles_placed,
        "sum_score": sum_score,
    }


def evaluate_cyborg_vs_hasty(
    *,
    mode: str = "primitives",
    weights_dict: dict[str, float] | None = None,
    rule_names: list[str] | None = None,
    rule_weights: list[float] | None = None,
    num_pairs: int = 2000,
    master_seed: int = VAL_SEED,
    allow_test: bool = False,
    top_k: int = 24,
    min_bag_apply: int = 1,
    num_workers: int = 16,
    batch_size: int = 64,
    lexicon: str = "NWL23",
) -> PairedEvalSummary:
    """Evaluate Cyborg-HastyBot vs classic HastyBot across parallel worker processes."""
    if master_seed == TEST_SEED and not allow_test:
        raise RuntimeError(
            "Refusing to evaluate on TEST_SEED=42 without explicit allow_test=True!"
        )
    with GameContext(lexicon=lexicon) as ctx:
        seeds = ctx.xoshiro_seeds(master_seed, num_pairs)

    n_workers = max(1, min(int(num_workers), num_pairs))
    shards = np.array_split(seeds, n_workers)
    shards = [s for s in shards if s.size > 0]
    worker_threads = max(1, 20 // len(shards))

    tasks = [
        (
            shard,
            mode,
            weights_dict,
            rule_names or [],
            rule_weights or [],
            int(top_k),
            int(min_bag_apply),
            int(batch_size),
            int(worker_threads),
            lexicon,
        )
        for shard in shards
    ]

    t0 = time.perf_counter()
    if len(tasks) == 1:
        results = [_worker_eval_shard(tasks[0])]
    else:
        mp_ctx = mp.get_context("spawn")
        with mp_ctx.Pool(processes=len(tasks)) as pool:
            results = pool.map(_worker_eval_shard, tasks)
    elapsed = time.perf_counter() - t0

    p0_all = np.concatenate([r["p0_scores"] for r in results], axis=0)
    p1_all = np.concatenate([r["p1_scores"] for r in results], axis=0)
    total_turns = sum(int(r["total_turns"]) for r in results)

    t = sum(int(r["turns"]) for r in results)
    pl = sum(int(r["placements"]) for r in results)
    beh = BehaviorStats(
        turns=t,
        placements=pl,
        exchanges=sum(int(r["exchanges"]) for r in results),
        passes=sum(int(r["passes"]) for r in results),
        bingos=sum(int(r["bingos"]) for r in results),
        exchange_rate=(sum(int(r["exchanges"]) for r in results) / t) if t > 0 else 0.0,
        pass_rate=(sum(int(r["passes"]) for r in results) / t) if t > 0 else 0.0,
        bingo_rate=(sum(int(r["bingos"]) for r in results) / t) if t > 0 else 0.0,
        avg_tiles_played=(sum(int(r["sum_tiles_all"]) for r in results) / t) if t > 0 else 0.0,
        avg_tiles_placed=(sum(int(r["sum_tiles_placed"]) for r in results) / pl) if pl > 0 else 0.0,
        avg_move_score=(sum(int(r["sum_score"]) for r in results) / t) if t > 0 else 0.0,
    )
    return summarize_paired_scores(
        p0_all, p1_all, total_turns=total_turns, elapsed_sec=elapsed, behavior=beh
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate Cyborg-HastyBot vs classic HastyBot.")
    p.add_argument("--weights-json", type=Path, default=None, help="JSON file with weights dict or {mode, rule_names, rule_weights}.")
    p.add_argument("--pairs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=VAL_SEED)
    p.add_argument("--allow-test-once", action="store_true", help="Explicitly unlock TEST_SEED=42 for final Step 4 eval.")
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--min-bag-apply", type=int, default=1)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--label", default="Cyborg-HastyBot vs HastyBot")
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args(argv)

    mode = "primitives"
    weights_dict: dict[str, float] = {}
    rule_names: list[str] = []
    rule_weights: list[float] = []
    if args.weights_json is not None:
        cfg = json.loads(args.weights_json.read_text(encoding="utf-8"))
        if cfg.get("mode") == "rules":
            mode = "rules"
            rule_names = list(cfg["rule_names"])
            rule_weights = [float(x) for x in cfg["rule_weights"]]
        else:
            weights_dict = {k: float(v) for k, v in cfg.get("weights", cfg).items()}

    summary = evaluate_cyborg_vs_hasty(
        mode=mode,
        weights_dict=weights_dict,
        rule_names=rule_names,
        rule_weights=rule_weights,
        num_pairs=args.pairs,
        master_seed=args.seed,
        allow_test=args.allow_test_once,
        top_k=args.top_k,
        min_bag_apply=args.min_bag_apply,
        num_workers=args.workers,
        batch_size=args.batch_size,
    )
    print(summary.format_summary(args.label))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        out = summary.to_dict(split=("test" if args.seed == TEST_SEED else "val"), seed=args.seed)
        out["label"] = args.label
        out["top_k"] = args.top_k
        out["min_bag_apply"] = args.min_bag_apply
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
