#!/usr/bin/env python3
"""Phase 2 Stage 0B: Fable's Placement Prize-Sizing Arena Test (VAL_SEED = 100_000 ONLY!).

Measures how many percentage points of ZeroBerry v1.0's +8.27 pp edge live strictly in
SAME-TILE PLACEMENT GEOMETRY (Slice A) vs. TILE/LEAVE CHOICE x BOARD:
  - Arm 1 (`zb_same_leave_all`): HastyBot chooses the tile multiset (leave_counts of Hasty #1);
    ZeroBerry AS-a+TTA picks the best placement among ALL legal moves sharing that exact leave.
  - Arm 2 (`zb_same_leave_pm2`): Same, further restricted to |score(a) - score(h0)| <= 2 (exact
    Slice A definition in live closed-loop play!).
  - Arm 3 (`cyborg16_same_leave_all`): Deployed Cyborg-16 restricted to the exact same
    `same_leave_all` candidate set, showing what share of the placement prize Cyborg-16 captures.

Strictly uses VAL_SEED = 100_000 (never touches TEST_SEED = 42).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from zeroberry import GameContext, VecGameEnv
from zeroberry._lib import BOARD_SQUARES, Policy
from zeroberry.env import AfterstatePool
from zeroberry.eval import VAL_SEED, summarize_paired_scores
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import encode_bonus_types, get_transpose_sq_perm
from interp.rules import eval_rule_set

WEIGHTS_PATH = Path("artifacts/weights/v1.0/nwl23/zeroberry-as-7.2m-a.pt")
FROZEN_16 = Path("runs/interp-pilot/frozen_final_rules.json")
OUT_DIR = Path("runs/interp-phase2")


def _run_prize_arm(
    ctx: GameContext,
    arm: str,
    num_pairs: int,
    batch_size: int,
    model: ZeroBerryASNet | None,
    device: torch.device,
    rule_names: list[str],
    rule_weights: list[float],
) -> dict[str, object]:
    t0 = time.perf_counter()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    perm = get_transpose_sq_perm().numpy()
    seeds = ctx.xoshiro_seeds(VAL_SEED, num_pairs)

    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    model_turns = 0
    turns_with_choice = 0
    turns_flipped = 0

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    eff_batch = min(batch_size, num_pairs)
    with (
        VecGameEnv(ctx, batch_size=eff_batch, num_threads=12, include_diagnostics=True) as vec,
        AfterstatePool(ctx, num_threads=12, initial_capacity=max(4096, eff_batch * 24)) as pool,
    ):
        for start_p in (0, 1):
            for offset in range(0, num_pairs, eff_batch):
                chunk = min(eff_batch, num_pairs - offset)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1

                chunk_seeds = np.zeros((eff_batch,), dtype=np.uint64)
                chunk_starts = np.full((eff_batch,), start_p, dtype=np.int32)
                chunk_seeds[:chunk] = seeds[offset : offset + chunk]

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

                    cand_flat = []
                    cand_env = []
                    env_ranges = []  # (env_i, h0_local, start_in_flat, count, local_indices)

                    for e in live_envs:
                        lo, hi = int(offsets[e]), int(offsets[e + 1])
                        if hi <= lo:
                            continue
                        eq = eq_all[lo:hi]
                        mt = csr.move_type[lo:hi]
                        valid = (mt != 2) & np.isfinite(eq)
                        h0_loc = int(np.argmax(np.where(valid, eq, -1e9))) if np.any(valid) else 0
                        actions[e] = h0_loc
                        model_turns += 1

                        if int(mt[h0_loc]) != 0:
                            continue
                        h0_lv = csr.leave_counts[lo + h0_loc]
                        h0_sc = int(csr.score[lo + h0_loc])
                        same_lv = (mt == 0) & np.all(csr.leave_counts[lo:hi] == h0_lv[None, :], axis=1)
                        if arm == "zb_same_leave_pm2":
                            same_lv &= np.abs(csr.score[lo:hi].astype(np.int32) - h0_sc) <= 2
                        locs = np.nonzero(same_lv)[0]
                        if locs.size < 2:
                            continue
                        if locs.size > 24:
                            order = np.argsort(-csr.score[lo + locs])[:24]
                            locs = locs[order]
                            if h0_loc not in locs:
                                locs[-1] = h0_loc

                        turns_with_choice += 1
                        start = sum(len(x) for x in cand_flat)
                        cand_flat.append((lo + locs).astype(np.int32))
                        cand_env.append(np.full(locs.size, e, dtype=np.int32))
                        env_ranges.append((int(e), h0_loc, start, int(locs.size), locs))

                    if cand_flat:
                        flat = np.concatenate(cand_flat)
                        par = np.concatenate(cand_env)
                        asv = pool.compute(
                            obs.board_tiles.reshape(eff_batch, BOARD_SQUARES),
                            obs.board_is_blank.reshape(eff_batch, BOARD_SQUARES),
                            par,
                            csr.move_type[flat],
                            csr.row[flat],
                            csr.col[flat],
                            csr.dir[flat],
                            csr.tiles_length[flat],
                            csr.tiles[flat],
                            csr.tile_is_blank[flat],
                            copy_output=True,
                        )
                        un_after = obs.unseen_counts[par].copy()

                        if arm.startswith("zb_"):
                            assert model is not None
                            pre_sc = obs.scalars[par, :6].astype(np.int32, copy=False)
                            bt_o = asv.board_tiles
                            bb_o = asv.board_is_blank
                            cs_o = asv.cross_sets.astype(np.int32, copy=False)
                            csc_o = asv.cross_scores
                            anc_o = asv.anchors
                            np_o = asv.newly_placed

                            with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                w1, sp1, _ = model(
                                    _t(bt_o), _t(bb_o), _t(cs_o), _t(csc_o), _t(anc_o), _t(np_o),
                                    _t(csr.leave_counts[flat]), _t(un_after), _t(pre_sc),
                                    _t(csr.move_type[flat]), _t(csr.score[flat]), _t(csr.tiles_played[flat]), _t(csr.is_bingo[flat]),
                                )
                                w2, sp2, _ = model(
                                    _t(np.ascontiguousarray(bt_o[:, perm])),
                                    _t(np.ascontiguousarray(bb_o[:, perm])),
                                    _t(np.ascontiguousarray(cs_o[:, perm, ::-1])),
                                    _t(np.ascontiguousarray(csc_o[:, perm, ::-1])),
                                    _t(np.ascontiguousarray(anc_o[:, perm, ::-1])),
                                    _t(np.ascontiguousarray(np_o[:, perm])),
                                    _t(csr.leave_counts[flat]), _t(un_after), _t(pre_sc),
                                    _t(csr.move_type[flat]), _t(csr.score[flat]), _t(csr.tiles_played[flat]), _t(csr.is_bingo[flat]),
                                )
                            p1 = torch.softmax(w1.float(), dim=-1)
                            p2 = torch.softmax(w2.float(), dim=-1)
                            wp = 0.5 * ((p1[:, 2] + 0.5 * p1[:, 1]) + (p2[:, 2] + 0.5 * p2[:, 1]))
                            sp = 0.5 * (sp1.float() + sp2.float()) * 100.0
                            scores_c = (wp + 1e-4 * sp).cpu().numpy()
                        else:
                            patch = eval_rule_set(
                                rule_names=rule_names,
                                rule_weights=rule_weights,
                                board_tiles=asv.board_tiles,
                                cross_sets=asv.cross_sets,
                                cross_scores=asv.cross_scores,
                                anchors=asv.anchors,
                                newly_placed=asv.newly_placed,
                                leave_counts=csr.leave_counts[flat],
                                unseen_counts=un_after,
                                lead_pre=(obs.my_score[par] - obs.opp_score[par]).astype(np.float32),
                                bag_pre=obs.bag_size[par].astype(np.float32),
                                move_type=csr.move_type[flat],
                                move_score=csr.score[flat].astype(np.float32),
                                tiles_played=csr.tiles_played[flat].astype(np.float32),
                                is_bingo=csr.is_bingo[flat],
                                klv2_leave=csr.klv_leave_value[flat],
                                bonus_types=bonus_types,
                            )
                            scores_c = eq_all[flat] + patch

                        for e, h0_loc, start, cnt, locs in env_ranges:
                            best_k = int(np.argmax(scores_c[start : start + cnt]))
                            pick_loc = int(locs[best_k])
                            actions[e] = pick_loc
                            if pick_loc != h0_loc:
                                turns_flipped += 1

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

    summary = summarize_paired_scores(p0_scores, p1_scores, elapsed_sec=time.perf_counter() - t0, total_turns=total_turns)
    res = summary.to_dict(split="val", seed=VAL_SEED)
    res["arm"] = arm
    res["model_turns"] = model_turns
    res["turns_with_same_leave_choice"] = turns_with_choice
    res["turns_flipped"] = turns_flipped
    res["frac_turns_with_choice"] = round(turns_with_choice / max(model_turns, 1), 4)
    res["frac_turns_flipped"] = round(turns_flipped / max(model_turns, 1), 4)
    print(
        f"  [{arm:26s}] WR={res['win_rate']*100:.2f}% +- {res['ci95']*100:.2f}% | "
        f"spread={res['mean_spread']:+.2f} +- {res['spread_ci95']:.2f} | "
        f"choice={res['frac_turns_with_choice']*100:.1f}% flip={res['frac_turns_flipped']*100:.1f}% ({res['elapsed_sec']:.1f}s)",
        flush=True,
    )
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 2 Stage 0B: Same-Tile Placement Prize Sizing on VAL_SEED=100k.")
    p.add_argument("--pairs", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen16 = json.loads(FROZEN_16.read_text(encoding="utf-8"))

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

        print(f"=== Stage 0B: Placement Prize Sizing (VAL_SEED={VAL_SEED}, {args.pairs} pairs = {2*args.pairs} games) ===", flush=True)
        out = {}
        for arm in ["zb_same_leave_all", "zb_same_leave_pm2", "cyborg16_same_leave_all"]:
            out[arm] = _run_prize_arm(
                ctx, arm, args.pairs, args.batch_size,
                model=(model if arm.startswith("zb_") else None),
                device=device,
                rule_names=frozen16["rule_names"],
                rule_weights=frozen16["rule_weights"],
            )

    out_p = OUT_DIR / "stage0b_prize_sizing.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
