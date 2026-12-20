#!/usr/bin/env python3
"""Phase 2 Stage 2B: Policy-Ladder CRN + Closed-Loop VAL Arena Verification of Surviving Alien Rules.

Tests ONLY the two uncrushed TRAIN-fit survivors from Stage 2A on top of frozen Cyborg-16:
  1. `a02_priv_bingo_lane` (w = +0.945, VAL H24 WP-regret +0.66 pp over Cyborg-16!)
  2. `a01b_exch_lock_le6`  (bag_pre in [8..15] & bag_after <= 6, w = +0.316, VAL +0.26 pp;
                            also tests larger flip threshold at w = +1.0 for clean CRN probe)
  3. Also tests `a02_priv_bingo_lane` REPLACING Phase 1's anti-verified `r09_private_setup`!

Runs strictly on VAL / VAL_SEED = 100_000 (NEVER touches TEST_SEED = 42).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from zeroberry._lib import BOARD_SQUARES, Policy
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED, summarize_paired_scores
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from interp.phase2.stage2_alien_rules import (
    ALIEN_RULES,
    AlienContext,
    build_alien_context,
    policy_ladder_verify_rule,
)
from interp.rules import RULES as BASE_RULES
from interp.slices_and_baseline import _pos_offsets

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")


def alien_exch_lock_le6(a: AlienContext) -> np.ndarray:
    """In pre-pre-endgame (bag 8..15), crossing bag_after <= 6 locks opponent out of exchanging."""
    c = a.base
    return ((c.bag_pre >= 8.0) & (c.bag_pre <= 15.0) & (c.bag_after <= 6.0) & (c.move_type == 0)).astype(np.float32)


SURVIVOR_RULES = {
    "a02_priv_bingo_lane": ALIEN_RULES["a02_priv_bingo_lane"],
    "a01b_exch_lock_le6": alien_exch_lock_le6,
}


def _eval_h2h_fast(
    ctx: GameContext,
    p0_base: tuple[list[str], list[float]],
    p0_alien: tuple[list[str], list[float]],
    p1_base: tuple[list[str], list[float]] | None,
    num_pairs: int = 2000,
    batch_size: int = 128,
    top_k: int = 32,
) -> dict[str, object]:
    """Paired VAL_SEED=100k closed-loop arena: P0 vs P1 (Cyborg-16 or Vanilla HastyBot)."""
    t0 = time.perf_counter()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    seeds = ctx.xoshiro_seeds(VAL_SEED, num_pairs)
    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    eff_batch = min(batch_size, num_pairs)

    def _choose(pool, obs, csr, envs, b_cfg, a_cfg):
        rnames, rw = b_cfg
        anames, aw = a_cfg
        need_alien = len(anames) > 0
        actions = np.full((eff_batch,), -1, dtype=np.int32)
        offsets = csr.move_offsets
        eq_all = csr.static_equity
        c_flat, c_loc, c_par, counts, pe = [], [], [], [], []
        for env_i in envs:
            lo, hi = int(offsets[env_i]), int(offsets[env_i + 1])
            n = hi - lo
            if n <= 1:
                actions[env_i] = 0
                continue
            eq_s = eq_all[lo:hi]
            tloc = np.arange(n, dtype=np.int32) if n <= top_k else np.argpartition(eq_s, n - top_k)[n - top_k :].astype(np.int32)
            fin = tloc[np.isfinite(eq_s[tloc])]
            if fin.size > 0:
                tloc = fin
            pe.append(int(env_i))
            c_flat.append(lo + tloc)
            c_loc.append(tloc)
            c_par.append(np.full(tloc.size, env_i, dtype=np.int32))
            counts.append(int(tloc.size))
        if pe:
            flat = np.concatenate(c_flat)
            loc = np.concatenate(c_loc)
            par = np.concatenate(c_par)
            asv = pool.compute(
                obs.board_tiles.reshape(eff_batch, BOARD_SQUARES),
                obs.board_is_blank.reshape(eff_batch, BOARD_SQUARES),
                par, csr.move_type[flat], csr.row[flat], csr.col[flat], csr.dir[flat],
                csr.tiles_length[flat], csr.tiles[flat], csr.tile_is_blank[flat], copy_output=True,
            )
            un_after = obs.unseen_counts[par].copy()
            exm = csr.move_type[flat] == 1
            if np.any(exm):
                ret = obs.my_rack[par[exm]].astype(np.int16) - csr.leave_counts[flat[exm]].astype(np.int16)
                un_after[exm] = np.clip(un_after[exm].astype(np.int16) + ret, 0, 255).astype(np.uint8)
            if need_alien:
                actx = build_alien_context(
                    asv.board_tiles, asv.cross_sets, asv.cross_scores, asv.anchors, asv.newly_placed,
                    csr.leave_counts[flat], un_after,
                    (obs.my_score[par] - obs.opp_score[par]).astype(np.float32),
                    obs.bag_size[par].astype(np.float32),
                    csr.move_type[flat], csr.score[flat].astype(np.float32),
                    csr.tiles_played[flat].astype(np.float32), csr.is_bingo[flat],
                    klv2_leave=csr.klv_leave_value[flat], bonus_types=bonus_types,
                )
                bctx = actx.base
            else:
                from interp.rules import build_rule_context
                actx = None
                bctx = build_rule_context(
                    asv.board_tiles, asv.cross_sets, asv.cross_scores, asv.anchors, asv.newly_placed,
                    csr.leave_counts[flat], un_after,
                    (obs.my_score[par] - obs.opp_score[par]).astype(np.float32),
                    obs.bag_size[par].astype(np.float32),
                    csr.move_type[flat], csr.score[flat].astype(np.float32),
                    csr.tiles_played[flat].astype(np.float32), csr.is_bingo[flat],
                    klv2_leave=csr.klv_leave_value[flat], bonus_types=bonus_types,
                )
            patch = np.zeros((flat.size,), dtype=np.float32)
            for rn, w in zip(rnames, rw):
                if w != 0.0:
                    patch += float(w) * BASE_RULES[rn](bctx)
            if need_alien:
                assert actx is not None
                for an, w in zip(anames, aw):
                    if w != 0.0:
                        patch += float(w) * SURVIVOR_RULES[an](actx)
            tot = eq_all[flat] + patch
            pos = 0
            for ci, env_i in enumerate(pe):
                cnt = counts[ci]
                actions[env_i] = int(loc[pos + int(np.argmax(tot[pos : pos + cnt]))])
                pos += cnt
        return actions

    with (
        VecGameEnv(ctx, batch_size=eff_batch, num_threads=16, include_diagnostics=True) as vec,
        AfterstatePool(ctx, num_threads=16, initial_capacity=eff_batch * top_k) as pool,
    ):
        for start_p in (0, 1):
            for offset in range(0, num_pairs, eff_batch):
                chunk = min(eff_batch, num_pairs - offset)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1
                cs = np.zeros((eff_batch,), dtype=np.uint64)
                cs[:chunk] = seeds[offset : offset + chunk]
                vec.reset_paired(cs, np.full((eff_batch,), start_p, dtype=np.int32), env_mask=active)
                if p1_base is None:
                    if start_p == 1:
                        vec.play_policy(Policy.HASTY, env_mask=active)
                    obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=True, sort_moves=False)
                    while True:
                        live = (active == 1) & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        acts = _choose(pool, obs, csr, np.flatnonzero(live), p0_base, p0_alien)
                        obs, csr = vec.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.HASTY, env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=False)
                else:
                    obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=True, sort_moves=False)
                    while True:
                        live = (active == 1) & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        live_e = np.flatnonzero(live)
                        e_p0 = live_e[obs.player_on_turn[live_e] == 0]
                        e_p1 = live_e[obs.player_on_turn[live_e] == 1]
                        acts = np.full((eff_batch,), -1, dtype=np.int32)
                        if e_p0.size > 0:
                            a0 = _choose(pool, obs, csr, e_p0, p0_base, p0_alien)
                            acts[e_p0] = a0[e_p0]
                        if e_p1.size > 0:
                            a1 = _choose(pool, obs, csr, e_p1, p1_base, ([], []))
                            acts[e_p1] = a1[e_p1]
                        obs, csr = vec.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=False)
                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    return summarize_paired_scores(p0_scores, p1_scores, elapsed_sec=time.perf_counter() - t0, total_turns=total_turns).to_dict(split="val", seed=VAL_SEED)


def main() -> int:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    ca = dict(np.load(PHASE2_TMP / "alien_mat_tr25k_va20k.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)
    c16_va = (va_rm["R_mid"] @ w16).astype(np.float64)

    # Also build Cyborg-16 WITHOUT r09_private_setup so we can test a02 REPLACING r09!
    w15_no_r09 = w16.copy()
    w15_no_r09[rnames.index("r09_private_setup")] = 0.0
    c15_va = (va_rm["R_mid"] @ w15_no_r09).astype(np.float64)

    # Build survivor matrix on VAL 20k: [a02_priv_bingo_lane, a01b_exch_lock_le6]
    pos_va = va_ds["mv_pos_idx"]
    bag_va = va_ds["pos_scalars"][pos_va, 2].astype(np.float32)
    mt_va = va_ds["mv_type"]
    tp_va = va_ds["mv_tplay"].astype(np.float32)
    ba_va = np.where(mt_va == 0, np.maximum(bag_va - tp_va, 0.0), bag_va)
    f_lock = ((bag_va >= 8.0) & (bag_va <= 15.0) & (ba_va <= 6.0) & (mt_va == 0)).astype(np.float32)
    A_surv_va = np.column_stack([ca["A_va"][:, 1], f_lock])  # col 0 = a02, col 1 = a01b_exch_lock_le6

    with GameContext() as ctx:
        plq = torch.load("artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", map_location="cpu", weights_only=False)
        qnet = ZeroBerryQNet(ModelConfig.from_dict(plq["model_config"]), encode_bonus_types(ctx.letter_mult, ctx.word_mult), ctx.tile_counts, ctx.tile_scores).to(device).eval()
        qnet.load_state_dict(plq["model_state_dict"])
        qpol = NeuralQPolicy(qnet, device=device)

        print("=== RULE-LEVEL POLICY-LADDER CRN VERIFICATION (100 VAL triggers x 64 worlds, H/H vs Q/Q) ===", flush=True)
        verif = {}
        for label, base_sc, col_i, wt, rname, mdr in [
            ("a02_priv_bingo_lane (over C16, w=+0.945)", c16_va, 0, 0.945, "a02_priv_bingo_lane", 1.0),
            ("a02_priv_bingo_lane (REPLACING r09 over C15, w=+1.20)", c15_va, 0, 1.20, "a02_priv_bingo_lane", 1.0),
            ("a01b_exch_lock_le6 (over C16, w=+0.316)", c16_va, 1, 0.316, "a01b_exch_lock_le6", 0.25),
            ("a01b_exch_lock_le6 (over C16, w=+1.20 probe)", c16_va, 1, 1.20, "a01b_exch_lock_le6", 1.0),
        ]:
            rv = policy_ladder_verify_rule(ctx, qpol, va_ds, base_sc, A_surv_va, col_i, wt, rname, max_pos=100, worlds=64, min_dr=mdr)
            verif[label] = rv
            if "arms" in rv:
                hh = rv["arms"]["H/H"]
                qq = rv["arms"]["Q/Q"]
                print(
                    f"  {label:56s} (flips={rv['total_flips_val20k']:4d}) | ZB={rv['zb_mean_dwp_pp']:+5.2f}pp\n"
                    f"      H/H: dWP={hh['dwp_pp']:+5.2f}%+-{hh['ci95_wp_pp']:.2f}% ({hh['z_wp']:+4.2f}z) | dSp={hh['dsp_pts']:+5.2f}+-{hh['ci95_sp_pts']:.2f} ({hh['z_sp']:+4.2f}z)\n"
                    f"      Q/Q: dWP={qq['dwp_pp']:+5.2f}%+-{qq['ci95_wp_pp']:.2f}% ({qq['z_wp']:+4.2f}z) | dSp={qq['dsp_pts']:+5.2f}+-{qq['ci95_sp_pts']:.2f} ({qq['z_sp']:+4.2f}z)",
                    flush=True,
                )

        print("\n=== CLOSED-LOOP VAL_SEED=100,000 ARENA (2,000 pairs = 4,000 games) ===", flush=True)
        b16 = (frozen16["rule_names"], frozen16["rule_weights"])
        b15_no_r09 = (
            [n for n in frozen16["rule_names"] if n != "r09_private_setup"],
            [w for n, w in zip(frozen16["rule_names"], frozen16["rule_weights"]) if n != "r09_private_setup"],
        )
        arenas = {}
        for tag, p0b, p0a, p1b in [
            ("C16+a02+a01b vs C16", b16, (["a02_priv_bingo_lane", "a01b_exch_lock_le6"], [0.945, 0.316]), b16),
            ("C16+a02+a01b vs HastyBot", b16, (["a02_priv_bingo_lane", "a01b_exch_lock_le6"], [0.945, 0.316]), None),
            ("C15(no_r09)+a02+a01b vs HastyBot", b15_no_r09, (["a02_priv_bingo_lane", "a01b_exch_lock_le6"], [1.20, 0.316]), None),
        ]:
            ar = _eval_h2h_fast(ctx, p0b, p0a, p1b, num_pairs=2000, batch_size=128)
            arenas[tag] = ar
            print(
                f"  [{tag:34s}] WR={ar['win_rate']*100:.2f}% +- {ar['ci95']*100:.2f}% | "
                f"spread={ar['mean_spread']:+.2f} +- {ar['spread_ci95']:.2f} ({ar['elapsed_sec']:.1f}s)",
                flush=True,
            )

    out = {"policy_ladder_verif": verif, "arenas_val2000p": arenas, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    out_p = OUT_DIR / "stage2b_verify_survivors.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
