#!/usr/bin/env python3
"""Phase 2 Stage 3D: Cyborg-19 & Cyborg-20 (Excess Duplicate-Draw Risk + Blank Saturation).

Distills Stage 3B's zero-board pool-conditioned leave discovery (+2.47 pp WPR from 250-tree GBDT)
into TWO <=6-line coordinate-free rules (suggested & offline-verified by Astra 6.3):
  - Rule 19 (`r19_excess_duplicate_risk`, 5 lines):
      -7.0 * tiles_drawn * sum_{l=A..Z} leave[l] * (p_unseen[l] - p_normal[l])
    KLV2 already prices duplicate-draw risk at normal 100-tile bag frequencies; centering by
    p_normal isolates the exact pool-conditioned excess duplicate risk!
  - Rule 20 (`r20_blank_saturation`, 4 lines):
      -18.6 * (leave[?] > 0) * tiles_drawn * p_unseen[?]
    Discounts turnover into a blank-rich pool when you already hold a blank.

Runs strictly on TRAIN (fits) + VAL / VAL_SEED = 100_000 (eval). NEVER touches TEST_SEED = 42!
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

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
from interp.phase2.stage2_verify_survivors import alien_exch_lock_le6
from interp.phase2.stage3b_klv_and_volatility import _build_zero_board_leave_feats, _wp_regret_scores
from interp.rules import RULES as BASE_RULES
from interp.slices_and_baseline import _pos_offsets, demean_by_pos

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")

# Official 100-tile NWL23/English letter distribution [?, A..Z] / 100.0 (rule of the game)
TILE_DIST_NORM = np.array(
    [2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1],
    dtype=np.float32,
) / 100.0


def rule_excess_duplicate_risk(a: AlienContext) -> np.ndarray:
    """Don't keep letters over-represented in the unseen pool relative to normal tile frequencies."""
    c = a.base
    p = c.unseen[:, 1:] / np.maximum(c.unseen_total[:, None], 1.0)
    excess = (c.leave[:, 1:] * (p - TILE_DIST_NORM[1:])).sum(axis=1)
    return ((c.bag_pre >= 1.0) * c.tiles_drawn * excess).astype(np.float32)


def rule_blank_saturation(a: AlienContext) -> np.ndarray:
    """Discount drawing into a blank-rich unseen pool when you already hold a blank."""
    c = a.base
    p_blank = c.unseen[:, 0] / np.maximum(c.unseen_total, 1.0)
    return ((c.bag_pre >= 1.0) * (c.leave[:, 0] > 0.5) * c.tiles_drawn * p_blank).astype(np.float32)


PHASE2_RULES = {
    "a02_priv_bingo_lane": ALIEN_RULES["a02_priv_bingo_lane"],
    "a01b_exch_lock_le6": alien_exch_lock_le6,
    "r19_excess_duplicate_risk": rule_excess_duplicate_risk,
    "r20_blank_saturation": rule_blank_saturation,
}


def _compute_r19_r20_fast(ds: dict[str, np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized offline computation of r19 and r20 (identical to live AlienContext rules)."""
    p_idx = ds["mv_pos_idx"][:n]
    mt = ds["mv_type"][:n]
    tp = ds["mv_tplay"][:n].astype(np.float32)
    bag = ds["pos_scalars"][p_idx, 2].astype(np.float32)
    lv = ds["mv_leave"][:n].astype(np.float32)
    un = ds["pos_unseen"][p_idx].astype(np.float32).copy()
    exm = mt == 1
    if np.any(exm):
        ret = ds["pos_my_rack"][p_idx[exm]].astype(np.float32) - lv[exm]
        un[exm] = np.clip(un[exm] + ret, 0.0, 255.0)
    un_tot = np.maximum(un.sum(axis=1), 1.0)
    td = np.where(mt == 0, np.minimum(bag, tp), np.where(mt == 1, tp, 0.0)).astype(np.float32)

    p = un[:, 1:] / un_tot[:, None]
    r19 = ((bag >= 1.0) * td * (lv[:, 1:] * (p - TILE_DIST_NORM[1:])).sum(axis=1)).astype(np.float32)
    r20 = ((bag >= 1.0) * (lv[:, 0] > 0.5) * td * (un[:, 0] / un_tot)).astype(np.float32)
    return r19, r20


def _eval_h2h_phase2(
    ctx: GameContext,
    p0_base: tuple[list[str], list[float]],
    p0_ext: tuple[list[str], list[float]],
    p1_cfg: tuple[tuple[list[str], list[float]], tuple[list[str], list[float]]] | None,
    num_pairs: int = 2000,
    batch_size: int = 128,
    top_k: int = 32,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    """Paired VAL_SEED=100k closed-loop arena: P0 vs P1 (another Cyborg or Vanilla HastyBot)."""
    t0 = time.perf_counter()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    seeds = ctx.xoshiro_seeds(VAL_SEED, num_pairs)
    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    eff_batch = min(batch_size, num_pairs)

    def _choose(pool, obs, csr, envs, b_cfg, e_cfg):
        rnames, rw = b_cfg
        enames, ew = e_cfg
        need_ext = len(enames) > 0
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
            patch = np.zeros((flat.size,), dtype=np.float32)
            for rn, w in zip(rnames, rw):
                if w != 0.0:
                    patch += float(w) * BASE_RULES[rn](bctx)
            if need_ext:
                for en, w in zip(enames, ew):
                    if w != 0.0:
                        patch += float(w) * PHASE2_RULES[en](actx)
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
                if p1_cfg is None:
                    if start_p == 1:
                        vec.play_policy(Policy.HASTY, env_mask=active)
                    obs, csr = vec.observe_and_gen_csr(env_mask=active, sort_by_equity=True, sort_moves=False)
                    while True:
                        live = (active == 1) & (obs.game_over == 0)
                        if not np.any(live):
                            break
                        acts = _choose(pool, obs, csr, np.flatnonzero(live), p0_base, p0_ext)
                        obs, csr = vec.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.HASTY, env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=False)
                else:
                    p1_base, p1_ext = p1_cfg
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
                            a0 = _choose(pool, obs, csr, e_p0, p0_base, p0_ext)
                            acts[e_p0] = a0[e_p0]
                        if e_p1.size > 0:
                            a1 = _choose(pool, obs, csr, e_p1, p1_base, p1_ext)
                            acts[e_p1] = a1[e_p1]
                        obs, csr = vec.step_obs_gen_csr(move_indices=acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8), sort_by_equity=True, sort_moves=False)
                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    summary = summarize_paired_scores(p0_scores, p1_scores, elapsed_sec=time.perf_counter() - t0, total_turns=total_turns).to_dict(split="val", seed=VAL_SEED)
    return summary, p0_scores, p1_scores


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) AST line-count check for all 4 Phase 2 rules (must be <= 15 lines each!)
    line_counts = {}
    for rn, fn in PHASE2_RULES.items():
        n_lines = len(inspect.getsource(fn).splitlines())
        line_counts[rn] = n_lines
        assert n_lines <= 15, f"Rule {rn} has {n_lines} > 15 lines!"
    print("Phase 2 rule line counts (all <=15):", line_counts, flush=True)

    # 2) Clean TRAIN fit of w19 and (w19, w20) over C18 + VAL H24 WP-regret + GBDT residual check
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    ca = dict(np.load(PHASE2_TMP / "alien_mat_tr25k_va20k.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)

    n_tr, n_va = len(ca["A_tr"]), len(ca["A_va"])
    c16_tr = (tr_rm["R_mid"][:n_tr] @ w16).astype(np.float64)
    c16_va = (va_rm["R_mid"][:n_va] @ w16).astype(np.float64)

    def _lock_feat(ds, n):
        p = ds["mv_pos_idx"][:n]
        bag = ds["pos_scalars"][p, 2].astype(np.float32)
        mt = ds["mv_type"][:n]
        tp = ds["mv_tplay"][:n].astype(np.float32)
        ba = np.where(mt == 0, np.maximum(bag - tp, 0.0), bag)
        return ((bag >= 8.0) & (bag <= 15.0) & (ba <= 6.0) & (mt == 0)).astype(np.float64)

    c18_tr = c16_tr + 0.945 * ca["A_tr"][:, 1] + 0.316 * _lock_feat(tr_ds, n_tr)
    c18_va = c16_va + 0.945 * ca["A_va"][:, 1] + 0.316 * _lock_feat(va_ds, n_va)

    r19_tr, r20_tr = _compute_r19_r20_fast(tr_ds, n_tr)
    r19_va, r20_va = _compute_r19_r20_fast(va_ds, n_va)

    tr_val = (tr_ds["mv_type"][:n_tr] != 2) & np.isfinite(tr_ds["mv_eq"][:n_tr]) & (tr_ds["mv_in_hasty"][:n_tr] > 0)
    va_val = (va_ds["mv_type"][:n_va] != 2) & np.isfinite(va_ds["mv_eq"][:n_va]) & (va_ds["mv_in_hasty"][:n_va] > 0)
    n_tr_p = int(tr_ds["pos_scalars"].shape[0])
    n_va_p = int(va_ds["pos_scalars"].shape[0])
    va_offs = _pos_offsets(va_ds["mv_pos_idx"][:n_va], n_va_p)

    # Demean strictly within TRAIN positions and fit w19 and (w19, w20) on (as_sp - (eq + c18))
    y_res_tr = demean_by_pos((tr_ds["mv_as_sp"][:n_tr] - (tr_ds["mv_eq"][:n_tr] + c18_tr))[tr_val], tr_ds["mv_pos_idx"][:n_tr][tr_val], n_tr_p)
    x19_tr = demean_by_pos(r19_tr[tr_val].astype(np.float64), tr_ds["mv_pos_idx"][:n_tr][tr_val], n_tr_p)
    x20_tr = demean_by_pos(r20_tr[tr_val].astype(np.float64), tr_ds["mv_pos_idx"][:n_tr][tr_val], n_tr_p)

    w19_only = float(np.dot(x19_tr, y_res_tr) / max(np.dot(x19_tr, x19_tr), 1e-12))
    X1920 = np.column_stack([x19_tr, x20_tr])
    w19_j, w20_j = [float(x) for x in np.linalg.lstsq(X1920, y_res_tr, rcond=None)[0]]

    eq_va = va_ds["mv_eq"][:n_va]
    wp_va = va_ds["mv_as_wp"][:n_va]
    wpr_c16 = _wp_regret_scores(eq_va + c16_va, eq_va, wp_va, va_val, va_offs)
    wpr_c18 = _wp_regret_scores(eq_va + c18_va, eq_va, wp_va, va_val, va_offs)
    wpr_c19 = _wp_regret_scores(eq_va + c18_va + w19_only * r19_va, eq_va, wp_va, va_val, va_offs)
    wpr_c20 = _wp_regret_scores(eq_va + c18_va + w19_j * r19_va + w20_j * r20_va, eq_va, wp_va, va_val, va_offs)

    print(
        f"\n=== OFFLINE TRAIN-FIT -> VAL 20K H24 WP-REGRET ===\n"
        f"  C16: {wpr_c16*100:.2f}% | C18: {wpr_c18*100:.2f}% | "
        f"C19 (w19={w19_only:+.3f}): {wpr_c19*100:.2f}% (+{(wpr_c19-wpr_c18)*100:.2f}pp) | "
        f"C20 (w19={w19_j:+.3f}, w20={w20_j:+.3f}): {wpr_c20*100:.2f}% (+{(wpr_c20-wpr_c18)*100:.2f}pp)",
        flush=True,
    )

    # Astra's GBDT-on-C19-residual compression check!
    tr_full_mask = np.zeros(len(tr_ds["mv_eq"]), dtype=bool); tr_full_mask[:n_tr] = tr_val
    va_full_mask = np.zeros(len(va_ds["mv_eq"]), dtype=bool); va_full_mask[:n_va] = va_val
    zb_tr = _build_zero_board_leave_feats(tr_ds, tr_full_mask)["leave_bag_pool"]
    zb_va = _build_zero_board_leave_feats(va_ds, va_full_mask)["leave_bag_pool"]
    y_c19_tr_dm = demean_by_pos((tr_ds["mv_as_sp"][:n_tr] - (tr_ds["mv_eq"][:n_tr] + c18_tr + w19_only * r19_tr))[tr_val], tr_ds["mv_pos_idx"][:n_tr][tr_val], n_tr_p)
    gb = HistGradientBoostingRegressor(max_depth=6, max_iter=250, learning_rate=0.06, min_samples_leaf=80, random_state=42)
    gb.fit(zb_tr, y_c19_tr_dm)
    p_rem = np.zeros(n_va, dtype=np.float64)
    p_rem[va_val] = gb.predict(zb_va)
    wpr_c19_plus_gbdt = _wp_regret_scores(eq_va + c18_va + w19_only * r19_va + 0.7 * p_rem, eq_va, wp_va, va_val, va_offs)
    print(f"  Compression check: C19 + 250-tree GBDT(leave_bag_pool) on C19 residual -> {wpr_c19_plus_gbdt*100:.2f}% (delta = +{(wpr_c19_plus_gbdt - wpr_c19)*100:.2f}pp)", flush=True)

    # 3) Policy-Ladder CRN Verification on r19_excess_duplicate_risk (100 VAL triggers x 64 worlds, H/H & Q/Q)
    with GameContext() as ctx:
        plq = torch.load("artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt", map_location="cpu", weights_only=False)
        qnet = ZeroBerryQNet(ModelConfig.from_dict(plq["model_config"]), encode_bonus_types(ctx.letter_mult, ctx.word_mult), ctx.tile_counts, ctx.tile_scores).to(device).eval()
        qnet.load_state_dict(plq["model_state_dict"])
        qpol = NeuralQPolicy(qnet, device=device)

        print("\n=== POLICY-LADDER CRN VERIFICATION FOR r19_excess_duplicate_risk (100 VAL triggers x 64 worlds) ===", flush=True)
        rv_r19 = policy_ladder_verify_rule(ctx, qpol, va_ds, c18_va, r19_va[:, None], 0, w19_only, "r19_excess_duplicate_risk", max_pos=100, worlds=64, min_dr=1.0)
        if "arms" in rv_r19:
            hh, qq = rv_r19["arms"]["H/H"], rv_r19["arms"]["Q/Q"]
            print(
                f"  r19_excess_duplicate_risk (flips={rv_r19['total_flips_val20k']}) | ZB={rv_r19['zb_mean_dwp_pp']:+.2f}pp\n"
                f"    H/H: dWP={hh['dwp_pp']:+.2f}%+-{hh['ci95_wp_pp']:.2f}% ({hh['z_wp']:+.2f}z) | dSp={hh['dsp_pts']:+.2f}+-{hh['ci95_sp_pts']:.2f} ({hh['z_sp']:+.2f}z)\n"
                f"    Q/Q: dWP={qq['dwp_pp']:+.2f}%+-{qq['ci95_wp_pp']:.2f}% ({qq['z_wp']:+.2f}z) | dSp={qq['dsp_pts']:+.2f}+-{qq['ci95_sp_pts']:.2f} ({qq['z_sp']:+.2f}z)",
                flush=True,
            )

        # 4) Closed-Loop VAL_SEED=100k Arena!
        print("\n=== CLOSED-LOOP VAL_SEED=100,000 ARENA (C19 & C20) ===", flush=True)
        b16 = (frozen16["rule_names"], frozen16["rule_weights"])
        e18 = (["a02_priv_bingo_lane", "a01b_exch_lock_le6"], [0.945, 0.316])
        e19 = (["a02_priv_bingo_lane", "a01b_exch_lock_le6", "r19_excess_duplicate_risk"], [0.945, 0.316, w19_only])
        e20 = (["a02_priv_bingo_lane", "a01b_exch_lock_le6", "r19_excess_duplicate_risk", "r20_blank_saturation"], [0.945, 0.316, w19_j, w20_j])

        arenas = {}
        pair_scores = {}
        for tag, p0e, p1c, npairs in [
            ("C19_vs_C18_2000p", e19, (b16, e18), 2000),
            ("C19_vs_Hasty_4000p", e19, None, 4000),
            ("C20_vs_Hasty_2000p", e20, None, 2000),
        ]:
            ar, p0s, p1s = _eval_h2h_phase2(ctx, b16, p0e, p1c, num_pairs=npairs, batch_size=128)
            arenas[tag] = ar
            pair_scores[f"{tag}_p0"] = p0s
            pair_scores[f"{tag}_p1"] = p1s
            print(
                f"  [{tag:22s}] WR={ar['win_rate']*100:.2f}% +- {ar['ci95']*100:.2f}% | "
                f"spread={ar['mean_spread']:+.2f} +- {ar['spread_ci95']:.2f} ({ar['elapsed_sec']:.1f}s)",
                flush=True,
            )

    out = {
        "line_counts": line_counts,
        "train_fits": {"w19_only": round(w19_only, 4), "w19_joint": round(w19_j, 4), "w20_joint": round(w20_j, 4)},
        "offline_val20k_wpr": {
            "C16": round(wpr_c16, 5),
            "C18": round(wpr_c18, 5),
            "C19": round(wpr_c19, 5),
            "C20": round(wpr_c20, 5),
            "C19_plus_gbdt_leave_bag_pool": round(wpr_c19_plus_gbdt, 5),
        },
        "policy_ladder_r19": rv_r19,
        "arenas_val_seed100k": arenas,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage3d_cyborg19_20.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(PHASE2_TMP / "stage3d_cyborg19_20_pairs.npz", **pair_scores)
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
