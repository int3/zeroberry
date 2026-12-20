#!/usr/bin/env python3
"""Phase 2 Stage 1A: MAGPIE C-Engine Lexical-Reply & Own-Leave Follow-Up Oracle Ladder.

Measures how much of ZeroBerry's unexplained residual beyond `C_129 + L_zb` is absorbed by
actual MAGPIE legal move generation over R=32 shared CRN worlds per pair:
  - L1: 1-tile opponent best reply (score & equity)
  - L2: 2-tile opponent best reply (score & equity)
  - L3+: 3+-tile opponent parallel/through/extension reply (score & equity)
  - L_bingo: opponent bingo rate & conditional bingo score
  - L_all_opp: full opponent best-reply distribution (mean, std, q75, q90, P>=30, P>=50, exch, top1-top2)
  - L_own_ply2: OUR OWN replenished-rack legal moves AFTER opponent's Hasty reply
                (best score, best equity, own bingo rate, q75/q90, exch rate, 2-ply net spread/equity)
  - L_4ply: 4-ply CRN Hasty net spread & equity

Runs on TWO strictly TRAIN/VAL disjoint cohorts (NEVER touches TEST_SEED = 42):
  1. `diff_leave_h24`: TRAIN (4,000) + VAL (2,000) H24 pairs where ZeroBerry AS-a disagrees with
     Cyborg-16 on different-leave placements (where 68.8% of the remaining ~5.8 pp real-game prize lives!).
  2. `exact_score_slice_a`: TRAIN (3,000) + VAL (1,500, including the exact 1,024 Stage 0C VAL pairs!).

Also computes split-half reliability (worlds 0..R/2-1 vs R/2..R-1) to disattenuate Monte Carlo noise.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from zeroberry._lib import MoveType, Policy
from zeroberry.env import GameContext, VecGameEnv
from interp.rollout_verify import build_cgp_from_state, find_matching_move_idx
from interp.slices_and_baseline import _pos_offsets

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PILOT_RUN = Path("runs/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return 1.0 - float(np.sum((y - p) ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)


def _extract_ply_stats_from_csr(csr, n_envs: int) -> dict[str, np.ndarray]:
    """Vectorized extraction of per-env legal-move distribution statistics from a MAGPIE CSR batch.

    Returns dict of [n_envs] float32 arrays:
      - best_sc_1t, best_eq_1t (1-tile placements)
      - best_sc_2t, best_eq_2t (2-tile placements)
      - best_sc_3p, best_eq_3p (3+-tile placements)
      - best_sc_all, best_eq_all (best legal move overall)
      - hasty_sc (score of equity-optimal Hasty move), hasty_klv (leave value of Hasty move)
      - top12_eq_gap (best_eq - 2nd_best_eq)
      - has_bingo, best_bingo_sc, is_exch_best
      - n_legal_ge30, n_legal_ge50
    """
    offs = csr.move_offsets
    mt = csr.move_type
    tp = csr.tiles_played
    sc = csr.score.astype(np.float32)
    eq = csr.static_equity.astype(np.float32)
    klv = csr.klv_leave_value.astype(np.float32) if csr.klv_leave_value is not None else np.zeros_like(eq)
    bg = csr.is_bingo

    out_keys = [
        "best_sc_1t", "best_eq_1t",
        "best_sc_2t", "best_eq_2t",
        "best_sc_3p", "best_eq_3p",
        "best_sc_all", "best_eq_all",
        "hasty_sc", "hasty_klv", "top12_eq_gap",
        "has_bingo", "best_bingo_sc", "is_exch_best",
        "ge30", "ge50",
    ]
    res = {k: np.zeros(n_envs, dtype=np.float32) for k in out_keys}

    for e in range(n_envs):
        lo, hi = int(offs[e]), int(offs[e + 1])
        if hi <= lo:
            continue
        mt_e = mt[lo:hi]
        eq_e = eq[lo:hi]
        sc_e = sc[lo:hi]
        tp_e = tp[lo:hi]
        bg_e = bg[lo:hi]
        klv_e = klv[lo:hi]

        valid = (mt_e != int(MoveType.PASS)) & np.isfinite(eq_e)
        if not np.any(valid):
            continue
        v_eq = np.where(valid, eq_e, -1e9)
        i_best = int(np.argmax(v_eq))
        best_eq = float(v_eq[i_best])
        res["best_eq_all"][e] = best_eq
        res["hasty_sc"][e] = float(sc_e[i_best])
        res["hasty_klv"][e] = float(klv_e[i_best])
        res["is_exch_best"][e] = 1.0 if int(mt_e[i_best]) == int(MoveType.EXCHANGE) else 0.0

        # 2nd best equity gap
        if int(valid.sum()) >= 2:
            v_eq2 = v_eq.copy()
            v_eq2[i_best] = -1e9
            res["top12_eq_gap"][e] = max(0.0, best_eq - float(np.max(v_eq2)))

        is_pl = mt_e == int(MoveType.TILE_PLACEMENT)
        if np.any(is_pl):
            sc_pl = np.where(is_pl, sc_e, -1e9)
            best_sc = float(np.max(sc_pl))
            res["best_sc_all"][e] = best_sc
            res["ge30"][e] = 1.0 if best_sc >= 30.0 else 0.0
            res["ge50"][e] = 1.0 if best_sc >= 50.0 else 0.0

            m1 = is_pl & (tp_e == 1)
            if np.any(m1):
                res["best_sc_1t"][e] = float(np.max(sc_e[m1]))
                res["best_eq_1t"][e] = float(np.max(eq_e[m1]))
            m2 = is_pl & (tp_e == 2)
            if np.any(m2):
                res["best_sc_2t"][e] = float(np.max(sc_e[m2]))
                res["best_eq_2t"][e] = float(np.max(eq_e[m2]))
            m3 = is_pl & (tp_e >= 3)
            if np.any(m3):
                res["best_sc_3p"][e] = float(np.max(sc_e[m3]))
                res["best_eq_3p"][e] = float(np.max(eq_e[m3]))

            mb = is_pl & (bg_e > 0)
            if np.any(mb):
                res["has_bingo"][e] = 1.0
                res["best_bingo_sc"][e] = float(np.max(sc_e[mb]))

    return res


def _agg_worlds_for_pair(
    raw: dict[str, np.ndarray],
    R: int,
    prefix: str,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Aggregate [2*R] raw per-world arrays into (full_diff, half0_diff, half1_diff) for move A - move B."""
    half = R // 2

    def _agg_slice(a_s: dict[str, np.ndarray], b_s: dict[str, np.ndarray]) -> dict[str, float]:
        d = {}
        for k in raw:
            va, vb = a_s[k], b_s[k]
            d[f"{prefix}_{k}_mean"] = float(np.mean(va) - np.mean(vb))
        # Add tail/dispersion features on best_sc_all, best_eq_all, hasty_sc
        for k in ("best_sc_all", "best_eq_all", "hasty_sc"):
            va, vb = a_s[k], b_s[k]
            d[f"{prefix}_{k}_std"] = float(np.std(va) - np.std(vb))
            d[f"{prefix}_{k}_q75"] = float(np.percentile(va, 75) - np.percentile(vb, 75))
            d[f"{prefix}_{k}_q90"] = float(np.percentile(va, 90) - np.percentile(vb, 90))
        return d

    a_all = {k: v[:R] for k, v in raw.items()}
    b_all = {k: v[R:] for k, v in raw.items()}
    a_h0 = {k: v[:half] for k, v in raw.items()}
    b_h0 = {k: v[R : R + half] for k, v in raw.items()}
    a_h1 = {k: v[half:R] for k, v in raw.items()}
    b_h1 = {k: v[R + half :] for k, v in raw.items()}
    return _agg_slice(a_all, b_all), _agg_slice(a_h0, b_h0), _agg_slice(a_h1, b_h1)


def compute_lexical_oracle_batch(
    ctx: GameContext,
    ds: dict[str, np.ndarray],
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    *,
    worlds: int = 32,
    pos_batch: int = 16,
    seed_base: int = 5_000_000,
    num_threads: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Compute exact 1-ply opp, 2-ply own-after-opp, and 4-ply spread features over R shared CRN worlds.

    Returns `(X_full [P, F], X_h0 [P, F], X_h1 [P, F], feat_names, valid_mask [P])`.
    """
    n_p = len(pair_i)
    R = int(worlds)
    half = R // 2
    B = int(pos_batch)
    sim_batch = B * 2 * R

    src_vec = VecGameEnv(ctx, batch_size=B, num_threads=min(B, num_threads), include_diagnostics=False)
    sim_vec = VecGameEnv(ctx, batch_size=sim_batch, num_threads=num_threads, include_diagnostics=True)

    feat_names: list[str] | None = None
    X_full = None
    X_h0 = None
    X_h1 = None
    valid_mask = np.zeros(n_p, dtype=bool)

    t0 = time.perf_counter()
    try:
        for p0 in range(0, n_p, B):
            p1 = min(p0 + B, n_p)
            cur_b = p1 - p0

            # Load `cur_b` positions into src_vec
            active_src = np.zeros(B, dtype=np.uint8)
            active_src[:cur_b] = 1
            for bi in range(cur_b):
                k = p0 + bi
                ma = int(pair_i[k])
                pos = int(ds["mv_pos_idx"][ma])
                sc = ds["pos_scalars"][pos]
                cgp = build_cgp_from_state(
                    ds["pos_board_tiles"][pos],
                    ds["pos_board_is_blank"][pos],
                    ds["pos_my_rack"][pos],
                    ds["pos_unseen"][pos],
                    int(sc[0]),
                    int(sc[1]),
                    int(sc[3]),
                    int(sc[4]),
                )
                src_vec.load_cgp(cgp, slot=bi, turn_number=int(sc[5]))

            _, src_csr = src_vec.observe_and_gen_csr(env_mask=active_src, sort_by_equity=True, sort_moves=False)

            src_ids = np.zeros(sim_batch, dtype=np.int32)
            cand_ids = np.zeros(sim_batch, dtype=np.int32)
            ws_full = np.ones(sim_batch, dtype=np.uint64)
            active_sim = np.zeros(sim_batch, dtype=np.uint8)
            ok_local = np.zeros(cur_b, dtype=bool)
            d_imm_sc = np.zeros(cur_b, dtype=np.float32)

            for bi in range(cur_b):
                k = p0 + bi
                ma, mb = int(pair_i[k]), int(pair_j[k])
                la = find_matching_move_idx(
                    src_csr, bi, int(ds["mv_type"][ma]), int(ds["mv_row"][ma]), int(ds["mv_col"][ma]),
                    int(ds["mv_dir"][ma]), int(ds["mv_tlen"][ma]), ds["mv_tiles"][ma], ds["mv_tblank"][ma],
                )
                lb = find_matching_move_idx(
                    src_csr, bi, int(ds["mv_type"][mb]), int(ds["mv_row"][mb]), int(ds["mv_col"][mb]),
                    int(ds["mv_dir"][mb]), int(ds["mv_tlen"][mb]), ds["mv_tiles"][mb], ds["mv_tblank"][mb],
                )
                if la < 0 or lb < 0:
                    continue
                ok_local[bi] = True
                valid_mask[k] = True
                d_imm_sc[bi] = float(ds["mv_score"][ma] - ds["mv_score"][mb])
                w_seeds = ctx.xoshiro_seeds(seed_base + k * 97, R)
                s0 = bi * 2 * R
                src_ids[s0 : s0 + 2 * R] = bi
                cand_ids[s0 : s0 + R] = la
                cand_ids[s0 + R : s0 + 2 * R] = lb
                ws_full[s0 : s0 + R] = w_seeds
                ws_full[s0 + R : s0 + 2 * R] = w_seeds
                active_sim[s0 : s0 + 2 * R] = 1

            if not np.any(ok_local):
                continue

            # --- PLY 1: Fork CRN worlds & generate ALL legal opponent replies ---
            obs1, csr1 = sim_vec.fork_crn_csr(
                src_vec,
                src_ids,
                cand_ids,
                ws_full,
                sort_by_equity=True,
                sort_moves=False,
                preserve_opp_leave=False,
            )
            ply1_raw = _extract_ply_stats_from_csr(csr1, sim_batch)

            # --- PLY 2: Opponent plays Hasty reply -> generate ALL legal OWN follow-up moves! ---
            live1 = (active_sim == 1) & (obs1.game_over == 0)
            sim_vec.play_policy(Policy.HASTY, env_mask=live1.astype(np.uint8))
            obs2, csr2 = sim_vec.observe_and_gen_csr(env_mask=live1.astype(np.uint8), sort_by_equity=True, sort_moves=False)
            ply2_raw = _extract_ply_stats_from_csr(csr2, sim_batch)

            # --- PLY 3-4: Play 2 more Hasty plies (our ply-2 + opp ply-3) -> exact 4-ply spread! ---
            live2 = (active_sim == 1) & (obs2.game_over == 0)
            sim_vec.play_policy(Policy.HASTY, env_mask=live2.astype(np.uint8))
            obs3, _ = sim_vec.observe_and_gen_csr(env_mask=live2.astype(np.uint8), sort_by_equity=False, sort_moves=False)
            live3 = (active_sim == 1) & (obs3.game_over == 0)
            sim_vec.play_policy(Policy.HASTY, env_mask=live3.astype(np.uint8))
            s0_4p, s1_4p = sim_vec.get_scores()
            sp_4p = (s0_4p - s1_4p).astype(np.float32)

            # Aggregate each position bi
            for bi in range(cur_b):
                if not ok_local[bi]:
                    continue
                k = p0 + bi
                off = bi * 2 * R
                sl_opp = {fk: v[off : off + 2 * R] for fk, v in ply1_raw.items()}
                sl_own = {fk: v[off : off + 2 * R] for fk, v in ply2_raw.items()}
                sp4_a = sp_4p[off : off + R]
                sp4_b = sp_4p[off + R : off + 2 * R]

                o_full, o_h0, o_h1 = _agg_worlds_for_pair(sl_opp, R, "opp")
                w_full, w_h0, w_h1 = _agg_worlds_for_pair(sl_own, R, "own")

                def _combine(od, wd, s4a, s4b):
                    row = {**od, **wd}
                    # Subtract immediate score diff from 4-ply spread so it measures pure post-move spread!
                    row["net_4ply_post_sp_mean"] = float(np.mean(s4a - s4b)) - float(d_imm_sc[bi])
                    row["net_4ply_post_sp_std"] = float(np.std(s4a) - np.std(s4b))
                    row["net_4ply_post_sp_q25"] = float(np.percentile(s4a, 25) - np.percentile(s4b, 25))
                    row["net_4ply_post_sp_q75"] = float(np.percentile(s4a, 75) - np.percentile(s4b, 75))
                    return row

                r_full = _combine(o_full, w_full, sp4_a, sp4_b)
                r_h0 = _combine(o_h0, w_h0, sp4_a[:half], sp4_b[:half])
                r_h1 = _combine(o_h1, w_h1, sp4_a[half:], sp4_b[half:])

                if feat_names is None:
                    feat_names = list(r_full.keys())
                    X_full = np.zeros((n_p, len(feat_names)), dtype=np.float32)
                    X_h0 = np.zeros((n_p, len(feat_names)), dtype=np.float32)
                    X_h1 = np.zeros((n_p, len(feat_names)), dtype=np.float32)

                X_full[k] = [r_full[fn] for fn in feat_names]
                X_h0[k] = [r_h0[fn] for fn in feat_names]
                X_h1[k] = [r_h1[fn] for fn in feat_names]

            if (p1 % 512 == 0) or p1 == n_p:
                el = time.perf_counter() - t0
                print(f"  Lexical oracle progress: {p1:5d}/{n_p} pairs ({p1/max(el,1e-6):.1f} pairs/s, {el:.1f}s)", flush=True)
    finally:
        src_vec.close()
        sim_vec.close()

    assert feat_names is not None and X_full is not None and X_h0 is not None and X_h1 is not None
    return X_full, X_h0, X_h1, feat_names, valid_mask


def _select_diff_leave_h24_pairs(
    ds: dict[str, np.ndarray],
    R_mid: np.ndarray,
    w16: np.ndarray,
    max_pairs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select H24 pairs (iz=ZeroBerry #1, ic=Cyborg-16 #1) where iz != ic, both placements,
    different leaves (where ~70% of remaining real-game prize lives!), returning (pair_i, pair_j, pos_idx)."""
    n_pos = int(ds["pos_scalars"].shape[0])
    offs = _pos_offsets(ds["mv_pos_idx"], n_pos)
    eq = ds["mv_eq"]
    c16 = (R_mid @ w16).astype(np.float64)
    val = (ds["mv_type"] != 2) & np.isfinite(eq) & (ds["mv_in_hasty"] > 0)

    pi_list, pj_list, pos_list = [], [], []
    for p in range(n_pos):
        lo, hi = int(offs[p]), int(offs[p + 1])
        v = val[lo:hi]
        if not np.any(v):
            continue
        iz = int(np.argmax(np.where(v, ds["mv_as_wp"][lo:hi], -1e9)))
        ic = int(np.argmax(np.where(v, eq[lo:hi] + c16[lo:hi], -1e9)))
        if iz == ic:
            continue
        # Focus on different-leave placements (exclude same-leave & pass; keep exchanges too if desired -> exclude exchanges so both are placements with clean post-move boards, OR keep exchanges! fork_crn_csr handles exchanges seamlessly!)
        if int(ds["mv_type"][lo + iz]) == 0 and int(ds["mv_type"][lo + ic]) == 0:
            if np.array_equal(ds["mv_leave"][lo + iz], ds["mv_leave"][lo + ic]):
                continue  # skip Slice A same-leave; that's Cohort B!
        pi_list.append(lo + iz)
        pj_list.append(lo + ic)
        pos_list.append(p)

    pi = np.asarray(pi_list, dtype=np.int32)
    pj = np.asarray(pj_list, dtype=np.int32)
    po = np.asarray(pos_list, dtype=np.int32)
    if len(pi) > max_pairs:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(len(pi), size=max_pairs, replace=False))
        pi, pj, po = pi[sel], pj[sel], po[sel]
    return pi, pj, po


def _eval_lexical_ladder(
    cohort_name: str,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    dc16_va: np.ndarray,
    dX129_tr: np.ndarray,
    dX129_va: np.ndarray,
    q_opp_tr: np.ndarray,
    q_opp_va: np.ndarray,
    L_tr: np.ndarray,
    L_va: np.ndarray,
    L_va_h0: np.ndarray,
    L_va_h1: np.ndarray,
    fnames: list[str],
    v_tr: np.ndarray,
    v_va: np.ndarray,
) -> dict[str, object]:
    """Fit nested lexical ladder strictly on TRAIN, evaluate out-of-sample on VAL + MC reliability!"""
    y_tr, y_va = y_tr[v_tr], y_va[v_va]
    dc16_va = dc16_va[v_va]
    dX129_tr, dX129_va = dX129_tr[v_tr], dX129_va[v_va]
    q_opp_tr, q_opp_va = q_opp_tr[v_tr], q_opp_va[v_va]
    L_tr, L_va = L_tr[v_tr], L_va[v_va]
    L_va_h0, L_va_h1 = L_va_h0[v_va], L_va_h1[v_va]

    def _cols(substrs: list[str]) -> list[int]:
        return [i for i, fn in enumerate(fnames) if any(s in fn for s in substrs)]

    c_l1 = _cols(["opp_best_sc_1t", "opp_best_eq_1t"])
    c_l2 = c_l1 + _cols(["opp_best_sc_2t", "opp_best_eq_2t"])
    c_l3 = c_l2 + _cols(["opp_best_sc_3p", "opp_best_eq_3p", "opp_has_bingo", "opp_best_bingo_sc"])
    c_opp_all = _cols(["opp_"])
    c_own_all = _cols(["own_"])
    c_4ply = _cols(["net_4ply_"])

    # Fit base M1 (129 primitives)
    m1 = Ridge(alpha=200.0).fit(dX129_tr, y_tr)
    p_m1_va = m1.predict(dX129_va)
    sse_m0 = float(np.sum((y_va - dc16_va) ** 2))
    sse_m1 = float(np.sum((y_va - p_m1_va) ** 2))

    # Also evaluate how well MAGPIE legal opp-reply predicts ZeroBerry's own opp_reply head q_opp!
    m_opp_129 = Ridge(alpha=200.0).fit(dX129_tr, q_opp_tr)
    m_opp_lex = Ridge(alpha=200.0).fit(np.hstack([dX129_tr, L_tr[:, c_opp_all]]), q_opp_tr)
    r2_q_129 = _r2(q_opp_va, m_opp_129.predict(dX129_va))
    r2_q_lex = _r2(q_opp_va, m_opp_lex.predict(np.hstack([dX129_va, L_va[:, c_opp_all]])))
    # Split-half MC reliability of the opp_lex prediction on VAL!
    pq_h0 = m_opp_lex.predict(np.hstack([dX129_va, L_va_h0[:, c_opp_all]]))
    pq_h1 = m_opp_lex.predict(np.hstack([dX129_va, L_va_h1[:, c_opp_all]]))
    r_half_q = float(np.corrcoef(pq_h0, pq_h1)[0, 1])
    rel_full_q = 2.0 * r_half_q / max(1.0 + r_half_q, 1e-6)

    steps = [
        ("S0_cyborg16", None, None),
        ("S1_129_primitives", dX129_tr, dX129_va),
        ("S2_plus_L1_opp1t", np.hstack([dX129_tr, L_tr[:, c_l1]]), np.hstack([dX129_va, L_va[:, c_l1]])),
        ("S3_plus_L2_opp2t", np.hstack([dX129_tr, L_tr[:, c_l2]]), np.hstack([dX129_va, L_va[:, c_l2]])),
        ("S4_plus_L3_opp3p_bingo", np.hstack([dX129_tr, L_tr[:, c_l3]]), np.hstack([dX129_va, L_va[:, c_l3]])),
        ("S5_plus_L_all_opp", np.hstack([dX129_tr, L_tr[:, c_opp_all]]), np.hstack([dX129_va, L_va[:, c_opp_all]])),
        ("S6_plus_L_own_ply2", np.hstack([dX129_tr, L_tr[:, c_opp_all + c_own_all]]), np.hstack([dX129_va, L_va[:, c_opp_all + c_own_all]])),
        ("S7_plus_L_4ply", np.hstack([dX129_tr, L_tr[:, c_opp_all + c_own_all + c_4ply]]), np.hstack([dX129_va, L_va[:, c_opp_all + c_own_all + c_4ply]])),
        ("S8_neural_opp_head_ref", np.hstack([dX129_tr, q_opp_tr[:, None]]), np.hstack([dX129_va, q_opp_va[:, None]])),
        ("S9_all_lex_plus_neural_opp", np.hstack([dX129_tr, L_tr, q_opp_tr[:, None]]), np.hstack([dX129_va, L_va, q_opp_va[:, None]])),
    ]

    print(f"\n=== STAGE 1A LEXICAL ORACLE LADDER: {cohort_name} (TRAIN={len(y_tr):,}, VAL={len(y_va):,}) ===", flush=True)
    print(f"  [Predicting ZB opp_reply head q_opp]: 129_prims R2={r2_q_129:.4f} -> +MAGPIE_opp_lex R2={r2_q_lex:.4f} (MC split-half rel={rel_full_q:.4f})", flush=True)
    ladder_res = {}
    for name, Ztr, Zva in steps:
        if Ztr is None:
            pred = dc16_va
        else:
            reg = Ridge(alpha=200.0).fit(Ztr, y_tr)
            pred = reg.predict(Zva)
        r2 = _r2(y_va, pred)
        sse = float(np.sum((y_va - pred) ** 2))
        rmse = float(np.sqrt(np.mean((y_va - pred) ** 2)))
        pr2_m0 = 1.0 - sse / max(sse_m0, 1e-12)
        pr2_m1 = 1.0 - sse / max(sse_m1, 1e-12)
        # Split-half reliability of S7 full lexical prediction
        rel_info = {}
        if name == "S7_plus_L_4ply":
            reg = Ridge(alpha=200.0).fit(Ztr, y_tr)
            p0 = reg.predict(np.hstack([dX129_va, L_va_h0[:, c_opp_all + c_own_all + c_4ply]]))
            p1 = reg.predict(np.hstack([dX129_va, L_va_h1[:, c_opp_all + c_own_all + c_4ply]]))
            rh = float(np.corrcoef(p0 - p_m1_va, p1 - p_m1_va)[0, 1])
            rel_full = 2.0 * rh / max(1.0 + rh, 1e-6)
            rel_info = {"mc_split_half_rel_of_lex_gain": round(rel_full, 4), "disattenuated_partR2_over_M1": round(pr2_m1 / max(rel_full, 1e-3), 4)}
        ladder_res[name] = {
            "r2": round(r2, 4),
            "rmse_pts": round(rmse, 3),
            "partial_r2_over_M0": round(pr2_m0, 4),
            "partial_r2_over_M1": round(pr2_m1, 4),
            **rel_info,
        }
        extra = f" | disatt_partR2={rel_info['disattenuated_partR2_over_M1']:+.4f} (MC_rel={rel_info['mc_split_half_rel_of_lex_gain']:.3f})" if rel_info else ""
        print(f"  {name:28s}: R2={r2:.4f} | RMSE={rmse:.3f} | partR2(>M0)={pr2_m0:+.4f} | partR2(>M1)={pr2_m1:+.4f}{extra}", flush=True)

    # Also test GBDT depth 5 on S7 (129 + full MAGPIE lexical oracle)
    gb = HistGradientBoostingRegressor(max_depth=5, max_iter=200, learning_rate=0.05, min_samples_leaf=40, random_state=42)
    gb.fit(np.hstack([dX129_tr, L_tr]), y_tr)
    p_gb = gb.predict(np.hstack([dX129_va, L_va]))
    r2_gb = _r2(y_va, p_gb)
    sse_gb = float(np.sum((y_va - p_gb) ** 2))
    ladder_res["S7b_gbdt_129_plus_all_lex"] = {
        "r2": round(r2_gb, 4),
        "rmse_pts": round(float(np.sqrt(np.mean((y_va - p_gb) ** 2))), 3),
        "partial_r2_over_M0": round(1.0 - sse_gb / max(sse_m0, 1e-12), 4),
        "partial_r2_over_M1": round(1.0 - sse_gb / max(sse_m1, 1e-12), 4),
    }
    print(f"  {'S7b_gbdt_129_plus_all_lex':28s}: R2={r2_gb:.4f} | RMSE={ladder_res['S7b_gbdt_129_plus_all_lex']['rmse_pts']:.3f} | partR2(>M1)={ladder_res['S7b_gbdt_129_plus_all_lex']['partial_r2_over_M1']:+.4f}", flush=True)

    return {
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "q_opp_r2_129": round(r2_q_129, 4),
        "q_opp_r2_plus_magpie_lex": round(r2_q_lex, 4),
        "q_opp_lex_mc_rel": round(rel_full_q, 4),
        "ladder": ladder_res,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Phase 2 Stage 1A: MAGPIE Lexical-Reply & Own-Leave Oracle Ladder.")
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--diff-train", type=int, default=3000)
    p.add_argument("--diff-val", type=int, default=1500)
    p.add_argument("--sa-train", type=int, default=2500)
    p.add_argument("--sa-val", type=int, default=1024)
    p.add_argument("--pos-batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=20)
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PHASE2_TMP.mkdir(parents=True, exist_ok=True)

    print("Loading datasets, primitives, and Cyborg-16...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_sa = dict(np.load(PILOT_TMP / "train_slice_a.npz"))
    va_sa = dict(np.load(PILOT_TMP / "val_slice_a.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    tr_rm = dict(np.load(PILOT_TMP / "rule_mat_train.npz"))
    va_rm = dict(np.load(PILOT_TMP / "rule_mat_val.npz"))
    frozen16 = json.loads((PILOT_RUN / "frozen_final_rules.json").read_text(encoding="utf-8"))

    rnames = [str(x) for x in va_rm["rule_names"]]
    w16 = np.zeros(len(rnames), dtype=np.float64)
    for rn, w in zip(frozen16["rule_names"], frozen16["rule_weights"]):
        w16[rnames.index(rn)] = float(w)

    c16_tr = (tr_rm["R_mid"] @ w16).astype(np.float64)
    c16_va = (va_rm["R_mid"] @ w16).astype(np.float64)

    # Cohort 1: Different-leave H24 disagreements (ZeroBerry #1 vs Cyborg-16 #1)
    dl_tr_i, dl_tr_j, _ = _select_diff_leave_h24_pairs(tr_ds, tr_rm["R_mid"], w16, args.diff_train, seed=3001)
    dl_va_i, dl_va_j, _ = _select_diff_leave_h24_pairs(va_ds, va_rm["R_mid"], w16, args.diff_val, seed=3002)

    # Cohort 2: Exact-score Slice A (using exact same seed=2002 stratified selection on VAL as Stage 0C!)
    from interp.phase2.stage0c_paired_patching import _select_stratified_eq0_pairs
    y_tr_sa_all = (tr_sa["delta_sp"] - tr_sa["delta_score"]).astype(np.float64)
    y_va_sa_all = (va_sa["delta_sp"] - va_sa["delta_score"]).astype(np.float64)
    r16_tr_sa_all = y_tr_sa_all - (c16_tr[tr_sa["pair_i"]] - c16_tr[tr_sa["pair_j"]])
    r16_va_sa_all = y_va_sa_all - (c16_va[va_sa["pair_i"]] - c16_va[va_sa["pair_j"]])

    sel_sa_tr = _select_stratified_eq0_pairs(tr_sa, r16_tr_sa_all, args.sa_train, seed=1001)
    sel_sa_va = _select_stratified_eq0_pairs(va_sa, r16_va_sa_all, args.sa_val, seed=2002)
    sa_tr_i, sa_tr_j = tr_sa["pair_i"][sel_sa_tr], tr_sa["pair_j"][sel_sa_tr]
    sa_va_i, sa_va_j = va_sa["pair_i"][sel_sa_va], va_sa["pair_j"][sel_sa_va]

    with GameContext() as ctx:
        print(f"\n[1/4] Diff-leave H24 TRAIN ({len(dl_tr_i)} pairs x {args.worlds} worlds)...", flush=True)
        dl_L_tr, dl_h0_tr, dl_h1_tr, fnames, dl_v_tr = compute_lexical_oracle_batch(
            ctx, tr_ds, dl_tr_i, dl_tr_j, worlds=args.worlds, pos_batch=args.pos_batch, seed_base=5_100_000, num_threads=args.threads
        )
        print(f"\n[2/4] Diff-leave H24 VAL ({len(dl_va_i)} pairs x {args.worlds} worlds)...", flush=True)
        dl_L_va, dl_h0_va, dl_h1_va, _, dl_v_va = compute_lexical_oracle_batch(
            ctx, va_ds, dl_va_i, dl_va_j, worlds=args.worlds, pos_batch=args.pos_batch, seed_base=5_200_000, num_threads=args.threads
        )
        print(f"\n[3/4] Exact-score Slice A TRAIN ({len(sa_tr_i)} pairs x {args.worlds} worlds)...", flush=True)
        sa_L_tr, sa_h0_tr, sa_h1_tr, _, sa_v_tr = compute_lexical_oracle_batch(
            ctx, tr_ds, sa_tr_i, sa_tr_j, worlds=args.worlds, pos_batch=args.pos_batch, seed_base=5_300_000, num_threads=args.threads
        )
        print(f"\n[4/4] Exact-score Slice A VAL ({len(sa_va_i)} pairs x {args.worlds} worlds)...", flush=True)
        sa_L_va, sa_h0_va, sa_h1_va, _, sa_v_va = compute_lexical_oracle_batch(
            ctx, va_ds, sa_va_i, sa_va_j, worlds=args.worlds, pos_batch=args.pos_batch, seed_base=5_400_000, num_threads=args.threads
        )

    # Cache all computed lexical oracle arrays for Stage 1B sparse discovery!
    np.savez_compressed(
        PHASE2_TMP / "stage1a_lexical_oracle_cache.npz",
        feat_names=np.asarray(fnames),
        dl_tr_i=dl_tr_i, dl_tr_j=dl_tr_j, dl_L_tr=dl_L_tr, dl_v_tr=dl_v_tr,
        dl_va_i=dl_va_i, dl_va_j=dl_va_j, dl_L_va=dl_L_va, dl_h0_va=dl_h0_va, dl_h1_va=dl_h1_va, dl_v_va=dl_v_va,
        sa_tr_i=sa_tr_i, sa_tr_j=sa_tr_j, sa_L_tr=sa_L_tr, sa_v_tr=sa_v_tr,
        sa_va_i=sa_va_i, sa_va_j=sa_va_j, sa_L_va=sa_L_va, sa_h0_va=sa_h0_va, sa_h1_va=sa_h1_va, sa_v_va=sa_v_va,
    )

    # Evaluate Cohort 1: Diff-leave H24 (target = Δas_spread - Δstatic_equity!)
    y_dl_tr = (tr_ds["mv_as_sp"][dl_tr_i] - tr_ds["mv_as_sp"][dl_tr_j]).astype(np.float64) - (tr_ds["mv_eq"][dl_tr_i] - tr_ds["mv_eq"][dl_tr_j]).astype(np.float64)
    y_dl_va = (va_ds["mv_as_sp"][dl_va_i] - va_ds["mv_as_sp"][dl_va_j]).astype(np.float64) - (va_ds["mv_eq"][dl_va_i] - va_ds["mv_eq"][dl_va_j]).astype(np.float64)
    res_dl = _eval_lexical_ladder(
        "diff_leave_h24 (ZB vs Cyborg-16)",
        y_dl_tr, y_dl_va,
        c16_va[dl_va_i] - c16_va[dl_va_j],
        (tr_fv["X"][dl_tr_i] - tr_fv["X"][dl_tr_j]).astype(np.float32),
        (va_fv["X"][dl_va_i] - va_fv["X"][dl_va_j]).astype(np.float32),
        -(tr_ds["mv_as_opp"][dl_tr_i] - tr_ds["mv_as_opp"][dl_tr_j]).astype(np.float64),
        -(va_ds["mv_as_opp"][dl_va_i] - va_ds["mv_as_opp"][dl_va_j]).astype(np.float64),
        dl_L_tr, dl_L_va, dl_h0_va, dl_h1_va, fnames, dl_v_tr, dl_v_va,
    )

    # Evaluate Cohort 2: Exact-score Slice A (target = Δas_spread - Δscore = Δas_spread)
    res_sa = _eval_lexical_ladder(
        "exact_score_slice_a",
        y_tr_sa_all[sel_sa_tr], y_va_sa_all[sel_sa_va],
        c16_va[sa_va_i] - c16_va[sa_va_j],
        (tr_fv["X"][sa_tr_i] - tr_fv["X"][sa_tr_j]).astype(np.float32),
        (va_fv["X"][sa_va_i] - va_fv["X"][sa_va_j]).astype(np.float32),
        -(tr_ds["mv_as_opp"][sa_tr_i] - tr_ds["mv_as_opp"][sa_tr_j]).astype(np.float64),
        -(va_ds["mv_as_opp"][sa_va_i] - va_ds["mv_as_opp"][sa_va_j]).astype(np.float64),
        sa_L_tr, sa_L_va, sa_h0_va, sa_h1_va, fnames, sa_v_tr, sa_v_va,
    )

    out = {
        "worlds_per_pair": args.worlds,
        "feat_names": fnames,
        "diff_leave_h24": res_dl,
        "exact_score_slice_a": res_sa,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage1a_lexical_oracle.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
