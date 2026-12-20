#!/usr/bin/env python3
"""Phase 2 Stage 3E: Independent 128-World Fresh Replication of All 66 Stage-3A Bin-3 Positions.

Answers Fable & Astra's Q2 ("Is Bin 3 — Q/Q or Q/H ONLY — real self-play-only signal or
selection-contaminated 32-world MC noise?"):
  - Freezes exact membership of all 66 Bin-3 positions from Stage 3A (`stage3a_tomography_arrays.npz`).
  - Re-rolls ALL 66 positions on R=128 COMPLETELY FRESH matched hidden worlds (disjoint seed
    base 9_500_000 vs Stage 3A's 7_100_000) across the full 2x2 factorial (H/H, Q/H, H/Q, Q/Q).
  - Saves per-world paired differences `[66, 128]` for every arm.
  - Reports pre-registered game-seed cluster-bootstrapped 95% CIs on:
      - Primary: G_own = 0.5 * s * [(D_QH - D_HH) + (D_QQ - D_HQ)]
      - C1 = s * (D_QH - D_HH), C2 = s * (D_QQ - D_HQ), C3 = s * (D_HQ - D_HH)
      - Fresh H/H (`s * D_HH_fresh`) & Fresh Q/Q (`s * D_QQ_fresh`)
      - Split into ALL 66, NO-BLANK on rack (n=54), and HAS-BLANK on rack (n=12)!
  - Also checks how much Rule 19 (`r19_excess_duplicate_risk`) explains Bin 3 vs Bin 1!

Strictly VAL positions (NEVER touches TEST_SEED = 42).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from interp.phase2.stage1a_lexical_oracle import build_cgp_from_state, find_matching_move_idx
from interp.phase2.stage3d_cyborg19_20 import TILE_DIST_NORM

PILOT_TMP = Path("artifacts/tmp/interp-pilot")
PHASE2_TMP = Path("artifacts/tmp/interp-phase2")
OUT_DIR = Path("runs/interp-phase2")
Q_CKPT = Path("artifacts/weights/v1.0/nwl23/zeroberry-q-1.8m.pt")


def _cluster_boot_ci(vals: np.ndarray, clusters: np.ndarray, n_boot: int = 4000, seed: int = 2026) -> dict[str, float]:
    """Game-seed cluster bootstrap 95% CI for mean of `vals`."""
    uniq = np.unique(clusters)
    n_c = len(uniq)
    if len(vals) == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    c_sums = np.array([vals[clusters == u].sum() for u in uniq], dtype=np.float64)
    c_cnts = np.array([(clusters == u).sum() for u in uniq], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    means = c_sums[idx].sum(axis=1) / np.maximum(c_cnts[idx].sum(axis=1), 1.0)
    mu = float(np.mean(vals))
    se = float(np.std(means, ddof=1))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "n": int(len(vals)),
        "n_clusters": int(n_c),
        "mean": round(mu, 3),
        "se": round(se, 3),
        "ci95_lo": round(float(lo), 3),
        "ci95_hi": round(float(hi), 3),
        "z_approx": round(mu / max(se, 1e-9), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=128)
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading Stage 3A arrays to reconstruct exact frozen Bin-3 membership...", flush=True)
    tr_ds = dict(np.load(PILOT_TMP / "train_dataset.npz"))
    va_ds = dict(np.load(PILOT_TMP / "val_dataset.npz"))
    tr_fv = dict(np.load(PILOT_TMP / "features_v3_train.npz"))
    va_fv = dict(np.load(PILOT_TMP / "features_v3_val.npz"))
    lex = dict(np.load(PHASE2_TMP / "stage1a_lexical_oracle_cache.npz"))
    s3a = dict(np.load(PHASE2_TMP / "stage3a_tomography_arrays.npz"))

    dl_v_tr, dl_v_va = lex["dl_v_tr"].astype(bool), lex["dl_v_va"].astype(bool)
    ti, tj = lex["dl_tr_i"][dl_v_tr], lex["dl_tr_j"][dl_v_tr]
    vi, vj = lex["dl_va_i"][dl_v_va], lex["dl_va_j"][dl_v_va]
    y_tr = (tr_ds["mv_as_sp"][ti] - tr_ds["mv_as_sp"][tj]).astype(np.float64) - (tr_ds["mv_eq"][ti] - tr_ds["mv_eq"][tj]).astype(np.float64)
    mlex = Ridge(alpha=200.0).fit(np.hstack([(tr_fv["X"][ti] - tr_fv["X"][tj]).astype(np.float32), lex["dl_L_tr"][dl_v_tr]]), y_tr)
    pred_lex_va = mlex.predict(np.hstack([(va_fv["X"][vi] - va_fv["X"][vj]).astype(np.float32), lex["dl_L_va"][dl_v_va]]))

    sel = s3a["sel"]
    ok = s3a["ok_mask"].astype(bool)
    rlex_s = s3a["rlex_va"].astype(np.float64)
    d_eq = (va_ds["mv_eq"][vi[sel]] - va_ds["mv_eq"][vj[sel]]).astype(np.float64)
    real_hh_rlex = (s3a["hh_term_sp"] - d_eq) - pred_lex_va[sel]
    real_qh_rlex = (s3a["fac_term_sp_QH"] - d_eq) - pred_lex_va[sel]
    real_qq_rlex = (s3a["fac_term_sp_QQ"] - d_eq) - pred_lex_va[sel]

    sgn = np.sign(rlex_s)
    big = ok & (np.abs(rlex_s) >= 3.0)
    hh_dir = sgn * real_hh_rlex
    qh_dir = sgn * real_qh_rlex
    qq_dir = sgn * real_qq_rlex
    bin1_mask = big & (hh_dir >= 1.5)
    bin3_mask = big & (hh_dir < 1.5) & ((qq_dir >= 2.5) | (qh_dir >= 2.5))
    b3_idx = np.flatnonzero(bin3_mask)
    n_b3 = len(b3_idx)
    print(f"Reconstructed frozen Bin-3 membership: n={n_b3} (expected 66; Bin-1 n={int(bin1_mask.sum())})", flush=True)

    # Check Rule 19 delta on Bin 3 vs Bin 1!
    def _r19_val(mv_idx: np.ndarray) -> np.ndarray:
        p_idx = va_ds["mv_pos_idx"][mv_idx]
        mt = va_ds["mv_type"][mv_idx]
        tp = va_ds["mv_tplay"][mv_idx].astype(np.float32)
        bag = va_ds["pos_scalars"][p_idx, 2].astype(np.float32)
        lv = va_ds["mv_leave"][mv_idx].astype(np.float32)
        un = va_ds["pos_unseen"][p_idx].astype(np.float32).copy()
        exm = mt == 1
        if np.any(exm):
            un[exm] = np.clip(un[exm] + (va_ds["pos_my_rack"][p_idx[exm]] - lv[exm]), 0.0, 255.0)
        un_tot = np.maximum(un.sum(axis=1), 1.0)
        td = np.where(mt == 0, np.minimum(bag, tp), np.where(mt == 1, tp, 0.0))
        return -7.0 * (bag >= 1.0) * td * (lv[:, 1:] * (un[:, 1:] / un_tot[:, None] - TILE_DIST_NORM[1:])).sum(axis=1)

    dr19_all = sgn * (_r19_val(vi[sel]) - _r19_val(vj[sel]))
    r19_diag = {
        "bin1_mean_signed_r19_pts": round(float(dr19_all[bin1_mask].mean()), 3),
        "bin3_mean_signed_r19_pts": round(float(dr19_all[bin3_mask].mean()), 3),
        "bin3_frac_positive_r19": round(float((dr19_all[bin3_mask] > 0.25).mean()), 3),
    }
    print("Rule 19 on Bin-1 vs Bin-3:", r19_diag, flush=True)

    R = int(args.worlds)
    arms = [("HH", "hasty", "hasty"), ("QH", "zbq", "hasty"), ("HQ", "hasty", "zbq"), ("QQ", "zbq", "zbq")]
    per_world_sp = {a[0]: np.zeros((n_b3, R), dtype=np.float32) for a in arms}
    per_world_wp = {a[0]: np.zeros((n_b3, R), dtype=np.float32) for a in arms}
    has_blank = np.zeros(n_b3, dtype=bool)
    pos_ids = np.zeros(n_b3, dtype=np.int32)
    game_seeds = np.zeros(n_b3, dtype=np.int64)
    b3_sgn = sgn[b3_idx].astype(np.float64)
    b3_d_eq = d_eq[b3_idx].astype(np.float64)
    b3_pred_lex = pred_lex_va[sel[b3_idx]].astype(np.float64)
    b3_rlex = rlex_s[b3_idx].astype(np.float64)

    with GameContext() as ctx:
        plq = torch.load(str(Q_CKPT), map_location="cpu", weights_only=False)
        qnet = ZeroBerryQNet(
            ModelConfig.from_dict(plq["model_config"]),
            encode_bonus_types(ctx.letter_mult, ctx.word_mult),
            ctx.tile_counts, ctx.tile_scores,
        ).to(device).eval()
        qnet.load_state_dict(plq["model_state_dict"])
        qpol = NeuralQPolicy(qnet, device=device)

        src = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=True)
        sim = VecGameEnv(ctx, batch_size=2 * R, num_threads=20, include_diagnostics=True)
        t_loop = time.perf_counter()
        try:
            for bi, si in enumerate(b3_idx):
                k_idx = int(sel[si])
                ma, mb = int(vi[k_idx]), int(vj[k_idx])
                pos = int(va_ds["mv_pos_idx"][ma])
                pos_ids[bi] = pos
                # Group by pos (or game_idx if stored in val_dataset)
                game_seeds[bi] = int(va_ds["pos_game_idx"][pos]) if "pos_game_idx" in va_ds else pos
                has_blank[bi] = bool(va_ds["pos_my_rack"][pos, 0] > 0)

                sc = va_ds["pos_scalars"][pos]
                cgp = build_cgp_from_state(
                    va_ds["pos_board_tiles"][pos], va_ds["pos_board_is_blank"][pos],
                    va_ds["pos_my_rack"][pos], va_ds["pos_unseen"][pos],
                    int(sc[0]), int(sc[1]), int(sc[3]), int(sc[4]),
                )
                src.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
                _, csr0 = src.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
                la = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][ma]), int(va_ds["mv_row"][ma]), int(va_ds["mv_col"][ma]), int(va_ds["mv_dir"][ma]), int(va_ds["mv_tlen"][ma]), va_ds["mv_tiles"][ma], va_ds["mv_tblank"][ma])
                lb = find_matching_move_idx(csr0, 0, int(va_ds["mv_type"][mb]), int(va_ds["mv_row"][mb]), int(va_ds["mv_col"][mb]), int(va_ds["mv_dir"][mb]), int(va_ds["mv_tlen"][mb]), va_ds["mv_tiles"][mb], va_ds["mv_tblank"][mb])
                assert la >= 0 and lb >= 0

                # FRESH disjoint world seeds (9_500_000 base vs Stage 3A's 7_100_000!)
                ws = ctx.xoshiro_seeds(9_500_000 + pos * 53 + bi, R)
                for aname, my_pol, opp_pol in arms:
                    obs, csr = sim.fork_crn_csr(
                        src, np.zeros(2 * R, dtype=np.int32),
                        np.array([la] * R + [lb] * R, dtype=np.int32),
                        np.concatenate([ws, ws]),
                        sort_by_equity=True, sort_moves=False, preserve_opp_leave=False,
                    )
                    for _ in range(1, 70):
                        live = obs.game_over == 0
                        if not np.any(live):
                            break
                        if my_pol == "hasty" and opp_pol == "hasty":
                            sim.play_policy(Policy.HASTY, env_mask=live.astype(np.uint8))
                            obs, _ = sim.observe_and_gen_csr(env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)
                        else:
                            on_p0 = obs.player_on_turn == 0
                            actions = np.full(2 * R, -1, dtype=np.int32)
                            need_q = live & ((on_p0 & (my_pol == "zbq")) | ((~on_p0) & (opp_pol == "zbq")))
                            need_h = live & (~need_q)
                            if np.any(need_q):
                                qa = qpol(obs, csr, need_q)
                                actions[need_q] = qa[need_q]
                            if np.any(need_h):
                                for e in np.flatnonzero(need_h):
                                    lo, hi = int(csr.move_offsets[e]), int(csr.move_offsets[e + 1])
                                    eq = csr.static_equity[lo:hi]
                                    actions[e] = int(np.argmax(np.where(np.isfinite(eq), eq, -1e9)))
                            obs, csr = sim.step_obs_gen_csr(
                                move_indices=actions, auto_reply_policy=Policy.NONE,
                                env_mask=live.astype(np.uint8),
                                sort_by_equity=(my_pol == "hasty" or opp_pol == "hasty"),
                                sort_moves=False,
                            )
                    s0, s1 = sim.get_scores()
                    sp = (s0 - s1).astype(np.float64)
                    wp = np.where(sp > 0, 1.0, np.where(sp == 0, 0.5, 0.0))
                    per_world_sp[aname][bi] = (sp[:R] - sp[R:]).astype(np.float32)
                    per_world_wp[aname][bi] = (wp[:R] - wp[R:]).astype(np.float32)

                if (bi + 1) % 11 == 0 or (bi + 1) == n_b3:
                    dt = time.perf_counter() - t_loop
                    print(f"  Bin-3 fresh 128w progress: {bi+1:2d}/{n_b3} ({(bi+1)/dt:.2f} pos/s, {dt:.1f}s)", flush=True)
        finally:
            src.close()
            sim.close()

    # Save full per-world arrays
    np.savez_compressed(
        PHASE2_TMP / "stage3e_bin3_fresh128w.npz",
        b3_idx=b3_idx, pos_ids=pos_ids, game_seeds=game_seeds, has_blank=has_blank,
        b3_sgn=b3_sgn, b3_d_eq=b3_d_eq, b3_pred_lex=b3_pred_lex, b3_rlex=b3_rlex,
        **{f"pw_sp_{k}": v for k, v in per_world_sp.items()},
        **{f"pw_wp_{k}": v for k, v in per_world_wp.items()},
    )

    # Pre-registered contrasts (averaged over R=128 worlds per position, cluster-bootstrapped by game_seed!)
    m_HH = per_world_sp["HH"].mean(axis=1).astype(np.float64)
    m_QH = per_world_sp["QH"].mean(axis=1).astype(np.float64)
    m_HQ = per_world_sp["HQ"].mean(axis=1).astype(np.float64)
    m_QQ = per_world_sp["QQ"].mean(axis=1).astype(np.float64)

    C1_qh_hh = b3_sgn * (m_QH - m_HH)
    C2_qq_hq = b3_sgn * (m_QQ - m_HQ)
    C3_hq_hh = b3_sgn * (m_HQ - m_HH)
    G_own = 0.5 * (C1_qh_hh + C2_qq_hq)
    HH_rlex_dir = b3_sgn * ((m_HH - b3_d_eq) - b3_pred_lex)
    QQ_rlex_dir = b3_sgn * ((m_QQ - b3_d_eq) - b3_pred_lex)

    # Per-position t-stat on (QQ - HH) across the 128 matched worlds!
    pw_qq_hh = b3_sgn[:, None] * (per_world_sp["QQ"] - per_world_sp["HH"])
    t_qq_hh = pw_qq_hh.mean(axis=1) / np.maximum(pw_qq_hh.std(axis=1, ddof=1) / np.sqrt(R), 1e-6)
    pw_g_own = 0.5 * b3_sgn[:, None] * ((per_world_sp["QH"] - per_world_sp["HH"]) + (per_world_sp["QQ"] - per_world_sp["HQ"]))
    t_g_own = pw_g_own.mean(axis=1) / np.maximum(pw_g_own.std(axis=1, ddof=1) / np.sqrt(R), 1e-6)

    subsets = {
        "all_bin3": np.ones(n_b3, dtype=bool),
        "no_blank_on_rack": ~has_blank,
        "has_blank_on_rack": has_blank,
    }
    summary = {}
    for sname, sm in subsets.items():
        summary[sname] = {
            "G_own_primary": _cluster_boot_ci(G_own[sm], game_seeds[sm]),
            "C1_QH_minus_HH": _cluster_boot_ci(C1_qh_hh[sm], game_seeds[sm]),
            "C2_QQ_minus_HQ": _cluster_boot_ci(C2_qq_hq[sm], game_seeds[sm]),
            "C3_HQ_minus_HH": _cluster_boot_ci(C3_hq_hh[sm], game_seeds[sm]),
            "fresh_HH_rlex_dir": _cluster_boot_ci(HH_rlex_dir[sm], game_seeds[sm]),
            "fresh_QQ_rlex_dir": _cluster_boot_ci(QQ_rlex_dir[sm], game_seeds[sm]),
            "n_pos_t_gown_gt2": int((t_g_own[sm] > 2.0).sum()),
            "n_pos_t_qq_hh_gt2": int((t_qq_hh[sm] > 2.0).sum()),
            "n_pos_t_gown_lt_m2": int((t_g_own[sm] < -2.0).sum()),
        }

    # Export top-10 individually surviving G_own positions
    order = np.argsort(-t_g_own)
    top_surv = []
    for bi in order[:10]:
        top_surv.append({
            "pos_idx": int(pos_ids[bi]),
            "has_blank": bool(has_blank[bi]),
            "r_post_lex": round(float(b3_rlex[bi]), 2),
            "G_own_pts": round(float(G_own[bi]), 2),
            "t_G_own": round(float(t_g_own[bi]), 2),
            "C1_QH_HH": round(float(C1_qh_hh[bi]), 2),
            "C2_QQ_HQ": round(float(C2_qq_hq[bi]), 2),
            "fresh_HH_rlex_dir": round(float(HH_rlex_dir[bi]), 2),
            "fresh_QQ_rlex_dir": round(float(QQ_rlex_dir[bi]), 2),
        })

    print("\n=== STAGE 3E FRESH 128-WORLD BIN-3 REPLICATION ===", flush=True)
    for sname, sd in summary.items():
        g = sd["G_own_primary"]
        print(
            f"  [{sname:18s} n={g['n']:2d}] G_own={g['mean']:+.2f} [{g['ci95_lo']:+.2f}, {g['ci95_hi']:+.2f}] (z={g['z_approx']:+.2f}) | "
            f"C1(QH-HH)={sd['C1_QH_minus_HH']['mean']:+.2f} | C2(QQ-HQ)={sd['C2_QQ_minus_HQ']['mean']:+.2f} | "
            f"C3(HQ-HH)={sd['C3_HQ_minus_HH']['mean']:+.2f} | fresh_HH={sd['fresh_HH_rlex_dir']['mean']:+.2f} | "
            f"t(G_own)>2: {sd['n_pos_t_gown_gt2']} vs <-2: {sd['n_pos_t_gown_lt_m2']}",
            flush=True,
        )

    out = {
        "n_bin3": n_b3,
        "worlds_fresh": R,
        "rule19_on_bin3": r19_diag,
        "contrasts": summary,
        "top_10_by_t_G_own": top_surv,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_p = OUT_DIR / "stage3e_bin3_replication.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_p} ({out['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
