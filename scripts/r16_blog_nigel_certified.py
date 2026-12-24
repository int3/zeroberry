#!/usr/bin/env python3
"""Publication-Grade Certified High-N (`R = 4,096`, Exact `bag == 0`) Nigel Richards Analyses for v1.4 (`C1_proper`).

Produces exact certified tables + Astra's `Delta(R)` decomposition for Jez's blog post:
  1. `ALLETEN` Ply 22 (Mike Johnson vs. Nigel Richards, Word Cup 2025 R11, bag=7, 379-326):
       - Exact `U = 1,201` posterior marginals (`P(S), P(E), P(ERS), EIRSTU`) for Uniform, v1.3, v1.4 (`C1_proper`).
       - `R = 4,096` paired CRN exact `bag == 0` (256k budget) rankings for Uniform, v1.3, v1.4 (`C1_proper`), Oracle (`EIRSTU`).
       - Astra's `Delta(R) = V(exch | R) - V(B6.ALLEE | R)` decomposition by opponent leave class (`ERS`, `S_no_ERS`, `E_no_S`, `other`).
  2. `TRIGO` Ply 22 (Ben Schoenbrun vs. Nigel Richards, 2013 NSC R16, bag=6, 311-367, `?EGIORT`):
       - `R = 4,096` paired CRN exact `bag == 0` (128k budget) rankings for Top-12 moves under Uniform, v1.3, v1.4 (`C1_proper`), Oracle (`CGINNST`).
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r14_belief_gate2b_diagnostics as g2b  # noqa: E402
from r14_verify_iconic_nigel_qfull import _worker as _eg_worker  # noqa: E402
from r16_crab2_prior_lik_diag import _lse  # noqa: E402

from zeroberry._lib import ALPHABET_SIZE  # noqa: E402
from zeroberry.env import GameContext, VecGameEnv  # noqa: E402
from zeroberry.gcg_redactor import rack_str_to_counts, reconstruct_public_state, redact_gcg_to_public_payload  # noqa: E402
from zeroberry.macondo_bridge import csr_move_to_siu  # noqa: E402
from zeroberry.manifest import load_release_defaults  # noqa: E402
from zeroberry.models.afterstate import AfterStateRerankerPolicy  # noqa: E402
from zeroberry.models.belief import NeuralRackBeliefPolicy, _match_placement_in_csr  # noqa: E402
from zeroberry.models.policy import NeuralQPolicy  # noqa: E402
from zeroberry.rack_infer import (  # noqa: E402
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    compute_lagged_neural_log_prior_ratios,
    enumerate_multiset_leaves,
    log_hypergeom_leaves,
)


def _run_eg_regimes(
    weights_dir: str,
    cgp: str,
    turn_num: int,
    cands_siu: list[str],
    cands_ml: list[int],
    regimes: list[tuple[str, np.ndarray | None]],
    R: int,
    eg_budget: int,
    seed_base: int,
) -> dict[str, dict[str, Any]]:
    ctx_mp = mp.get_context("spawn")
    tq, rq = ctx_mp.Queue(), ctx_mp.Queue()
    procs = []
    for g in range(8):
        pr = ctx_mp.Process(
            target=_eg_worker,
            args=(g, g, weights_dir, cgp, turn_num, cands_ml, eg_budget, tq, rq),
        )
        pr.start()
        procs.append(pr)

    tasks_meta = []
    cid = 0
    for tag, lvs in regimes:
        for s0 in range(0, R, 64):
            s1 = min(s0 + 64, R)
            tasks_meta.append((cid, tag, s0, s1))
            tq.put({
                "tag": tag,
                "chunk_id": cid,
                "opp_leaves": None if lvs is None else lvs[s0:s1],
                "seeds": np.arange(seed_base + s0, seed_base + s1, dtype=np.uint64),
            })
            cid += 1
    for _ in procs:
        tq.put(None)

    mats = {tag: np.zeros((len(cands_ml), R), dtype=np.float64) for tag, _ in regimes}
    ex_cnt = {tag: [0, 0] for tag, _ in regimes}
    for _ in tasks_meta:
        res = rq.get()
        assert isinstance(res, dict) and res.get("kind") == "done", res
        _, tag, s0, s1 = tasks_meta[res["chunk_id"]]
        mats[tag][:, s0:s1] = res["wp"]
        ex_cnt[tag][0] += int(res.get("exact_cnt", res.get("exact", 0)))
        ex_cnt[tag][1] += int(res.get("tot_worlds", res.get("tot", 0)))
    for pr in procs:
        pr.join()

    out = {}
    for tag, _ in regimes:
        wp_mat = mats[tag]
        means = wp_mat.mean(axis=1)
        order = np.argsort(-means)
        b0 = int(order[0])
        rows = []
        for rk, ci in enumerate(order):
            w = wp_mat[ci]
            d = w - wp_mat[b0]
            se = float(w.std(ddof=1) / math.sqrt(R))
            dse = float(d.std(ddof=1) / math.sqrt(R)) if ci != b0 else 0.0
            rows.append({
                "rank": rk + 1,
                "move": cands_siu[ci],
                "wp_pct": round(100.0 * float(means[ci]), 2),
                "ci95_pct": round(1.96 * 100.0 * se, 2),
                "delta_vs_top1_pct": round(100.0 * float(d.mean()), 2),
                "delta_ci95_pct": round(1.96 * 100.0 * dse, 2),
                "z_vs_top1": round(float(d.mean() / dse), 2) if dse > 1e-12 else 0.0,
            })
        ex, tot = ex_cnt[tag]
        out[tag] = {
            "exact_pct": round(100.0 * ex / max(1, tot), 2),
            "ranking": rows,
            "_wp_mat": wp_mat,
        }
    return out


def main() -> int:
    t0 = time.time()
    weights_dir = "artifacts/weights/v1.3/nwl23"
    rel = load_release_defaults(weights_dir, preset="search")
    R = 4096
    report: dict[str, Any] = {"R": R, "w0_v14": list(DEFAULT_STACK_SPREAD_W0), "w1_v14": list(DEFAULT_STACK_SPREAD_W1)}

    # =========================================================================
    # 1. ALLETEN Ply 22 (Word Cup 2025 R11, Mike Johnson vs. Nigel Richards)
    # =========================================================================
    all_lines = Path("web/app/src/data/games/02_johnson_richards_55430.gcg").read_text().splitlines()
    p22 = all_lines[: all_lines.index([l for l in all_lines if "ALLETEN -EELLT" in l][0])]
    p20 = all_lines[: all_lines.index([l for l in all_lines if "O11 FUN" in l][0])]
    pub_22 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p22), "ALLETEN"), hist_len=12)
    pub_20 = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(p20), "FUNATEN"), hist_len=12)

    device = "cuda:0"; ctx = GameContext()
    q_pol = NeuralQPolicy.from_checkpoint(rel["agent"], device=device, use_bf16=True, compile_model=False)
    v5_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        compile_observer=False, use_bf16=True, num_samples=1,
        logit_scale=float(rel.get("belief_scale", 1.0)), defensive_eps=float(rel.get("belief_eps", 0.1102)),
        max_bag=86, min_bag=1, num_threads=2,
    )
    log_comb = v5_pol.model.log_comb_table.detach().cpu().float()
    rng = np.random.default_rng(20261224)

    with VecGameEnv(ctx, batch_size=1, num_threads=1) as va, VecGameEnv(ctx, batch_size=1, num_threads=1) as vp, VecGameEnv(ctx, batch_size=512, num_threads=2) as wv:
        va.load_cgp(pub_20.current_cgp, slot=0, turn_number=pub_20.turn_number); obs_20, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vp.load_cgp(pub_20.prev_opp_cgp, slot=0, turn_number=pub_20.prev_opp_turn_number); vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        v5_p20 = {}; v5_pol.infer(obs_20, vp, pub_20.prev_opp_board_tiles, pub_20.last_public_opp_move, int(pub_20.last_opp_score), pub_20.opp_hist_array, rng, out_params=v5_p20)
        prev_v5 = {"pi_logits": v5_p20["pi_logits"].detach().cpu().float().unsqueeze(0), "f_logits": (v5_p20["f_keep"].detach().cpu().float() * float(v5_p20["eff_scale"])).unsqueeze(0), "k_keep": int(v5_p20["k_keep"]), "u_after": obs_20.unseen_counts[0].copy(), "eps": float(v5_pol.defensive_eps)}
        va.load_cgp(pub_22.current_cgp, slot=0, turn_number=pub_22.turn_number); obs_22, csr_22 = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        vp.load_cgp(pub_22.prev_opp_cgp, slot=0, turn_number=pub_22.prev_opp_turn_number); vp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

        unseen = obs_22.unseen_counts[0].copy()
        uniq_lvs = enumerate_multiset_leaves(unseen, 6); log_p0 = log_hypergeom_leaves(uniq_lvs, unseen, 6)
        p0 = np.exp(log_p0); p0 /= p0.sum()
        U = uniq_lvs.shape[0]; placed = pub_22.last_public_opp_move.placed_counts.astype(np.uint8); racks = uniq_lvs + placed[None, :]
        log_jac = g2b._log_rack_leave_jacobian(uniq_lvs, placed)
        log_v5_lag = compute_lagged_neural_log_prior_ratios(prev_v5, unseen.astype(np.int64) + placed.astype(np.int64), racks, log_comb)

        lp_l = np.full((8, U), -1e9); lp_s = np.full((8, U), -1e9)
        for s0 in range(0, U, 512):
            s1 = min(s0 + 512, U); nu = s1 - s0
            src = np.full((512,), -1, dtype=np.int32); src[:nu] = 0; rp = np.zeros((512, ALPHABET_SIZE), dtype=np.uint8); rp[:nu] = racks[s0:s1]
            oi, ci = wv.fork_set_mover_rack_csr(vp, src, rp, sort_by_equity=False, sort_moves=False)
            with torch.inference_mode():
                _, q_wp_t, q_sp_t, _, _, _ = q_pol._score_csr_tensors_with_probs(oi, ci, np.arange(512, dtype=np.int32), use_coarse_filter=False)
            wp_np = np.clip(q_wp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4); lgt_np = np.log(wp_np / (1.0 - wp_np))
            sp_np = q_sp_t.cpu().numpy().astype(np.float64)
            for i in range(nu):
                lo_i, hi_i = int(ci.move_offsets[i]), int(ci.move_offsets[i + 1])
                ml = _match_placement_in_csr(ci, lo_i, hi_i, pub_22.last_public_opp_move)
                if ml < 0: continue
                sl = lgt_np[lo_i:hi_i]; mx = float(sl.max()); dl = sl - mx; al = float(sl[ml]) - mx
                for bi, b in enumerate(DEFAULT_LOGIT_Q_BETA_GRID):
                    lp_l[bi, s0 + i] = b * al - float(np.log(np.sum(np.exp(np.clip(b * dl, -700.0, 0.0)))))
                ss = sp_np[lo_i:hi_i]; ms = float(ss.max()); ds = ss - ms; as_ = float(ss[ml]) - ms
                for bi, b in enumerate(DEFAULT_SPREAD_Q_BETA_GRID):
                    lp_s[bi, s0 + i] = b * as_ - float(np.log(np.sum(np.exp(np.clip(b * ds, -700.0, 0.0)))))

        log_pr = log_p0 + log_jac + log_v5_lag; log_zp = _lse(log_pr, axis=0)
        # v1.3 posterior
        ev_l = np.empty(8); wt_l = np.empty((8, U))
        for bi in range(8):
            lj = log_pr + lp_l[bi]; lz = _lse(lj, axis=0); ev_l[bi] = lz - log_zp
            wt_l[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt_l[bi] /= wt_l[bi].sum()
        lw_l = ev_l - _lse(ev_l, axis=0); wm_l = np.exp(np.clip(lw_l, -700.0, 0.0)); wm_l /= wm_l.sum()
        eps = float(DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
        w_v13 = (1.0 - eps) * (wm_l[:, None] * wt_l).sum(axis=0) + eps * p0; w_v13 /= w_v13.sum()

        # v1.4 (C1_proper) posterior
        wt_s = np.empty((8, U))
        for bi in range(8):
            lj = log_pr + lp_s[bi]; lz = _lse(lj, axis=0)
            wt_s[bi] = np.exp(np.clip(lj - lz, -700.0, 0.0)); wt_s[bi] /= wt_s[bi].sum()
        x22 = float(pub_22.last_public_opp_move.bag_before) / 86.0
        w0_np = np.asarray(DEFAULT_STACK_SPREAD_W0); w0_np /= w0_np.sum()
        w1_np = np.asarray(DEFAULT_STACK_SPREAD_W1); w1_np /= w1_np.sum()
        w22 = (1.0 - x22) * w0_np + x22 * w1_np
        w_v14 = float(w22[0]) * p0 + (w22[1:, None] * wt_s).sum(axis=0); w_v14 /= w_v14.sum()

        true_lv = rack_str_to_counts("EIRSTU")
        idx_t = int(np.flatnonzero(np.all(uniq_lvs == true_lv[None, :], axis=1))[0])
        al_marg = {}
        print("\n=== ALLETEN Ply 22 Exact Posterior Marginals (U=1,201) ===", flush=True)
        for nm, wv_p in [("uniform", p0), ("v1.3", w_v13), ("v1.4_C1_proper", w_v14)]:
            p_s = float(wv_p[uniq_lvs[:, 19] > 0].sum())
            p_e = float(wv_p[uniq_lvs[:, 5] > 0].sum())
            p_ers = float(wv_p[(uniq_lvs[:, 5] > 0) & (uniq_lvs[:, 18] > 0) & (uniq_lvs[:, 19] > 0)].sum())
            p_t = float(wv_p[idx_t])
            al_marg[nm] = {
                "P_S_pct": round(100 * p_s, 2), "P_E_pct": round(100 * p_e, 2),
                "P_ERS_pct": round(100 * p_ers, 2), "P_EIRSTU_pct": round(100 * p_t, 3),
                "bits_EIRSTU": round(math.log2(p_t / float(p0[idx_t])), 4),
            }
            print(f"  {nm:16s}: P(S)={100*p_s:5.1f}% P(E)={100*p_e:5.1f}% P(ERS)={100*p_ers:5.1f}% EIRSTU={100*p_t:.3f}% ({al_marg[nm]['bits_EIRSTU']:+.3f}b)", flush=True)

        al_cands = ["ex.ELLT", "ex.AEELLNT", "ex.EELLNT", "ex.EELLT", "B6.ALLEE", "B6.ANELE", "8K.(YE)NTE"]
        lo0, hi0 = int(csr_22.move_offsets[0]), int(csr_22.move_offsets[1])
        siu_to_ml = {csr_move_to_siu(obs_22.board_tiles[0].reshape(15, 15), obs_22.board_is_blank[0].reshape(15, 15), csr_22, lo0 + k): k for k in range(hi0 - lo0)}
        al_mls = [siu_to_ml[s] for s in al_cands]

    lvs_unif = uniq_lvs[rng.choice(U, size=R, replace=True, p=p0)]
    lvs_v13 = uniq_lvs[rng.choice(U, size=R, replace=True, p=w_v13)]
    lvs_v14 = uniq_lvs[rng.choice(U, size=R, replace=True, p=w_v14)]
    lvs_oracle = np.repeat(true_lv[None, :], R, axis=0)

    print(f"\nRunning ALLETEN Ply 22 R={R} exact bag==0 (256k budget) across 4 regimes...", flush=True)
    al_res = _run_eg_regimes(
        weights_dir, pub_22.current_cgp, pub_22.turn_number, al_cands, al_mls,
        [("uniform", lvs_unif), ("v1.3", lvs_v13), ("v1.4_C1_proper", lvs_v14), ("oracle_EIRSTU", lvs_oracle)],
        R=R, eg_budget=256000, seed_base=700000,
    )

    # Astra's Delta(R) = V(ex.ELLT|R) - V(B6.ALLEE|R) and V(ex.AEELLNT|R) - V(B6.ALLEE|R) decomposition!
    idx_ellt = al_cands.index("ex.ELLT"); idx_aeellnt = al_cands.index("ex.AEELLNT"); idx_allee = al_cands.index("B6.ALLEE")
    decomp = {}
    for tag, lvs_arr in [("uniform", lvs_unif), ("v1.4_C1_proper", lvs_v14)]:
        wm = al_res[tag]["_wp_mat"]
        d_ellt = (wm[idx_ellt] - wm[idx_allee]) * 100.0
        d_ae = (wm[idx_aeellnt] - wm[idx_allee]) * 100.0
        has_e = lvs_arr[:, 5] > 0; has_r = lvs_arr[:, 18] > 0; has_s = lvs_arr[:, 19] > 0
        buckets = [
            ("has_ERS", has_e & has_r & has_s),
            ("has_S_not_ERS", has_s & ~(has_e & has_r)),
            ("has_E_no_S", has_e & ~has_s),
            ("no_E_no_S", (~has_e) & (~has_s)),
        ]
        decomp[tag] = {}
        print(f"\n=== ALLETEN Astra Delta(R) Decomposition [{tag}] ===", flush=True)
        for bname, bm in buckets:
            cnt = int(bm.sum())
            if cnt == 0: continue
            me = float(d_ellt[bm].mean()); se = float(d_ellt[bm].std(ddof=1) / math.sqrt(cnt))
            ma = float(d_ae[bm].mean()); sa = float(d_ae[bm].std(ddof=1) / math.sqrt(cnt))
            decomp[tag][bname] = {
                "share_pct": round(100.0 * cnt / R, 1),
                "d_exELLT_minus_ALLEE_pct": round(me, 2), "se_ellt": round(se, 2),
                "d_exAEELLNT_minus_ALLEE_pct": round(ma, 2), "se_aeellnt": round(sa, 2),
            }
            print(f"  {bname:15s} ({100*cnt/R:4.1f}%): ex.ELLT-ALLEE = {me:+6.2f}% ± {1.96*se:4.2f}% | ex.AEELLNT-ALLEE = {ma:+6.2f}% ± {1.96*sa:4.2f}%", flush=True)

    for tag in al_res:
        print(f"\n=== ALLETEN Ply 22 [{tag}] (exact={al_res[tag]['exact_pct']}%) ===", flush=True)
        for rw in al_res[tag]["ranking"]:
            print(f"  #{rw['rank']} {rw['move']:11s}: {rw['wp_pct']:5.2f}% ± {rw['ci95_pct']:4.2f}% | d={rw['delta_vs_top1_pct']:+6.2f}% (z={rw['z_vs_top1']:+5.2f})", flush=True)
        del al_res[tag]["_wp_mat"]

    report["alleten"] = {"marginals": al_marg, "regimes": al_res, "astra_delta_decomp": decomp}

    # =========================================================================
    # 2. TRIGO Ply 22 (2013 NSC R16, Ben Schoenbrun vs. Nigel Richards)
    # =========================================================================
    tr_lines = Path("web/app/src/data/games/00_schoenbrun_richards_2013_trigo.gcg").read_text().splitlines()
    tr_pre = []
    for ln in tr_lines:
        if "TRIGO" in ln:
            break
        tr_pre.append(ln)
    pub_tr = reconstruct_public_state(redact_gcg_to_public_payload("\n".join(tr_pre), "?EGIORT"), hist_len=12)

    as_ens = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=q_pol,
        as_ckpt=rel["as_checkpoint"], extra_as_ckpts=rel["as_extra_checkpoints"],
        top_k=24, device=device, use_bf16=True, rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=2,
    )
    bma_v13 = ZeroPriorLogitBMAInferrer(ctx, q_pol, num_particles=512, utility_mode="logit_wp", defensive_eps=eps, num_threads=2)
    bma_v14 = ZeroPriorLogitBMAInferrer(ctx, q_pol, num_particles=512, utility_mode="spread", num_threads=2)
    pol_v13 = ZeroPriorLaggedBMAPolicy(v5_pol, bma_v13)
    pol_v14 = ZeroPriorLaggedBMAPolicy(v5_pol, bma_v14)

    with VecGameEnv(ctx, batch_size=1, num_threads=1) as vt, VecGameEnv(ctx, batch_size=1, num_threads=1) as vtp:
        vt.load_cgp(pub_tr.current_cgp, slot=0, turn_number=pub_tr.turn_number)
        obs_t, csr_t = vt.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo_t, hi_t = int(csr_t.move_offsets[0]), int(csr_t.move_offsets[1])
        _, cl_t, cw_t, _, nc_t = as_ens.score_top_k(obs_t, csr_t, np.array([True]), top_k=hi_t - lo_t)
        tr_cands, tr_mls = [], []
        for i in range(min(12, int(nc_t[0]))):
            ml = int(cl_t[0, i])
            tr_mls.append(ml)
            tr_cands.append(csr_move_to_siu(obs_t.board_tiles[0].reshape(15, 15), obs_t.board_is_blank[0].reshape(15, 15), csr_t, lo_t + ml))
        # Ensure 15B.TRIGO is in the candidate list
        for ml in range(hi_t - lo_t):
            s = csr_move_to_siu(obs_t.board_tiles[0].reshape(15, 15), obs_t.board_is_blank[0].reshape(15, 15), csr_t, lo_t + ml)
            if s == "15B.TRIGO" and s not in tr_cands:
                tr_cands.append(s); tr_mls.append(ml)
        vtp.load_cgp(pub_tr.prev_opp_cgp, slot=0, turn_number=pub_tr.prev_opp_turn_number)
        vtp.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        post_tr_v13 = pol_v13.infer(obs_t, vtp, pub_tr.prev_opp_board_tiles, pub_tr.last_public_opp_move, pub_tr.last_opp_score, pub_tr.opp_hist_array, np.random.default_rng(77))
        post_tr_v14 = pol_v14.infer(obs_t, vtp, pub_tr.prev_opp_board_tiles, pub_tr.last_public_opp_move, pub_tr.last_opp_score, pub_tr.opp_hist_array, np.random.default_rng(77))

    bma_v13.close(); bma_v14.close(); v5_pol.close(); as_ens.close(); ctx.close()

    lvs_tr_v13 = post_tr_v13.opp_leaves[rng.choice(len(post_tr_v13.weights), size=R, replace=True, p=post_tr_v13.weights)] if post_tr_v13 is not None else None
    lvs_tr_v14 = post_tr_v14.opp_leaves[rng.choice(len(post_tr_v14.weights), size=R, replace=True, p=post_tr_v14.weights)] if post_tr_v14 is not None else None
    lv_tr_oracle = np.repeat(rack_str_to_counts("CGINNST")[None, :], R, axis=0)

    print(f"\nRunning TRIGO Ply 22 R={R} exact bag==0 (128k budget) across 4 regimes...", flush=True)
    tr_res = _run_eg_regimes(
        weights_dir, pub_tr.current_cgp, pub_tr.turn_number, tr_cands, tr_mls,
        [("uniform", None), ("v1.3", lvs_tr_v13), ("v1.4_C1_proper", lvs_tr_v14), ("oracle_CGINNST", lv_tr_oracle)],
        R=R, eg_budget=128000, seed_base=800000,
    )
    for tag in tr_res:
        print(f"\n=== TRIGO Ply 22 [{tag}] (exact={tr_res[tag]['exact_pct']}%) ===", flush=True)
        for rw in tr_res[tag]["ranking"][:8]:
            print(f"  #{rw['rank']} {rw['move']:13s}: {rw['wp_pct']:5.2f}% ± {rw['ci95_pct']:4.2f}% | d={rw['delta_vs_top1_pct']:+6.2f}% (z={rw['z_vs_top1']:+5.2f})", flush=True)
        del tr_res[tag]["_wp_mat"]
    report["trigo"] = {"regimes": tr_res}
    report["elapsed_sec"] = round(time.time() - t0, 1)

    out_p = Path("runs/r16-blog-nigel-certified/report.json"); out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved publication-grade Nigel Richards certified report to {out_p} in {report['elapsed_sec']}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
