#!/usr/bin/env python3
"""Rung 21 Track A — Fresh Untouched `VAL_R21_CONFIRM` (200 b1 + 200 b2, seed >= 45M) 2×2 Scaling Evaluation.

Evaluates Astra 6.3's clean 2×2 scaling & distribution-shift ablation with paired 95% CIs vs BOTH
`v1.5_Q11` and `v1.5_AS10` (plus exact improved/worsened/tied counts):
  - `eg4_120k_orig`   (Gate 0 baseline: 120k rows, 10% on-policy ply>=1)
  - `eg4_120k_deploy` (Distribution control: 120k rows, 50% searched 1-ply children)
  - `eg4_480k_deploy` (4× Data scale: 480k rows, 50% searched 1-ply children)
  - `eg10_480k_deploy`(Capacity + scale: 10L256 on 480k rows)

Evaluates EVERY arm at BOTH 0-ply and score+PASS 1-ply (`k_opp=8`, top-8 `AS10` AND full `M~22` union).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.r21_gate0_eval import _build_afterstates_from_csr, _load_ckpt_model, _score_eg0_0ply_state  # noqa: E402
from zeroberry._lib import BOARD_SQUARES  # noqa: E402
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv  # noqa: E402
from zeroberry.models.eg0 import delta_logits_to_expected_delta, delta_logits_to_mover_wp  # noqa: E402


@torch.inference_mode()
def _score_eg0_1ply_score_pass(
    model: Any,
    v1: VecGameEnv,
    sv: VecGameEnv,
    pool: AfterstatePool,
    cands: list[int],
    after_lead_us: np.ndarray,
    w_t0: np.ndarray,
    w_t1: np.ndarray,
    w_probs: np.ndarray,
    bag: int,
    turn_next: int,
    k_opp: int,
    device: torch.device,
) -> np.ndarray:
    """1-ply score+PASS opponent-reply minimax with `ZeroberryEG0Net` leaf (strictly zero-prior, zero Q11 cost)."""
    M = len(cands); W = len(w_probs); S = sv.batch_size
    pairs = [(mi, wi) for mi in range(M) for wi in range(W)]
    cell_wp = np.zeros((M, W), dtype=np.float64)
    tile_pts = model.tile_scores_raw.cpu().numpy()
    src_b = np.full((S,), -1, dtype=np.int32)
    cnd_b = np.zeros((S,), dtype=np.int32)
    t0_b = np.zeros((S,), dtype=np.uint8)
    t1_b = np.zeros((S,), dtype=np.uint8)

    for off in range(0, len(pairs), S):
        ch = pairs[off : off + S]
        nu = len(ch)
        src_b[:nu] = 0
        if nu < S:
            src_b[nu:] = -1
        for ki, (mi, wi) in enumerate(ch):
            cnd_b[ki] = cands[mi]; t0_b[ki] = w_t0[wi]; t1_b[ki] = w_t1[wi]
        if bag == 1:
            obs_f, csr_f = sv.fork_bag1_exact_csr(v1, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False)
        else:
            obs_f, csr_f = sv.fork_bag2_exact_csr(v1, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False)

        eval_envs: list[int] = []
        eval_locs: list[int] = []
        eval_meta: list[tuple[int, int, int]] = []  # (ki, lead_us_after_r, consec_after_r)
        slot_best: dict[int, tuple[float, float]] = {}

        for ki, (mi, wi) in enumerate(ch):
            al_us = int(after_lead_us[mi])
            lo, hi = int(csr_f.move_offsets[ki]), int(csr_f.move_offsets[ki + 1])
            if hi <= lo:
                slot_best[ki] = (1.0 if al_us > 0 else (0.5 if al_us == 0 else 0.0), float(al_us))
                continue
            opp_sz = int(obs_f.my_rack[ki].sum())
            us_pts = int(np.dot(obs_f.unseen_counts[ki].astype(np.float32), tile_pts))
            mt = csr_f.move_type[lo:hi]; tp = csr_f.tiles_played[lo:hi]; sc = csr_f.score[lo:hi]
            go_mask = (mt == 0) & (tp == opp_sz)
            if np.any(go_mask):
                fin_us = al_us - int(sc[go_mask].max()) - 2 * us_pts
                wp_go = 1.0 if fin_us > 0 else (0.5 if fin_us == 0 else 0.0)
                slot_best[ki] = (wp_go, float(fin_us))
                if wp_go == 0.0:
                    continue
            non_go = np.flatnonzero(~go_mask)
            if non_go.size > 0:
                ord_sc = [int(x) for x in non_go[np.argsort(-sc[non_go], kind="stable")][:k_opp]]
                pass_i = np.flatnonzero(mt == 2)
                if pass_i.size > 0 and int(pass_i[0]) not in ord_sc:
                    ord_sc.append(int(pass_i[0]))
                for rii in ord_sc:
                    c_after = int(obs_f.consecutive_scoreless[ki]) + 1 if int(mt[rii]) == 2 else 0
                    eval_envs.append(ki)
                    eval_locs.append(rii)
                    eval_meta.append((ki, al_us - int(sc[rii]), c_after))

        if eval_envs:
            as_v, rep_leave, rep_unseen = _build_afterstates_from_csr(
                pool, obs_f, csr_f, np.asarray(eval_envs, dtype=np.int32), np.asarray(eval_locs, dtype=np.int32)
            )
            n_ev = len(eval_envs)
            leads_us = torch.tensor([m[1] for m in eval_meta], device=device, dtype=torch.int32)
            consec_r = torch.tensor([m[2] for m in eval_meta], device=device, dtype=torch.int16)
            turn_r = torch.full((n_ev,), turn_next + 1, device=device, dtype=torch.int16)
            lg_l = []
            for eo in range(0, n_ev, 1024):
                ehi = min(n_ev, eo + 1024)
                nb = ehi - eo
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg_l.append(
                        model(
                            board_tiles=torch.from_numpy(as_v.board_tiles[eo:ehi].reshape(nb, BOARD_SQUARES)).to(device),
                            board_is_blank=torch.from_numpy(as_v.board_is_blank[eo:ehi].reshape(nb, BOARD_SQUARES)).to(device),
                            cross_sets=torch.from_numpy(as_v.cross_sets[eo:ehi].reshape(nb, BOARD_SQUARES, 2).astype(np.int32)).to(device),
                            cross_scores=torch.from_numpy(as_v.cross_scores[eo:ehi].reshape(nb, BOARD_SQUARES, 2)).to(device),
                            anchors=torch.from_numpy(as_v.anchors[eo:ehi].reshape(nb, BOARD_SQUARES, 2)).to(device),
                            mover_rack=torch.from_numpy(rep_unseen[eo:ehi]).to(device),
                            opp_rack=torch.from_numpy(rep_leave[eo:ehi]).to(device),
                            consec=consec_r[eo:ehi],
                            turn=turn_r[eo:ehi],
                        ).float()
                    )
            lg_all = torch.cat(lg_l, dim=0)
            wp_r = delta_logits_to_mover_wp(lg_all, leads_us).cpu().numpy()
            ed_r = delta_logits_to_expected_delta(lg_all).cpu().numpy()
            for ei_r, (ki, l_us, _ca) in enumerate(eval_meta):
                ck = (float(wp_r[ei_r]), float(l_us) + float(ed_r[ei_r]))
                if ki not in slot_best or ck < slot_best[ki]:
                    slot_best[ki] = ck

        for ki, (mi, wi) in enumerate(ch):
            cell_wp[mi, wi] = slot_best[ki][0]
    return cell_wp @ w_probs


def _paired_stats(reg: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    diff = reg - ref
    ci = 1.96 * float(np.std(diff, ddof=1)) / np.sqrt(max(1, len(diff)))
    imp = int(np.sum(diff < -1e-9))
    wrs = int(np.sum(diff > 1e-9))
    tie = int(len(diff) - imp - wrs)
    return {
        "delta_pct": round(100.0 * float(diff.mean()), 2),
        "ci95_pct": round(100.0 * ci, 2),
        "imp_wrs_tie": [imp, wrs, tie],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-bank", default="artifacts/tmp/r21_val_confirm_bank.jsonl.gz")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="runs/r21-pre-endgame/confirm_2x2_eval.json")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    ckpt_map = {
        "eg4_120k_orig": ROOT_DIR / "artifacts/tmp/r21_gate0_ckpts/eg0_as4_delta.pt",
        "eg4_120k_deploy": ROOT_DIR / "artifacts/tmp/r21_deploy_ckpts/eg4_120k_deploy.pt",
        "eg4_480k_deploy": ROOT_DIR / "artifacts/tmp/r21_deploy_ckpts/eg4_480k_deploy.pt",
        "eg10_480k_deploy": ROOT_DIR / "artifacts/tmp/r21_deploy_ckpts/eg10_480k_deploy.pt",
    }
    models = {nm: _load_ckpt_model(p, device)[0] for nm, p in ckpt_map.items() if p.exists()}

    with gzip.open(ROOT_DIR / args.val_bank, "rt") as f:
        rows = [json.loads(l) for l in f if l.strip()]

    methods = ["v1.5_Q11", "v1.5_AS4", "v1.5_AS10"]
    for nm in models:
        methods.append(f"{nm}_0ply")
        methods.append(f"{nm}_1ply")

    store: dict[str, dict[int, dict[str, dict[str, list[float]]]]] = {
        pool_tag: {bg: {m: {"reg": [], "top1": []} for m in methods} for bg in (1, 2)}
        for pool_tag in ("full_union", "as10_k8")
    }

    t0 = time.perf_counter()
    print(f"[R21 Confirm 2x2] Evaluating {len(models)} EG0 models on fresh {len(rows)} states ({args.val_bank})...", flush=True)
    with GameContext() as ctx, \
         VecGameEnv(ctx, batch_size=1, num_threads=2, include_diagnostics=False) as v1, \
         VecGameEnv(ctx, batch_size=64, num_threads=8, include_diagnostics=False) as sv, \
         AfterstatePool(ctx, num_threads=8, initial_capacity=4096) as pool:

        for idx, r in enumerate(rows):
            bg = int(r["bag"])
            cands = [int(x) for x in r["cands"]]
            M = len(cands)
            after_lead_us = np.asarray(r["after_lead_us"], dtype=np.int32)
            w_t0 = np.asarray(r["w_t0"], dtype=np.uint8)
            w_t1 = np.asarray(r["w_t1"], dtype=np.uint8)
            w_probs = np.asarray(r["w_probs"], dtype=np.float64)
            ed_opp = np.asarray(r["exact_delta_opp"], dtype=np.int32)
            true_wp = ((ed_opp < after_lead_us[:, None]).astype(float) + 0.5 * (ed_opp == after_lead_us[:, None]).astype(float)) @ w_probs

            v1.load_cgp(r["cgp"], slot=0, turn_number=int(r["turn"]))
            obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo = int(csr.move_offsets[0])
            as_v, leave_m, _ = _build_afterstates_from_csr(pool, obs, csr, np.zeros((M,), dtype=np.int32), np.asarray(cands, dtype=np.int32))
            as_bt = torch.from_numpy(as_v.board_tiles[:M].reshape(M, BOARD_SQUARES)).to(device)
            as_bb = torch.from_numpy(as_v.board_is_blank[:M].reshape(M, BOARD_SQUARES)).to(device)
            as_cs = torch.from_numpy(as_v.cross_sets[:M].reshape(M, BOARD_SQUARES, 2).astype(np.int32)).to(device)
            as_csc = torch.from_numpy(as_v.cross_scores[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
            as_anc = torch.from_numpy(as_v.anchors[:M].reshape(M, BOARD_SQUARES, 2)).to(device)
            unseen_u = obs.unseen_counts[0].copy()
            my_sc_after = int(obs.my_score[0]) + np.asarray([int(csr.score[lo + c]) for c in cands], dtype=np.int32)
            opp_sc = int(obs.opp_score[0])

            preds: dict[str, np.ndarray] = {
                "v1.5_Q11": np.asarray(r["q11_wp"], dtype=np.float64),
                "v1.5_AS4": np.asarray(r["as4_wp"], dtype=np.float64),
                "v1.5_AS10": np.asarray(r["as10_wp"], dtype=np.float64),
            }
            for nm, m_eg in models.items():
                wp0, _ = _score_eg0_0ply_state(
                    m_eg, "delta", as_bt, as_bb, as_cs, as_csc, as_anc, leave_m, unseen_u,
                    w_t0, w_t1, w_probs, bg, my_sc_after, opp_sc, int(r["turn"]) + 1, device,
                )
                preds[f"{nm}_0ply"] = wp0
                preds[f"{nm}_1ply"] = _score_eg0_1ply_score_pass(
                    m_eg, v1, sv, pool, cands, after_lead_us, w_t0, w_t1, w_probs, bg, int(r["turn"]) + 1, 8, device
                )

            k8_idx = np.argsort(-preds["v1.5_AS10"], kind="stable")[:8]
            for pool_tag, sel in (("full_union", np.arange(M)), ("as10_k8", k8_idx)):
                tw_sub = true_wp[sel]
                best_sub = float(tw_sub.max())
                for nm, wp_arr in preds.items():
                    pick = int(np.argmax(wp_arr[sel]))
                    reg = max(0.0, best_sub - float(tw_sub[pick]))
                    store[pool_tag][bg][nm]["reg"].append(reg)
                    store[pool_tag][bg][nm]["top1"].append(1.0 if reg <= 1e-9 else 0.0)

            if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
                print(f"  done {idx+1}/{len(rows)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    summary: dict[str, Any] = {}
    for pool_tag in ("full_union", "as10_k8"):
        summary[pool_tag] = {}
        for bg in (1, 2):
            ref_as10 = np.asarray(store[pool_tag][bg]["v1.5_AS10"]["reg"], dtype=np.float64)
            ref_q11 = np.asarray(store[pool_tag][bg]["v1.5_Q11"]["reg"], dtype=np.float64)
            ref_orig = np.asarray(store[pool_tag][bg]["eg4_120k_orig_1ply"]["reg"], dtype=np.float64) if "eg4_120k_orig_1ply" in store[pool_tag][bg] else ref_as10
            print(f"\n=== VAL_R21_CONFIRM [{pool_tag}] bag == {bg} (N={len(ref_as10)}) ===")
            print(f"{'Method':<24} | {'Regret':>6} {'Top1':>6} | {'vs AS10 (95% CI)':>18} | {'vs Q11 (95% CI)':>18} | {'vs orig1p (W/L)':>16}")
            print("-" * 100)
            summary[pool_tag][f"bag{bg}"] = {}
            for nm in methods:
                reg = np.asarray(store[pool_tag][bg][nm]["reg"], dtype=np.float64)
                t1 = np.asarray(store[pool_tag][bg][nm]["top1"], dtype=np.float64)
                s_as10 = _paired_stats(reg, ref_as10)
                s_q11 = _paired_stats(reg, ref_q11)
                s_or = _paired_stats(reg, ref_orig)
                summary[pool_tag][f"bag{bg}"][nm] = {
                    "regret_pct": round(100.0 * float(reg.mean()), 2),
                    "top1_pct": round(100.0 * float(t1.mean()), 1),
                    "vs_as10": s_as10,
                    "vs_q11": s_q11,
                    "vs_orig_1ply": s_or,
                }
                print(
                    f"{nm:<24} | {100*reg.mean():5.2f}% {100*t1.mean():5.1f}% | "
                    f"{s_as10['delta_pct']:+6.2f}% ± {s_as10['ci95_pct']:5.2f}% | "
                    f"{s_q11['delta_pct']:+6.2f}% ± {s_q11['ci95_pct']:5.2f}% | "
                    f"{s_or['delta_pct']:+5.2f}% ({s_or['imp_wrs_tie'][0]}/{s_or['imp_wrs_tie'][1]})"
                )

    out_p = ROOT_DIR / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"elapsed_s": round(time.perf_counter() - t0, 1), "results": summary}, indent=2) + "\n")
    print(f"\nSaved {out_p} in {time.perf_counter()-t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
