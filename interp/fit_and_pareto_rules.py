#!/usr/bin/env python3
"""Step 3 Final: Fit the 18 scalar weights for `interp/rules.py` strictly on TRAIN,
measure offline Slice A + Slice B fidelity on VAL, and evaluate the closed-loop
VAL Arena Pareto Curve (1, 3, 5, 10, 15, 18 rules) using `mode="rules"`.

Never touches `TEST_SEED = 42`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from zeroberry import GameContext
from zeroberry.env import AfterstatePool
from zeroberry.eval import VAL_SEED
from zeroberry.models.qnet import encode_bonus_types
from interp.discover import compute_offline_regret_metrics
from interp.eval_cyborg import evaluate_cyborg_vs_hasty
from interp.rules import RULES, build_rule_context
from interp.slices_and_baseline import _pos_offsets
from interp.synthesize_v3 import optimize_weights_wp_regret_weighted

DATA_DIR = Path("artifacts/tmp/interp-pilot")
OUT_DIR = Path("runs/interp-pilot")


def _extract_rule_matrix(data: dict[str, np.ndarray], ctx: GameContext, pool: AfterstatePool, chunk_pos: int = 2000) -> tuple[list[str], np.ndarray]:
    rule_names = list(RULES.keys())
    n_pos = int(data["pos_scalars"].shape[0])
    n_mv = int(data["mv_pos_idx"].shape[0])
    pos_idx = data["mv_pos_idx"]
    offs = _pos_offsets(pos_idx, n_pos)
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    R = np.empty((n_mv, len(rule_names)), dtype=np.float32)

    for p0 in range(0, n_pos, chunk_pos):
        p1 = min(p0 + chunk_pos, n_pos)
        lo, hi = int(offs[p0]), int(offs[p1])
        if hi <= lo:
            continue
        p_sub = (pos_idx[lo:hi] - p0).astype(np.int32)
        mt = data["mv_type"][lo:hi]
        lv = data["mv_leave"][lo:hi]
        as_view = pool.compute(
            pre_board_tiles=data["pos_board_tiles"][p0:p1],
            pre_board_is_blank=data["pos_board_is_blank"][p0:p1],
            parent_idx=p_sub,
            move_type=mt,
            row=data["mv_row"][lo:hi],
            col=data["mv_col"][lo:hi],
            direction=data["mv_dir"][lo:hi],
            tiles_length=data["mv_tlen"][lo:hi],
            tiles=data["mv_tiles"][lo:hi],
            tile_is_blank=data["mv_tblank"][lo:hi],
            copy_output=False,
        )
        pre_un = data["pos_unseen"][p0:p1]
        pre_rk = data["pos_my_rack"][p0:p1]
        un_after = pre_un[p_sub].copy()
        exch_m = mt == 1
        if np.any(exch_m):
            ret = pre_rk[p_sub[exch_m]].astype(np.int16) - lv[exch_m].astype(np.int16)
            un_after[exch_m] = np.clip(un_after[exch_m].astype(np.int16) + ret, 0, 255).astype(np.uint8)

        sc_pos = data["pos_scalars"][p0:p1]
        lead_pre = (sc_pos[:, 0] - sc_pos[:, 1]).astype(np.float32)[p_sub]
        bag_pre = sc_pos[:, 2].astype(np.float32)[p_sub]

        rctx = build_rule_context(
            as_view.board_tiles, as_view.cross_sets, as_view.cross_scores,
            as_view.anchors, as_view.newly_placed, lv, un_after, lead_pre, bag_pre,
            mt, data["mv_score"][lo:hi].astype(np.float32),
            data["mv_tplay"][lo:hi].astype(np.float32), data["mv_bingo"][lo:hi],
            klv2_leave=data["mv_klv2"][lo:hi], bonus_types=bonus_types,
        )
        for j, rname in enumerate(rule_names):
            R[lo:hi, j] = RULES[rname](rctx)
    return rule_names, R


def _load_or_build_rule_mats(data_dir: Path, force: bool = False):
    p_tr = data_dir / "rule_mat_train.npz"
    p_va = data_dir / "rule_mat_val.npz"
    if not force and p_tr.exists() and p_va.exists():
        rt = np.load(p_tr, allow_pickle=False)
        rv = np.load(p_va, allow_pickle=False)
        return [str(x) for x in rt["rule_names"]], rt["R_mid"], rt["R_late"], rv["R_mid"], rv["R_late"]

    t0 = time.perf_counter()
    with GameContext() as ctx, AfterstatePool(ctx, num_threads=16, initial_capacity=8192) as pool:
        rnames, R_tr_mid = _extract_rule_matrix(dict(np.load(data_dir / "train_dataset.npz")), ctx, pool)
        _, R_va_mid = _extract_rule_matrix(dict(np.load(data_dir / "val_dataset.npz")), ctx, pool)
        _, R_tr_late = _extract_rule_matrix(dict(np.load(data_dir / "late" / "train_dataset.npz")), ctx, pool)
        _, R_va_late = _extract_rule_matrix(dict(np.load(data_dir / "late" / "val_dataset.npz")), ctx, pool)
    np.savez(p_tr, rule_names=np.array(rnames), R_mid=R_tr_mid, R_late=R_tr_late)
    np.savez(p_va, rule_names=np.array(rnames), R_mid=R_va_mid, R_late=R_va_late)
    print(f"Extracted 18-rule matrices in {time.perf_counter()-t0:.1f}s", flush=True)
    return rnames, R_tr_mid, R_tr_late, R_va_mid, R_va_late


def _pack(data_dir: Path, split: str, R_mid: np.ndarray, R_late: np.ndarray):
    mid_d = dict(np.load(data_dir / f"{split}_dataset.npz"))
    late_d = dict(np.load(data_dir / "late" / f"{split}_dataset.npz"))
    n_mid = int(mid_d["pos_scalars"].shape[0])
    n_late = int(late_d["pos_scalars"].shape[0])
    bag_late = late_d["pos_scalars"][:, 2]
    pos_idx = np.concatenate([mid_d["mv_pos_idx"], late_d["mv_pos_idx"] + n_mid])
    eq = np.concatenate([mid_d["mv_eq"], late_d["mv_eq"]])
    as_wp = np.concatenate([mid_d["mv_as_wp"], late_d["mv_as_wp"]])
    as_dsp = np.concatenate([mid_d["mv_as_dsp"], late_d["mv_as_dsp"]])
    mt = np.concatenate([mid_d["mv_type"], late_d["mv_type"]])
    in_h = np.concatenate([mid_d["mv_in_hasty"], late_d["mv_in_hasty"]]) > 0
    valid_h24 = (mt != 2) & np.isfinite(eq) & in_h
    pos_phase = np.concatenate([
        np.zeros((n_mid,), dtype=np.int8),
        np.where(bag_late >= 1, 1, 2).astype(np.int8),
    ])
    return {
        "R": np.concatenate([R_mid, R_late], axis=0),
        "pos_idx": pos_idx,
        "eq": eq,
        "as_wp": as_wp,
        "as_dsp": as_dsp,
        "valid_h24": valid_h24,
        "pos_phase": pos_phase,
        "mv_phase": pos_phase[pos_idx],
        "n_mid": n_mid,
        "n_late": n_late,
        "n_total": n_mid + n_late,
    }


def _eval_off(b: dict, patch: np.ndarray) -> dict[str, dict[str, float]]:
    out = {
        "all_h24": compute_offline_regret_metrics(
            b["eq"], patch, b["as_wp"], b["as_dsp"], b["pos_idx"], b["n_total"], b["valid_h24"]
        )
    }
    for pname, pid in [("mid_ge8", 0), ("peg_1_7", 1), ("eg_0", 2)]:
        m = b["mv_phase"] == pid
        p_ids = np.flatnonzero(b["pos_phase"] == pid)
        remap = np.full((b["n_total"],), -1, dtype=np.int32)
        remap[p_ids] = np.arange(p_ids.size, dtype=np.int32)
        out[pname] = compute_offline_regret_metrics(
            b["eq"][m], patch[m], b["as_wp"][m], b["as_dsp"][m],
            remap[b["pos_idx"][m]], int(p_ids.size), b["valid_h24"][m]
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fit 18-rule scalar weights & run VAL Pareto curve.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--eval-pairs", type=int, default=2000)
    p.add_argument("--confirm-pairs", type=int, default=4000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--force-extract", action="store_true")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rnames, R_tr_mid, R_tr_late, R_va_mid, R_va_late = _load_or_build_rule_mats(args.data_dir, force=args.force_extract)
    tr = _pack(args.data_dir, "train", R_tr_mid, R_tr_late)
    va = _pack(args.data_dir, "val", R_va_mid, R_va_late)
    pw_tr = np.where(tr["pos_phase"] == 0, 1.0, np.where(tr["pos_phase"] == 1, 2.5, 1.8)).astype(np.float32)

    # 1. Fit all 18 scalar weights on TRAIN
    w18 = optimize_weights_wp_regret_weighted(
        tr["R"], tr["eq"], tr["as_wp"], tr["pos_idx"], tr["valid_h24"], tr["n_total"],
        pos_weights=pw_tr, temp=1.0, l2_reg=1e-5, steps=120,
    )
    off18 = _eval_off(va, va["R"] @ w18)
    print("\n=== 18 Standalone Rules (TRAIN-fit scalar weights -> VAL offline) ===", flush=True)
    for k, m in off18.items():
        print(f"  VAL {k:10s}: WP_rec={m['wp_regret_recovery']*100:5.2f}%, SP_rec={m['sp_regret_recovery']*100:5.2f}%, agreeAS={m['agree_as_cyborg']*100:5.2f}%, flipPrec={m['flip_precision_wp']*100:5.2f}%", flush=True)

    print("\n--- Fitted 18 Scalar Rule Weights ---")
    for rn, wv in zip(rnames, w18):
        print(f"  {rn:22s}: w = {wv:+.4f}")

    # Check VAL Slice A matched-move fidelity directly!
    va_sa = dict(np.load(args.data_dir / "val_slice_a.npz"))
    pi, pj = va_sa["pair_i"], va_sa["pair_j"]
    d_patch_sa = (R_va_mid[pi] - R_va_mid[pj]) @ w18
    d_sp_sa = va_sa["delta_sp"] - va_sa["delta_score"].astype(np.float32)
    r2_sa = 1.0 - float(np.var(d_sp_sa - d_patch_sa) / np.var(d_sp_sa))
    big2 = np.abs(d_sp_sa) >= 2.0
    big3 = np.abs(d_sp_sa) >= 3.0
    acc2 = float(np.mean(np.sign(d_patch_sa[big2]) == np.sign(d_sp_sa[big2])))
    acc3 = float(np.mean(np.sign(d_patch_sa[big3]) == np.sign(d_sp_sa[big3])))
    print(f"\nVAL Slice A (44,338 same-tile pairs): R²={r2_sa:.4f}, sign_acc(|Δ|>=2pt)={acc2*100:.2f}%, sign_acc(|Δ|>=3pt)={acc3*100:.2f}%", flush=True)

    # 2. Greedy Forward Selection across the 18 standalone rules (1..18)
    print("\n=== Greedy Forward Selection (1..18 Standalone Rules) ===", flush=True)
    selected: list[int] = []
    remaining = list(range(len(rnames)))
    trace = []
    for k in range(1, len(rnames) + 1):
        best_c = -1
        best_obj = 1e9
        best_w = None
        best_off = None
        for c in remaining:
            trial = selected + [c]
            wt = optimize_weights_wp_regret_weighted(
                tr["R"][:, trial], tr["eq"], tr["as_wp"], tr["pos_idx"], tr["valid_h24"], tr["n_total"],
                pos_weights=pw_tr, temp=1.0, l2_reg=1e-5, steps=80,
            )
            om = _eval_off(va, va["R"][:, trial] @ wt)
            obj = (
                0.78 * om["mid_ge8"]["cyborg_wp_regret_pct"]
                + 0.12 * om["peg_1_7"]["cyborg_wp_regret_pct"]
                + 0.10 * om["eg_0"]["cyborg_wp_regret_pct"]
            )
            if obj < best_obj:
                best_obj = obj
                best_c = c
                best_w = wt
                best_off = om
        selected.append(best_c)
        remaining.remove(best_c)
        assert best_w is not None and best_off is not None
        rec = {
            "k": k,
            "added": rnames[best_c],
            "rule_names": [rnames[i] for i in selected],
            "rule_weights": [round(float(x), 4) for x in best_w],
            "val_offline": best_off,
        }
        trace.append(rec)
        print(
            f"  k={k:2d} +{rnames[best_c]:20s} | "
            f"mid={best_off['mid_ge8']['wp_regret_recovery']*100:5.2f}% "
            f"peg={best_off['peg_1_7']['wp_regret_recovery']*100:5.2f}% "
            f"eg={best_off['eg_0']['wp_regret_recovery']*100:5.2f}% "
            f"all={best_off['all_h24']['wp_regret_recovery']*100:5.2f}%",
            flush=True,
        )

    # 3. Closed-Loop VAL Arena Pareto Curve (k = 1, 3, 5, 10, 15, 18) using ACTUAL `interp/rules.py`!
    print(f"\n=== Closed-Loop VAL Arena Pareto Curve (interp/rules.py, VAL_SEED={VAL_SEED}, {args.eval_pairs}p) ===", flush=True)
    pareto_arena = {}
    t_map = {r["k"]: r for r in trace}
    for k in [1, 3, 5, 10, 15, 18]:
        rec = t_map[k]
        s = evaluate_cyborg_vs_hasty(
            mode="rules",
            rule_names=rec["rule_names"],
            rule_weights=rec["rule_weights"],
            num_pairs=args.eval_pairs,
            master_seed=VAL_SEED,
            top_k=32,
            min_bag_apply=0,
            num_workers=args.workers,
        )
        gap_rec = (s.win_rate - 0.50) / 0.0827 * 100.0
        pp_pt = (s.win_rate - 0.50) * 100.0 / max(abs(s.mean_spread), 0.01)
        print(
            f"  k={k:2d}: WR={s.win_rate*100:.2f}% ± {1.96*s.win_rate_se*100:.2f}% "
            f"(gap_rec={gap_rec:.1f}%), spread={s.mean_spread:+.2f} ± {1.96*s.mean_spread_se:.2f} "
            f"(pp/pt={pp_pt:.3f}), bingo={s.behavior.bingo_rate*100:.2f}%, exch={s.behavior.exchange_rate*100:.2f}%",
            flush=True,
        )
        pareto_arena[str(k)] = s.to_dict(split="val", seed=VAL_SEED)

    # High-precision VAL confirmation for full 18 rules (4,000 pairs = 8,000 games)
    rec18 = t_map[18]
    print(f"\n=== VAL Confirmation for Frozen 18-Rule Cyborg-HastyBot ({args.confirm_pairs} pairs = {2*args.confirm_pairs} games) ===", flush=True)
    s18_conf = evaluate_cyborg_vs_hasty(
        mode="rules",
        rule_names=rec18["rule_names"],
        rule_weights=rec18["rule_weights"],
        num_pairs=args.confirm_pairs,
        master_seed=VAL_SEED,
        top_k=32,
        min_bag_apply=0,
        num_workers=args.workers,
    )
    print(s18_conf.format_summary("Frozen 18-Rule Cyborg-HastyBot (VAL Confirm)"), flush=True)

    # Also test global weight scale alpha in {0.8, 1.0, 1.2} on VAL 2000p? Only keep 1.0 unless huge clear gain.
    # Save frozen config for Step 4!
    frozen_cfg = {
        "mode": "rules",
        "num_rules": 18,
        "rule_names": rec18["rule_names"],
        "rule_weights": rec18["rule_weights"],
        "top_k": 32,
        "min_bag_apply": 0,
    }
    (args.out_dir / "frozen_18_rules.json").write_text(json.dumps(frozen_cfg, indent=2) + "\n", encoding="utf-8")

    report = {
        "rule_names": rnames,
        "w18_train_fit": {rn: round(float(wv), 4) for rn, wv in zip(rnames, w18)},
        "val_offline_18": off18,
        "val_slice_a_18": {
            "pairs": int(len(pi)),
            "r2": round(r2_sa, 4),
            "sign_acc_ge2pt": round(acc2, 4),
            "sign_acc_ge3pt": round(acc3, 4),
        },
        "forward_selection_18": trace,
        "val_arena_pareto": pareto_arena,
        "val_confirm_18": s18_conf.to_dict(split="val_confirm", seed=VAL_SEED),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = args.out_dir / "step3_final_pareto.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 3 final Pareto & frozen 18-rule config -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
