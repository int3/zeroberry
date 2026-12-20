#!/usr/bin/env python3
"""Step 3b: Unified full-game (midgame + pre-endgame + endgame) rule discovery,
WP-regret optimization, forward selection (1..20), and closed-loop VAL Pareto evaluation.

Trains strictly on TRAIN (`seed >= 2_500_000`); selects & measures Pareto curve strictly
on VAL (`seed >= 2_600_000` offline + `VAL_SEED = 100_000` online). Never touches `TEST_SEED = 42`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from zeroberry.eval import VAL_SEED
from interp.discover import compute_offline_regret_metrics, optimize_weights_wp_regret
from interp.eval_cyborg import evaluate_cyborg_vs_hasty

DATA_DIR = Path("artifacts/tmp/interp-pilot")
OUT_DIR = Path("runs/interp-pilot")

EXCLUDE_CTX = {
    "lead_after", "lead_tanh", "bag_after", "late_phase",
    "unseen_blanks", "unseen_s", "unseen_power", "unseen_vowel_excess",
}


def _load_combined(data_dir: Path, split: str):
    mid_d = dict(np.load(data_dir / f"{split}_dataset.npz"))
    mid_f = np.load(data_dir / f"features_v2_{split}.npz", allow_pickle=False)
    late_d = dict(np.load(data_dir / "late" / f"{split}_dataset.npz"))
    late_f = np.load(data_dir / "late" / f"features_v2_{split}.npz", allow_pickle=False)

    feat_names = [str(x) for x in mid_f["feat_names"]]
    assert feat_names == [str(x) for x in late_f["feat_names"]]

    n_pos_mid = int(mid_d["pos_scalars"].shape[0])
    n_pos_late = int(late_d["pos_scalars"].shape[0])

    pos_idx = np.concatenate([mid_d["mv_pos_idx"], late_d["mv_pos_idx"] + n_pos_mid])
    eq = np.concatenate([mid_d["mv_eq"], late_d["mv_eq"]])
    as_wp = np.concatenate([mid_d["mv_as_wp"], late_d["mv_as_wp"]])
    as_dsp = np.concatenate([mid_d["mv_as_dsp"], late_d["mv_as_dsp"]])
    mt = np.concatenate([mid_d["mv_type"], late_d["mv_type"]])
    X = np.concatenate([mid_f["X"], late_f["X"]], axis=0)
    valid = (mt != 2) & np.isfinite(eq)
    is_late_mv = np.concatenate([
        np.zeros((mid_d["mv_pos_idx"].shape[0],), dtype=bool),
        np.ones((late_d["mv_pos_idx"].shape[0],), dtype=bool),
    ])

    return {
        "feat_names": feat_names,
        "X": X,
        "pos_idx": pos_idx,
        "eq": eq,
        "as_wp": as_wp,
        "as_dsp": as_dsp,
        "valid": valid,
        "n_pos_mid": n_pos_mid,
        "n_pos_late": n_pos_late,
        "n_pos_total": n_pos_mid + n_pos_late,
        "is_late_mv": is_late_mv,
        "mid_d": mid_d,
        "late_d": late_d,
    }


def _eval_split_offline(bundle: dict, patch: np.ndarray) -> dict[str, dict[str, float]]:
    n_mid = bundle["n_pos_mid"]
    n_late = bundle["n_pos_late"]
    m_mid = ~bundle["is_late_mv"]
    m_late = bundle["is_late_mv"]

    all_m = compute_offline_regret_metrics(
        bundle["eq"], patch, bundle["as_wp"], bundle["as_dsp"],
        bundle["pos_idx"], bundle["n_pos_total"], bundle["valid"]
    )
    mid_m = compute_offline_regret_metrics(
        bundle["eq"][m_mid], patch[m_mid], bundle["as_wp"][m_mid], bundle["as_dsp"][m_mid],
        bundle["pos_idx"][m_mid], n_mid, bundle["valid"][m_mid]
    )
    late_m = compute_offline_regret_metrics(
        bundle["eq"][m_late], patch[m_late], bundle["as_wp"][m_late], bundle["as_dsp"][m_late],
        bundle["pos_idx"][m_late] - n_mid, n_late, bundle["valid"][m_late]
    )
    return {"all": all_m, "mid_bag_ge8": mid_m, "late_bag_0_7": late_m}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Step 3b unified discovery & Pareto curve.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--eval-pairs", type=int, default=2000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-k", type=int, default=20)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tr = _load_combined(args.data_dir, "train")
    va = _load_combined(args.data_dir, "val")
    feat_names = tr["feat_names"]
    active_names = [fn for fn in feat_names if fn not in EXCLUDE_CTX]
    active_idx = [feat_names.index(fn) for fn in active_names]

    X_tr = tr["X"][:, active_idx]
    X_va = va["X"][:, active_idx]
    print(f"Loaded combined TRAIN={tr['n_pos_total']:,} pos ({X_tr.shape}), VAL={va['n_pos_total']:,} pos ({X_va.shape})", flush=True)

    # 1. All-active WP-regret upper bound
    w_all = optimize_weights_wp_regret(
        X_tr, tr["eq"], tr["as_wp"], tr["pos_idx"], tr["valid"], tr["n_pos_total"],
        temp=1.2, l2_reg=2e-5, steps=120,
    )
    all_off = _eval_split_offline(va, X_va @ w_all)
    print("\n=== All-121 Coordinate-Free Primitives (WP-Regret Opt on TRAIN) ===", flush=True)
    for k, m in all_off.items():
        print(f"  VAL {k:14s}: WP_rec={m['wp_regret_recovery']*100:5.2f}%, SP_rec={m['sp_regret_recovery']*100:5.2f}%, agreeAS={m['agree_as_cyborg']*100:5.2f}%, flipPrec={m['flip_precision_wp']*100:5.2f}%", flush=True)

    # Rank all features by standardized impact on TRAIN
    stds = np.maximum(X_va[va["valid"]].std(axis=0), 1e-4)
    imp = sorted(
        [(float(abs(w_all[j]) * stds[j]), j, active_names[j], float(w_all[j])) for j in range(len(active_names))],
        reverse=True,
    )
    print("\n=== Top 30 Features by Standardized WP-Regret Impact ===", flush=True)
    for sc, j, fn, w in imp[:30]:
        print(f"  {fn:30s} w={w:+8.4f} imp={sc:.3f}", flush=True)

    # 2. Greedy Forward Selection (1..max_k) maximizing VAL WP-regret reduction
    # Shortlist top-18 remaining by all-feature impact + gradient at current w on TRAIN!
    print(f"\n=== Greedy Forward Selection (1..{args.max_k}) ===", flush=True)
    selected: list[int] = []
    remaining = list(range(len(active_names)))
    trace = []

    # Prepare GPU tensors once for fast gradient-based shortlisting on TRAIN
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_v = X_tr[tr["valid"]]
    std_tr = np.maximum(X_tr_v.std(axis=0), 1e-4).astype(np.float32)
    X_tr_norm_t = torch.from_numpy((X_tr_v / std_tr[None, :]).astype(np.float32)).to(dev)
    eq_tr_t = torch.from_numpy(tr["eq"][tr["valid"]].astype(np.float32)).to(dev)
    wp_tr_t = torch.from_numpy(tr["as_wp"][tr["valid"]].astype(np.float32)).to(dev)
    p_tr_t = torch.from_numpy(tr["pos_idx"][tr["valid"]].astype(np.int64)).to(dev)
    n_pos_tr = tr["n_pos_total"]
    max_wp_p = torch.full((n_pos_tr,), -1.0, device=dev, dtype=torch.float32)
    max_wp_p.scatter_reduce_(0, p_tr_t, wp_tr_t, reduce="amax", include_self=True)
    regret_tr_t = max_wp_p[p_tr_t] - wp_tr_t
    has_pos = (max_wp_p >= 0.0).float().sum().clamp(min=1.0)

    cur_w_full = np.zeros((len(active_names),), dtype=np.float32)

    for step_k in range(1, args.max_k + 1):
        # Compute exact gradient of TRAIN WP-regret loss w.r.t. ALL remaining features at current solution!
        w_t = torch.from_numpy((cur_w_full * std_tr).astype(np.float32)).to(dev).requires_grad_(True)
        u = (eq_tr_t + X_tr_norm_t @ w_t) / 1.2
        u_max = torch.full((n_pos_tr,), -1e30, device=dev, dtype=torch.float32)
        u_max.scatter_reduce_(0, p_tr_t, u, reduce="amax", include_self=True)
        e_u = torch.exp((u - u_max[p_tr_t]).clamp(min=-40.0, max=0.0))
        z = torch.zeros((n_pos_tr,), device=dev, dtype=torch.float32)
        z.scatter_add_(0, p_tr_t, e_u)
        prob = e_u / z[p_tr_t].clamp(min=1e-12)
        loss = (prob * regret_tr_t).sum() / has_pos
        loss.backward()
        grad_abs = w_t.grad.abs().detach().cpu().numpy()

        # Shortlist top-10 by TRAIN gradient magnitude + top-4 remaining by all-121 impact
        rem_by_grad = sorted(remaining, key=lambda idx: -float(grad_abs[idx]))
        shortlist = rem_by_grad[:10]
        for _, idx_i, _, _ in imp:
            if idx_i in remaining and idx_i not in shortlist:
                shortlist.append(idx_i)
                if len(shortlist) >= 14:
                    break

        best_cand = -1
        best_reg = 1e9
        best_w = None
        best_off = None
        for cand_i in shortlist:
            trial = selected + [cand_i]
            wt = optimize_weights_wp_regret(
                X_tr[:, trial], tr["eq"], tr["as_wp"], tr["pos_idx"], tr["valid"], tr["n_pos_total"],
                temp=1.2, l2_reg=2e-5, steps=60,
            )
            off_m = _eval_split_offline(va, X_va[:, trial] @ wt)
            if off_m["all"]["cyborg_wp_regret_pct"] < best_reg:
                best_reg = off_m["all"]["cyborg_wp_regret_pct"]
                best_cand = cand_i
                best_w = wt
                best_off = off_m

        selected.append(best_cand)
        remaining.remove(best_cand)
        assert best_w is not None and best_off is not None
        cur_w_full[:] = 0.0
        for ii, wv in zip(selected, best_w):
            cur_w_full[ii] = wv

        rec = {
            "k": step_k,
            "added": active_names[best_cand],
            "features": [active_names[i] for i in selected],
            "weights": {active_names[i]: round(float(w), 4) for i, w in zip(selected, best_w)},
            "val_offline": best_off,
        }
        trace.append(rec)
        print(
            f"  k={step_k:2d} +{active_names[best_cand]:28s} | "
            f"ALL WP_rec={best_off['all']['wp_regret_recovery']*100:5.2f}% "
            f"(mid={best_off['mid_bag_ge8']['wp_regret_recovery']*100:5.2f}%, "
            f"late={best_off['late_bag_0_7']['wp_regret_recovery']*100:5.2f}%) "
            f"agree={best_off['all']['agree_as_cyborg']*100:5.2f}%",
            flush=True,
        )

    # 3. Closed-loop VAL Arena Pareto Curve (k = 1, 3, 5, 10, 15, 20 + all-121 ceiling)
    print(f"\n=== Closed-Loop VAL Arena Pareto Curve (VAL_SEED={VAL_SEED}, {args.eval_pairs} pairs) ===", flush=True)
    pareto_arena = {}
    t_map = {r["k"]: r for r in trace}
    for k in [1, 3, 5, 10, 15, 20]:
        if k not in t_map:
            continue
        s = evaluate_cyborg_vs_hasty(
            mode="primitives",
            weights_dict=t_map[k]["weights"],
            num_pairs=args.eval_pairs,
            master_seed=VAL_SEED,
            top_k=24,
            min_bag_apply=0,
            num_workers=args.workers,
        )
        gap_rec = (s.win_rate - 0.50) / 0.0827 * 100.0
        print(
            f"  k={k:2d}: WR={s.win_rate*100:.2f}% ± {1.96*s.win_rate_se*100:.2f}% "
            f"(gap_rec={gap_rec:.1f}%), spread={s.mean_spread:+.2f} ± {1.96*s.mean_spread_se:.2f}, "
            f"exch={s.behavior.exchange_rate*100:.2f}%, bingo={s.behavior.bingo_rate*100:.2f}% ({s.elapsed_sec:.1f}s)",
            flush=True,
        )
        pareto_arena[str(k)] = s.to_dict(split="val", seed=VAL_SEED)

    w_all_dict = {fn: float(w) for fn, w in zip(active_names, w_all)}
    s_all = evaluate_cyborg_vs_hasty(
        mode="primitives",
        weights_dict=w_all_dict,
        num_pairs=args.eval_pairs,
        master_seed=VAL_SEED,
        top_k=24,
        min_bag_apply=0,
        num_workers=args.workers,
    )
    print(
        f"  ALL(121): WR={s_all.win_rate*100:.2f}% ± {1.96*s_all.win_rate_se*100:.2f}% "
        f"(gap_rec={(s_all.win_rate-0.50)/0.0827*100:.1f}%), spread={s_all.mean_spread:+.2f} ± {1.96*s_all.mean_spread_se:.2f}",
        flush=True,
    )
    pareto_arena["all_121"] = s_all.to_dict(split="val", seed=VAL_SEED)

    out = {
        "all_121_val_offline": all_off,
        "top_30_impact": [{"feature": fn, "weight": round(w, 4), "impact": round(sc, 4)} for sc, _, fn, w in imp[:30]],
        "forward_selection": trace,
        "val_arena_pareto": pareto_arena,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = args.out_dir / "step3b_unified_pareto.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 3b unified Pareto results -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
