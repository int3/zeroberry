#!/usr/bin/env python3
"""Step 3c: V3 Synthesis with fixed lead_pre variance control, exact hypergeometric expected
hook threat, disposal scarcity, explicit KLV2 phase calibration, deployment-matched H24 training,
and full phase decomposition + Pareto evaluation on VAL_SEED = 100_000.

Strictly trains on TRAIN (`seed >= 2_500_000`) and evaluates on VAL (`seed >= 2_600_000` / `VAL_SEED=100_000`).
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
from interp.discover import compute_offline_regret_metrics
from interp.eval_cyborg import evaluate_cyborg_vs_hasty
from interp.slices_and_baseline import extract_all_primitives_chunked

DATA_DIR = Path("artifacts/tmp/interp-pilot")
OUT_DIR = Path("runs/interp-pilot")


def optimize_weights_wp_regret_weighted(
    X_tr: np.ndarray,
    static_eq_tr: np.ndarray,
    as_wp_tr: np.ndarray,
    pos_idx_tr: np.ndarray,
    valid_tr: np.ndarray,
    n_pos_tr: int,
    pos_weights: np.ndarray | None = None,
    *,
    temp: float = 1.0,
    l2_reg: float = 2e-5,
    steps: int = 100,
    device: str = "cuda",
) -> np.ndarray:
    """Optimize linear weights `w` on TRAIN to minimize position-weighted expected ZeroBerry-WP regret
    over the deployment candidate set (HastyBot top-24!)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    X_v = X_tr[valid_tr]
    eq_v = static_eq_tr[valid_tr]
    wp_v = as_wp_tr[valid_tr]
    p_v = pos_idx_tr[valid_tr]

    # Within-position standard deviation for well-conditioned L-BFGS (per Astra P1!)
    std = np.maximum(X_v.std(axis=0), 1e-4).astype(np.float32)
    X_norm = (X_v / std[None, :]).astype(np.float32)

    X_t = torch.from_numpy(X_norm).to(dev)
    eq_t = torch.from_numpy(eq_v.astype(np.float32)).to(dev)
    wp_t = torch.from_numpy(wp_v.astype(np.float32)).to(dev)
    p_t = torch.from_numpy(p_v.astype(np.int64)).to(dev)

    max_wp_p = torch.full((n_pos_tr,), -1.0, device=dev, dtype=torch.float32)
    max_wp_p.scatter_reduce_(0, p_t, wp_t, reduce="amax", include_self=True)
    regret_t = max_wp_p[p_t] - wp_t

    if pos_weights is None:
        pw_t = torch.ones((n_pos_tr,), device=dev, dtype=torch.float32)
    else:
        pw_t = torch.from_numpy(pos_weights.astype(np.float32)).to(dev)
    active_p = (max_wp_p >= 0.0).float() * pw_t
    denom = active_p.sum().clamp(min=1.0)
    mv_pw = pw_t[p_t]

    w_param = torch.zeros((X_v.shape[1],), device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w_param], lr=0.8, max_iter=steps, history_size=20, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        u = (eq_t + X_t @ w_param) / temp
        u_max = torch.full((n_pos_tr,), -1e30, device=dev, dtype=torch.float32)
        u_max.scatter_reduce_(0, p_t, u, reduce="amax", include_self=True)
        e_u = torch.exp((u - u_max[p_t]).clamp(min=-40.0, max=0.0))
        z = torch.zeros((n_pos_tr,), device=dev, dtype=torch.float32)
        z.scatter_add_(0, p_t, e_u)
        prob = e_u / z[p_t].clamp(min=1e-12)
        loss = (prob * regret_t * mv_pw).sum() / denom + l2_reg * (w_param ** 2).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    return (w_param.detach().cpu().numpy() / std).astype(np.float32)


def _extract_if_needed(data_dir: Path, force: bool = False):
    mid_tr_p = data_dir / "features_v3_train.npz"
    mid_va_p = data_dir / "features_v3_val.npz"
    late_tr_p = data_dir / "late" / "features_v3_train.npz"
    late_va_p = data_dir / "late" / "features_v3_val.npz"
    if not force and all(p.exists() for p in (mid_tr_p, mid_va_p, late_tr_p, late_va_p)):
        print("Reusing cached v3 features.", flush=True)
        return
    with GameContext() as ctx, AfterstatePool(ctx, num_threads=16, initial_capacity=8192) as pool:
        for base, out_tr, out_va in [
            (data_dir, mid_tr_p, mid_va_p),
            (data_dir / "late", late_tr_p, late_va_p),
        ]:
            tr = dict(np.load(base / "train_dataset.npz"))
            va = dict(np.load(base / "val_dataset.npz"))
            fn, Xtr = extract_all_primitives_chunked(tr, ctx, pool)
            _, Xva = extract_all_primitives_chunked(va, ctx, pool)
            np.savez(out_tr, feat_names=np.array(fn), X=Xtr)
            np.savez(out_va, feat_names=np.array(fn), X=Xva)


def _load_bundle(data_dir: Path, split: str):
    mid_d = dict(np.load(data_dir / f"{split}_dataset.npz"))
    mid_f = np.load(data_dir / f"features_v3_{split}.npz", allow_pickle=False)
    late_d = dict(np.load(data_dir / "late" / f"{split}_dataset.npz"))
    late_f = np.load(data_dir / "late" / f"features_v3_{split}.npz", allow_pickle=False)

    feat_names = [str(x) for x in mid_f["feat_names"]]
    n_mid = int(mid_d["pos_scalars"].shape[0])
    n_late = int(late_d["pos_scalars"].shape[0])
    bag_late = late_d["pos_scalars"][:, 2]

    pos_idx = np.concatenate([mid_d["mv_pos_idx"], late_d["mv_pos_idx"] + n_mid])
    eq = np.concatenate([mid_d["mv_eq"], late_d["mv_eq"]])
    as_wp = np.concatenate([mid_d["mv_as_wp"], late_d["mv_as_wp"]])
    as_dsp = np.concatenate([mid_d["mv_as_dsp"], late_d["mv_as_dsp"]])
    as_opp = np.concatenate([mid_d["mv_as_opp"], late_d["mv_as_opp"]])
    mt = np.concatenate([mid_d["mv_type"], late_d["mv_type"]])
    in_h = np.concatenate([mid_d["mv_in_hasty"], late_d["mv_in_hasty"]]) > 0
    X = np.concatenate([mid_f["X"], late_f["X"]], axis=0)
    # Deployment-matched candidate mask: non-pass, finite static_equity, AND in HastyBot top-24!
    valid_h24 = (mt != 2) & np.isfinite(eq) & in_h
    valid_all = (mt != 2) & np.isfinite(eq)

    # Phase per position: 0=mid(>=8), 1=PEG(1..7), 2=EG(0)
    pos_phase = np.concatenate([
        np.zeros((n_mid,), dtype=np.int8),
        np.where(bag_late >= 1, 1, 2).astype(np.int8),
    ])
    mv_phase = pos_phase[pos_idx]

    return {
        "feat_names": feat_names,
        "X": X,
        "pos_idx": pos_idx,
        "eq": eq,
        "as_wp": as_wp,
        "as_dsp": as_dsp,
        "as_opp": as_opp,
        "valid_h24": valid_h24,
        "valid_all": valid_all,
        "pos_phase": pos_phase,
        "mv_phase": mv_phase,
        "n_mid": n_mid,
        "n_late": n_late,
        "n_total": n_mid + n_late,
    }


def _eval_phases(b: dict, patch: np.ndarray) -> dict[str, dict[str, float]]:
    out = {}
    # Full combined (H24 deployment set!)
    out["all_h24"] = compute_offline_regret_metrics(
        b["eq"], patch, b["as_wp"], b["as_dsp"], b["pos_idx"], b["n_total"], b["valid_h24"]
    )
    for pname, pid in [("mid_ge8", 0), ("peg_1_7", 1), ("eg_0", 2)]:
        m = b["mv_phase"] == pid
        # Remap pos_idx compactly
        p_raw = b["pos_idx"][m]
        p_ids = np.flatnonzero(b["pos_phase"] == pid)
        remap = np.full((b["n_total"],), -1, dtype=np.int32)
        remap[p_ids] = np.arange(p_ids.size, dtype=np.int32)
        out[pname] = compute_offline_regret_metrics(
            b["eq"][m], patch[m], b["as_wp"][m], b["as_dsp"][m],
            remap[p_raw], int(p_ids.size), b["valid_h24"][m]
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Step 3c v3 synthesis & closed-loop VAL arena eval.")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--eval-pairs", type=int, default=2000)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--force-extract", action="store_true")
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    _extract_if_needed(args.data_dir, force=args.force_extract)

    tr = _load_bundle(args.data_dir, "train")
    va = _load_bundle(args.data_dir, "val")
    feat_names = tr["feat_names"]
    X_tr, X_va = tr["X"], va["X"]
    print(f"Loaded v3: TRAIN={tr['n_total']:,} pos ({X_tr.shape}), VAL={va['n_total']:,} pos ({X_va.shape})", flush=True)

    # Natural game-turn weighting: midgame ~78% (~14 turns), PEG ~12% (~2.2 turns), EG ~10% (~1.8 turns)
    # In our combined TRAIN: mid=80k, PEG=~5k, EG=~7k -> upweight PEG by 2.5x and EG by 1.8x to match real game frequency!
    pw_tr = np.where(tr["pos_phase"] == 0, 1.0, np.where(tr["pos_phase"] == 1, 2.5, 1.8)).astype(np.float32)

    # 1. All-v3 WP-regret optimization strictly on deployment H24 candidates!
    w_all = optimize_weights_wp_regret_weighted(
        X_tr, tr["eq"], tr["as_wp"], tr["pos_idx"], tr["valid_h24"], tr["n_total"],
        pos_weights=pw_tr, temp=1.0, l2_reg=2e-5, steps=120,
    )
    off_all = _eval_phases(va, X_va @ w_all)
    print("\n=== ALL-v3 (127 coordinate-free primitives, fixed lead_pre, H24 deployment-matched) ===", flush=True)
    for k, m in off_all.items():
        print(f"  VAL {k:10s}: WP_rec={m['wp_regret_recovery']*100:5.2f}%, SP_rec={m['sp_regret_recovery']*100:5.2f}%, agreeAS={m['agree_as_cyborg']*100:5.2f}%, flipPrec={m['flip_precision_wp']*100:5.2f}%", flush=True)

    # Also check how well v3 predicts as_opp_reply_score on midgame VAL!
    from sklearn.linear_model import Ridge
    from interp.slices_and_baseline import demean_by_pos
    m_mid_tr = (tr["mv_phase"] == 0) & tr["valid_h24"]
    m_mid_va = (va["mv_phase"] == 0) & va["valid_h24"]
    X_opp_tr = demean_by_pos(X_tr[m_mid_tr], tr["pos_idx"][m_mid_tr], tr["n_mid"])
    y_opp_tr = demean_by_pos(tr["as_opp"][m_mid_tr], tr["pos_idx"][m_mid_tr], tr["n_mid"])
    X_opp_va = demean_by_pos(X_va[m_mid_va], va["pos_idx"][m_mid_va], va["n_mid"])
    y_opp_va = demean_by_pos(va["as_opp"][m_mid_va], va["pos_idx"][m_mid_va], va["n_mid"])
    r_opp = Ridge(alpha=500.0, fit_intercept=False).fit(X_opp_tr, y_opp_tr)
    pred_opp = X_opp_va @ r_opp.coef_.astype(np.float32)
    r2_opp = 1.0 - float(np.var(y_opp_va - pred_opp) / np.var(y_opp_va))
    print(f"  VAL Midgame as_opp_reply_score R² = {r2_opp:.4f} (std={y_opp_va.std():.3f} -> rmse={np.std(y_opp_va-pred_opp):.3f} pts)", flush=True)

    # Print top 25 features by WITHIN-POSITION standardized impact!
    X_va_dm = demean_by_pos(X_va[va["valid_h24"]], va["pos_idx"][va["valid_h24"]], va["n_total"])
    within_std = X_va_dm.std(axis=0)
    imp = sorted(
        [(float(abs(w_all[j]) * within_std[j]), j, feat_names[j], float(w_all[j]), float(within_std[j])) for j in range(len(feat_names))],
        reverse=True,
    )
    print("\n=== Top 30 Features by WITHIN-POSITION Standardized Impact (pts) ===", flush=True)
    for sc, j, fn, w, ws in imp[:30]:
        print(f"  {fn:30s} within_std={ws:6.3f} w={w:+8.4f} imp={sc:.3f}", flush=True)

    # 2. Greedy Forward Selection (1..20) with exact TRAIN gradient shortlisting & game-weighted VAL WP regret!
    print("\n=== Greedy Forward Selection (1..20, H24 deployment-matched) ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_v = X_tr[tr["valid_h24"]]
    std_tr = np.maximum(X_tr_v.std(axis=0), 1e-4).astype(np.float32)
    X_tr_norm_t = torch.from_numpy((X_tr_v / std_tr[None, :]).astype(np.float32)).to(dev)
    eq_tr_t = torch.from_numpy(tr["eq"][tr["valid_h24"]].astype(np.float32)).to(dev)
    wp_tr_t = torch.from_numpy(tr["as_wp"][tr["valid_h24"]].astype(np.float32)).to(dev)
    p_tr_t = torch.from_numpy(tr["pos_idx"][tr["valid_h24"]].astype(np.int64)).to(dev)
    pw_t = torch.from_numpy(pw_tr).to(dev)
    max_wp_p = torch.full((tr["n_total"],), -1.0, device=dev, dtype=torch.float32)
    max_wp_p.scatter_reduce_(0, p_tr_t, wp_tr_t, reduce="amax", include_self=True)
    regret_tr_t = max_wp_p[p_tr_t] - wp_tr_t
    mv_pw_t = pw_t[p_tr_t]
    denom_t = ((max_wp_p >= 0.0).float() * pw_t).sum().clamp(min=1.0)

    selected: list[int] = []
    remaining = list(range(len(feat_names)))
    cur_w_full = np.zeros((len(feat_names),), dtype=np.float32)
    trace = []

    for step_k in range(1, 21):
        w_t = torch.from_numpy((cur_w_full * std_tr).astype(np.float32)).to(dev).requires_grad_(True)
        u = (eq_tr_t + X_tr_norm_t @ w_t) / 1.0
        u_max = torch.full((tr["n_total"],), -1e30, device=dev, dtype=torch.float32)
        u_max.scatter_reduce_(0, p_tr_t, u, reduce="amax", include_self=True)
        e_u = torch.exp((u - u_max[p_tr_t]).clamp(min=-40.0, max=0.0))
        z = torch.zeros((tr["n_total"],), device=dev, dtype=torch.float32)
        z.scatter_add_(0, p_tr_t, e_u)
        prob = e_u / z[p_tr_t].clamp(min=1e-12)
        loss = (prob * regret_tr_t * mv_pw_t).sum() / denom_t
        loss.backward()
        grad_abs = w_t.grad.abs().detach().cpu().numpy()

        rem_by_grad = sorted(remaining, key=lambda idx: -float(grad_abs[idx]))
        shortlist = rem_by_grad[:10]
        for _, idx_i, _, _, _ in imp:
            if idx_i in remaining and idx_i not in shortlist:
                shortlist.append(idx_i)
                if len(shortlist) >= 14:
                    break

        best_cand = -1
        best_score = 1e9
        best_w = None
        best_off = None
        for cand_i in shortlist:
            trial = selected + [cand_i]
            wt = optimize_weights_wp_regret_weighted(
                X_tr[:, trial], tr["eq"], tr["as_wp"], tr["pos_idx"], tr["valid_h24"], tr["n_total"],
                pos_weights=pw_tr, temp=1.0, l2_reg=2e-5, steps=60,
            )
            off_m = _eval_phases(va, X_va[:, trial] @ wt)
            # Weighted VAL WP regret matching natural game turn proportions (0.78 mid + 0.12 PEG + 0.10 EG)
            obj_val = (
                0.78 * off_m["mid_ge8"]["cyborg_wp_regret_pct"]
                + 0.12 * off_m["peg_1_7"]["cyborg_wp_regret_pct"]
                + 0.10 * off_m["eg_0"]["cyborg_wp_regret_pct"]
            )
            if obj_val < best_score:
                best_score = obj_val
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
            "added": feat_names[best_cand],
            "features": [feat_names[i] for i in selected],
            "weights": {feat_names[i]: round(float(w), 4) for i, w in zip(selected, best_w)},
            "val_offline": best_off,
        }
        trace.append(rec)
        print(
            f"  k={step_k:2d} +{feat_names[best_cand]:28s} | "
            f"mid={best_off['mid_ge8']['wp_regret_recovery']*100:5.2f}% "
            f"peg={best_off['peg_1_7']['wp_regret_recovery']*100:5.2f}% "
            f"eg={best_off['eg_0']['wp_regret_recovery']*100:5.2f}% "
            f"all={best_off['all_h24']['wp_regret_recovery']*100:5.2f}%",
            flush=True,
        )

    # 3. Closed-Loop VAL Arena Evaluation (VAL_SEED=100_000, 2,000 pairs = 4,000 games!)
    print(f"\n=== Closed-Loop VAL Arena Evaluation (VAL_SEED={VAL_SEED}, {args.eval_pairs} pairs) ===", flush=True)
    arena = {}
    t_map = {r["k"]: r for r in trace}
    for k in [1, 3, 5, 10, 15, 20]:
        s = evaluate_cyborg_vs_hasty(
            mode="primitives",
            weights_dict=t_map[k]["weights"],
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
        arena[str(k)] = s.to_dict(split="val", seed=VAL_SEED)

    w_all_dict = {fn: float(w) for fn, w in zip(feat_names, w_all)}
    s_all = evaluate_cyborg_vs_hasty(
        mode="primitives",
        weights_dict=w_all_dict,
        num_pairs=args.eval_pairs,
        master_seed=VAL_SEED,
        top_k=32,
        min_bag_apply=0,
        num_workers=args.workers,
    )
    print(
        f"  ALL(v3): WR={s_all.win_rate*100:.2f}% ± {1.96*s_all.win_rate_se*100:.2f}% "
        f"(gap_rec={(s_all.win_rate-0.50)/0.0827*100:.1f}%), spread={s_all.mean_spread:+.2f} ± {1.96*s_all.mean_spread_se:.2f} "
        f"(pp/pt={(s_all.win_rate-0.5)*100/max(abs(s_all.mean_spread),0.01):.3f}), bingo={s_all.behavior.bingo_rate*100:.2f}%",
        flush=True,
    )
    arena["all_v3"] = s_all.to_dict(split="val", seed=VAL_SEED)

    out = {
        "all_v3_val_offline": off_all,
        "val_midgame_opp_reply_r2": round(r2_opp, 4),
        "top_30_within_pos_impact": [
            {"feature": fn, "weight": round(w, 4), "within_std": round(ws, 4), "impact": round(sc, 4)}
            for sc, _, fn, w, ws in imp[:30]
        ],
        "forward_selection": trace,
        "val_arena_pareto": arena,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = args.out_dir / "step3c_v3_pareto.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 3c v3 Pareto -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
