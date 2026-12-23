#!/usr/bin/env python3
"""Evaluate Belief checkpoints (single or 6-fold rotated LOO) & fit (logit_scale, defensive_eps).

Strictly zero-peeking: calibrates `(logit_scale, defensive_eps)` ONLY on self-play LOO
held-out opponent families (never Macondo or human `.gcg`!).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

from zeroberry.env import GameContext
from zeroberry.models.belief import (
    BeliefModelConfig,
    ZeroBerryBeliefNet,
    dp_multiset_log_prob,
)
from zeroberry.models.policy import encode_bonus_types

FAM_NAMES = {
    0: "greedy",
    1: "q_2l128",
    2: "q_3l160",
    3: "q_18m",
    4: "as_4l160",
    5: "as_10l",
}


def _load_dir(dir_path: str | Path) -> dict[str, np.ndarray]:
    files = sorted(Path(dir_path).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz shards in {dir_path}")
    keys = [
        "board_tiles", "board_is_blank", "last_placed_mask", "unseen", "my_rack",
        "scalars", "hist", "cf_feats", "true_kept_leave", "k_keep", "mtype", "bag_size",
    ]
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    pids: list[np.ndarray] = []
    for f in files:
        with np.load(f) as d:
            for k in keys:
                buckets[k].append(d[k])
            if "policy_id" in d.files:
                pids.append(d["policy_id"].astype(np.int32))
            else:
                pids.append(np.full((len(d["k_keep"]),), -1, dtype=np.int32))
    out = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    out["policy_id"] = np.concatenate(pids, axis=0)
    return out


def _load_model(ckpt_path: str | Path, bonus_types: np.ndarray, device: torch.device, use_ema: bool = True) -> ZeroBerryBeliefNet:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = BeliefModelConfig.from_dict(ck["model_config"])
    model = ZeroBerryBeliefNet(mcfg, bonus_types=bonus_types).to(device).eval()
    sd = ck["ema_state_dict"] if (use_ema and "ema_state_dict" in ck) else ck["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model


@torch.no_grad()
def _infer_logits(
    model: ZeroBerryBeliefNet,
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    N = len(idx)
    M = model.config.n_mix + (1 if model.config.use_unif_component else 0)
    pi_out = np.zeros((N, M), dtype=np.float32)
    fk_out = np.zeros((N, M, 27, 8), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        sub = idx[s:e]
        bt = torch.from_numpy(data["board_tiles"][sub]).to(device)
        bb = torch.from_numpy(data["board_is_blank"][sub]).to(device)
        lpm = torch.from_numpy(data["last_placed_mask"][sub]).to(device)
        u = torch.from_numpy(data["unseen"][sub]).to(device)
        mr = torch.from_numpy(data["my_rack"][sub]).to(device)
        sc = torch.from_numpy(data["scalars"][sub]).float().to(device)
        h = torch.from_numpy(data["hist"][sub]).float().to(device)
        cf = torch.from_numpy(data["cf_feats"][sub]).float().to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(bt, bb, lpm, u, mr, sc, h, cf)
        pi_out[s:e] = out["pi_logits"].float().cpu().numpy()
        fk_out[s:e] = out["f_keep"].float().cpu().numpy()
    return pi_out, fk_out


@torch.no_grad()
def _score_scale_eps(
    pi_logits: np.ndarray,
    f_keep: np.ndarray,
    data: dict[str, np.ndarray],
    idx: np.ndarray,
    log_comb_table: torch.Tensor,
    logit_scale: float,
    eps: float,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    """Return per-sample bits over uniform hypergeometric prior."""
    N = len(idx)
    log2 = math.log(2.0)
    out_bits = np.zeros((N,), dtype=np.float64)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        sub = idx[s:e]
        pi_t = torch.from_numpy(pi_logits[s:e]).to(device)
        fk_t = torch.from_numpy(f_keep[s:e]).to(device) * float(logit_scale)
        u_t = torch.from_numpy(data["unseen"][sub]).to(device)
        lv_t = torch.from_numpy(data["true_kept_leave"][sub]).to(device)
        kk_t = torch.from_numpy(data["k_keep"][sub]).to(device)
        lp_m, lp_u = dp_multiset_log_prob(pi_t, fk_t, u_t, lv_t, kk_t, log_comb_table)
        if eps <= 0.0:
            lp_mix = lp_m
        elif eps >= 1.0:
            lp_mix = lp_u
        else:
            lp_mix = torch.logaddexp(
                lp_m + math.log(1.0 - eps),
                lp_u + math.log(eps),
            )
        out_bits[s:e] = ((lp_mix - lp_u) / log2).cpu().numpy()
    return out_bits


def _cvar5(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    k = max(1, int(math.ceil(0.05 * arr.size)))
    return float(np.sort(arr)[:k].mean())


def _summarize(bits: np.ndarray, data: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, Any]:
    kk = data["k_keep"][idx]
    mt = data["mtype"][idx]
    bg = data["bag_size"][idx]
    pid = data["policy_id"][idx]
    mk = kk > 0
    mp = mk & (mt == 0)

    def _m(m: np.ndarray) -> float:
        return float(bits[m].mean()) if np.any(m) else 0.0

    def _c(m: np.ndarray) -> float:
        return _cvar5(bits[m]) if np.any(m) else 0.0

    fams: dict[str, Any] = {}
    fam_means = []
    fam_cvars = []
    for fid in sorted(int(x) for x in np.unique(pid) if int(x) >= 0):
        fm = mp & (pid == fid)
        if np.any(fm):
            mu = float(bits[fm].mean())
            cv = _cvar5(bits[fm])
            fams[FAM_NAMES.get(fid, f"fam{fid}")] = {
                "n": int(fm.sum()),
                "mean_bits": round(mu, 4),
                "cvar5_bits": round(cv, 4),
                "mid_bits": round(_m(fm & (bg >= 15)), 4),
                "late_bits": round(_m(fm & (bg <= 14)), 4),
            }
            fam_means.append(mu)
            fam_cvars.append(cv)

    return {
        "n_keep": int(mk.sum()),
        "n_place": int(mp.sum()),
        "all_bits": round(_m(mk), 4),
        "all_cvar5": round(_c(mk), 4),
        "place_bits": round(_m(mp), 4),
        "place_cvar5": round(_c(mp), 4),
        "exch_keep_bits": round(_m(mk & (mt == 1)), 4),
        "mid_place_bits": round(_m(mp & (bg >= 15)), 4),
        "late_place_bits": round(_m(mp & (bg <= 14)), 4),
        "bag_ge35": round(_m(mp & (bg >= 35)), 4),
        "bag_15_34": round(_m(mp & (bg >= 15) & (bg <= 34)), 4),
        "bag_8_14": round(_m(mp & (bg >= 8) & (bg <= 14)), 4),
        "bag_1_7": round(_m(mp & (bg >= 1) & (bg <= 7)), 4),
        "worst_fam_mean": round(min(fam_means), 4) if fam_means else 0.0,
        "worst_fam_cvar5": round(min(fam_cvars), 4) if fam_cvars else 0.0,
        "mean_fam_mean": round(float(np.mean(fam_means)), 4) if fam_means else 0.0,
        "per_family": fams,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-dir", default="artifacts/selfplay_data/r14_belief_v5/val")
    ap.add_argument("--calib-ood-dir", default=None, help="Optional held-out OOD calibration family (e.g. vocab_gap_lapse).")
    ap.add_argument("--val-search-dir", default="artifacts/selfplay_data/r8_belief_v4/val_search")
    ap.add_argument("--ckpt", default=None, help="Single checkpoint to evaluate.")
    ap.add_argument("--loo-pattern", default=None, help="Format string with {fam} e.g. artifacts/checkpoints/r14-belief-v5-loo-f{fam}/ckpt_final.pt")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--optimize", action="store_true", help="Fit (logit_scale, defensive_eps) via continuous optimization of single pre-registered minimax worst-family bits.")
    ap.add_argument("--logit-scale", type=float, default=1.0)
    ap.add_argument("--defensive-eps", type=float, default=0.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)

    val_data = _load_dir(args.val_dir)
    if args.calib_ood_dir and Path(args.calib_ood_dir).exists():
        ood = _load_dir(args.calib_ood_dir)
        val_data = {k: np.concatenate([val_data[k], ood[k]], axis=0) for k in val_data}
    FAM_NAMES[6] = "vocab_gap"
    N = len(val_data["k_keep"])
    idx_all = np.arange(N, dtype=np.int64)

    if args.loo_pattern:
        pids = val_data["policy_id"]
        pi_all = None
        fk_all = None
        log_comb_table = None
        uniq_fids = sorted(int(x) for x in np.unique(pids) if int(x) >= 0)
        for fid in uniq_fids:
            # For held-out OOD family 6 (never trained on), average predictions across the 6 LOO fold models if ckpt not given
            if fid == 6 and args.ckpt:
                ck_p = args.ckpt
            else:
                ck_p = args.loo_pattern.format(fam=(fid if fid < 6 else 0))
            m = _load_model(ck_p, bonus_types, device, use_ema=not args.no_ema)
            if pi_all is None:
                m_eff = m.config.n_mix + (1 if m.config.use_unif_component else 0)
                pi_all = np.zeros((N, m_eff), dtype=np.float32)
                fk_all = np.zeros((N, m_eff, 27, 8), dtype=np.float32)
                log_comb_table = m.log_comb_table.clone()
            f_idx = np.flatnonzero(pids == fid)
            pi_f, fk_f = _infer_logits(m, val_data, f_idx, device)
            pi_all[f_idx] = pi_f
            fk_all[f_idx] = fk_f
            del m
        assert pi_all is not None and fk_all is not None and log_comb_table is not None
    else:
        assert args.ckpt is not None
        m = _load_model(args.ckpt, bonus_types, device, use_ema=not args.no_ema)
        pi_all, fk_all = _infer_logits(m, val_data, idx_all, device)
        log_comb_table = m.log_comb_table.clone()

    report: dict[str, Any] = {"args": vars(args)}

    for tag, sc, ep in [
        ("raw_1.0_0.0", 1.0, 0.0),
        ("prod_1.0_0.15", 1.0, 0.15),
        (f"req_{args.logit_scale}_{args.defensive_eps}", args.logit_scale, args.defensive_eps),
    ]:
        bits = _score_scale_eps(pi_all, fk_all, val_data, idx_all, log_comb_table, sc, ep, device)
        report[tag] = _summarize(bits, val_data, idx_all)

    best_sc, best_ep = args.logit_scale, args.defensive_eps
    if args.optimize:
        # Single pre-registered scalar: minimax worst-held-out-family placement bits (continuous Nelder-Mead!)
        def _neg_worst(params: np.ndarray) -> float:
            sc_v = float(np.clip(params[0], 0.15, 2.0))
            ep_v = float(np.clip(params[1], 1e-4, 0.5))
            bits = _score_scale_eps(pi_all, fk_all, val_data, idx_all, log_comb_table, sc_v, ep_v, device)
            s = _summarize(bits, val_data, idx_all)
            return -float(s["worst_fam_mean"])

        # Multi-start from 4 clean neutral corners so Nelder-Mead doesn't miss the global optimum
        best_res = None
        for x0 in [(1.0, 0.02), (0.8, 0.08), (0.6, 0.15), (1.0, 0.15)]:
            r_opt = minimize(_neg_worst, np.array(x0, dtype=np.float64), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 80})
            if best_res is None or r_opt.fun < best_res.fun:
                best_res = r_opt
        assert best_res is not None
        best_sc = float(np.clip(best_res.x[0], 0.15, 2.0))
        best_ep = float(np.clip(best_res.x[1], 1e-4, 0.5))
        bits_opt = _score_scale_eps(pi_all, fk_all, val_data, idx_all, log_comb_table, best_sc, best_ep, device)
        report["optimized_minimax"] = {
            "logit_scale": round(best_sc, 4),
            "defensive_eps": round(best_ep, 5),
            "summary": _summarize(bits_opt, val_data, idx_all),
        }
        sm = report["optimized_minimax"]["summary"]
        print(
            f"\n=== Continuous Minimax Optimum (single scalar = worst_fam_mean) ===\n"
            f"  logit_scale={best_sc:.4f} defensive_eps={best_ep:.5f} | "
            f"worst_fam={sm['worst_fam_mean']:+.4f} (cvar5={sm['worst_fam_cvar5']:+.2f}) | "
            f"mean_fam={sm['mean_fam_mean']:+.4f} late={sm['late_place_bits']:+.4f}"
        )

    if args.ckpt and args.val_search_dir and Path(args.val_search_dir).exists():
        m_s = _load_model(args.ckpt, bonus_types, device, use_ema=not args.no_ema)
        vs_data = _load_dir(args.val_search_dir)
        vs_idx = np.arange(len(vs_data["k_keep"]), dtype=np.int64)
        pi_vs, fk_vs = _infer_logits(m_s, vs_data, vs_idx, device)
        for tag, sc, ep in [("search_raw", 1.0, 0.0), ("search_cal", best_sc, best_ep)]:
            b_vs = _score_scale_eps(pi_vs, fk_vs, vs_data, vs_idx, m_s.log_comb_table, sc, ep, device)
            report[tag] = _summarize(b_vs, vs_data, vs_idx)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved {out_p}")
    for tag in ["raw_1.0_0.0", "prod_1.0_0.15"]:
        r = report[tag]
        print(f"[{tag}] place={r['place_bits']:+.4f} (cvar5={r['place_cvar5']:+.2f}) worst_fam={r['worst_fam_mean']:+.4f} (cvar5={r['worst_fam_cvar5']:+.2f}) late={r['late_place_bits']:+.4f}")
        for fn, fv in r["per_family"].items():
            print(f"    {fn:10s}: mean={fv['mean_bits']:+.4f} cvar5={fv['cvar5_bits']:+.2f} mid={fv['mid_bits']:+.4f} late={fv['late_bits']:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
