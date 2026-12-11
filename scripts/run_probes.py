#!/usr/bin/env python3
"""Linear concept-emergence probes across frozen checkpoints on held-out VAL_SEED positions.

Fits Ridge regression (R^2) and L2-regularized Logistic Regression (ROC-AUC) on frozen
trunk & Q-head representations across a checkpoint progression (including an untrained
random-init control), saving structured results to `runs/probes/emergence.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, MoveType, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types

# English vowels: A=1, E=5, I=9, O=15, U=21 (0=blank is neither vowel nor consonant)
VOWEL_IDS = np.array([1, 5, 9, 15, 21], dtype=np.int64)
CONSONANT_IDS = np.array(
    [i for i in range(1, 27) if i not in (1, 5, 9, 15, 21)], dtype=np.int64
)
S_ID = 19
BLANK_ID = 0


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC via Mann-Whitney U / rank sum (handles ties cleanly)."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for tied scores
    ranks = np.arange(1, len(s) + 1, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    pos_rank_sum = float(np.sum(ranks[y_sorted == 1]))
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_ridge_r2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[float, float, float]:
    """Fit standardized Ridge regression, choosing alpha via inner train split; return (val_r2, val_rmse, best_alpha)."""
    # Standardize features on training split only
    mu = x_train.mean(axis=0, keepdims=True)
    sd = x_train.std(axis=0, keepdims=True) + 1e-6
    xt = ((x_train - mu) / sd).astype(np.float64)
    xv = ((x_val - mu) / sd).astype(np.float64)
    yt = y_train.astype(np.float64)
    yv = y_val.astype(np.float64)
    y_mu = float(yt.mean())
    yt_c = yt - y_mu

    # 80/20 inner split of train for hyperparameter selection (never peek at x_val!)
    n_tr = xt.shape[0]
    cut = int(n_tr * 0.8)
    x_in_tr, y_in_tr = xt[:cut], yt_c[:cut]
    x_in_va, y_in_va = xt[cut:], yt_c[cut:]

    d = xt.shape[1]
    eye = np.eye(d, dtype=np.float64)
    xtx_in = x_in_tr.T @ x_in_tr
    xty_in = x_in_tr.T @ y_in_tr

    best_alpha = alphas[0]
    best_mse = float("inf")
    for a in alphas:
        w = np.linalg.solve(xtx_in + a * eye, xty_in)
        pred = x_in_va @ w
        mse = float(np.mean((pred - y_in_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = a

    w_full = np.linalg.solve(xt.T @ xt + best_alpha * eye, xt.T @ yt_c)
    pred_v = y_mu + xv @ w_full
    ss_res = float(np.sum((yv - pred_v) ** 2))
    ss_tot = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse = float(np.sqrt(ss_res / max(len(yv), 1)))
    return float(r2), rmse, float(best_alpha)


def _fit_logistic_auc(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    l2_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1),
) -> tuple[float, float]:
    """Fit L2-regularized linear logistic probe using L-BFGS; return (val_auc, best_l2)."""
    mu = x_train.mean(axis=0, keepdims=True)
    sd = x_train.std(axis=0, keepdims=True) + 1e-6
    xt = torch.from_numpy(((x_train - mu) / sd).astype(np.float32))
    xv = torch.from_numpy(((x_val - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.float32))

    cut = int(xt.shape[0] * 0.8)
    x_in_tr, y_in_tr = xt[:cut], yt[:cut]
    x_in_va, y_in_va = xt[cut:], y_train[cut:]

    def _train_one(x_tr: torch.Tensor, y_tr: torch.Tensor, l2: float) -> tuple[torch.Tensor, torch.Tensor]:
        d = x_tr.shape[1]
        w = torch.zeros((d,), dtype=torch.float32, requires_grad=True)
        b = torch.zeros((1,), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            logits = x_tr @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, y_tr) + 0.5 * l2 * (w @ w)
            loss.backward()
            return loss

        opt.step(closure)
        return w.detach(), b.detach()

    best_l2 = l2_grid[0]
    best_auc = -1.0
    for l2 in l2_grid:
        w, b = _train_one(x_in_tr, y_in_tr, l2)
        with torch.no_grad():
            sc = (x_in_va @ w + b).numpy()
        auc = _roc_auc(y_in_va, sc)
        if auc > best_auc:
            best_auc = auc
            best_l2 = l2

    w_f, b_f = _train_one(xt, yt, best_l2)
    with torch.no_grad():
        val_sc = (xv @ w_f + b_f).numpy()
    return _roc_auc(y_val, val_sc), float(best_l2)


def collect_val_probe_dataset(
    ctx: GameContext,
    num_games: int = 2000,
    samples_per_game: int = 5,
    seed_offset: int = 20000,
) -> dict[str, np.ndarray]:
    """Collect held-out probe positions from VAL_SEED HastyBot self-play games with ground-truth labels.

    NOTE: `klv_leave_value` is extracted ONLY as an evaluation probe label (never fed to models).
    """
    # Use VAL_SEED stream well past the first 10k confirm seeds, still strictly in VAL_SEED domain
    all_seeds = ctx.xoshiro_seeds(VAL_SEED, seed_offset + num_games)
    seeds = all_seeds[seed_offset : seed_offset + num_games]
    rng = np.random.default_rng(VAL_SEED + 777)

    # Pre-compute bonus grid for lane openness label
    is_tw_dw = ((ctx.word_mult >= 2).reshape(BOARD_SQUARES)).astype(np.uint8)

    records: list[dict[str, Any]] = []
    batch_size = 128

    with VecGameEnv(ctx, batch_size=batch_size, num_threads=20, include_diagnostics=True) as vec:
        for offset in range(0, num_games, batch_size):
            chunk = min(batch_size, num_games - offset)
            active = np.zeros((batch_size,), dtype=np.uint8)
            active[:chunk] = 1
            b_seeds = np.zeros((batch_size,), dtype=np.uint64)
            b_starts = np.zeros((batch_size,), dtype=np.int32)
            b_seeds[:chunk] = seeds[offset : offset + chunk]
            b_starts[:chunk] = (np.arange(offset, offset + chunk) & 1).astype(np.int32)

            vec.reset_paired(b_seeds, b_starts, env_mask=active)
            obs, csr = vec.observe_and_gen_csr(
                env_mask=active, sort_by_equity=True, sort_moves=True
            )

            # Store full per-game trajectory summaries so we can read t+1 (opp reply) and t+2 (my next turn!)
            ep_plies: list[list[dict[str, Any]]] = [[] for _ in range(chunk)]

            while True:
                live = (active == 1) & (obs.game_over == 0)
                if not np.any(live):
                    break
                live_envs = np.flatnonzero(live)
                offsets = csr.move_offsets
                actions = np.full((batch_size,), -1, dtype=np.int32)

                for env_i in live_envs:
                    lo = int(offsets[env_i])
                    hi = int(offsets[env_i + 1])
                    # Index 0 is HastyBot's best equity move (sort_by_equity=True, sort_moves=True)
                    best_f = lo
                    actions[env_i] = 0

                    # Also pick a random legal move for diverse Q-head leave-value probing
                    n_m = hi - lo
                    rand_local = int(rng.integers(0, n_m))
                    rand_f = lo + rand_local
                    # Use 50/50 HastyBot move vs random legal move for Q-head probe variety
                    probe_f = best_f if (len(ep_plies[env_i]) % 2 == 0) else rand_f

                    # Compute board openness: number of empty TW/DW anchor squares
                    bt = obs.board_tiles[env_i].reshape(BOARD_SQUARES)
                    anc_any = (
                        (obs.anchors[env_i, :, :, 0] | obs.anchors[env_i, :, :, 1]).reshape(BOARD_SQUARES)
                    )
                    open_bonus_anchors = int(np.sum((bt == 0) & (anc_any > 0) & (is_tw_dw > 0)))

                    # Does mover have a bingo available this turn?
                    has_bingo_now = int(np.any(csr.is_bingo[lo:hi] != 0))

                    # Played move stats (HastyBot's actual move)
                    played_score = int(csr.score[best_f])
                    played_bingo = int(csr.is_bingo[best_f])
                    played_klv = float(csr.klv_leave_value[best_f]) if csr.klv_leave_value is not None else 0.0

                    # Probed move fields (for Q-head leave probe)
                    probe_klv = float(csr.klv_leave_value[probe_f]) if csr.klv_leave_value is not None else 0.0
                    probe_leave = csr.leave_counts[probe_f].copy()

                    ep_plies[env_i].append(
                        {
                            "board_tiles": bt.copy(),
                            "board_is_blank": obs.board_is_blank[env_i].reshape(BOARD_SQUARES).copy(),
                            "cross_sets": obs.cross_sets[env_i].reshape(BOARD_SQUARES, 2).astype(np.int32, copy=True),
                            "cross_scores": obs.cross_scores[env_i].reshape(BOARD_SQUARES, 2).astype(np.int16, copy=True),
                            "anchors": obs.anchors[env_i].reshape(BOARD_SQUARES, 2).copy(),
                            "my_rack": obs.my_rack[env_i].copy(),
                            "unseen_counts": obs.unseen_counts[env_i].copy(),
                            "scalars": obs.scalars[env_i, :6].astype(np.int16, copy=True),
                            # Probed candidate move (for Q-head probe)
                            "move_type": np.uint8(csr.move_type[probe_f]),
                            "row": np.uint8(csr.row[probe_f]),
                            "col": np.uint8(csr.col[probe_f]),
                            "dir": np.uint8(csr.dir[probe_f]),
                            "tiles_length": np.uint8(csr.tiles_length[probe_f]),
                            "tiles_played": np.uint8(csr.tiles_played[probe_f]),
                            "tiles": csr.tiles[probe_f].copy(),
                            "tile_is_blank": csr.tile_is_blank[probe_f].copy(),
                            "score": np.int16(csr.score[probe_f]),
                            "leave_counts": probe_leave,
                            "is_bingo": np.uint8(csr.is_bingo[probe_f]),
                            # Labels
                            "played_score": played_score,
                            "played_bingo": played_bingo,
                            "played_klv": played_klv,
                            "probe_klv": probe_klv,
                            "has_bingo_now": has_bingo_now,
                            "open_bonus_anchors": open_bonus_anchors,
                        }
                    )

                obs, csr = vec.step_obs_gen_csr(
                    move_indices=actions,
                    auto_reply_policy=Policy.NONE,
                    env_mask=live.astype(np.uint8),
                    sort_by_equity=True,
                    sort_moves=True,
                )

            # Sample `samples_per_game` plies with valid t+1 (opp reply) and t+2 (my next turn)
            for env_i in range(chunk):
                traj = ep_plies[env_i]
                max_t = len(traj) - 2  # ensure both t+1 and t+2 exist!
                if max_t <= 1:
                    continue
                k = min(samples_per_game, max_t)
                chosen_ts = rng.choice(max_t, size=k, replace=False)
                for t in chosen_ts:
                    cur = traj[int(t)]
                    opp_next = traj[int(t) + 1]
                    my_next = traj[int(t) + 2]

                    leave = cur["leave_counts"]
                    l_vowels = int(leave[VOWEL_IDS].sum())
                    l_cons = int(leave[CONSONANT_IDS].sum())
                    l_s_blank = int(leave[S_ID] + leave[BLANK_ID])

                    rack = cur["my_rack"]
                    r_vowels = int(rack[VOWEL_IDS].sum())
                    r_cons = int(rack[CONSONANT_IDS].sum())
                    r_s_blank = int(rack[S_ID] + rack[BLANK_ID])

                    cur["opp_next_score"] = int(opp_next["played_score"])
                    cur["opp_high_reply"] = int(opp_next["played_score"] >= 40)
                    cur["my_next_turn_bingo"] = int(my_next["played_bingo"])
                    cur["my_next_has_bingo"] = int(my_next["has_bingo_now"])
                    cur["leave_vc_imbalance"] = abs(l_vowels - l_cons)
                    cur["leave_has_s_or_blank"] = int(l_s_blank > 0)
                    cur["rack_vc_imbalance"] = abs(r_vowels - r_cons)
                    cur["rack_s_blank_count"] = r_s_blank
                    records.append(cur)

    n = len(records)
    out: dict[str, np.ndarray] = {}
    for k in records[0]:
        out[k] = np.stack([r[k] for r in records], axis=0)
    print(f"[probes] Collected {n:,} held-out VAL_SEED positions from {num_games:,} games", flush=True)
    return out


@torch.inference_mode()
def extract_features(
    model: ZeroBerryQNet,
    data: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen pre-move trunk `[N, 2*d_model]` (CLS + mean board) and Q-head `h32` `[N, d_q_hidden]`."""
    model = model.to(device).eval()
    n = int(data["board_tiles"].shape[0])
    trunk_feats: list[np.ndarray] = []
    q_feats: list[np.ndarray] = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        b_t = {
            k: torch.from_numpy(np.ascontiguousarray(data[k][s:e])).to(device)
            for k in (
                "board_tiles", "board_is_blank", "cross_sets", "cross_scores",
                "anchors", "my_rack", "unseen_counts", "scalars",
                "move_type", "row", "col", "dir", "tiles_length", "tiles_played",
                "tiles", "tile_is_blank", "score", "leave_counts", "is_bingo",
            )
        }
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            x = model.encode_trunk(
                board_tiles=b_t["board_tiles"],
                board_is_blank=b_t["board_is_blank"],
                cross_sets=b_t["cross_sets"],
                cross_scores=b_t["cross_scores"],
                anchors=b_t["anchors"],
                my_rack=b_t["my_rack"],
                unseen_counts=b_t["unseen_counts"],
                scalars=b_t["scalars"],
            )
            cls_tok = x[:, 0, :].float()
            sq_mean_tok = x[:, 1 : 1 + BOARD_SQUARES, :].float().mean(dim=1)
            trunk_feats.append(torch.cat([cls_tok, sq_mean_tok], dim=-1).cpu().numpy())

            # Also extract Q-head penultimate hidden representation h32 for candidate move
            sq_tok = x[:, 1 : 1 + BOARD_SQUARES, :]
            cls_h = model.q_cls_fc1(x[:, 0, :])
            sq_q = model.sq_q_proj(sq_tok)
            tile_ctx = model.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])
            sq_perim = model.sq_perim_proj(sq_tok) if model.sq_perim_proj is not None else None
            board_empty = (
                (b_t["board_tiles"].reshape(e - s, BOARD_SQUARES) == 0)
                if model.sq_perim_proj is not None
                else None
            )
            env_idx = torch.arange(e - s, device=device, dtype=torch.long)
            cur_lead = b_t["scalars"][:, 0].float() - b_t["scalars"][:, 1].float()
            _, _, h32 = model._score_moves_chunk_with_h32(
                cls_out=cls_h,
                sq_q=sq_q,
                tile_ctx=tile_ctx,
                move_env_idx=env_idx,
                move_type=b_t["move_type"],
                row=b_t["row"],
                col=b_t["col"],
                dir_=b_t["dir"],
                tiles_length=b_t["tiles_length"],
                tiles_played=b_t["tiles_played"],
                tiles=b_t["tiles"],
                tile_is_blank=b_t["tile_is_blank"],
                score=b_t["score"],
                leave_counts=b_t["leave_counts"],
                is_bingo=b_t["is_bingo"],
                cur_lead=cur_lead,
                sq_perim=sq_perim,
                board_empty=board_empty,
            )
            q_feats.append(h32.cpu().numpy())

    return np.concatenate(trunk_feats, axis=0), np.concatenate(q_feats, axis=0)


def run_probes_on_checkpoint(
    label: str,
    ckpt_path: Path | None,
    data: dict[str, np.ndarray],
    ctx: GameContext,
    device: torch.device,
    train_frac: float = 0.75,
) -> dict[str, Any]:
    """Load checkpoint (or random init if ckpt_path is None) and fit all emergence probes."""
    t0 = time.perf_counter()
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    meta: dict[str, Any] = {"label": label, "checkpoint": str(ckpt_path) if ckpt_path else "random_init"}

    if ckpt_path is None:
        torch.manual_seed(0)
        model = ZeroBerryQNet(
            config=ModelConfig(residual_spread=True),
            bonus_types=bonus_types,
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        )
        meta.update({"run_id": "random_init", "rung": 0, "gen": 0, "step": 0})
    else:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        mcfg = ModelConfig.from_dict(payload["model_config"])
        model = ZeroBerryQNet(
            config=mcfg,
            bonus_types=bonus_types,
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        )
        model.load_state_dict(payload["model_state_dict"])
        meta.update(
            {
                "run_id": payload.get("run_id", ckpt_path.parent.name),
                "rung": payload.get("rung", 1),
                "gen": payload.get("gen", 0),
                "step": payload.get("step", 0),
                "use_spatial_aux": mcfg.use_spatial_aux,
            }
        )

    trunk_x, q_x = extract_features(model, data, device=device)
    n = trunk_x.shape[0]
    cut = int(n * train_frac)

    probes: dict[str, Any] = {}

    # 1. KLV2 leave value (Q-head representation -> exact MAGPIE KLV2 value of candidate leave)
    r2, rmse, a = _fit_ridge_r2(q_x[:cut], data["probe_klv"][:cut], q_x[cut:], data["probe_klv"][cut:])
    probes["klv2_leave_r2"] = round(r2, 4)
    probes["klv2_leave_rmse"] = round(rmse, 3)

    # 2. KLV2 leave value of best equity play from pre-move trunk alone
    r2_tr, rmse_tr, _ = _fit_ridge_r2(trunk_x[:cut], data["played_klv"][:cut], trunk_x[cut:], data["played_klv"][cut:])
    probes["trunk_best_klv2_r2"] = round(r2_tr, 4)

    # 3. S/blank & vowel/consonant features (Q-head leave & trunk rack)
    auc_sb, _ = _fit_logistic_auc(q_x[:cut], data["leave_has_s_or_blank"][:cut], q_x[cut:], data["leave_has_s_or_blank"][cut:])
    probes["leave_s_blank_auc"] = round(auc_sb, 4)

    r2_vc, _, _ = _fit_ridge_r2(q_x[:cut], data["leave_vc_imbalance"][:cut], q_x[cut:], data["leave_vc_imbalance"][cut:])
    probes["leave_vc_balance_r2"] = round(r2_vc, 4)

    r2_rsb, _, _ = _fit_ridge_r2(trunk_x[:cut], data["rack_s_blank_count"][:cut], trunk_x[cut:], data["rack_s_blank_count"][cut:])
    probes["rack_s_blank_r2"] = round(r2_rsb, 4)

    r2_rvc, _, _ = _fit_ridge_r2(trunk_x[:cut], data["rack_vc_imbalance"][:cut], trunk_x[cut:], data["rack_vc_imbalance"][cut:])
    probes["rack_vc_balance_r2"] = round(r2_rvc, 4)

    # 4. Next-turn bingo AUC (does mover play a bingo on ply t+2, AND current-turn bingo availability)
    auc_nb, _ = _fit_logistic_auc(trunk_x[:cut], data["my_next_turn_bingo"][:cut], trunk_x[cut:], data["my_next_turn_bingo"][cut:])
    probes["next_turn_bingo_auc"] = round(auc_nb, 4)

    auc_hb, _ = _fit_logistic_auc(trunk_x[:cut], data["has_bingo_now"][:cut], trunk_x[cut:], data["has_bingo_now"][cut:])
    probes["current_has_bingo_auc"] = round(auc_hb, 4)

    # 5. Opponent next-turn score & defense (high reply >= 40 pts, lane openness)
    r2_opp, rmse_opp, _ = _fit_ridge_r2(trunk_x[:cut], data["opp_next_score"][:cut], trunk_x[cut:], data["opp_next_score"][cut:])
    probes["opp_next_score_r2"] = round(r2_opp, 4)
    probes["opp_next_score_rmse"] = round(rmse_opp, 3)

    auc_opp_hi, _ = _fit_logistic_auc(trunk_x[:cut], data["opp_high_reply"][:cut], trunk_x[cut:], data["opp_high_reply"][cut:])
    probes["opp_high_reply_auc"] = round(auc_opp_hi, 4)

    r2_open, _, _ = _fit_ridge_r2(trunk_x[:cut], data["open_bonus_anchors"][:cut], trunk_x[cut:], data["open_bonus_anchors"][cut:])
    probes["lane_openness_r2"] = round(r2_open, 4)

    dt = time.perf_counter() - t0
    print(
        f"[probe] {label:24s} | klv2_R2={probes['klv2_leave_r2']:.3f} "
        f"vc_R2={probes['leave_vc_balance_r2']:.3f} s/bl_AUC={probes['leave_s_blank_auc']:.3f} "
        f"next_bingo_AUC={probes['next_turn_bingo_auc']:.3f} "
        f"opp_score_R2={probes['opp_next_score_r2']:.3f} opp_40+_AUC={probes['opp_high_reply_auc']:.3f} "
        f"({dt:.1f}s)",
        flush=True,
    )
    meta["probes"] = probes
    meta["elapsed_sec"] = round(dt, 2)
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit linear concept-emergence probes across checkpoints.")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="List of `label=path` entries (use `random_init=NONE` for untrained baseline).",
    )
    p.add_argument("--num-games", type=int, default=2000)
    p.add_argument("--samples-per-game", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("runs/probes/emergence.json"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        data = collect_val_probe_dataset(
            ctx,
            num_games=args.num_games,
            samples_per_game=args.samples_per_game,
        )
        results: list[dict[str, Any]] = []
        for spec in args.checkpoints:
            if "=" not in spec:
                raise ValueError(f"Expected label=path, got {spec!r}")
            label, path_str = spec.split("=", 1)
            ckpt = None if path_str.upper() == "NONE" else Path(path_str)
            if ckpt is not None and not ckpt.exists():
                print(f"[warn] Skipping missing checkpoint {ckpt}", flush=True)
                continue
            results.append(run_probes_on_checkpoint(label, ckpt, data, ctx, device))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "val_seed": VAL_SEED,
        "num_positions": int(data["board_tiles"].shape[0]),
        "train_positions": int(data["board_tiles"].shape[0] * 0.75),
        "val_positions": int(data["board_tiles"].shape[0] - int(data["board_tiles"].shape[0] * 0.75)),
        "checkpoints": results,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[probes] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
