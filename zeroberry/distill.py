"""Multi-move 2-ply CRN simulation distillation dataset, generator, and co-training loop.

Strictly zero-prior: generates multi-move `(s, a_1..a_K)` targets using ONLY crossword game rules
and our own neural Q(s, a) inside Common-Random-Number (CRN) 2-ply rollouts, then distills
those ultra-low-variance pointwise + within-state pairwise targets back into our single-
forward-pass `ZeroBerryQNet` while co-training on real-game replay shards to prevent OOD
overestimation and preserve spatial auxiliary representations.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
import yaml

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, MOVE_MAX_TILES, Policy, repo_root
from zeroberry.crn_sim import CRN2PlyEvaluator
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED, evaluate_python_policy_paired_csr, train_seed_for
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import (
    ModelConfig,
    ZeroBerryQNet,
    compute_opp_reply_score_loss,
    compute_rank_score_from_wp,
    compute_spatial_aux_losses,
    encode_bonus_types,
    get_transpose_sq_perm,
    transpose_batch_torch,
)
from zeroberry.replay import InMemoryReplayDataset
from zeroberry.train import (
    _ModelEMA,
    _cosine_lr,
    _save_checkpoint,
    git_short_sha,
    init_wandb_safe,
)


def sim_distill_fields(top_k: int) -> dict[str, tuple[tuple[int, ...], Any]]:
    k = int(top_k)
    return {
        # Pre-move public observation
        "board_tiles": ((BOARD_SQUARES,), np.uint8),
        "board_is_blank": ((BOARD_SQUARES,), np.uint8),
        "cross_sets": ((BOARD_SQUARES, 2), np.uint32),
        "cross_scores": ((BOARD_SQUARES, 2), np.int16),
        "anchors": ((BOARD_SQUARES, 2), np.uint8),
        "my_rack": ((ALPHABET_SIZE,), np.uint8),
        "unseen_counts": ((ALPHABET_SIZE,), np.uint8),
        "scalars": ((6,), np.int16),
        # K candidate moves
        "num_cands": ((), np.uint8),
        "move_type": ((k,), np.uint8),
        "row": ((k,), np.uint8),
        "col": ((k,), np.uint8),
        "dir": ((k,), np.uint8),
        "tiles_length": ((k,), np.uint8),
        "tiles_played": ((k,), np.uint8),
        "tiles": ((k, MOVE_MAX_TILES), np.uint8),
        "tile_is_blank": ((k, MOVE_MAX_TILES), np.uint8),
        "score": ((k,), np.int16),
        "leave_counts": ((k, ALPHABET_SIZE), np.uint8),
        "is_bingo": ((k,), np.uint8),
        # 2-ply CRN targets & uncertainty moments per candidate
        "sim_spread": ((k,), np.float32),
        "sim_wdl": ((k, 3), np.float32),
        "sim_opp_reply_score": ((k,), np.float32),
        "sim_has_opp_reply": ((k,), np.float32),
        "sim_spread_std": ((k,), np.float32),
        "sim_diff_se": ((k,), np.float32),
        "sim_terminal_frac": ((k,), np.float32),
    }


class SimDistillShardWriter:
    """Buffers multi-move CRN distillation states and flushes uncompressed `.npz` shards."""

    def __init__(
        self,
        out_dir: Path | str,
        top_k: int = 8,
        shard_size: int = 50_000,
        prefix: str = "simdistill",
        metadata: dict[str, int] | None = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.top_k = int(top_k)
        self.shard_size = int(shard_size)
        self.prefix = str(prefix)
        self.metadata = dict(metadata) if metadata else {}
        self._fields = sim_distill_fields(self.top_k)
        self.shard_paths: list[Path] = []
        self.total_written = 0
        self._pos = 0
        self._bufs: dict[str, np.ndarray] = {
            name: np.empty((self.shard_size, *shape), dtype=dtype)
            for name, (shape, dtype) in self._fields.items()
        }

    def add_batch(self, batch: dict[str, np.ndarray]) -> None:
        n_in = int(batch["num_cands"].shape[0])
        src = 0
        while src < n_in:
            space = self.shard_size - self._pos
            take = min(space, n_in - src)
            dst0 = self._pos
            dst1 = dst0 + take
            for name in self._fields:
                self._bufs[name][dst0:dst1] = batch[name][src : src + take]
            self._pos = dst1
            src += take
            if self._pos >= self.shard_size:
                self.flush()

    def flush(self) -> Path | None:
        if self._pos == 0:
            return None
        n = self._pos
        shard_idx = len(self.shard_paths)
        path = self.out_dir / f"{self.prefix}_{shard_idx:04d}.npz"
        tmp_path = self.out_dir / f".{self.prefix}_{shard_idx:04d}.tmp.npz"
        payload = {name: arr[:n] for name, arr in self._bufs.items()}
        for mk, mv in self.metadata.items():
            payload[f"meta_{mk}"] = np.asarray(mv, dtype=np.int32)
        np.savez(tmp_path, **payload)
        tmp_path.replace(path)
        self.shard_paths.append(path)
        self.total_written += n
        self._pos = 0
        return path

    def close(self) -> list[Path]:
        self.flush()
        return list(self.shard_paths)


class InMemorySimDistillDataset:
    """Loads multi-move CRN distillation shards into contiguous RAM or GPU unified memory."""

    def __init__(
        self,
        shard_paths: list[Path | str],
        max_samples: int | None = None,
        device: str | torch.device | None = None,
        subsample_seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        paths = [Path(p) for p in shard_paths]
        if not paths:
            raise ValueError("No distillation shard paths provided")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")

        with np.load(paths[0]) as z0:
            self.top_k = int(z0["move_type"].shape[1])
        fields = sim_distill_fields(self.top_k)
        keys = list(fields.keys())
        optional_zero_keys = {"sim_spread_std", "sim_diff_se", "sim_terminal_frac"}

        counts: list[int] = []
        meta_seen: dict[str, set[int]] = {}
        for p in paths:
            with np.load(p) as z:
                if int(z["move_type"].shape[1]) != self.top_k:
                    raise ValueError(f"Shard {p} has K={z['move_type'].shape[1]} != {self.top_k}")
                counts.append(int(z["num_cands"].shape[0]))
                for zk in z.files:
                    if zk.startswith("meta_"):
                        meta_seen.setdefault(zk[5:], set()).add(int(np.asarray(z[zk]).item()))
        self.shard_metadata: dict[str, list[int]] = {
            mk: sorted(vals) for mk, vals in meta_seen.items()
        }
        total_avail = sum(counts)
        if max_samples is not None and total_avail > max_samples:
            rng = np.random.default_rng(subsample_seed)
            keep_global = np.sort(rng.choice(total_avail, size=int(max_samples), replace=False))
            total_global = int(max_samples)
        else:
            keep_global = None
            total_global = total_avail

        # Balanced disjoint DDP rank-sharding: each rank holds 1/world_size in RAM/HBM
        # and each nominal epoch covers 100% of unique states across ranks.
        if world_size > 1:
            if keep_global is None:
                keep_rank = np.arange(rank, total_global, world_size, dtype=np.int64)
            else:
                keep_rank = keep_global[rank::world_size]
            total = int(keep_rank.size)
        else:
            keep_rank = keep_global
            total = total_global

        self.global_num_samples = total_global
        self.num_samples = total
        self.data: dict[str, np.ndarray] = {
            k: np.empty((total, *fields[k][0]), dtype=fields[k][1]) for k in keys
        }

        src_offset = 0
        dst_cursor = 0
        for p, cnt in zip(paths, counts):
            if dst_cursor >= total:
                break
            if keep_rank is None:
                take = min(cnt, total - dst_cursor)
                with np.load(p) as z:
                    avail_keys = set(z.files)
                    for k in keys:
                        if k in avail_keys:
                            self.data[k][dst_cursor : dst_cursor + take] = z[k][:take]
                        elif k in optional_zero_keys:
                            self.data[k][dst_cursor : dst_cursor + take] = 0
                        else:
                            raise KeyError(f"Missing required key {k!r} in shard {p}")
                dst_cursor += take
            else:
                lo_i = int(np.searchsorted(keep_rank, src_offset, side="left"))
                hi_i = int(np.searchsorted(keep_rank, src_offset + cnt, side="left"))
                if hi_i > lo_i:
                    local_idx = keep_rank[lo_i:hi_i] - src_offset
                    take = hi_i - lo_i
                    with np.load(p) as z:
                        avail_keys = set(z.files)
                        for k in keys:
                            if k in avail_keys:
                                self.data[k][dst_cursor : dst_cursor + take] = z[k][local_idx]
                            elif k in optional_zero_keys:
                                self.data[k][dst_cursor : dst_cursor + take] = 0
                            else:
                                raise KeyError(f"Missing required key {k!r} in shard {p}")
                    dst_cursor += take
            src_offset += cnt

        self._gpu_device: torch.device | None = None
        self._gpu_tensors: dict[str, torch.Tensor] | None = None
        if device is not None and torch.device(device).type == "cuda":
            self.to_gpu(device)

    def to_gpu(self, device: str | torch.device = "cuda") -> None:
        dev = torch.device(device)
        tensors: dict[str, torch.Tensor] = {}
        for k, arr in self.data.items():
            src = arr.view(np.int32) if k == "cross_sets" else arr
            tensors[k] = torch.from_numpy(src).to(dev)
        self._gpu_tensors = tensors
        self._gpu_device = dev
        self.data = {}

    def __len__(self) -> int:
        return self.num_samples

    def get_batch_tensors(
        self, indices: np.ndarray | torch.Tensor, device: torch.device | str
    ) -> dict[str, torch.Tensor]:
        if self._gpu_tensors is not None:
            idx_t = (
                indices
                if isinstance(indices, torch.Tensor) and indices.device == self._gpu_device
                else torch.as_tensor(indices, dtype=torch.long, device=self._gpu_device)
            )
            return {k: t.index_select(0, idx_t) for k, t in self._gpu_tensors.items()}

        idx_np = indices.cpu().numpy() if isinstance(indices, torch.Tensor) else indices
        batch: dict[str, torch.Tensor] = {}
        for k, arr in self.data.items():
            sl = arr[idx_np]
            if k == "cross_sets":
                sl = sl.view(np.int32)
            batch[k] = torch.from_numpy(sl).to(device, non_blocking=True)
        return batch


def transpose_sim_batch_torch(
    batch: dict[str, torch.Tensor],
    mask: torch.Tensor,
    sq_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Apply exact main-diagonal transpose `(r, c) <-> (c, r)` to a multi-move `[B, K]` batch."""
    out = dict(batch)
    dev = batch["board_tiles"].device
    perm = get_transpose_sq_perm(dev) if sq_perm is None else sq_perm
    m1 = mask.unsqueeze(1)               # [B, 1]
    m2 = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1]

    for key in ("board_tiles", "board_is_blank"):
        x = out[key]
        out[key] = torch.where(m1, x[:, perm], x)
    for key in ("cross_sets", "cross_scores", "anchors"):
        x = out[key]
        out[key] = torch.where(m2, x[:, perm].flip(-1), x)

    # Candidate moves have shape [B, K]
    is_place = (out["move_type"] == 0) & m1
    row_orig = out["row"]
    col_orig = out["col"]
    dir_orig = out["dir"]
    out["row"] = torch.where(is_place, col_orig, row_orig)
    out["col"] = torch.where(is_place, row_orig, col_orig)
    out["dir"] = torch.where(is_place, 1 - dir_orig, dir_orig)
    return out


@dataclass(frozen=True)
class SimDistillGenSummary:
    num_states: int
    num_games_started: int
    num_games_finished: int
    frac_bag_le7: float
    frac_bag_eq0: float
    top1_changed_rate: float
    mean_top1_gain_pts: float
    shard_paths: list[str]
    elapsed_sec: float
    states_per_sec: float
    master_seed: int


def generate_sim_distill_data(
    ctx: GameContext,
    actor_policy: NeuralQPolicy,
    crn_eval: CRN2PlyEvaluator,
    out_dir: Path | str,
    target_states: int,
    gen: int,
    worker: int = 0,
    parent_batch_size: int = 64,
    num_threads: int = 20,
    shard_size: int = 50_000,
    p_sample_midgame: float = 0.25,
    p_sample_endgame: float = 0.75,
    p_sample_bag0: float | None = None,
    endgame_bag_thresh: int = 10,
    actor_follow_teacher_prob: float = 0.0,
    log_every_states: int = 5_000,
) -> SimDistillGenSummary:
    """Play self-play games with `actor_policy`, sample diverse states (oversampling
    pre-endgame/endgame `bag <= endgame_bag_thresh`), label Top-K candidates via
    2-ply CRN neural sim, and save compact multi-move `.npz` shards."""
    if target_states <= 0:
        raise ValueError("target_states must be positive")

    master_seed = train_seed_for(gen, worker)
    rng = np.random.default_rng(master_seed ^ 0x517CC1B727220A95)
    # Pre-generate plenty of unique game seeds via MAGPIE XoshiroPRNG
    max_games = max(target_states * 2, parent_batch_size * 4)
    game_seeds = ctx.xoshiro_seeds(master_seed, max_games)
    game_starts = (np.arange(max_games, dtype=np.int32) & 1).astype(np.int32)

    K = crn_eval.top_k
    cand_mode_id = {"neural_topk": 0, "neural_plus_explore": 1, "legacy_reserved": 2, "as_broad": 3}.get(
        crn_eval.candidate_mode, -1
    )
    writer = SimDistillShardWriter(
        out_dir,
        top_k=K,
        shard_size=shard_size,
        prefix=f"sim_gen{gen}_w{worker}",
        metadata={
            "preserve_opp_leave": int(crn_eval.preserve_opp_leave),
            "endgame_4ply_bag_thresh": int(crn_eval.endgame_4ply_bag_thresh),
            "midgame_plies": int(getattr(crn_eval, "midgame_plies", 2)),
            "late_terminal_bag_thresh": int(getattr(crn_eval, "late_terminal_bag_thresh", -1)),
            "late_max_plies": int(getattr(crn_eval, "late_max_plies", 20)),
            "late_eg_solve": int(getattr(crn_eval, "late_eg_solve", False)),
            "late_eg_soft_ms": int(round(1000.0 * float(getattr(crn_eval, "late_eg_soft_sec", 0.010)))),
            "late_eg_hard_ms": int(round(1000.0 * float(getattr(crn_eval, "late_eg_hard_sec", 0.025)))),
            "peg_diverse_bag_thresh": int(getattr(crn_eval, "peg_diverse_bag_thresh", -1)),
            "rollout_as_k": int(getattr(crn_eval, "rollout_as_k", 0)),
            "actor_follow_teacher_prob_pct": int(round(100.0 * float(actor_follow_teacher_prob))),
            "num_worlds": int(crn_eval.num_worlds),
            "top_k": int(crn_eval.top_k),
            "candidate_mode_id": int(cand_mode_id),
            "has_as_leaf": int(getattr(crn_eval, "as_leaf_policy", None) is not None),
            "as_prop_k": int(getattr(crn_eval, "as_prop_k", 0)),
        },
    )

    B = int(parent_batch_size)
    active = np.ones((B,), dtype=np.uint8)
    slot_seeds = game_seeds[:B].copy()
    slot_starts = game_starts[:B].copy()
    next_game = B
    # Track disjoint top-up counter cleanly outside TRAIN_SEED_BASE + gen*10_000 + worker
    topup_idx = 0
    games_finished = 0
    states_written = 0
    cnt_bag_le7 = 0
    cnt_bag_eq0 = 0
    cnt_top1_changed = 0
    sum_top1_gain = 0.0
    next_log = log_every_states

    t0 = time.perf_counter()

    with VecGameEnv(
        ctx, batch_size=B, num_threads=num_threads, include_diagnostics=False
    ) as parent_vec:
        parent_vec.reset_paired(slot_seeds, slot_starts, env_mask=active)
        obs, csr = parent_vec.observe_and_gen_csr(
            env_mask=active, sort_by_equity=False, sort_moves=False
        )

        while states_written < target_states:
            live_bool = (active == 1) & (obs.game_over == 0)
            live_envs = np.flatnonzero(live_bool)
            if live_envs.size == 0:
                break

            # Choose which live envs to label with CRN this turn
            bags_live = obs.bag_size[live_envs]
            probs_sel = np.where(bags_live <= endgame_bag_thresh, p_sample_endgame, p_sample_midgame)
            if p_sample_bag0 is not None:
                probs_sel = np.where(bags_live == 0, float(p_sample_bag0), probs_sel)
            sel_mask = np.zeros((B,), dtype=bool)
            sel_mask[live_envs] = rng.random(live_envs.size) < probs_sel

            teacher_actions: np.ndarray | None = None
            if np.any(sel_mask):
                res = crn_eval.evaluate_batch(parent_vec, obs, csr, sel_mask)
                if actor_follow_teacher_prob > 0.0 and res.live_envs.size > 0:
                    teacher_actions = np.full((B,), -1, dtype=np.int32)
                    teacher_actions[res.live_envs] = res.best_local_action
                L = int(res.live_envs.size)
                need = target_states - states_written
                take = min(L, need)
                if take > 0:
                    le = res.live_envs[:take]
                    cl = res.cand_local_idx[:take]
                    nc = res.num_cands[:take]
                    sp = res.sim_spread[:take]
                    wdl = res.sim_wdl[:take]
                    opp_sc = res.sim_opp_reply_score[:take]
                    has_opp = res.sim_has_opp_reply[:take]
                    sp_std = res.sim_spread_std[:take]
                    diff_se = res.sim_diff_se[:take]
                    term_frac = res.sim_terminal_frac[:take]

                    # Pack candidate move arrays [take, K, ...]
                    m_type = np.zeros((take, K), dtype=np.uint8)
                    m_row = np.zeros((take, K), dtype=np.uint8)
                    m_col = np.zeros((take, K), dtype=np.uint8)
                    m_dir = np.zeros((take, K), dtype=np.uint8)
                    m_tlen = np.zeros((take, K), dtype=np.uint8)
                    m_tpl = np.zeros((take, K), dtype=np.uint8)
                    m_tiles = np.zeros((take, K, MOVE_MAX_TILES), dtype=np.uint8)
                    m_tblank = np.zeros((take, K, MOVE_MAX_TILES), dtype=np.uint8)
                    m_score = np.zeros((take, K), dtype=np.int16)
                    m_leave = np.zeros((take, K, ALPHABET_SIZE), dtype=np.uint8)
                    m_bingo = np.zeros((take, K), dtype=np.uint8)

                    offsets = csr.move_offsets
                    for i in range(take):
                        env_i = int(le[i])
                        lo = int(offsets[env_i])
                        m_cnt = int(nc[i])
                        flat_idx = lo + cl[i, :m_cnt]
                        m_type[i, :m_cnt] = csr.move_type[flat_idx]
                        m_row[i, :m_cnt] = csr.row[flat_idx]
                        m_col[i, :m_cnt] = csr.col[flat_idx]
                        m_dir[i, :m_cnt] = csr.dir[flat_idx]
                        m_tlen[i, :m_cnt] = csr.tiles_length[flat_idx]
                        m_tpl[i, :m_cnt] = csr.tiles_played[flat_idx]
                        m_tiles[i, :m_cnt] = csr.tiles[flat_idx]
                        m_tblank[i, :m_cnt] = csr.tile_is_blank[flat_idx]
                        m_score[i, :m_cnt] = np.clip(csr.score[flat_idx], -32768, 32767)
                        m_leave[i, :m_cnt] = csr.leave_counts[flat_idx]
                        m_bingo[i, :m_cnt] = csr.is_bingo[flat_idx]

                        # Track how often 2-ply CRN disagrees with base Q's #1 move (cand 0)
                        # using the exact same hybrid/spread/wp ranking rule as evaluation
                        if m_cnt > 1:
                            if crn_eval.policy.rank_mode == "spread" or (
                                crn_eval.policy.rank_mode == "hybrid"
                                and int(obs.bag_size[env_i]) > crn_eval.policy.hybrid_bag_threshold
                            ):
                                best_k = int(np.argmax(sp[i, :m_cnt]))
                            else:
                                wp_k = torch.from_numpy(wdl[i, :m_cnt, 2] + 0.5 * wdl[i, :m_cnt, 1])
                                sp_k = torch.from_numpy(sp[i, :m_cnt] / 100.0)
                                best_k = int(np.argmax(compute_rank_score_from_wp(wp_k, sp_k).numpy()))
                            if best_k != 0:
                                cnt_top1_changed += 1
                                sum_top1_gain += float(sp[i, best_k] - sp[i, 0])

                    batch_np = {
                        "board_tiles": obs.board_tiles[le].reshape(take, BOARD_SQUARES).copy(),
                        "board_is_blank": obs.board_is_blank[le].reshape(take, BOARD_SQUARES).copy(),
                        "cross_sets": obs.cross_sets[le].reshape(take, BOARD_SQUARES, 2).astype(np.uint32, copy=True),
                        "cross_scores": np.clip(
                            obs.cross_scores[le].reshape(take, BOARD_SQUARES, 2), -32768, 32767
                        ).astype(np.int16),
                        "anchors": obs.anchors[le].reshape(take, BOARD_SQUARES, 2).copy(),
                        "my_rack": obs.my_rack[le].copy(),
                        "unseen_counts": obs.unseen_counts[le].copy(),
                        "scalars": np.clip(obs.scalars[le, :6], -32768, 32767).astype(np.int16),
                        "num_cands": nc.astype(np.uint8),
                        "move_type": m_type,
                        "row": m_row,
                        "col": m_col,
                        "dir": m_dir,
                        "tiles_length": m_tlen,
                        "tiles_played": m_tpl,
                        "tiles": m_tiles,
                        "tile_is_blank": m_tblank,
                        "score": m_score,
                        "leave_counts": m_leave,
                        "is_bingo": m_bingo,
                        "sim_spread": sp.copy(),
                        "sim_wdl": wdl.copy(),
                        "sim_opp_reply_score": opp_sc.copy(),
                        "sim_has_opp_reply": has_opp.copy(),
                        "sim_spread_std": sp_std.copy(),
                        "sim_diff_se": diff_se.copy(),
                        "sim_terminal_frac": term_frac.copy(),
                    }
                    writer.add_batch(batch_np)
                    states_written += take
                    cnt_bag_le7 += int(np.sum(obs.bag_size[le] <= 7))
                    cnt_bag_eq0 += int(np.sum(obs.bag_size[le] == 0))

                    if log_every_states > 0 and states_written >= next_log:
                        dt = time.perf_counter() - t0
                        print(
                            f"[sim_distill gen={gen}] {states_written:,}/{target_states:,} states "
                            f"({states_written / max(dt, 1e-6):.1f} states/s, "
                            f"bag<=7={100.0 * cnt_bag_le7 / max(states_written, 1):.1f}%, "
                            f"top1_flip={100.0 * cnt_top1_changed / max(states_written, 1):.1f}%, "
                            f"avg_gain={sum_top1_gain / max(states_written, 1):+.2f} pts)",
                            flush=True,
                        )
                        next_log += log_every_states

                    if states_written >= target_states:
                        break

            # Advance self-play games 1 ply with actor_policy (optionally following deep teacher on sampled turns)
            actions = np.asarray(actor_policy(obs, csr, live_bool), dtype=np.int32)
            if teacher_actions is not None and actor_follow_teacher_prob > 0.0:
                follow = (teacher_actions >= 0) & (rng.random(B) < actor_follow_teacher_prob)
                actions = np.where(follow, teacher_actions, actions)
            obs, csr = parent_vec.step_obs_gen_csr(
                move_indices=actions,
                auto_reply_policy=Policy.NONE,
                env_mask=active,
                sort_by_equity=False,
                sort_moves=False,
            )

            finished = (active == 1) & (obs.game_over == 1)
            if np.any(finished):
                fin_envs = np.flatnonzero(finished)
                reset_mask = np.zeros((B,), dtype=np.uint8)
                for env_i in fin_envs:
                    games_finished += 1
                    if next_game >= max_games:
                        # Top up seeds from a 64-bit SplitMix hash disjoint from train_seed_for(gen, worker)
                        topup_idx += 1
                        topup_seed = int(
                            (
                                (int(master_seed) ^ 0x9E3779B97F4A7C15)
                                + topup_idx * 0xBF58476D1CE4E5B9
                            )
                            & 0xFFFFFFFFFFFFFFFF
                        )
                        extra = ctx.xoshiro_seeds(topup_seed, B * 16)
                        game_seeds = np.concatenate([game_seeds, extra])
                        game_starts = np.concatenate(
                            [game_starts, (np.arange(extra.size, dtype=np.int32) & 1).astype(np.int32)]
                        )
                        max_games = int(game_seeds.size)
                    slot_seeds[env_i] = game_seeds[next_game]
                    slot_starts[env_i] = game_starts[next_game]
                    next_game += 1
                    reset_mask[env_i] = 1

                parent_vec.reset_paired(slot_seeds, slot_starts, env_mask=reset_mask)
                obs, _ = parent_vec.observe_and_gen_csr(
                    env_mask=reset_mask, sort_by_equity=False, sort_moves=False
                )
                csr = parent_vec.repack_moves_csr(env_mask=active)

    shard_paths = writer.close()
    elapsed = time.perf_counter() - t0
    summary = SimDistillGenSummary(
        num_states=writer.total_written,
        num_games_started=next_game,
        num_games_finished=games_finished,
        frac_bag_le7=cnt_bag_le7 / max(writer.total_written, 1),
        frac_bag_eq0=cnt_bag_eq0 / max(writer.total_written, 1),
        top1_changed_rate=cnt_top1_changed / max(writer.total_written, 1),
        mean_top1_gain_pts=sum_top1_gain / max(writer.total_written, 1),
        shard_paths=[str(p) for p in shard_paths],
        elapsed_sec=elapsed,
        states_per_sec=writer.total_written / max(elapsed, 1e-6),
        master_seed=master_seed,
    )
    meta_path = Path(out_dir) / f"sim_gen{gen}_w{worker}_manifest.json"
    meta_path.write_text(json.dumps(asdict(summary), indent=2) + "\n")
    return summary


def compute_sim_distill_losses(
    wdl_logits: torch.Tensor,          # [B, K, 3] float32
    spread_pred: torch.Tensor,         # [B, K] float32 (/100)
    opp_reply_pred: torch.Tensor | None,  # [B, K] float32 (/50)
    num_cands: torch.Tensor,           # [B] uint8/long
    sim_spread: torch.Tensor,          # [B, K] float32 (pts)
    sim_wdl: torch.Tensor,             # [B, K, 3] float32 (probs)
    sim_opp_reply_score: torch.Tensor, # [B, K] float32 (pts)
    sim_has_opp_reply: torch.Tensor,   # [B, K] float32 ([0, 1])
    spread_beta: float = 1.0,
    pair_spread_beta: float = 0.5,
    pair_wp_beta: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Compute pointwise + within-state pairwise distillation losses over valid candidates."""
    b, k = spread_pred.shape
    k_idx = torch.arange(k, device=spread_pred.device).unsqueeze(0)  # [1, K]
    valid = k_idx < num_cands.long().unsqueeze(1)                    # [B, K]
    valid_f = valid.float()
    valid_denom = valid_f.sum().clamp(min=1.0)

    # 1. Pointwise soft WDL cross-entropy
    log_probs = F.log_softmax(wdl_logits.float(), dim=-1)
    ce_mat = -(sim_wdl.float() * log_probs).sum(dim=-1)
    loss_wdl = (ce_mat * valid_f).sum() / valid_denom

    # 2. Pointwise spread SmoothL1 (normalized / 100)
    sp_targ = sim_spread.float() / 100.0
    sp_mat = F.smooth_l1_loss(spread_pred.float(), sp_targ, beta=spread_beta, reduction="none")
    loss_spread = (sp_mat * valid_f).sum() / valid_denom

    # 3. Within-state pairwise spread difference SmoothL1 (normalized PER STATE so endgame
    #    positions with 2-4 legal moves receive equal weight to 8-candidate midgame states!)
    eye = torch.eye(k, device=spread_pred.device, dtype=torch.bool).unsqueeze(0)
    pair_valid = (valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye)).float()
    pair_cnt_per_state = pair_valid.sum(dim=(1, 2))                  # [B]
    has_pairs = (pair_cnt_per_state > 0).float()                     # [B]
    state_pair_denom = has_pairs.sum().clamp(min=1.0)

    pred_sp_diff = spread_pred.float().unsqueeze(2) - spread_pred.float().unsqueeze(1)
    targ_sp_diff = sp_targ.unsqueeze(2) - sp_targ.unsqueeze(1)
    pair_sp_mat = F.smooth_l1_loss(pred_sp_diff, targ_sp_diff, beta=pair_spread_beta, reduction="none")
    pair_sp_per_state = (pair_sp_mat * pair_valid).sum(dim=(1, 2)) / pair_cnt_per_state.clamp(min=1.0)
    loss_pair_spread = (pair_sp_per_state * has_pairs).sum() / state_pair_denom

    # 4. Within-state pairwise WP difference SmoothL1 (per-state normalized)
    probs = F.softmax(wdl_logits.float(), dim=-1)
    pred_wp = probs[:, :, 2] + 0.5 * probs[:, :, 1]
    targ_wp = sim_wdl.float()[:, :, 2] + 0.5 * sim_wdl.float()[:, :, 1]
    pred_wp_diff = pred_wp.unsqueeze(2) - pred_wp.unsqueeze(1)
    targ_wp_diff = targ_wp.unsqueeze(2) - targ_wp.unsqueeze(1)
    pair_wp_mat = F.smooth_l1_loss(pred_wp_diff, targ_wp_diff, beta=pair_wp_beta, reduction="none")
    pair_wp_per_state = (pair_wp_mat * pair_valid).sum(dim=(1, 2)) / pair_cnt_per_state.clamp(min=1.0)
    loss_pair_wp = (pair_wp_per_state * has_pairs).sum() / state_pair_denom

    out: dict[str, torch.Tensor] = {
        "wdl": loss_wdl,
        "spread": loss_spread,
        "pair_spread": loss_pair_spread,
        "pair_wp": loss_pair_wp,
    }
    if opp_reply_pred is not None:
        opp_w = valid_f * sim_has_opp_reply.float()
        opp_mat = F.smooth_l1_loss(
            opp_reply_pred.float(), sim_opp_reply_score.float() / 50.0, beta=0.5, reduction="none"
        )
        out["opp_reply"] = (opp_mat * opp_w).sum() / opp_w.sum().clamp(min=1.0)
    return out


@dataclass
class DistillTrainConfig:
    run_id: str
    gen: int
    rung: int = 3
    parent_run: str | None = None
    sim_shard_paths: tuple[str, ...] = ()
    replay_shard_paths: tuple[str, ...] = ()
    init_checkpoint: str | None = None
    max_sim_samples: int | None = None
    max_replay_samples: int | None = None
    sim_batch_size: int = 256
    replay_batch_size: int = 512
    epochs: float = 8.0
    max_steps: int | None = None
    lr: float = 3e-4
    min_lr: float = 2e-5
    warmup_frac: float = 0.05
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # Distillation loss weights (unbiased MSE regime: spread_beta=1.0, pair_beta=0.5)
    distill_spread_weight: float = 2.0
    pair_spread_weight: float = 10.0
    pair_wp_weight: float = 10.0
    distill_opp_reply_weight: float = 0.25
    # Co-training real-game replay loss weights
    replay_weight: float = 0.5
    replay_phase_weight: bool = False
    replay_spread_weight: float = 1.0
    replay_spread_beta: float = 1.0
    use_spatial_aux: bool = True
    use_opp_reply_aux: bool = True
    aux_target_ratio: float = 0.15
    aux_balance_every: int = 100
    aux_warmup_steps: int = 50
    aux_weight_ema: float = 0.85
    ema_decay: float = 0.998
    transpose_aug: bool = True
    use_bf16: bool = True
    use_compile: bool = True
    seed: int = 3001
    log_every: int = 50
    eval_every: int = 0
    eval_val_pairs: int = 500
    eval_batch_size: int = 256
    eval_num_threads: int = 20
    rank_mode: str = "hybrid"
    hybrid_bag_threshold: int = 21
    tta_transpose_eval: bool = False
    use_wandb: bool = True
    wandb_tags: tuple[str, ...] = ("rung3", "crn_distill")
    device: str = "cuda"


@dataclass
class DistillTrainResult:
    run_id: str
    run_dir: Path
    ckpt_dir: Path
    final_ckpt: Path
    best_ckpt: Path
    total_steps: int
    elapsed_sec: float
    best_val_wr_hasty: float
    best_val_spread_hasty: float
    last_loss: float


def train_sim_distill(
    cfg: DistillTrainConfig,
    model_cfg: ModelConfig | None = None,
    ctx: GameContext | None = None,
) -> DistillTrainResult:
    """Co-train `ZeroBerryQNet` on multi-move 2-ply CRN targets + real-game replay shards.

    Supports multi-GPU DDP automatically when launched via `torchrun --nproc_per_node=N`.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1
    is_main = rank == 0

    if is_ddp:
        req_dev = torch.device(cfg.device)
        if req_dev.type == "cuda":
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    else:
        device = torch.device(cfg.device)

    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)
    use_bf16 = bool(cfg.use_bf16 and device.type == "cuda")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    own_ctx = ctx is None
    if ctx is None:
        ctx = GameContext(lexicon="NWL23", use_wmp=True, use_rit=False)

    run_dir = repo_root() / "runs" / cfg.run_id
    ckpt_dir = repo_root() / "artifacts" / "checkpoints" / cfg.run_id
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    mcfg = model_cfg or ModelConfig(
        residual_spread=True,
        use_spatial_aux=cfg.use_spatial_aux,
        use_opp_reply_aux=cfg.use_opp_reply_aux,
    )
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    model = ZeroBerryQNet(
        config=mcfg,
        bonus_types=bonus_types,
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    ).to(device)

    if cfg.init_checkpoint is not None:
        init_payload = torch.load(cfg.init_checkpoint, map_location="cpu", weights_only=False)
        init_sd = dict(init_payload["model_state_dict"])
        # Support exact zero-init warm-start when enabling use_move_perimeter on a non-perimeter ckpt:
        # insert zero columns in q_move_fc1.weight right after [sq_mean, sq_max] so step-0 output is identical!
        if (
            mcfg.use_move_perimeter
            and "q_move_fc1.weight" in init_sd
            and init_sd["q_move_fc1.weight"].shape != model.q_move_fc1.weight.shape
        ):
            old_w = init_sd["q_move_fc1.weight"]
            pad_cols = 2 * mcfg.d_sq_proj
            if old_w.shape[0] == model.q_move_fc1.weight.shape[0] and old_w.shape[1] + pad_cols == model.q_move_fc1.weight.shape[1]:
                split = 2 * mcfg.d_sq_proj
                zeros_mid = torch.zeros((old_w.shape[0], pad_cols), dtype=old_w.dtype)
                init_sd["q_move_fc1.weight"] = torch.cat([old_w[:, :split], zeros_mid, old_w[:, split:]], dim=1)
                print(
                    f"[distill] Zero-initialized {pad_cols} new perimeter columns in q_move_fc1.weight",
                    flush=True,
                )
        incompat = model.load_state_dict(init_sd, strict=False)
        if incompat.unexpected_keys:
            raise RuntimeError(f"Unexpected keys in init_checkpoint: {incompat.unexpected_keys}")
        ckpt_l = int(init_payload["model_config"]["n_layers"])
        ext_prefixes = tuple(f"blocks.{k}." for k in range(ckpt_l, mcfg.n_layers))
        allowed_prefixes = (
            "spatial_aux_head.",
            "opp_reply_score_head.",
            "sq_perim_proj.",
            "perim_tile_emb.",
            "sq_inter_proj.",
            "tile_inter_proj.",
            "sq_inter_out.",
        ) + ext_prefixes
        bad_missing = [
            k for k in incompat.missing_keys if not k.startswith(allowed_prefixes)
        ]
        if bad_missing:
            raise RuntimeError(f"Missing non-aux keys in init_checkpoint: {bad_missing}")
        for k in range(ckpt_l, mcfg.n_layers):
            torch.nn.init.zeros_(model.blocks[k].proj.weight)
            torch.nn.init.zeros_(model.blocks[k].proj.bias)
            torch.nn.init.zeros_(model.blocks[k].fc2.weight)
            torch.nn.init.zeros_(model.blocks[k].fc2.bias)
        if is_main:
            ext_msg = f" (extended {ckpt_l}L->{mcfg.n_layers}L zero-init identity)" if mcfg.n_layers > ckpt_l else ""
            print(
                f"[distill] Warm-started from {cfg.init_checkpoint}{ext_msg} "
                f"(new keys={len(incompat.missing_keys)})",
                flush=True,
            )

    if is_ddp:
        # Ensure all ranks start from identical initial weights
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    sq_perm = get_transpose_sq_perm(device) if cfg.transpose_aug else None
    if sq_perm is not None and not torch.equal(model.bonus_types[sq_perm], model.bonus_types):
        raise ValueError("transpose_aug=True requires a main-diagonal symmetric bonus layout")

    t_load = time.perf_counter()
    sim_ds = InMemorySimDistillDataset(
        list(cfg.sim_shard_paths),
        max_samples=cfg.max_sim_samples,
        device=device if device.type == "cuda" else None,
        subsample_seed=cfg.seed,
        rank=rank,
        world_size=world_size,
    )
    n_sim = len(sim_ds)
    n_sim_global = sim_ds.global_num_samples
    if n_sim_global < world_size or n_sim == 0:
        raise ValueError(
            f"Need at least world_size={world_size} sim states (got global={n_sim_global}, rank_local={n_sim})"
        )

    use_replay = bool(cfg.replay_shard_paths) and cfg.replay_weight > 0.0 and cfg.replay_batch_size > 0
    replay_ds: InMemoryReplayDataset | None = None
    n_rep = 0
    n_rep_global = 0
    if use_replay:
        replay_ds = InMemoryReplayDataset(
            list(cfg.replay_shard_paths),
            max_samples=cfg.max_replay_samples,
            include_rung2_masks=bool(cfg.use_spatial_aux or cfg.use_opp_reply_aux),
            device=device if device.type == "cuda" else None,
            subsample_seed=cfg.seed + 1,
            rank=rank,
            world_size=world_size,
        )
        n_rep = len(replay_ds)
        n_rep_global = replay_ds.global_num_samples
        if n_rep_global == 0:
            use_replay = False
            replay_ds = None
        elif n_rep == 0:
            raise ValueError(
                f"Replay dataset has fewer samples ({n_rep_global}) than world_size={world_size}"
            )
    if is_main:
        print(
            f"[distill] {cfg.run_id}: {model.num_parameters:,} params | world_size={world_size} | "
            f"sim={n_sim_global:,} ({n_sim:,}/rank, K={sim_ds.top_k}) | "
            f"replay={n_rep_global:,} ({n_rep:,}/rank) loaded in {time.perf_counter() - t_load:.2f}s",
            flush=True,
        )

    # Identical across all ranks even if n_sim_global % world_size != 0
    steps_per_epoch = max((n_sim_global // world_size) // cfg.sim_batch_size, 1)
    total_steps = (
        int(cfg.max_steps)
        if cfg.max_steps is not None
        else max(int(round(steps_per_epoch * cfg.epochs)), 1)
    )
    warmup_steps = int(round(total_steps * cfg.warmup_frac))
    eval_every = int(cfg.eval_every) if cfg.eval_every > 0 else max(total_steps // 4, 1)

    full_cfg = {
        "train": asdict(cfg),
        "model": mcfg.to_dict(),
        "derived": {
            "num_parameters": model.num_parameters,
            "world_size": world_size,
            "global_sim_batch_size": cfg.sim_batch_size * world_size,
            "global_replay_batch_size": cfg.replay_batch_size * world_size,
            "num_sim_states": n_sim_global,
            "num_sim_states_per_rank": n_sim,
            "top_k": sim_ds.top_k,
            "sim_shard_metadata": sim_ds.shard_metadata,
            "num_replay_samples": n_rep_global,
            "num_replay_samples_per_rank": n_rep,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "eval_every": eval_every,
            "git_sha": git_short_sha(),
        },
    }
    if is_main:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(full_cfg, sort_keys=False))

    wb_run = init_wandb_safe(
        run_id=cfg.run_id,
        config=full_cfg,
        tags=list(cfg.wandb_tags) + [f"gen{cfg.gen}"],
        enabled=(cfg.use_wandb and is_main),
    )

    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "ln" in name or "emb" in name or "cls_base" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    ema = _ModelEMA(model, cfg.ema_decay) if (cfg.ema_decay > 0.0 and is_main) else None
    eval_model = (
        ZeroBerryQNet(
            config=mcfg,
            bonus_types=bonus_types,
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        ).to(device).eval()
        if (ema is not None and is_main)
        else None
    )

    use_spatial = bool(use_replay and cfg.use_spatial_aux and mcfg.use_spatial_aux)
    use_opp = bool(cfg.use_opp_reply_aux and mcfg.use_opp_reply_aux)
    trunk_probe_param = model.blocks[-1].fc2.weight
    aux_weights = [0.5, 0.5, 0.5, 0.5]
    aux_balanced_once = False

    if use_spatial and cfg.use_compile and device.type == "cuda":
        # Periodic aux gradient-norm balancing calls autograd.grad(..., retain_graph=True)
        # starting at aux_warmup_steps; disable AOT donated buffers so retain_graph works cleanly.
        torch._functorch.config.donated_buffer = False

    sim_fwd = (
        torch.compile(model.forward_multi_move)
        if (cfg.use_compile and device.type == "cuda")
        else model.forward_multi_move
    )
    rep_raw = model.forward_played_full_aux if use_opp else (
        model.forward_played_with_aux if use_spatial else model.forward_played
    )
    rep_fwd = (
        torch.compile(rep_raw)
        if (use_replay and cfg.use_compile and device.type == "cuda")
        else rep_raw
    )

    gen_torch = torch.Generator(device=device)
    gen_torch.manual_seed(cfg.seed + rank * 7919)
    sim_perm = torch.randperm(n_sim, generator=gen_torch, device=device)
    sim_cur = 0
    rep_perm = torch.randperm(n_rep, generator=gen_torch, device=device) if use_replay else None
    rep_cur = 0

    best_val_spread = -1e9
    best_val_wr = -1.0
    best_ckpt = ckpt_dir / "ckpt_best.pt"
    final_ckpt = ckpt_dir / "ckpt_final.pt"
    metrics_f = (run_dir / "metrics.jsonl").open("w", encoding="utf-8") if is_main else None

    t_start = time.perf_counter()
    t_win = t_start
    steps_in_win = 0
    last_loss = 0.0

    try:
        for step in range(1, total_steps + 1):
            # Sample sim batch
            if sim_cur + cfg.sim_batch_size > n_sim:
                if n_sim >= cfg.sim_batch_size:
                    sim_perm = torch.randperm(n_sim, generator=gen_torch, device=device)
                    sim_cur = 0
                    s_idx = sim_perm[sim_cur : sim_cur + cfg.sim_batch_size]
                    sim_cur += cfg.sim_batch_size
                else:
                    s_idx = torch.randint(0, n_sim, (cfg.sim_batch_size,), generator=gen_torch, device=device)
            else:
                s_idx = sim_perm[sim_cur : sim_cur + cfg.sim_batch_size]
                sim_cur += cfg.sim_batch_size

            sim_batch = sim_ds.get_batch_tensors(s_idx, device=device)
            if cfg.transpose_aug:
                tm_s = torch.rand((s_idx.shape[0],), generator=gen_torch, device=device) < 0.5
                sim_batch = transpose_sim_batch_torch(sim_batch, tm_s, sq_perm=sq_perm)

            lr = _cosine_lr(step - 1, total_steps, warmup_steps, cfg.lr, cfg.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            model.train()
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                d_wdl, d_sp, d_opp = sim_fwd(sim_batch)

            d_losses = compute_sim_distill_losses(
                wdl_logits=d_wdl,
                spread_pred=d_sp,
                opp_reply_pred=d_opp,
                num_cands=sim_batch["num_cands"],
                sim_spread=sim_batch["sim_spread"],
                sim_wdl=sim_batch["sim_wdl"],
                sim_opp_reply_score=sim_batch["sim_opp_reply_score"],
                sim_has_opp_reply=sim_batch["sim_has_opp_reply"],
            )
            distill_loss = (
                d_losses["wdl"]
                + cfg.distill_spread_weight * d_losses["spread"]
                + cfg.pair_spread_weight * d_losses["pair_spread"]
                + cfg.pair_wp_weight * d_losses["pair_wp"]
            )
            if "opp_reply" in d_losses:
                distill_loss = distill_loss + cfg.distill_opp_reply_weight * d_losses["opp_reply"]

            total_loss = distill_loss
            rep_wdl_val = None
            rep_sp_val = None

            if use_replay and replay_ds is not None and rep_perm is not None:
                if rep_cur + cfg.replay_batch_size > n_rep:
                    if n_rep >= cfg.replay_batch_size:
                        rep_perm = torch.randperm(n_rep, generator=gen_torch, device=device)
                        rep_cur = 0
                        r_idx = rep_perm[rep_cur : rep_cur + cfg.replay_batch_size]
                        rep_cur += cfg.replay_batch_size
                    else:
                        r_idx = torch.randint(0, n_rep, (cfg.replay_batch_size,), generator=gen_torch, device=device)
                else:
                    r_idx = rep_perm[rep_cur : rep_cur + cfg.replay_batch_size]
                    rep_cur += cfg.replay_batch_size

                rep_batch = replay_ds.get_batch_tensors(r_idx, device=device)
                if cfg.transpose_aug:
                    tm_r = torch.rand((r_idx.shape[0],), generator=gen_torch, device=device) < 0.5
                    rep_batch = transpose_batch_torch(rep_batch, tm_r, sq_perm=sq_perm)

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    if use_opp:
                        r_wdl, r_sp, r_spatial, r_opp = rep_fwd(rep_batch)
                    elif use_spatial:
                        r_wdl, r_sp, r_spatial = rep_fwd(rep_batch)
                        r_opp = None
                    else:
                        r_wdl, r_sp = rep_fwd(rep_batch)
                        r_spatial, r_opp = None, None

                r_wdl_t = rep_batch["wdl"].long()
                r_sp_t = rep_batch["spread"].float() / 100.0
                if cfg.replay_phase_weight:
                    r_bag = rep_batch["scalars"][:, 2].float()
                    ph_w = 0.25 + 0.75 * ((28.0 - r_bag) / 20.0).clamp(0.0, 1.0)
                    r_wdl_loss = (F.cross_entropy(r_wdl.float(), r_wdl_t, reduction="none") * ph_w).mean()
                else:
                    r_wdl_loss = F.cross_entropy(r_wdl.float(), r_wdl_t)
                r_sp_loss = F.smooth_l1_loss(r_sp.float(), r_sp_t, beta=cfg.replay_spread_beta)
                r_prim = r_wdl_loss + cfg.replay_spread_weight * r_sp_loss
                r_tot = r_prim
                if r_opp is not None:
                    r_tot = r_tot + 0.25 * compute_opp_reply_score_loss(
                        r_opp, rep_batch["opp_reply_score"], rep_batch["has_opp_reply"]
                    )
                if use_spatial and r_spatial is not None:
                    sp_aux_losses = compute_spatial_aux_losses(
                        r_spatial,
                        rep_batch["board_tiles"],
                        rep_batch["my_placed_mask"],
                        rep_batch["opp_reply_mask"],
                        rep_batch["has_opp_reply"],
                        r_wdl_t,
                    )
                    do_bal = step >= cfg.aux_warmup_steps and (
                        (not aux_balanced_once)
                        or (cfg.aux_balance_every > 0 and step % cfg.aux_balance_every == 0)
                    )
                    if do_bal:
                        g_p = float(
                            torch.autograd.grad(r_prim, trunk_probe_param, retain_graph=True)[0]
                            .detach().float().norm().item()
                        )
                        if g_p > 1e-8:
                            for hi, lh in enumerate(sp_aux_losses):
                                g_h = float(
                                    torch.autograd.grad(lh, trunk_probe_param, retain_graph=True)[0]
                                    .detach().float().norm().item()
                                )
                                if g_h > 1e-8:
                                    tw = min(max((cfg.aux_target_ratio * g_p) / g_h, 0.02), 15.0)
                                    aux_weights[hi] = (
                                        tw if not aux_balanced_once
                                        else cfg.aux_weight_ema * aux_weights[hi] + (1.0 - cfg.aux_weight_ema) * tw
                                    )
                            aux_balanced_once = True
                        if is_ddp:
                            aw_t = torch.tensor(aux_weights, device=device, dtype=torch.float32)
                            dist.broadcast(aw_t, src=0)
                            aux_weights = [float(x) for x in aw_t.tolist()]
                    for wh, lh in zip(aux_weights, sp_aux_losses):
                        r_tot = r_tot + wh * lh

                total_loss = total_loss + cfg.replay_weight * r_tot
                rep_wdl_val = r_wdl_loss
                rep_sp_val = r_sp_loss

            total_loss.backward()
            if is_ddp:
                # Single coalesced all-reduce per dtype across all DDP ranks; materialize
                # zero grads for any unused requires_grad param so buffer sizes always match.
                inv_ws = 1.0 / float(world_size)
                grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
                for p in model.parameters():
                    if not p.requires_grad:
                        continue
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    grads_by_dtype.setdefault(p.grad.dtype, []).append(p.grad)
                for grads in grads_by_dtype.values():
                    flat = _flatten_dense_tensors(grads)
                    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                    flat.mul_(inv_ws)
                    for g, synced in zip(grads, _unflatten_dense_tensors(flat, grads)):
                        g.copy_(synced)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            if ema is not None:
                ema.update(model, step)
            steps_in_win += 1

            do_log = is_main and ((step == 1) or (step % cfg.log_every == 0) or (step == total_steps))
            do_eval = (cfg.eval_val_pairs > 0) and ((step % eval_every == 0) or (step == total_steps))
            rec: dict[str, Any] | None = None

            if do_log:
                now = time.perf_counter()
                sps = steps_in_win / max(now - t_win, 1e-6)
                t_win = now
                steps_in_win = 0
                last_loss = float(total_loss.detach().item())
                gn = float(grad_norm_t.detach().item())

                with torch.no_grad():
                    # Top-1 agreement on the current distillation minibatch using deployed rank_mode
                    k_idx = torch.arange(d_sp.shape[1], device=device).unsqueeze(0)
                    v_mask = k_idx < sim_batch["num_cands"].long().unsqueeze(1)
                    pred_sp = d_sp.float() * 100.0
                    targ_sp = sim_batch["sim_spread"].float()
                    if cfg.rank_mode == "spread":
                        pred_rk, targ_rk = pred_sp, targ_sp
                    else:
                        p_probs = F.softmax(d_wdl.float(), dim=-1)
                        p_wp = p_probs[..., 2] + 0.5 * p_probs[..., 1]
                        t_wdl = sim_batch["sim_wdl"].float()
                        t_wp = t_wdl[..., 2] + 0.5 * t_wdl[..., 1]
                        p_wp_rk = compute_rank_score_from_wp(p_wp, d_sp.float())
                        t_wp_rk = compute_rank_score_from_wp(t_wp, targ_sp / 100.0)
                        if cfg.rank_mode == "hybrid":
                            bag_gt = (sim_batch["scalars"][:, 2] > cfg.hybrid_bag_threshold).unsqueeze(1)
                            pred_rk = torch.where(bag_gt, pred_sp, p_wp_rk)
                            targ_rk = torch.where(bag_gt, targ_sp, t_wp_rk)
                        else:
                            pred_rk, targ_rk = p_wp_rk, t_wp_rk
                    pred_masked = pred_rk.masked_fill(~v_mask, -1e9)
                    targ_masked = targ_rk.masked_fill(~v_mask, -1e9)
                    top1_acc = float((pred_masked.argmax(dim=1) == targ_masked.argmax(dim=1)).float().mean().item())
                    sp_mae = float(
                        ((pred_sp - targ_sp).abs() * v_mask.float()).sum().item()
                        / v_mask.float().sum().clamp(min=1.0).item()
                    )

                rec = {
                    "step": step,
                    "wall_time": time.time(),
                    "elapsed_sec": round(now - t_start, 2),
                    "lr": lr,
                    "loss": round(last_loss, 6),
                    "distill_wdl": round(float(d_losses["wdl"].detach().item()), 6),
                    "distill_spread": round(float(d_losses["spread"].detach().item()), 6),
                    "distill_pair_sp": round(float(d_losses["pair_spread"].detach().item()), 6),
                    "distill_pair_wp": round(float(d_losses["pair_wp"].detach().item()), 6),
                    "distill_top1_acc": round(top1_acc, 4),
                    "distill_sp_mae_pts": round(sp_mae, 3),
                    "grad_norm_total": round(gn, 4),
                    "steps_per_sec": round(sps, 2),
                }
                if rep_wdl_val is not None and rep_sp_val is not None:
                    rec["wdl_loss"] = round(float(rep_wdl_val.detach().item()), 6)
                    rec["spread_loss"] = round(float(rep_sp_val.detach().item()), 6)

            if do_eval:
                if is_main:
                    if ema is not None and eval_model is not None:
                        ema.apply_to(eval_model)
                        active_eval_model = eval_model
                    else:
                        model.eval()
                        active_eval_model = model
                    eval_pol = NeuralQPolicy(
                        model=active_eval_model,
                        device=device,
                        use_bf16=use_bf16,
                        rank_mode=cfg.rank_mode,
                        hybrid_bag_threshold=cfg.hybrid_bag_threshold,
                        tta_transpose=cfg.tta_transpose_eval,
                        seed=cfg.seed + step,
                    )
                    res_h = evaluate_python_policy_paired_csr(
                        ctx,
                        eval_pol,
                        opponent_policy=Policy.HASTY,
                        num_pairs=cfg.eval_val_pairs,
                        master_seed=VAL_SEED,
                        batch_size=cfg.eval_batch_size,
                        num_threads=cfg.eval_num_threads,
                        include_diagnostics=False,
                        sort_by_equity=False,
                        sort_moves=False,
                    )
                    if rec is None:
                        rec = {"step": step, "wall_time": time.time(), "elapsed_sec": round(time.perf_counter() - t_start, 2), "lr": lr, "loss": round(last_loss, 6)}
                    rec["val_wr_vs_hasty"] = round(res_h.win_rate, 6)
                    rec["val_spread_vs_hasty"] = round(res_h.mean_spread, 3)
                    print(
                        f"[distill val {step}/{total_steps}] vs Hasty: "
                        f"{res_h.win_rate * 100:.2f}% ({res_h.mean_spread:+.2f} pts) "
                        f"({res_h.mean_p0_score:.1f} vs {res_h.mean_p1_score:.1f})",
                        flush=True,
                    )
                    # Select best checkpoint by paired spread (much higher SNR than WR on 500 pairs)
                    if res_h.mean_spread > best_val_spread:
                        best_val_spread = res_h.mean_spread
                        best_val_wr = res_h.win_rate
                        sd_save = ema.state_dict_for_model(model) if ema is not None else None
                        _save_checkpoint(best_ckpt, model, cfg, step, metrics=rec, state_dict=sd_save)
                    t_win = time.perf_counter()
                    steps_in_win = 0
                if is_ddp:
                    dist.barrier()

            if rec is not None and is_main and metrics_f is not None:
                metrics_f.write(json.dumps(rec) + "\n")
                metrics_f.flush()
                if wb_run is not None:
                    wb_run.log({k: v for k, v in rec.items() if v is not None and k != "wall_time"}, step=step)
                if step == 1 or step % (cfg.log_every * 4) == 0 or step == total_steps:
                    print(
                        f"[distill {step:5d}/{total_steps}] loss={last_loss:.4f} "
                        f"top1={rec.get('distill_top1_acc', 0)*100:.1f}% "
                        f"mae={rec.get('distill_sp_mae_pts', 0):.2f}pts "
                        f"pair_sp={rec.get('distill_pair_sp', 0):.4f} "
                        f"lr={lr:.2e} sps={rec.get('steps_per_sec', 0):.1f}",
                        flush=True,
                    )

        if is_main:
            sd_final = ema.state_dict_for_model(model) if ema is not None else None
            _save_checkpoint(final_ckpt, model, cfg, total_steps, metrics=None, state_dict=sd_final)
            if not best_ckpt.exists():
                _save_checkpoint(best_ckpt, model, cfg, total_steps, metrics=None, state_dict=sd_final)
        if is_ddp:
            dist.barrier()
    finally:
        if metrics_f is not None:
            metrics_f.close()
        if wb_run is not None:
            wb_run.finish()
        if own_ctx:
            ctx.close()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()

    return DistillTrainResult(
        run_id=cfg.run_id,
        run_dir=run_dir,
        ckpt_dir=ckpt_dir,
        final_ckpt=final_ckpt,
        best_ckpt=best_ckpt,
        total_steps=total_steps,
        elapsed_sec=time.perf_counter() - t_start,
        best_val_wr_hasty=best_val_wr,
        best_val_spread_hasty=best_val_spread,
        last_loss=last_loss,
    )
