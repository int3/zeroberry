"""Compact Rung-2-ready replay buffer format, sharded .npz writer/loader, and self-play generator."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES, MOVE_MAX_TILES, MoveType, Policy
from zeroberry.env import CSRMovesView, ObsView, GameContext, VecGameEnv
from zeroberry.eval import train_seed_for

PACKED_MASK_BYTES = (BOARD_SQUARES + 7) // 8  # 29 bytes for 225 bits

# Field schema for every replay shard (.npz)
REPLAY_FIELDS: dict[str, tuple[tuple[int, ...], Any]] = {
    # Pre-move obs (strictly public mover-perspective state)
    "board_tiles": ((BOARD_SQUARES,), np.uint8),
    "board_is_blank": ((BOARD_SQUARES,), np.uint8),
    "cross_sets": ((BOARD_SQUARES, 2), np.uint32),
    "cross_scores": ((BOARD_SQUARES, 2), np.int16),
    "anchors": ((BOARD_SQUARES, 2), np.uint8),
    "my_rack": ((ALPHABET_SIZE,), np.uint8),
    "unseen_counts": ((ALPHABET_SIZE,), np.uint8),
    # Scalars: [my_score, opp_score, bag_size, opp_rack_size, consecutive_scoreless, turn_number]
    "scalars": ((6,), np.int16),
    # Played move only
    "move_type": ((), np.uint8),
    "row": ((), np.uint8),
    "col": ((), np.uint8),
    "dir": ((), np.uint8),
    "tiles_length": ((), np.uint8),
    "tiles_played": ((), np.uint8),
    "tiles": ((MOVE_MAX_TILES,), np.uint8),
    "tile_is_blank": ((MOVE_MAX_TILES,), np.uint8),
    "score": ((), np.int16),
    "leave_counts": ((ALPHABET_SIZE,), np.uint8),
    "is_bingo": ((), np.uint8),
    # Terminal outcome targets (mover's perspective)
    "wdl": ((), np.uint8),       # 0=loss, 1=draw, 2=win
    "spread": ((), np.int16),    # final_mover_score - final_opp_score
    # Rung-2-ready spatial masks (unused in Rung 1 loss, bit-packed 15x15 = 29 bytes each)
    "my_placed_mask": ((PACKED_MASK_BYTES,), np.uint8),
    "opp_reply_mask": ((PACKED_MASK_BYTES,), np.uint8),
    "has_opp_reply": ((), np.uint8),
    "opp_reply_score": ((), np.int16),
}


def compute_placed_mask_packed(
    move_type: int,
    row: int,
    col: int,
    dir_: int,
    tiles: np.ndarray,
) -> np.ndarray:
    """Compute bit-packed 15x15 binary mask (`uint8[29]`) of newly placed tiles for one move."""
    mask = np.zeros((BOARD_SQUARES,), dtype=np.uint8)
    if move_type == int(MoveType.TILE_PLACEMENT):
        dr = int(dir_)
        dc = 1 - dr
        r = int(row)
        c = int(col)
        for k in range(MOVE_MAX_TILES):
            if tiles[k] != 0:
                rr = r + k * dr
                cc = c + k * dc
                if 0 <= rr < BOARD_DIM and 0 <= cc < BOARD_DIM:
                    mask[rr * BOARD_DIM + cc] = 1
    return np.packbits(mask)


def unpack_placed_mask(packed: np.ndarray) -> np.ndarray:
    """Unpack `uint8[..., 29]` bit-packed mask back into `[..., 15, 15]` uint8 {0, 1}."""
    bits = np.unpackbits(packed, axis=-1)[..., :BOARD_SQUARES]
    return bits.reshape(*packed.shape[:-1], BOARD_DIM, BOARD_DIM)


class ReplayShardWriter:
    """Buffers samples in preallocated arrays and flushes uncompressed `.npz` shards to disk."""

    def __init__(self, out_dir: Path | str, shard_size: int = 250_000, prefix: str = "shard") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = int(shard_size)
        self.prefix = str(prefix)
        self.shard_paths: list[Path] = []
        self.total_written = 0
        self._pos = 0
        self._bufs: dict[str, np.ndarray] = {
            name: np.empty((self.shard_size, *shape), dtype=dtype)
            for name, (shape, dtype) in REPLAY_FIELDS.items()
        }

    def add(self, sample: dict[str, Any]) -> None:
        i = self._pos
        for name in REPLAY_FIELDS:
            self._bufs[name][i] = sample[name]
        self._pos += 1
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
        np.savez(tmp_path, **payload)
        tmp_path.replace(path)
        self.shard_paths.append(path)
        self.total_written += n
        self._pos = 0
        return path

    def close(self) -> list[Path]:
        self.flush()
        return list(self.shard_paths)


class InMemoryReplayDataset:
    """Loads one or more `.npz` replay shards into contiguous RAM arrays for fast GPU batching.

    On DGX Spark (128 GB unified memory), 2M–6M samples (~7–21 GB) fit effortlessly in RAM,
    eliminating disk I/O latency during training.
    """

    def __init__(
        self,
        shard_paths: list[Path | str],
        max_samples: int | None = None,
        include_rung2_masks: bool = False,
        include_opp_reply: bool = False,
        device: str | torch.device | None = None,
        subsample_seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        paths = [Path(p) for p in shard_paths]
        if not paths:
            raise ValueError("No replay shard paths provided")

        keys = [
            k
            for k in REPLAY_FIELDS
            if include_rung2_masks
            or (k not in ("my_placed_mask", "opp_reply_mask") and (include_opp_reply or k not in ("has_opp_reply", "opp_reply_score")))
        ]

        # Pass 1: count samples per shard so we allocate exact contiguous arrays once
        counts: list[int] = []
        for p in paths:
            with np.load(p) as z:
                counts.append(int(z["wdl"].shape[0]))
        total_avail = sum(counts)
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
        if max_samples is not None and total_avail > max_samples:
            # Uniformly subsample across ALL shards (no bias toward early shards/workers)
            rng = np.random.default_rng(subsample_seed)
            keep_global = np.sort(rng.choice(total_avail, size=int(max_samples), replace=False))
            total_global = int(max_samples)
        else:
            keep_global = None
            total_global = total_avail

        # When running multi-GPU DDP (world_size > 1), assign each rank a balanced disjoint
        # stride-slice across all shards so every rank loads only 1/world_size into RAM/HBM
        # and each nominal epoch covers 100% of unique samples across ranks.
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
            k: np.empty((total, *REPLAY_FIELDS[k][0]), dtype=REPLAY_FIELDS[k][1])
            for k in keys
        }

        src_offset = 0
        dst_cursor = 0
        for p, cnt in zip(paths, counts):
            if dst_cursor >= total:
                break
            if keep_rank is None:
                take = min(cnt, total - dst_cursor)
                with np.load(p) as z:
                    for k in keys:
                        self.data[k][dst_cursor : dst_cursor + take] = z[k][:take]
                dst_cursor += take
            else:
                lo_i = int(np.searchsorted(keep_rank, src_offset, side="left"))
                hi_i = int(np.searchsorted(keep_rank, src_offset + cnt, side="left"))
                if hi_i > lo_i:
                    local_idx = keep_rank[lo_i:hi_i] - src_offset
                    take = hi_i - lo_i
                    with np.load(p) as z:
                        for k in keys:
                            self.data[k][dst_cursor : dst_cursor + take] = z[k][local_idx]
                    dst_cursor += take
            src_offset += cnt

        self._gpu_device: torch.device | None = None
        self._gpu_tensors: dict[str, torch.Tensor] | None = None
        if device is not None and torch.device(device).type == "cuda":
            self.to_gpu(device)

    def to_gpu(self, device: str | torch.device = "cuda") -> None:
        """Move compact integer/uint8 replay tensors onto GPU (unified memory on GB10)
        to eliminate CPU gather & H2D transfer overhead during training."""
        dev = torch.device(device)
        tensors: dict[str, torch.Tensor] = {}
        for k, arr in self.data.items():
            src = arr.view(np.int32) if k == "cross_sets" else arr
            tensors[k] = torch.from_numpy(src).to(dev)
        self._gpu_tensors = tensors
        self._gpu_device = dev
        # Release duplicate host arrays once GPU-resident
        self.data = {}

    def __len__(self) -> int:
        return self.num_samples

    def get_batch_tensors(
        self,
        indices: np.ndarray | torch.Tensor,
        device: torch.device | str,
    ) -> dict[str, torch.Tensor]:
        """Slice a minibatch directly on GPU (if GPU-resident) or transfer from host."""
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


def make_greedy_exploration_policy(
    epsilon: float = 0.08,
    exchange_boost: float = 0.25,
    random_opening_plies: int = 2,
    seed: int = 0,
) -> Callable[[ObsView, CSRMovesView, np.ndarray], np.ndarray]:
    """Gen 0 zero-prior Greedy + exploration policy.

    - Randomizes the first `random_opening_plies` plies for opening diversity.
    - With probability `epsilon`, picks an exploratory move (with probability `exchange_boost`,
      samples uniformly among legal exchanges if any exist, otherwise uniform over all legal moves).
    - Otherwise plays highest-scoring move with uniform random tie-breaking.
    """
    rng = np.random.default_rng(seed)

    def _policy(obs: ObsView, csr: CSRMovesView, live: np.ndarray) -> np.ndarray:
        b = len(live)
        actions = np.full((b,), -1, dtype=np.int32)
        offsets = csr.move_offsets
        scores = csr.score
        mtypes = csr.move_type
        turns = obs.turn_number

        live_envs = np.flatnonzero(live)
        if live_envs.size == 0:
            return actions
        u_eps = rng.random(live_envs.size)
        u_exch = rng.random(live_envs.size)

        for idx_i, env_i in enumerate(live_envs):
            lo = int(offsets[env_i])
            hi = int(offsets[env_i + 1])
            n = hi - lo
            if n <= 0:
                continue

            explore = (turns[env_i] < random_opening_plies) or (u_eps[idx_i] < epsilon)
            if explore:
                if u_exch[idx_i] < exchange_boost:
                    exch = np.flatnonzero(mtypes[lo:hi] == int(MoveType.EXCHANGE))
                    if exch.size > 0:
                        actions[env_i] = int(rng.choice(exch))
                        continue
                actions[env_i] = int(rng.integers(0, n))
            else:
                sc = scores[lo:hi]
                mx = sc.max()
                best = np.flatnonzero(sc == mx)
                actions[env_i] = int(best[0] if best.size == 1 else rng.choice(best))
        return actions

    return _policy


@dataclass
class _ReservoirEntry:
    ply: int
    mover: int
    sample: dict[str, Any]


@dataclass(frozen=True)
class SelfPlaySummary:
    num_games: int
    num_samples: int
    shard_paths: list[str]
    elapsed_sec: float
    games_per_sec: float
    turns_per_sec: float
    exchange_rate: float
    bingo_rate: float
    pass_rate: float
    mean_score: float
    master_seed: int


def generate_selfplay_data(
    ctx: GameContext,
    policy_fn: Callable[[ObsView, CSRMovesView, np.ndarray], np.ndarray],
    out_dir: Path | str,
    num_games: int,
    gen: int,
    worker: int = 0,
    samples_per_game: int = 2,
    batch_size: int = 256,
    num_threads: int = 20,
    shard_size: int = 250_000,
    sample_seed: int | None = None,
    log_every_games: int = 50_000,
    use_endgame_solver: bool = False,
    eg_soft_sec: float = 0.015,
    eg_hard_sec: float = 0.040,
    eg_first_win: bool = True,
    eg_margin: int = 100,
) -> SelfPlaySummary:
    """Generate `num_games` self-play games and save compact Rung-2-ready `.npz` shards.

    Uses continuous auto-reset across `batch_size` parallel C envs (zero stragglers) and
    online Algorithm R reservoir sampling (`samples_per_game` distinct random plies per game)
    while capturing both the mover's played-tile mask and the opponent's immediate reply mask.
    """
    if num_games <= 0:
        raise ValueError("num_games must be positive")
    if samples_per_game <= 0:
        raise ValueError("samples_per_game must be positive")

    master_seed = train_seed_for(gen, worker)
    game_seeds = ctx.xoshiro_seeds(master_seed, num_games)
    # Alternate starting player cleanly (0, 1, 0, 1, ...)
    game_starts = (np.arange(num_games, dtype=np.int32) & 1).astype(np.int32)

    sample_rng = np.random.default_rng(
        (master_seed ^ 0x9E3779B97F4A7C15) if sample_seed is None else sample_seed
    )

    out_path = Path(out_dir)
    writer = ReplayShardWriter(out_path, shard_size=shard_size, prefix=f"gen{gen}_w{worker}")

    eff_batch = min(int(batch_size), int(num_games))
    active = np.ones((eff_batch,), dtype=np.uint8)
    slot_seeds = np.zeros((eff_batch,), dtype=np.uint64)
    slot_starts = np.zeros((eff_batch,), dtype=np.int32)
    slot_seeds[:] = game_seeds[:eff_batch]
    slot_starts[:] = game_starts[:eff_batch]
    next_game = eff_batch

    reservoirs: list[list[_ReservoirEntry]] = [[] for _ in range(eff_batch)]
    slot_ply = np.zeros((eff_batch,), dtype=np.int32)

    games_done = 0
    total_turns = 0
    total_exch = 0
    total_pass = 0
    total_bingo = 0
    sum_final_scores = 0
    next_log = log_every_games

    t0 = time.perf_counter()

    with VecGameEnv(
        ctx,
        batch_size=eff_batch,
        num_threads=num_threads,
        include_diagnostics=False,
    ) as vec:
        vec.reset_paired(slot_seeds, slot_starts, env_mask=active)
        obs, csr = vec.observe_and_gen_csr(
            env_mask=active,
            sort_by_equity=False,
            sort_moves=False,
        )

        while np.any(active):
            live_bool = active == 1
            live_envs = np.flatnonzero(live_bool)
            actions = np.full((eff_batch,), -1, dtype=np.int32)
            need_policy = live_bool
            if use_endgame_solver:
                eg_mask = live_bool & (obs.bag_size == 0)
                if eg_margin > 0:
                    eg_mask = eg_mask & (np.abs(obs.my_score - obs.opp_score) <= eg_margin)
                if np.any(eg_mask):
                    eg_idx, _, eg_dep = vec.solve_endgame(
                        env_mask=eg_mask.astype(np.uint8),
                        soft_time_limit=eg_soft_sec,
                        hard_time_limit=eg_hard_sec,
                        first_win=eg_first_win,
                    )
                    solved = eg_mask & (eg_idx >= 0) & (eg_dep >= 1)
                    if np.any(solved):
                        actions[solved] = eg_idx[solved]
                        need_policy = live_bool & (~solved)
            if np.any(need_policy):
                chosen = np.asarray(policy_fn(obs, csr, need_policy), dtype=np.int32)
                actions[need_policy] = chosen[need_policy]
            live_choices = actions[live_bool]
            live_counts = csr.num_moves[live_bool]
            if np.any(live_choices < 0) or np.any(live_choices >= live_counts):
                raise ValueError("Self-play policy returned out-of-range move index")

            offsets = csr.move_offsets
            flat_chosen = offsets[live_envs] + live_choices
            chosen_mtype = csr.move_type[flat_chosen]
            chosen_bingo = csr.is_bingo[flat_chosen]
            total_turns += int(live_envs.size)
            total_exch += int(np.sum(chosen_mtype == int(MoveType.EXCHANGE)))
            total_pass += int(np.sum(chosen_mtype == int(MoveType.PASS)))
            total_bingo += int(np.sum(chosen_bingo != 0))

            # Vectorized random draws for Algorithm R reservoir sampling across live envs
            plies_live = slot_ply[live_envs]
            rand_slots = np.where(
                plies_live < samples_per_game,
                plies_live,
                np.floor(sample_rng.random(live_envs.size) * (plies_live + 1)).astype(np.int32),
            )

            # Update opp_reply_mask for any (ply - 1) reservoir entries & accept sampled turns
            for idx_i, env_i in enumerate(live_envs):
                p = int(plies_live[idx_i])
                f_idx = int(flat_chosen[idx_i])
                res_list = reservoirs[env_i]

                need_reply_entries = [e for e in res_list if e.ply == p - 1]
                r_slot = int(rand_slots[idx_i])
                accept = r_slot < samples_per_game

                if need_reply_entries or accept:
                    mtype_i = int(csr.move_type[f_idx])
                    row_i = int(csr.row[f_idx])
                    col_i = int(csr.col[f_idx])
                    dir_i = int(csr.dir[f_idx])
                    tiles_i = csr.tiles[f_idx]
                    score_i = int(csr.score[f_idx])
                    packed_mask = compute_placed_mask_packed(mtype_i, row_i, col_i, dir_i, tiles_i)

                    if need_reply_entries:
                        clipped_opp_sc = int(np.clip(score_i, -32768, 32767))
                        for e in need_reply_entries:
                            e.sample["opp_reply_mask"] = packed_mask
                            e.sample["has_opp_reply"] = np.uint8(1)
                            e.sample["opp_reply_score"] = np.int16(clipped_opp_sc)

                    if accept:
                        sample_dict: dict[str, Any] = {
                            "board_tiles": obs.board_tiles[env_i].reshape(BOARD_SQUARES).copy(),
                            "board_is_blank": obs.board_is_blank[env_i].reshape(BOARD_SQUARES).copy(),
                            "cross_sets": obs.cross_sets[env_i].reshape(BOARD_SQUARES, 2).astype(np.uint32, copy=True),
                            "cross_scores": np.clip(
                                obs.cross_scores[env_i].reshape(BOARD_SQUARES, 2), -32768, 32767
                            ).astype(np.int16),
                            "anchors": obs.anchors[env_i].reshape(BOARD_SQUARES, 2).copy(),
                            "my_rack": obs.my_rack[env_i].copy(),
                            "unseen_counts": obs.unseen_counts[env_i].copy(),
                            "scalars": np.clip(obs.scalars[env_i, :6], -32768, 32767).astype(np.int16),
                            "move_type": np.uint8(mtype_i),
                            "row": np.uint8(row_i),
                            "col": np.uint8(col_i),
                            "dir": np.uint8(dir_i),
                            "tiles_length": np.uint8(csr.tiles_length[f_idx]),
                            "tiles_played": np.uint8(csr.tiles_played[f_idx]),
                            "tiles": tiles_i.copy(),
                            "tile_is_blank": csr.tile_is_blank[f_idx].copy(),
                            "score": np.int16(np.clip(score_i, -32768, 32767)),
                            "leave_counts": csr.leave_counts[f_idx].copy(),
                            "is_bingo": np.uint8(csr.is_bingo[f_idx]),
                            "wdl": np.uint8(1),
                            "spread": np.int16(0),
                            "my_placed_mask": packed_mask,
                            "opp_reply_mask": np.zeros((PACKED_MASK_BYTES,), dtype=np.uint8),
                            "has_opp_reply": np.uint8(0),
                            "opp_reply_score": np.int16(0),
                        }
                        entry = _ReservoirEntry(
                            ply=p,
                            mover=int(obs.player_on_turn[env_i]),
                            sample=sample_dict,
                        )
                        if r_slot < len(res_list):
                            res_list[r_slot] = entry
                        else:
                            res_list.append(entry)

                slot_ply[env_i] = p + 1

            # Step all active envs once
            obs, csr = vec.step_obs_gen_csr(
                move_indices=actions,
                auto_reply_policy=Policy.NONE,
                env_mask=active,
                sort_by_equity=False,
                sort_moves=False,
            )

            finished = (active == 1) & (obs.game_over == 1)
            if np.any(finished):
                s0, s1 = vec.get_scores()
                fin_envs = np.flatnonzero(finished)
                reset_mask = np.zeros((eff_batch,), dtype=np.uint8)

                for env_i in fin_envs:
                    sc0 = int(s0[env_i])
                    sc1 = int(s1[env_i])
                    sum_final_scores += sc0 + sc1
                    for e in reservoirs[env_i]:
                        my_fin = sc0 if e.mover == 0 else sc1
                        opp_fin = sc1 if e.mover == 0 else sc0
                        sp = my_fin - opp_fin
                        e.sample["wdl"] = np.uint8(2 if sp > 0 else (1 if sp == 0 else 0))
                        e.sample["spread"] = np.int16(np.clip(sp, -32768, 32767))
                        writer.add(e.sample)
                    reservoirs[env_i].clear()
                    slot_ply[env_i] = 0
                    games_done += 1

                    if next_game < num_games:
                        slot_seeds[env_i] = game_seeds[next_game]
                        slot_starts[env_i] = game_starts[next_game]
                        next_game += 1
                        reset_mask[env_i] = 1
                    else:
                        active[env_i] = 0

                if np.any(reset_mask):
                    vec.reset_paired(slot_seeds, slot_starts, env_mask=reset_mask)
                    # Observe & gen ONLY for newly reset slots, then repack all active envs
                    obs, _ = vec.observe_and_gen_csr(
                        env_mask=reset_mask,
                        sort_by_equity=False,
                        sort_moves=False,
                    )
                    csr = vec.repack_moves_csr(env_mask=active)
                elif np.any(active):
                    # Some slots became inactive without resets; repack remaining active envs
                    csr = vec.repack_moves_csr(env_mask=active)

                if log_every_games > 0 and games_done >= next_log:
                    dt = time.perf_counter() - t0
                    print(
                        f"[selfplay gen={gen}] {games_done:,}/{num_games:,} games "
                        f"({games_done / max(dt, 1e-6):,.1f} games/s, "
                        f"{total_turns / max(dt, 1e-6):,.0f} turns/s, "
                        f"exch={100.0 * total_exch / max(total_turns, 1):.2f}%, "
                        f"bingo={100.0 * total_bingo / max(total_turns, 1):.2f}%)",
                        flush=True,
                    )
                    next_log += log_every_games

    shard_paths = writer.close()
    elapsed = time.perf_counter() - t0
    summary = SelfPlaySummary(
        num_games=games_done,
        num_samples=writer.total_written,
        shard_paths=[str(p) for p in shard_paths],
        elapsed_sec=elapsed,
        games_per_sec=(games_done / elapsed) if elapsed > 0 else 0.0,
        turns_per_sec=(total_turns / elapsed) if elapsed > 0 else 0.0,
        exchange_rate=(total_exch / total_turns) if total_turns > 0 else 0.0,
        bingo_rate=(total_bingo / total_turns) if total_turns > 0 else 0.0,
        pass_rate=(total_pass / total_turns) if total_turns > 0 else 0.0,
        mean_score=(sum_final_scores / (2.0 * games_done)) if games_done > 0 else 0.0,
        master_seed=master_seed,
    )
    meta_path = out_path / f"gen{gen}_w{worker}_manifest.json"
    meta_path.write_text(
        json.dumps(
            {
                "gen": gen,
                "worker": worker,
                "master_seed": master_seed,
                "num_games": summary.num_games,
                "num_samples": summary.num_samples,
                "samples_per_game": samples_per_game,
                "elapsed_sec": round(summary.elapsed_sec, 3),
                "games_per_sec": round(summary.games_per_sec, 2),
                "turns_per_sec": round(summary.turns_per_sec, 2),
                "exchange_rate": round(summary.exchange_rate, 6),
                "bingo_rate": round(summary.bingo_rate, 6),
                "pass_rate": round(summary.pass_rate, 6),
                "mean_score": round(summary.mean_score, 3),
                "shards": summary.shard_paths,
            },
            indent=2,
        )
        + "\n"
    )
    return summary
