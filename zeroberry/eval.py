"""Paired-seed evaluation harness (pure-C built-in matches & batched Python policies)."""

from __future__ import annotations

import ctypes
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from zeroberry._lib import (
    MoveType,
    MRLMatchResult,
    Policy,
    check_status,
    i32_ptr,
    u64_ptr,
)
from zeroberry.env import CSRMovesView, MovesView, ObsView, GameContext, VecGameEnv

Z_95 = 1.959963984540054

# Locked disjoint seed ranges (never tune hyperparams or pick checkpoints on TEST_SEED!)
TEST_SEED = 42
TEST_PAIRS = 10_000
VAL_SEED = 100_000
VAL_SCREEN_PAIRS = 2_000
VAL_CONFIRM_PAIRS = 10_000
TRAIN_SEED_BASE = 1_000_000
_TRAIN_GEN_STRIDE = 10_000


def get_eval_split_config(split: str) -> tuple[int, int]:
    """Return `(master_seed, default_num_pairs)` for a canonical eval split."""
    s = split.lower().strip()
    if s == "screen":
        return VAL_SEED, VAL_SCREEN_PAIRS
    if s == "confirm":
        return VAL_SEED, VAL_CONFIRM_PAIRS
    if s == "test":
        return TEST_SEED, TEST_PAIRS
    raise ValueError(f"Unknown eval split {split!r}; expected 'screen', 'confirm', or 'test'")


def train_seed_for(gen: int, worker: int = 0) -> int:
    """Return a strictly disjoint training master seed >= TRAIN_SEED_BASE."""
    if gen < 0:
        raise ValueError(f"gen must be >= 0, got {gen}")
    if worker < 0 or worker >= _TRAIN_GEN_STRIDE:
        raise ValueError(f"worker must be in [0, {_TRAIN_GEN_STRIDE}), got {worker}")
    seed = TRAIN_SEED_BASE + int(gen) * _TRAIN_GEN_STRIDE + int(worker)
    assert seed >= TRAIN_SEED_BASE and seed != TEST_SEED and seed != VAL_SEED
    return seed


@dataclass(frozen=True)
class BehaviorStats:
    """Aggregate move-choice statistics for seat 0 during an evaluation match."""

    turns: int
    placements: int
    exchanges: int
    passes: int
    bingos: int
    exchange_rate: float
    pass_rate: float
    bingo_rate: float
    avg_tiles_played: float
    avg_tiles_placed: float
    avg_move_score: float

    def to_dict(self) -> dict[str, int | float]:
        return {
            "turns": self.turns,
            "placements": self.placements,
            "exchanges": self.exchanges,
            "passes": self.passes,
            "bingos": self.bingos,
            "exchange_rate": round(self.exchange_rate, 6),
            "pass_rate": round(self.pass_rate, 6),
            "bingo_rate": round(self.bingo_rate, 6),
            "avg_tiles_played": round(self.avg_tiles_played, 4),
            "avg_tiles_placed": round(self.avg_tiles_placed, 4),
            "avg_move_score": round(self.avg_move_score, 4),
        }


class _BehaviorAccumulator:
    def __init__(self) -> None:
        self.turns = 0
        self.placements = 0
        self.exchanges = 0
        self.passes = 0
        self.bingos = 0
        self.sum_tiles_all = 0
        self.sum_tiles_placed = 0
        self.sum_score = 0

    def update_csr(
        self,
        csr: CSRMovesView,
        actions: np.ndarray,
        live_mask: np.ndarray,
    ) -> None:
        live_envs = np.flatnonzero(live_mask)
        if live_envs.size == 0:
            return
        flat_idx = csr.move_offsets[live_envs] + actions[live_envs]
        mtype = csr.move_type[flat_idx]
        tplayed = csr.tiles_played[flat_idx]
        is_b = csr.is_bingo[flat_idx]
        sc = csr.score[flat_idx]

        n = int(flat_idx.size)
        is_place = mtype == int(MoveType.TILE_PLACEMENT)
        self.turns += n
        self.placements += int(np.sum(is_place))
        self.exchanges += int(np.sum(mtype == int(MoveType.EXCHANGE)))
        self.passes += int(np.sum(mtype == int(MoveType.PASS)))
        self.bingos += int(np.sum(is_b != 0))
        self.sum_tiles_all += int(np.sum(tplayed, dtype=np.int64))
        self.sum_tiles_placed += int(np.sum(tplayed[is_place], dtype=np.int64))
        self.sum_score += int(np.sum(sc, dtype=np.int64))

    def finalize(self) -> BehaviorStats:
        t = self.turns
        p = self.placements
        return BehaviorStats(
            turns=t,
            placements=p,
            exchanges=self.exchanges,
            passes=self.passes,
            bingos=self.bingos,
            exchange_rate=(self.exchanges / t) if t > 0 else 0.0,
            pass_rate=(self.passes / t) if t > 0 else 0.0,
            bingo_rate=(self.bingos / t) if t > 0 else 0.0,
            avg_tiles_played=(self.sum_tiles_all / t) if t > 0 else 0.0,
            avg_tiles_placed=(self.sum_tiles_placed / p) if p > 0 else 0.0,
            avg_move_score=(self.sum_score / t) if t > 0 else 0.0,
        )


@dataclass(frozen=True)
class PairedEvalSummary:
    num_pairs: int
    num_games: int
    p0_wins: int
    p0_losses: int
    draws: int
    pair_sweeps: int
    pair_splits: int
    pair_losses: int
    pair_other: int
    win_rate: float
    win_rate_se: float
    win_rate_ci95: tuple[float, float]
    mean_spread: float
    mean_spread_se: float
    spread_ci95: tuple[float, float]
    mean_p0_score: float
    mean_p1_score: float
    total_turns: int
    elapsed_sec: float
    games_per_sec: float
    turns_per_sec: float
    p0_scores: np.ndarray | None = None
    p1_scores: np.ndarray | None = None
    behavior: BehaviorStats | None = None

    def to_dict(
        self,
        *,
        split: str | None = None,
        seed: int | None = None,
    ) -> dict:
        ci95 = float(Z_95 * self.win_rate_se) if not math.isnan(self.win_rate_se) else None
        sp_ci95 = (
            float(Z_95 * self.mean_spread_se) if not math.isnan(self.mean_spread_se) else None
        )
        out: dict = {}
        if split is not None:
            out["split"] = split
        if seed is not None:
            out["seed"] = int(seed)
        out.update(
            {
                "pairs": self.num_pairs,
                "games": self.num_games,
                "win_rate": round(self.win_rate, 6),
                "ci95": round(ci95, 6) if ci95 is not None else None,
                "mean_spread": round(self.mean_spread, 4),
                "spread_ci95": round(sp_ci95, 4) if sp_ci95 is not None else None,
                "wins": self.p0_wins,
                "losses": self.p0_losses,
                "draws": self.draws,
                "pair_sweeps": self.pair_sweeps,
                "pair_splits": self.pair_splits,
                "pair_losses": self.pair_losses,
                "pair_other": self.pair_other,
                "mean_p0_score": round(self.mean_p0_score, 3),
                "mean_p1_score": round(self.mean_p1_score, 3),
                "total_turns": self.total_turns,
                "elapsed_sec": round(self.elapsed_sec, 3),
                "games_per_sec": round(self.games_per_sec, 2),
                "turns_per_sec": round(self.turns_per_sec, 2),
            }
        )
        if self.behavior is not None:
            out["behavior"] = self.behavior.to_dict()
        return out

    def format_summary(self, label: str = "p0 vs p1") -> str:
        lo_wr, hi_wr = self.win_rate_ci95
        lo_sp, hi_sp = self.spread_ci95
        base = (
            f"{label} ({self.num_pairs} pairs = {self.num_games} games)\n"
            f"  Win rate:    {self.win_rate * 100:.2f}% ± {Z_95 * self.win_rate_se * 100:.2f}% "
            f"(95% CI [{lo_wr * 100:.2f}%, {hi_wr * 100:.2f}%])\n"
            f"  Games W/L/D: {self.p0_wins} / {self.p0_losses} / {self.draws}\n"
            f"  Pairs 2-0 / 1-1 / 0-2 / tie-half: "
            f"{self.pair_sweeps} / {self.pair_splits} / {self.pair_losses} / {self.pair_other}\n"
            f"  Mean spread: {self.mean_spread:+.2f} ± {Z_95 * self.mean_spread_se:.2f} "
            f"(95% CI [{lo_sp:+.2f}, {hi_sp:+.2f}])\n"
            f"  Mean scores: p0={self.mean_p0_score:.2f}, p1={self.mean_p1_score:.2f}\n"
            f"  Throughput:  {self.games_per_sec:,.1f} games/s, "
            f"{self.turns_per_sec:,.1f} turns/s ({self.elapsed_sec:.2f}s)"
        )
        if self.behavior is not None:
            b = self.behavior
            base += (
                f"\n  Behavior:    exch={b.exchange_rate * 100:.2f}%, "
                f"bingo={b.bingo_rate * 100:.2f}%, pass={b.pass_rate * 100:.2f}%, "
                f"tiles/turn={b.avg_tiles_played:.2f}, score/turn={b.avg_move_score:.2f}"
            )
        return base


def summarize_paired_scores(
    p0_scores: np.ndarray,
    p1_scores: np.ndarray,
    total_turns: int = 0,
    elapsed_sec: float = 0.0,
    keep_scores: bool = False,
    behavior: BehaviorStats | None = None,
) -> PairedEvalSummary:
    """Compute paired-seed win rate, spread, and 95% CIs from per-game score arrays.

    `p0_scores` and `p1_scores` may have shape `(num_pairs, 2)` or `(2 * num_pairs,)`,
    where pair `i` consists of game `2*i` (p0 starts) and game `2*i+1` (p1 starts).
    """
    s0 = np.asarray(p0_scores, dtype=np.int32).reshape(-1, 2)
    s1 = np.asarray(p1_scores, dtype=np.int32).reshape(-1, 2)
    if s0.shape != s1.shape or s0.shape[0] == 0:
        raise ValueError(f"Invalid score shapes: {s0.shape} vs {s1.shape}")

    num_pairs = int(s0.shape[0])
    num_games = num_pairs * 2

    wins_mat = (s0 > s1).astype(np.float64) + 0.5 * (s0 == s1).astype(np.float64)
    p0_wins = int(np.sum(s0 > s1))
    p0_losses = int(np.sum(s0 < s1))
    draws = int(np.sum(s0 == s1))

    pair_wr = wins_mat.mean(axis=1)
    pair_sweeps = int(np.sum(pair_wr == 1.0))
    pair_splits = int(np.sum(pair_wr == 0.5))
    pair_losses = int(np.sum(pair_wr == 0.0))
    pair_other = num_pairs - pair_sweeps - pair_splits - pair_losses

    win_rate = float(pair_wr.mean())
    if num_pairs > 1:
        win_rate_se = float(pair_wr.std(ddof=1) / math.sqrt(num_pairs))
        wr_lo = max(0.0, win_rate - Z_95 * win_rate_se)
        wr_hi = min(1.0, win_rate + Z_95 * win_rate_se)
    else:
        win_rate_se = float("nan")
        wr_lo = float("nan")
        wr_hi = float("nan")

    spread_mat = (s0 - s1).astype(np.float64)
    pair_spread = spread_mat.mean(axis=1)
    mean_spread = float(pair_spread.mean())
    if num_pairs > 1:
        mean_spread_se = float(pair_spread.std(ddof=1) / math.sqrt(num_pairs))
        sp_lo = mean_spread - Z_95 * mean_spread_se
        sp_hi = mean_spread + Z_95 * mean_spread_se
    else:
        mean_spread_se = float("nan")
        sp_lo = float("nan")
        sp_hi = float("nan")

    gps = (num_games / elapsed_sec) if elapsed_sec > 0.0 else 0.0
    tps = (total_turns / elapsed_sec) if elapsed_sec > 0.0 else 0.0

    return PairedEvalSummary(
        num_pairs=num_pairs,
        num_games=num_games,
        p0_wins=p0_wins,
        p0_losses=p0_losses,
        draws=draws,
        pair_sweeps=pair_sweeps,
        pair_splits=pair_splits,
        pair_losses=pair_losses,
        pair_other=pair_other,
        win_rate=win_rate,
        win_rate_se=win_rate_se,
        win_rate_ci95=(wr_lo, wr_hi),
        mean_spread=mean_spread,
        mean_spread_se=mean_spread_se,
        spread_ci95=(sp_lo, sp_hi),
        mean_p0_score=float(s0.mean()),
        mean_p1_score=float(s1.mean()),
        total_turns=int(total_turns),
        elapsed_sec=float(elapsed_sec),
        games_per_sec=gps,
        turns_per_sec=tps,
        p0_scores=(s0.copy() if keep_scores else None),
        p1_scores=(s1.copy() if keep_scores else None),
        behavior=behavior,
    )


def evaluate_builtin_paired(
    ctx: GameContext,
    policy0: Policy | int,
    policy1: Policy | int,
    num_pairs: int,
    master_seed: int = 42,
    seeds: np.ndarray | None = None,
    num_threads: int = 20,
    record_all_moves: bool = False,
    return_scores: bool = False,
) -> PairedEvalSummary:
    """Run a pure-C multi-threaded paired-seed match between built-in policies."""
    if seeds is None:
        seed_arr = ctx.xoshiro_seeds(master_seed, num_pairs)
    else:
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        num_pairs = int(seed_arr.shape[0])

    p0_scores = np.empty((num_pairs * 2,), dtype=np.int32) if return_scores else None
    p1_scores = np.empty((num_pairs * 2,), dtype=np.int32) if return_scores else None
    c_res = MRLMatchResult()

    t0 = time.perf_counter()
    check_status(
        ctx._lib.mrl_run_paired_match(
            ctx.handle,
            int(policy0),
            int(policy1),
            u64_ptr(seed_arr),
            int(num_pairs),
            int(num_threads),
            int(record_all_moves),
            ctypes.byref(c_res),
            i32_ptr(p0_scores),
            i32_ptr(p1_scores),
        ),
        "mrl_run_paired_match",
    )
    elapsed = time.perf_counter() - t0

    wr = float(c_res.p0_win_rate)
    sp = float(c_res.mean_spread)
    if int(c_res.num_pairs) > 1:
        wr_se = float(c_res.p0_win_rate_se)
        sp_se = float(c_res.mean_spread_se)
        wr_ci = (max(0.0, wr - Z_95 * wr_se), min(1.0, wr + Z_95 * wr_se))
        sp_ci = (sp - Z_95 * sp_se, sp + Z_95 * sp_se)
    else:
        wr_se = float("nan")
        sp_se = float("nan")
        wr_ci = (float("nan"), float("nan"))
        sp_ci = (float("nan"), float("nan"))
    num_games = int(c_res.num_games)
    total_turns = int(c_res.total_turns)

    return PairedEvalSummary(
        num_pairs=int(c_res.num_pairs),
        num_games=num_games,
        p0_wins=int(c_res.p0_wins),
        p0_losses=int(c_res.p0_losses),
        draws=int(c_res.draws),
        pair_sweeps=int(c_res.pair_sweeps),
        pair_splits=int(c_res.pair_splits),
        pair_losses=int(c_res.pair_losses),
        pair_other=int(c_res.pair_other),
        win_rate=wr,
        win_rate_se=wr_se,
        win_rate_ci95=wr_ci,
        mean_spread=sp,
        mean_spread_se=sp_se,
        spread_ci95=sp_ci,
        mean_p0_score=float(c_res.mean_p0_score),
        mean_p1_score=float(c_res.mean_p1_score),
        total_turns=total_turns,
        elapsed_sec=elapsed,
        games_per_sec=(num_games / elapsed) if elapsed > 0.0 else 0.0,
        turns_per_sec=(total_turns / elapsed) if elapsed > 0.0 else 0.0,
        p0_scores=(p0_scores.reshape(num_pairs, 2) if p0_scores is not None else None),
        p1_scores=(p1_scores.reshape(num_pairs, 2) if p1_scores is not None else None),
    )


BatchedPolicyFn = Callable[[ObsView, MovesView, np.ndarray, np.ndarray], np.ndarray]


def evaluate_python_policy_paired(
    ctx: GameContext,
    policy_fn: BatchedPolicyFn,
    opponent_policy: Policy = Policy.HASTY,
    num_pairs: int = 100,
    master_seed: int = 42,
    seeds: np.ndarray | None = None,
    batch_size: int = 64,
    num_threads: int = 20,
    max_moves: int = 4096,
    include_diagnostics: bool = False,
    sort_by_equity: bool = False,
    sort_moves: bool = False,
    return_scores: bool = False,
) -> PairedEvalSummary:
    """Evaluate a batched Python policy (as seat 0) vs a built-in opponent (seat 1)
    over `num_pairs` paired seeds (`2 * num_pairs` games) using `VecGameEnv`.
    """
    if opponent_policy not in (Policy.GREEDY, Policy.HASTY):
        raise ValueError("opponent_policy must be Policy.GREEDY or Policy.HASTY")

    if seeds is None:
        seed_arr = ctx.xoshiro_seeds(master_seed, num_pairs)
    else:
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        num_pairs = int(seed_arr.shape[0])

    # Build the 2*num_pairs game schedule:
    #   even index 2*i:   seed[i], starting_player=0 (agent moves first)
    #   odd  index 2*i+1: seed[i], starting_player=1 (opponent moves first)
    total_games = num_pairs * 2
    game_seeds = np.repeat(seed_arr, 2)
    game_starts = np.tile(np.array([0, 1], dtype=np.int32), num_pairs)

    p0_scores = np.zeros((total_games,), dtype=np.int32)
    p1_scores = np.zeros((total_games,), dtype=np.int32)
    total_turns = 0

    eff_batch = min(batch_size, total_games)
    t0 = time.perf_counter()

    with VecGameEnv(
        ctx,
        batch_size=eff_batch,
        num_threads=num_threads,
        max_moves=max_moves,
        include_diagnostics=include_diagnostics,
    ) as vec:
        for offset in range(0, total_games, eff_batch):
            chunk = min(eff_batch, total_games - offset)
            active = np.zeros((eff_batch,), dtype=np.uint8)
            active[:chunk] = 1

            chunk_seeds = np.zeros((eff_batch,), dtype=np.uint64)
            chunk_starts = np.zeros((eff_batch,), dtype=np.int32)
            chunk_seeds[:chunk] = game_seeds[offset : offset + chunk]
            chunk_starts[:chunk] = game_starts[offset : offset + chunk]

            vec.reset_paired(chunk_seeds, chunk_starts, env_mask=active)

            # For games where opponent starts (starting_player == 1), let opponent take opening turn
            opp_first_mask = (chunk_starts == 1).astype(np.uint8) & active
            if np.any(opp_first_mask):
                vec.play_policy(opponent_policy, env_mask=opp_first_mask)

            obs, moves, num_moves = vec.observe_and_gen(
                env_mask=active,
                sort_by_equity=sort_by_equity,
                sort_moves=sort_moves,
            )

            while True:
                live = (active == 1) & (obs.game_over == 0)
                if not np.any(live):
                    break
                actions = np.full((eff_batch,), -1, dtype=np.int32)
                chosen = np.asarray(policy_fn(obs, moves, num_moves, live), dtype=np.int32)
                actions[live] = chosen[live]

                obs, moves, num_moves = vec.step_obs_gen(
                    move_indices=actions,
                    auto_reply_policy=opponent_policy,
                    env_mask=live.astype(np.uint8),
                    sort_by_equity=sort_by_equity,
                    sort_moves=sort_moves,
                )

            s0, s1 = vec.get_scores()
            p0_scores[offset : offset + chunk] = s0[:chunk]
            p1_scores[offset : offset + chunk] = s1[:chunk]
            total_turns += int(obs.turn_number[:chunk].sum())

    elapsed = time.perf_counter() - t0
    return summarize_paired_scores(
        p0_scores,
        p1_scores,
        total_turns=total_turns,
        elapsed_sec=elapsed,
        keep_scores=return_scores,
    )


BatchedCSRPolicyFn = Callable[[ObsView, CSRMovesView, np.ndarray], np.ndarray]


def evaluate_python_policy_paired_csr(
    ctx: GameContext,
    policy_fn: BatchedCSRPolicyFn,
    opponent_policy: Policy = Policy.HASTY,
    num_pairs: int = VAL_SCREEN_PAIRS,
    master_seed: int = VAL_SEED,
    seeds: np.ndarray | None = None,
    batch_size: int = 256,
    num_threads: int = 20,
    include_diagnostics: bool = False,
    sort_by_equity: bool = False,
    sort_moves: bool = False,
    return_scores: bool = False,
) -> PairedEvalSummary:
    """Evaluate a CSR batched Python policy (seat 0) vs a built-in opponent (seat 1)
    over `num_pairs` paired seeds, recording seat-0 behavioral diagnostics."""
    if opponent_policy not in (Policy.GREEDY, Policy.HASTY):
        raise ValueError("opponent_policy must be Policy.GREEDY or Policy.HASTY")

    if seeds is None:
        seed_arr = ctx.xoshiro_seeds(master_seed, num_pairs)
    else:
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        num_pairs = int(seed_arr.shape[0])

    total_games = num_pairs * 2
    game_seeds = np.repeat(seed_arr, 2)
    game_starts = np.tile(np.array([0, 1], dtype=np.int32), num_pairs)

    p0_scores = np.zeros((total_games,), dtype=np.int32)
    p1_scores = np.zeros((total_games,), dtype=np.int32)
    total_turns = 0
    beh = _BehaviorAccumulator()

    eff_batch = min(batch_size, total_games)
    t0 = time.perf_counter()

    with VecGameEnv(
        ctx,
        batch_size=eff_batch,
        num_threads=num_threads,
        include_diagnostics=include_diagnostics,
    ) as vec:
        for offset in range(0, total_games, eff_batch):
            chunk = min(eff_batch, total_games - offset)
            active = np.zeros((eff_batch,), dtype=np.uint8)
            active[:chunk] = 1

            chunk_seeds = np.zeros((eff_batch,), dtype=np.uint64)
            chunk_starts = np.zeros((eff_batch,), dtype=np.int32)
            chunk_seeds[:chunk] = game_seeds[offset : offset + chunk]
            chunk_starts[:chunk] = game_starts[offset : offset + chunk]

            vec.reset_paired(chunk_seeds, chunk_starts, env_mask=active)

            opp_first_mask = (chunk_starts == 1).astype(np.uint8) & active
            if np.any(opp_first_mask):
                vec.play_policy(opponent_policy, env_mask=opp_first_mask)

            obs, csr = vec.observe_and_gen_csr(
                env_mask=active,
                sort_by_equity=sort_by_equity,
                sort_moves=sort_moves,
            )

            while True:
                live = (active == 1) & (obs.game_over == 0)
                if not np.any(live):
                    break
                actions = np.full((eff_batch,), -1, dtype=np.int32)
                chosen = np.asarray(policy_fn(obs, csr, live), dtype=np.int32)
                if chosen.shape != (eff_batch,):
                    raise ValueError(f"policy_fn returned shape {chosen.shape}, expected ({eff_batch},)")
                live_choices = chosen[live]
                live_counts = csr.num_moves[live]
                if np.any(live_choices < 0) or np.any(live_choices >= live_counts):
                    raise ValueError("policy_fn returned out-of-range move index for a live env")
                actions[live] = live_choices
                beh.update_csr(csr, actions, live)

                obs, csr = vec.step_obs_gen_csr(
                    move_indices=actions,
                    auto_reply_policy=opponent_policy,
                    env_mask=live.astype(np.uint8),
                    sort_by_equity=sort_by_equity,
                    sort_moves=sort_moves,
                )

            s0, s1 = vec.get_scores()
            p0_scores[offset : offset + chunk] = s0[:chunk]
            p1_scores[offset : offset + chunk] = s1[:chunk]
            total_turns += int(obs.turn_number[:chunk].sum())

    elapsed = time.perf_counter() - t0
    return summarize_paired_scores(
        p0_scores,
        p1_scores,
        total_turns=total_turns,
        elapsed_sec=elapsed,
        keep_scores=return_scores,
        behavior=beh.finalize(),
    )


def evaluate_python_vs_python_paired_csr(
    ctx: GameContext,
    policy0_fn: BatchedCSRPolicyFn,
    policy1_fn: BatchedCSRPolicyFn,
    num_pairs: int = VAL_SCREEN_PAIRS,
    master_seed: int = VAL_SEED,
    seeds: np.ndarray | None = None,
    batch_size: int = 256,
    num_threads: int = 20,
    include_diagnostics: bool = False,
    sort_by_equity: bool = False,
    sort_moves: bool = False,
    return_scores: bool = False,
) -> PairedEvalSummary:
    """Evaluate two CSR batched Python policies (`policy0_fn` vs `policy1_fn`) on paired seeds.

    Batches `starting_player=0` games separately from `starting_player=1` games so every
    active env in a step belongs to the same seat (one batched GPU forward pass per ply).
    Records behavioral diagnostics for seat 0 (`policy0_fn`).
    """
    if seeds is None:
        seed_arr = ctx.xoshiro_seeds(master_seed, num_pairs)
    else:
        seed_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        num_pairs = int(seed_arr.shape[0])

    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    total_turns = 0
    beh = _BehaviorAccumulator()

    eff_batch = min(batch_size, num_pairs)
    t0 = time.perf_counter()

    with VecGameEnv(
        ctx,
        batch_size=eff_batch,
        num_threads=num_threads,
        include_diagnostics=include_diagnostics,
    ) as vec:
        for start_p in (0, 1):
            for offset in range(0, num_pairs, eff_batch):
                chunk = min(eff_batch, num_pairs - offset)
                active = np.zeros((eff_batch,), dtype=np.uint8)
                active[:chunk] = 1

                chunk_seeds = np.zeros((eff_batch,), dtype=np.uint64)
                chunk_starts = np.full((eff_batch,), start_p, dtype=np.int32)
                chunk_seeds[:chunk] = seed_arr[offset : offset + chunk]

                vec.reset_paired(chunk_seeds, chunk_starts, env_mask=active)
                obs, csr = vec.observe_and_gen_csr(
                    env_mask=active,
                    sort_by_equity=sort_by_equity,
                    sort_moves=sort_moves,
                )

                cur_player = start_p
                while True:
                    live = (active == 1) & (obs.game_over == 0)
                    if not np.any(live):
                        break
                    if not np.all(obs.player_on_turn[live] == cur_player):
                        raise RuntimeError(
                            f"Expected all live envs on turn for seat {cur_player}, "
                            f"got {obs.player_on_turn[live]}"
                        )
                    actions = np.full((eff_batch,), -1, dtype=np.int32)
                    fn = policy0_fn if cur_player == 0 else policy1_fn
                    chosen = np.asarray(fn(obs, csr, live), dtype=np.int32)
                    if chosen.shape != (eff_batch,):
                        raise ValueError(
                            f"policy{cur_player}_fn returned shape {chosen.shape}, expected ({eff_batch},)"
                        )
                    live_choices = chosen[live]
                    live_counts = csr.num_moves[live]
                    if np.any(live_choices < 0) or np.any(live_choices >= live_counts):
                        raise ValueError(
                            f"policy{cur_player}_fn returned out-of-range move index for a live env"
                        )
                    actions[live] = live_choices
                    if cur_player == 0:
                        beh.update_csr(csr, actions, live)

                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=actions,
                        auto_reply_policy=Policy.NONE,
                        env_mask=live.astype(np.uint8),
                        sort_by_equity=sort_by_equity,
                        sort_moves=sort_moves,
                    )
                    cur_player = 1 - cur_player

                s0, s1 = vec.get_scores()
                p0_scores[offset : offset + chunk, start_p] = s0[:chunk]
                p1_scores[offset : offset + chunk, start_p] = s1[:chunk]
                total_turns += int(obs.turn_number[:chunk].sum())

    elapsed = time.perf_counter() - t0
    return summarize_paired_scores(
        p0_scores,
        p1_scores,
        total_turns=total_turns,
        elapsed_sec=elapsed,
        keep_scores=return_scores,
        behavior=beh.finalize(),
    )
