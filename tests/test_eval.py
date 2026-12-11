"""Unit tests for paired-seed evaluation harness and MAGPIE CLI ground-truth cross-check."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np

from zeroberry import (
    Policy,
    GameContext,
    evaluate_builtin_paired,
    evaluate_python_policy_paired,
    summarize_paired_scores,
)


def test_greedy_vs_greedy_exact_paired_symmetry(ctx: GameContext):
    """Symmetric deterministic Greedy vs Greedy on paired seeds must yield 50.0% WR & 0.0 spread."""
    res = evaluate_builtin_paired(
        ctx,
        Policy.GREEDY,
        Policy.GREEDY,
        num_pairs=100,
        master_seed=42,
        num_threads=8,
        return_scores=True,
    )
    assert res.num_pairs == 100
    assert res.num_games == 200
    assert res.win_rate == 0.5
    assert res.win_rate_se == 0.0
    assert res.mean_spread == 0.0
    assert res.mean_spread_se == 0.0
    assert res.pair_sweeps == 0
    assert res.pair_losses == 0
    assert res.pair_splits == 100
    assert res.pair_other == 0

    # Verify NumPy summarizer matches C Welford stats identically
    np_res = summarize_paired_scores(
        res.p0_scores, res.p1_scores, total_turns=res.total_turns, elapsed_sec=res.elapsed_sec
    )
    assert np_res.win_rate == res.win_rate
    assert np_res.mean_spread == res.mean_spread
    assert np_res.p0_wins == res.p0_wins
    assert np_res.draws == res.draws


def test_summarize_paired_scores_matches_c_welford_on_asymmetric_match(ctx: GameContext):
    res = evaluate_builtin_paired(
        ctx,
        Policy.HASTY,
        Policy.GREEDY,
        num_pairs=200,
        master_seed=123,
        num_threads=8,
        return_scores=True,
    )
    np_res = summarize_paired_scores(
        res.p0_scores, res.p1_scores, total_turns=res.total_turns, elapsed_sec=res.elapsed_sec
    )
    assert np_res.p0_wins == res.p0_wins
    assert np_res.p0_losses == res.p0_losses
    assert np_res.draws == res.draws
    assert np_res.pair_sweeps == res.pair_sweeps
    assert np_res.pair_splits == res.pair_splits
    assert np_res.pair_losses == res.pair_losses
    assert np_res.pair_other == res.pair_other
    assert np.isclose(np_res.win_rate, res.win_rate, atol=1e-12)
    assert np.isclose(np_res.win_rate_se, res.win_rate_se, atol=1e-12)
    assert np.isclose(np_res.mean_spread, res.mean_spread, atol=1e-12)
    assert np.isclose(np_res.mean_spread_se, res.mean_spread_se, atol=1e-12)
    # HastyBot should clearly beat Greedy
    assert res.win_rate > 0.60
    assert res.mean_spread > 25.0


def test_python_policy_eval_matches_builtin_c_eval(ctx: GameContext):
    """evaluate_python_policy_paired with sorted Greedy must match pure-C Greedy vs HastyBot."""
    c_res = evaluate_builtin_paired(
        ctx,
        Policy.GREEDY,
        Policy.HASTY,
        num_pairs=40,
        master_seed=99,
        num_threads=8,
        return_scores=True,
    )

    def py_greedy_sorted(obs, moves, num_moves, live):
        # Since sort_moves=True, sort_by_equity=False, index 0 is canonical best score move
        return np.zeros((len(num_moves),), dtype=np.int32)

    py_res = evaluate_python_policy_paired(
        ctx,
        py_greedy_sorted,
        opponent_policy=Policy.HASTY,
        num_pairs=40,
        master_seed=99,
        batch_size=32,
        num_threads=8,
        sort_by_equity=False,
        sort_moves=True,
        return_scores=True,
    )
    assert np.array_equal(py_res.p0_scores, c_res.p0_scores)
    assert np.array_equal(py_res.p1_scores, c_res.p1_scores)
    assert py_res.total_turns == c_res.total_turns
    assert np.isclose(py_res.win_rate, c_res.win_rate, atol=1e-12)
    assert np.isclose(py_res.mean_spread, c_res.mean_spread, atol=1e-12)


def test_ground_truth_crosscheck_against_magpie_cli_autoplay(ctx: GameContext):
    """Exact cross-check against native MAGPIE CLI `autoplay` on 500 paired seeds."""
    magpie_dir = Path(__file__).resolve().parent.parent / "third_party" / "MAGPIE"
    magpie_bin = magpie_dir / "bin" / "magpie"
    assert magpie_bin.exists(), f"Missing MAGPIE CLI binary at {magpie_bin}"

    num_pairs = 500
    seed = 42
    script = (
        "set -lex NWL23 -pat none -pegadjust none -poolshift 0 -book false "
        "-s1 equity -s2 score -r1 best -r2 best -numplays 1\n"
        f"autoplay games {num_pairs} -gp true -threads 20 -seed {seed} -hr true\n"
    )
    proc = subprocess.run(
        [str(magpie_bin)],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(magpie_dir),
        check=True,
    )
    out = proc.stdout

    # Parse "All Games" section
    m_games = re.search(r"Games Played:\s+(\d+)", out)
    m_turns = re.search(r"Turns Played:\s+(\d+)", out)
    m_wins = re.search(r"Wins:\s+(\d+)\s+\([\d.]+%\)\s+(\d+)", out)
    m_ties = re.search(r"Ties:\s+(\d+)\s+\([\d.]+%\)", out)
    m_spread = re.search(
        r"Player 1 spread per mirrored pair:\s+mean\s+([-\d.]+),\s+SE\s+([\d.]+)", out
    )
    assert m_games and m_turns and m_wins and m_ties and m_spread, f"Unexpected CLI output:\n{out}"

    cli_games = int(m_games.group(1))
    cli_turns = int(m_turns.group(1))
    cli_p1_wins = int(m_wins.group(1))
    cli_p2_wins = int(m_wins.group(2))
    cli_ties = int(m_ties.group(1))
    cli_pair_spread_sum = float(m_spread.group(1))
    cli_pair_spread_se = float(m_spread.group(2))

    our_res = evaluate_builtin_paired(
        ctx,
        Policy.HASTY,
        Policy.GREEDY,
        num_pairs=num_pairs,
        master_seed=seed,
        num_threads=20,
    )

    assert our_res.num_games == cli_games
    assert our_res.total_turns == cli_turns
    assert our_res.p0_wins == cli_p1_wins
    assert our_res.p0_losses == cli_p2_wins
    assert our_res.draws == cli_ties
    assert np.isclose(2.0 * our_res.mean_spread, cli_pair_spread_sum, atol=1e-3)
    assert np.isclose(2.0 * our_res.mean_spread_se, cli_pair_spread_se, atol=1e-3)


def test_single_pair_se_and_ci_are_nan(ctx: GameContext):
    import math

    res = evaluate_builtin_paired(ctx, Policy.HASTY, Policy.GREEDY, num_pairs=1, num_threads=1)
    assert math.isnan(res.win_rate_se)
    assert math.isnan(res.mean_spread_se)
    assert math.isnan(res.win_rate_ci95[0]) and math.isnan(res.win_rate_ci95[1])

    s = summarize_paired_scores(np.array([400, 350]), np.array([300, 380]))
    assert math.isnan(s.win_rate_se)
    assert math.isnan(s.mean_spread_se)


def test_seed_split_constants_and_disjointness():
    import pytest

    from zeroberry import (
        TEST_PAIRS,
        TEST_SEED,
        TRAIN_SEED_BASE,
        VAL_CONFIRM_PAIRS,
        VAL_SCREEN_PAIRS,
        VAL_SEED,
        get_eval_split_config,
        train_seed_for,
    )

    assert TEST_SEED == 42 and TEST_PAIRS == 10_000
    assert VAL_SEED == 100_000 and VAL_SCREEN_PAIRS == 2_000 and VAL_CONFIRM_PAIRS == 10_000
    assert TRAIN_SEED_BASE == 1_000_000

    assert get_eval_split_config("screen") == (VAL_SEED, VAL_SCREEN_PAIRS)
    assert get_eval_split_config("confirm") == (VAL_SEED, VAL_CONFIRM_PAIRS)
    assert get_eval_split_config("test") == (TEST_SEED, TEST_PAIRS)
    with pytest.raises(ValueError):
        get_eval_split_config("unknown")

    seen = {TEST_SEED, VAL_SEED}
    for gen in range(10):
        for worker in range(8):
            s = train_seed_for(gen, worker)
            assert s >= TRAIN_SEED_BASE
            assert s not in seen
            seen.add(s)


def test_csr_eval_and_python_vs_python_match_builtin_c(ctx: GameContext):
    from zeroberry import (
        evaluate_python_policy_paired_csr,
        evaluate_python_vs_python_paired_csr,
    )

    c_res = evaluate_builtin_paired(
        ctx,
        Policy.GREEDY,
        Policy.HASTY,
        num_pairs=30,
        master_seed=99,
        num_threads=8,
        return_scores=True,
    )

    def py_greedy_sorted_csr(obs, csr, live):
        return np.zeros((len(live),), dtype=np.int32)

    csr_res = evaluate_python_policy_paired_csr(
        ctx,
        py_greedy_sorted_csr,
        opponent_policy=Policy.HASTY,
        num_pairs=30,
        master_seed=99,
        batch_size=16,
        num_threads=8,
        sort_by_equity=False,
        sort_moves=True,
        return_scores=True,
    )
    assert np.array_equal(csr_res.p0_scores, c_res.p0_scores)
    assert np.array_equal(csr_res.p1_scores, c_res.p1_scores)
    assert csr_res.behavior is not None
    assert csr_res.behavior.turns > 0
    assert 0.0 <= csr_res.behavior.exchange_rate <= 1.0
    assert 0.0 <= csr_res.behavior.bingo_rate <= 1.0

    # Self-match python vs python greedy must be exact 50% / 0 spread
    pvp = evaluate_python_vs_python_paired_csr(
        ctx,
        py_greedy_sorted_csr,
        py_greedy_sorted_csr,
        num_pairs=20,
        master_seed=77,
        batch_size=16,
        num_threads=8,
        sort_by_equity=False,
        sort_moves=True,
    )
    assert pvp.win_rate == 0.5
    assert pvp.mean_spread == 0.0
    assert pvp.behavior is not None and pvp.behavior.turns > 0


