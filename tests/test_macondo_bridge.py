"""Unit tests for the Macondo SIU bridge (`zeroberry/macondo_bridge.py`)."""

from __future__ import annotations

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.macondo_bridge import (
    board_to_cgp_rows,
    csr_move_to_siu,
    obs_to_cgp,
    rack_counts_to_str,
    rank_ml_moves,
    siu_move_to_csr_idx,
)


def test_board_and_rack_cgp_encoding():
    bt = np.zeros((15, 15), dtype=np.uint8)
    bb = np.zeros((15, 15), dtype=np.uint8)
    # Row 7: 3sATIRE6 (cols 3..8)
    word = "SATIRE"
    for i, ch in enumerate(word):
        bt[7, 3 + i] = ord(ch) - ord("A") + 1
    bb[7, 3] = 1  # 's' is blank
    rows = board_to_cgp_rows(bt, bb).split("/")
    assert len(rows) == 15
    assert rows[0] == "15"
    assert rows[7] == "3sATIRE6"

    rack = np.zeros(27, dtype=np.uint8)
    rack[0] = 1  # '?'
    rack[1] = 2  # 'AA'
    rack[26] = 1  # 'Z'
    assert rack_counts_to_str(rack) == "AAZ?"


def test_csr_siu_roundtrip_over_real_games():
    """Every legal move (placements w/ through-tiles & blanks, exchanges, passes) round-trips."""
    rng = np.random.default_rng(12345)
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        for seed in (100_001, 100_002, 100_003):
            vec.reset_paired(
                np.array([seed], dtype=np.uint64),
                np.array([0], dtype=np.int32),
            )
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            for _ in range(30):
                if bool(obs.game_over[0]):
                    break
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                bt = obs.board_tiles[0].copy()
                bb = obs.board_is_blank[0].copy()

                # Check a sample of up to 40 legal moves including exchanges & pass
                n_moves = hi - lo
                idxs = list(range(lo, hi)) if n_moves <= 40 else rng.choice(range(lo, hi), size=40, replace=False).tolist()
                for mt in (1, 2):
                    matches = np.flatnonzero(csr.move_type[lo:hi] == mt)
                    if matches.size > 0:
                        idxs.append(lo + int(matches[0]))

                for midx in idxs:
                    siu = csr_move_to_siu(bt, bb, csr, midx, is_opponent_last_move=False)
                    got = siu_move_to_csr_idx(siu, bt, bb, csr, env_idx=0)
                    assert got == midx, f"Mismatch for {siu}: got {got}, expected {midx}"

                places = np.flatnonzero(csr.move_type[lo:hi] == 0)
                pick = int(places[rng.integers(0, places.size)]) if places.size > 0 else 0
                cgp = obs_to_cgp(obs, 0, last_move_siu="pass", last_move_score=0)
                assert "lex NWL23;" in cgp
                obs, csr = vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32),
                    sort_moves=False,
                    sort_by_equity=False,
                )


def test_rank_ml_moves_decided_tiebreak():
    # Normal regime: highest value wins
    idx = rank_ml_moves(
        ["8D.CAT", "8D.CATS"],
        [10, 15],
        [3, 4],
        [0.40, 0.55],
        [0.10, 0.05],
        spread_now=0,
    )
    assert idx == 1

    # Equal values within 1e-6: more tiles played wins
    idx = rank_ml_moves(
        ["8D.CAT", "8D.CATS"],
        [10, 10],
        [3, 4],
        [0.5000000, 0.4999995],
        [0.10, 0.10],
        spread_now=0,
    )
    assert idx == 1

    # Decided game (value >= 0.97): within 0.01 window, highest expected final spread wins
    idx = rank_ml_moves(
        ["8D.A", "8D.B", "8D.C"],
        [10, 40, 60],
        [1, 4, 6],
        [0.985, 0.978, 0.960],  # C is outside 0.01 window (0.985 - 0.01 = 0.975)
        [0.50, 0.50, 0.90],
        spread_now=120,
    )
    assert idx == 1  # B beats A on expected final spread, C excluded by window


def test_siu_match_invariant_to_1tile_axis_and_through_case():
    """Matching on newly placed tiles handles opposite-axis 1-tile hooks and uppercase blank through-tiles."""
    from zeroberry.env import CSRMovesView

    bt = np.zeros((15, 15), dtype=np.uint8)
    bb = np.zeros((15, 15), dtype=np.uint8)
    # Existing word "cAT" horizontally at 8E..8G (row 7, cols 4..6), 'c' is blank
    bt[7, 4], bb[7, 4] = 3, 1  # 'c'
    bt[7, 5], bb[7, 5] = 1, 0  # 'A'
    bt[7, 6], bb[7, 6] = 20, 0  # 'T'

    # MAGPIE stores 1-tile hook 'S' at (7, 7) vertically (dir=1, tiles_length=1, tiles_played=1)
    tiles = np.zeros((1, 15), dtype=np.uint8)
    tiles[0, 0] = 19  # 'S'
    blanks = np.zeros((1, 15), dtype=np.uint8)
    csr = CSRMovesView(
        total_moves=1,
        move_offsets=np.array([0, 1], dtype=np.int32),
        move_env_idx=np.array([0], dtype=np.int32),
        move_type=np.array([0], dtype=np.uint8),
        row=np.array([7], dtype=np.uint8),
        col=np.array([7], dtype=np.uint8),
        dir=np.array([1], dtype=np.uint8),
        tiles_length=np.array([1], dtype=np.uint8),
        tiles_played=np.array([1], dtype=np.uint8),
        tiles=tiles,
        tile_is_blank=blanks,
        score=np.array([5], dtype=np.int32),
        leave_counts=np.zeros((1, 27), dtype=np.uint8),
        is_bingo=np.array([0], dtype=np.uint8),
    )

    # Macondo prints the same move horizontally with uppercase through-tile 'C': "8E.(CAT)S"
    assert siu_move_to_csr_idx("8E.(CAT)S", bt, bb, csr, env_idx=0) == 0
