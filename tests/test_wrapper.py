"""Unit tests for GameContext and single-game CrosswordGame C wrapper."""

from __future__ import annotations

import math

import numpy as np
import pytest

from zeroberry import (
    ALPHABET_SIZE,
    BOARD_DIM,
    EndReason,
    MagpieRLError,
    MoveType,
    GameContext,
    CrosswordGame,
    Status,
)


def _move_signature_set(moves):
    """Canonical set of tuples representing all moves in a MovesView."""
    sigs = set()
    n = len(moves.move_type)
    for i in range(n):
        tlen = int(moves.tiles_length[i])
        sigs.add(
            (
                int(moves.move_type[i]),
                int(moves.row[i]),
                int(moves.col[i]),
                int(moves.dir[i]),
                tlen,
                int(moves.tiles_played[i]),
                tuple(int(x) for x in moves.tiles[i, :tlen]),
                tuple(int(x) for x in moves.tile_is_blank[i, :tlen]),
                int(moves.score[i]),
                tuple(int(x) for x in moves.leave_counts[i]),
                int(moves.is_bingo[i]),
            )
        )
    return sigs


def _board_tile_bag_counts(obs) -> np.ndarray:
    """Count all tiles currently on the board (blanks counted at index 0)."""
    counts = np.zeros((ALPHABET_SIZE,), dtype=np.int32)
    occupied = obs.board_tiles > 0
    blanks = occupied & (obs.board_is_blank == 1)
    non_blanks = occupied & (obs.board_is_blank == 0)
    counts[0] = int(np.sum(blanks))
    if np.any(non_blanks):
        letters = obs.board_tiles[non_blanks]
        np.add.at(counts, letters, 1)
    return counts


def test_context_layout_and_letter_dist(ctx: GameContext):
    assert ctx.letter_mult.shape == (BOARD_DIM, BOARD_DIM)
    assert ctx.word_mult.shape == (BOARD_DIM, BOARD_DIM)
    assert ctx.bonus_raw.shape == (BOARD_DIM, BOARD_DIM)

    # Standard 15x15 crossword bonus counts
    assert int(np.sum(ctx.word_mult == 3)) == 8
    assert int(np.sum(ctx.word_mult == 2)) == 17  # includes center star (7, 7)
    assert int(np.sum(ctx.letter_mult == 3)) == 12
    assert int(np.sum(ctx.letter_mult == 2)) == 24
    assert ctx.word_mult[7, 7] == 2
    assert ctx.word_mult[0, 0] == 3

    # Standard English 100-tile distribution
    assert ctx.tile_counts.shape == (ALPHABET_SIZE,)
    assert int(ctx.tile_counts.sum()) == 100
    assert int(ctx.tile_counts[0]) == 2  # blanks
    assert int(ctx.tile_counts[1]) == 9  # A
    assert int(ctx.tile_counts[5]) == 12  # E
    assert int(ctx.tile_scores[0]) == 0  # blank = 0 pts
    assert int(ctx.tile_scores[17]) == 10  # Q = 10 pts
    assert int(ctx.tile_scores[26]) == 10  # Z = 10 pts


def test_context_invalid_args_do_not_crash():
    with pytest.raises(MagpieRLError):
        GameContext(data_dir="/nonexistent/path/xyz", lexicon="NWL23")
    with pytest.raises(MagpieRLError):
        GameContext(lexicon="INVALID_LEX_999")


def test_paired_seed_determinism_and_seat_swap_symmetry(ctx: GameContext):
    with CrosswordGame(ctx) as g_a, CrosswordGame(ctx) as g_b, CrosswordGame(ctx) as g_swap:
        seed = 123456789
        g_a.reset_paired(seed, 0)
        g_b.reset_paired(seed, 0)
        g_swap.reset_paired(seed, 1)

        # Determinism: same seed & starting player -> exact same racks and scores
        assert np.array_equal(g_a.get_rack(0), g_b.get_rack(0))
        assert np.array_equal(g_a.get_rack(1), g_b.get_rack(1))

        # Seat-swap symmetry: starting_player=1 swaps initial racks exactly
        assert np.array_equal(g_a.get_rack(0), g_swap.get_rack(1))
        assert np.array_equal(g_a.get_rack(1), g_swap.get_rack(0))

        # Playing deterministic Greedy vs Greedy gives exact swapped final scores
        while g_a.get_obs().game_over == 0:
            g_a.play_greedy()
        while g_b.get_obs().game_over == 0:
            g_b.play_greedy()
        while g_swap.get_obs().game_over == 0:
            g_swap.play_greedy()

        s0_a, s1_a = g_a.get_scores()
        s0_b, s1_b = g_b.get_scores()
        s0_sw, s1_sw = g_swap.get_scores()

        assert (s0_a, s1_a) == (s0_b, s1_b)
        assert (s0_a, s1_a) == (s1_sw, s0_sw)


def test_obs_invariants_tile_conservation_and_no_opp_leakage(ctx: GameContext):
    with CrosswordGame(ctx) as g:
        g.reset_paired(777, 0)
        obs = g.get_obs()

        # Empty board cross_sets have bits 0..26 all set, no upper garbage bits
        expected_trivial = (1 << ALPHABET_SIZE) - 1
        assert np.all(obs.cross_sets == expected_trivial)
        assert np.all(obs.cross_scores == 0)
        assert obs.anchors[7, 7, 0] == 1
        assert int(obs.bag_size) == 86
        assert int(obs.opp_rack_size) == 7
        assert int(obs.turn_number) == 0

        saw_restricted_cross = False
        saw_positive_cross_score = False

        while obs.game_over == 0:
            cur = int(obs.player_on_turn)
            opp = 1 - cur
            cur_rack = g.get_rack(cur)
            opp_rack = g.get_rack(opp)

            # my_rack matches current player only
            assert np.array_equal(obs.my_rack, cur_rack)

            # unseen_counts = bag + opp_rack (strictly public info)
            board_counts = _board_tile_bag_counts(obs)
            total_counts = board_counts + obs.my_rack.astype(np.int32) + obs.unseen_counts.astype(np.int32)
            assert np.array_equal(total_counts, ctx.tile_counts.astype(np.int32))
            assert int(obs.unseen_counts.sum()) == int(obs.bag_size) + int(obs.opp_rack_size)
            # opp_rack must be a subset of unseen_counts
            assert np.all(obs.unseen_counts >= opp_rack)

            # Occupied squares have zero cross_set and cross_score; no bit >= 27 ever set
            occ = obs.board_tiles > 0
            if np.any(occ):
                assert np.all(obs.cross_sets[occ] == 0)
                assert np.all(obs.cross_scores[occ] == 0)
            assert np.all((obs.cross_sets >> ALPHABET_SIZE) == 0)
            if np.any((~occ)[:, :, None] & (obs.cross_sets != expected_trivial)):
                saw_restricted_cross = True
            if np.any(obs.cross_scores > 0):
                saw_positive_cross_score = True

            g.play_hasty()
            obs = g.get_obs()

        assert saw_restricted_cross
        assert saw_positive_cross_score


def test_wmp_vs_no_wmp_move_gen_parity(ctx: GameContext, ctx_no_wmp: GameContext):
    """MOVE_RECORD_ALL must generate the exact same set of legal moves with or without WMP."""
    with (
        CrosswordGame(ctx, include_diagnostics=True) as g_wmp,
        CrosswordGame(ctx_no_wmp, include_diagnostics=True) as g_nowmp,
    ):
        for seed in (101, 202, 303):
            g_wmp.reset_paired(seed, 0)
            g_nowmp.reset_paired(seed, 0)
            while g_wmp.get_obs().game_over == 0:
                m1 = g_wmp.gen_moves(sort_by_equity=True, sort_moves=True)
                m2 = g_nowmp.gen_moves(sort_by_equity=True, sort_moves=True)
                assert len(m1.move_type) == len(m2.move_type)
                assert _move_signature_set(m1) == _move_signature_set(m2)
                # Also verify top sorted static equity agrees
                assert np.allclose(
                    m1.static_equity[:-1], m2.static_equity[:-1], atol=1e-4
                )
                assert math.isinf(float(m1.static_equity[-1])) and m1.static_equity[-1] < 0
                g_wmp.play_move_idx(0)
                g_nowmp.play_move_idx(0)


def test_record_all_matches_record_best_for_greedy_and_hasty(ctx: GameContext):
    """Taking index 0 of sorted MOVE_RECORD_ALL must match MOVE_RECORD_BEST."""
    for policy_name in ("greedy", "hasty"):
        with (
            CrosswordGame(ctx, include_diagnostics=True) as g_best,
            CrosswordGame(ctx, include_diagnostics=True) as g_all,
        ):
            g_best.reset_paired(4242, 0)
            g_all.reset_paired(4242, 0)
            while g_best.get_obs().game_over == 0:
                if policy_name == "greedy":
                    g_all.gen_moves(sort_by_equity=False, sort_moves=True)
                    g_all.play_move_idx(0)
                    g_best.play_greedy()
                else:
                    g_all.gen_moves(sort_by_equity=True, sort_moves=True)
                    g_all.play_move_idx(0)
                    g_best.play_hasty()
                assert g_all.get_scores() == g_best.get_scores()
            assert g_all.get_scores() == g_best.get_scores()


def test_exchanges_and_pass_rules(ctx: GameContext):
    """Verify exact exchange subset count when bag >= 7, zero exchanges when bag < 7, and pass."""
    with CrosswordGame(ctx, include_diagnostics=True) as g:
        g.reset_paired(999, 0)
        saw_bag_ge_7 = False
        saw_bag_lt_7 = False

        while g.get_obs().game_over == 0:
            obs = g.get_obs()
            moves = g.gen_moves(sort_by_equity=False, sort_moves=False)
            n = len(moves.move_type)
            assert n >= 1

            # Exactly 1 PASS move
            pass_mask = moves.move_type == MoveType.PASS
            assert int(np.sum(pass_mask)) == 1
            pass_idx = int(np.argmax(pass_mask))
            assert int(moves.score[pass_idx]) == 0
            assert int(moves.tiles_played[pass_idx]) == 0
            assert int(moves.tiles_length[pass_idx]) == 0
            assert np.array_equal(moves.leave_counts[pass_idx], obs.my_rack)
            assert math.isinf(float(moves.static_equity[pass_idx]))

            # Exchange count check
            exch_mask = moves.move_type == MoveType.EXCHANGE
            num_exch = int(np.sum(exch_mask))
            bag_size = int(obs.bag_size)
            if bag_size >= 7:
                saw_bag_ge_7 = True
                # Number of unique non-empty subsets of rack multiset
                expected_exch = int(np.prod(obs.my_rack.astype(np.int64) + 1) - 1)
                assert num_exch == expected_exch
                # Check leave + exchanged == my_rack for every exchange
                for idx in np.flatnonzero(exch_mask):
                    tlen = int(moves.tiles_length[idx])
                    assert tlen == int(moves.tiles_played[idx])
                    assert int(moves.score[idx]) == 0
                    exch_counts = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                    for k in range(tlen):
                        ml = int(moves.tiles[idx, k])
                        exch_counts[ml] += 1
                        assert int(moves.tile_is_blank[idx, k]) == (1 if ml == 0 else 0)
                    assert np.array_equal(moves.leave_counts[idx] + exch_counts, obs.my_rack)
            else:
                saw_bag_lt_7 = True
                assert num_exch == 0

            g.play_hasty()

        assert saw_bag_ge_7 and saw_bag_lt_7


def test_blank_tile_handling_and_bingo_flag(ctx: GameContext):
    """Verify blanks in placements set tile_is_blank, decrement blank in leave, and mark board_is_blank."""
    saw_blank_play = False
    saw_bingo = False

    with CrosswordGame(ctx) as g:
        for seed in range(1, 40):
            g.reset_paired(seed, 0)
            while g.get_obs().game_over == 0:
                obs = g.get_obs()
                moves = g.gen_moves(sort_by_equity=False, sort_moves=True)

                # Verify is_bingo invariant for all moves
                expected_bingo = (
                    (moves.move_type == MoveType.TILE_PLACEMENT) & (moves.tiles_played == 7)
                ).astype(np.uint8)
                assert np.array_equal(moves.is_bingo, expected_bingo)
                if np.any(moves.is_bingo == 1):
                    saw_bingo = True

                # If current rack has a blank and a blank placement exists, play it and verify board
                if not saw_blank_play and obs.my_rack[0] > 0:
                    place_mask = moves.move_type == MoveType.TILE_PLACEMENT
                    has_blank_move = place_mask & np.any(moves.tile_is_blank == 1, axis=1)
                    if np.any(has_blank_move):
                        idx = int(np.flatnonzero(has_blank_move)[0])
                        r0 = int(moves.row[idx])
                        c0 = int(moves.col[idx])
                        d = int(moves.dir[idx])
                        tlen = int(moves.tiles_length[idx])
                        # Blank count in leave must decrease by number of blanks placed
                        blanks_used = int(np.sum(moves.tile_is_blank[idx, :tlen]))
                        assert blanks_used >= 1
                        assert int(moves.leave_counts[idx, 0]) == int(obs.my_rack[0]) - blanks_used

                        expected_blank_squares = []
                        for k in range(tlen):
                            if moves.tile_is_blank[idx, k] == 1:
                                rr = r0 + (k if d == 1 else 0)
                                cc = c0 + (k if d == 0 else 0)
                                letter = int(moves.tiles[idx, k])
                                assert 1 <= letter <= 26
                                expected_blank_squares.append((rr, cc, letter))

                        g.play_move_idx(idx)
                        next_obs = g.get_obs()
                        for rr, cc, letter in expected_blank_squares:
                            assert int(next_obs.board_is_blank[rr, cc]) == 1
                            assert int(next_obs.board_tiles[rr, cc]) == letter
                        saw_blank_play = True
                        continue

                g.play_move_idx(0)
            if saw_blank_play and saw_bingo:
                break

    assert saw_blank_play
    assert saw_bingo


def test_six_consecutive_scoreless_turns_termination(ctx: GameContext):
    """6 consecutive passes must end the game with CONSECUTIVE_ZEROS and rack penalties deducted."""
    with CrosswordGame(ctx) as g:
        g.reset_paired(555, 0)
        # Play 2 normal scoring moves first so scores are non-zero
        g.play_greedy()
        g.play_greedy()
        pre_s0, pre_s1 = g.get_scores()
        r0 = g.get_rack(0)
        r1 = g.get_rack(1)
        pen0 = int(np.sum(r0.astype(np.int32) * ctx.tile_scores))
        pen1 = int(np.sum(r1.astype(np.int32) * ctx.tile_scores))

        for k in range(6):
            obs = g.get_obs()
            assert int(obs.game_over) == 0
            assert int(obs.consecutive_scoreless) == k
            moves = g.gen_moves()
            pass_idx = int(np.flatnonzero(moves.move_type == MoveType.PASS)[0])
            g.play_move_idx(pass_idx)

        end_obs = g.get_obs()
        assert int(end_obs.game_over) == 1
        assert int(end_obs.end_reason) == EndReason.CONSECUTIVE_ZEROS
        assert int(end_obs.consecutive_scoreless) == 6
        end_s0, end_s1 = g.get_scores()
        assert end_s0 == pre_s0 - pen0
        assert end_s1 == pre_s1 - pen1


def test_going_out_double_opponent_rack_scoring(ctx: GameContext):
    """Verify standard going-out adds exactly 2x opponent's remaining rack value to the out-player."""
    verified_count = 0
    with CrosswordGame(ctx) as g:
        for seed in range(1, 20):
            g.reset_paired(seed, 0)
            while True:
                obs = g.get_obs()
                if obs.game_over:
                    break
                cur = int(obs.player_on_turn)
                opp = 1 - cur
                pre_scores = g.get_scores()
                opp_rack = g.get_rack(opp)
                moves = g.gen_moves(sort_by_equity=True, sort_moves=True)
                move_score = int(moves.score[0])
                g.play_move_idx(0)
                after_obs = g.get_obs()
                if after_obs.game_over and int(after_obs.end_reason) == EndReason.STANDARD:
                    post_scores = g.get_scores()
                    opp_rack_val = int(np.sum(opp_rack.astype(np.int32) * ctx.tile_scores))
                    assert post_scores[cur] == pre_scores[cur] + move_score + 2 * opp_rack_val
                    assert post_scores[opp] == pre_scores[opp]
                    verified_count += 1
                    break
    assert verified_count >= 10


def test_movelist_and_buffer_capacity_guard(ctx: GameContext):
    """Tiny initial MoveList capacity (64) + tiny Python buffer (16) must auto-grow with zero eviction."""
    with (
        CrosswordGame(ctx, initial_move_capacity=64, max_moves=16) as g_small,
        CrosswordGame(ctx, initial_move_capacity=16384, max_moves=8192) as g_big,
    ):
        g_small.reset_paired(2026, 0)
        g_big.reset_paired(2026, 0)

        grew_c_capacity = False
        for _ in range(12):
            if g_small.get_obs().game_over:
                break
            m_small = g_small.gen_moves(sort_by_equity=False, sort_moves=True)
            m_big = g_big.gen_moves(sort_by_equity=False, sort_moves=True)
            assert len(m_small.move_type) == len(m_big.move_type)
            assert _move_signature_set(m_small) == _move_signature_set(m_big)
            if g_small.move_list_capacity() > 64:
                grew_c_capacity = True
            g_small.play_move_idx(0)
            g_big.play_move_idx(0)

        assert grew_c_capacity


def test_defensive_error_handling_and_format_move(ctx: GameContext):
    with CrosswordGame(ctx) as g:
        g.reset_paired(1, 0)
        # Playing before gen_moves should error cleanly
        with pytest.raises(MagpieRLError) as exc:
            g.play_move_idx(0)
        assert exc.value.status == Status.ERR_INVALID_MOVE_IDX

        moves = g.gen_moves(sort_by_equity=False, sort_moves=True)
        n = len(moves.move_type)
        assert len(g.format_move(0)) > 0

        with pytest.raises(MagpieRLError):
            g.play_move_idx(-1)
        with pytest.raises(MagpieRLError):
            g.play_move_idx(n)

        # Invalid starting player
        with pytest.raises(MagpieRLError):
            g.reset_paired(1, 2)


def test_context_close_auto_closes_children_and_rejects_negative_seed():
    ctx_local = GameContext(lexicon="NWL23", use_wmp=False, use_rit=False)
    with pytest.raises(ValueError):
        ctx_local.xoshiro_seeds(-1, 5)
    g = CrosswordGame(ctx_local)
    g.reset_paired(1, 0)
    ctx_local.close()
    # Child game was closed safely before context destruction
    with pytest.raises(RuntimeError):
        g.get_obs()

