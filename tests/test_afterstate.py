"""Unit tests for strictly zero-prior ZeroBerry-AS C AfterstatePool and reranker model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from zeroberry._lib import MagpieRLError, MoveType, Policy
from zeroberry.env import AfterstatePool, CSRMovesView, CrosswordGame, GameContext, VecGameEnv
from zeroberry.models.afterstate import (
    AfterstateModelConfig,
    AfterStateRerankerPolicy,
    ZeroBerryASNet,
)
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import (
    ModelConfig,
    ZeroBerryQNet,
    encode_bonus_types,
    get_transpose_sq_perm,
)


@pytest.fixture(scope="module")
def ctx():
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as c:
        yield c


def test_afterstate_pool_exact_parity_with_game(ctx: GameContext):
    """AfterstatePool must match exact post-move board, blanks, cross-sets, cross-scores, and anchors
    across placements (including blanks), exchanges, passes, and multi-parent batches."""
    rng = np.random.default_rng(123)
    saw_blank = False
    saw_exch = False
    saw_pass = False
    checked = 0

    with AfterstatePool(ctx, num_threads=4, initial_capacity=64) as pool:
        game = CrosswordGame(ctx)
        try:
            for seed in range(100, 114):
                game.reset_paired(seed, 0)
                for ply in range(12):
                    obs_pre = game.get_obs()
                    if obs_pre.game_over:
                        break
                    moves = game.gen_moves(sort_by_equity=False, sort_moves=False)
                    n = int(len(moves.move_type))
                    assert n > 0

                    exch_idx = np.flatnonzero(moves.move_type == int(MoveType.EXCHANGE))
                    pass_idx = np.flatnonzero(moves.move_type == int(MoveType.PASS))
                    place_idx = np.flatnonzero(moves.move_type == int(MoveType.TILE_PLACEMENT))
                    blank_place = np.flatnonzero(
                        (moves.move_type == int(MoveType.TILE_PLACEMENT))
                        & (moves.tile_is_blank.sum(axis=-1) > 0)
                    )

                    # Force coverage of blanks, exchanges, passes, and ordinary placements
                    if not saw_blank and blank_place.size > 0:
                        chosen = int(blank_place[0])
                        saw_blank = True
                    elif not saw_exch and exch_idx.size > 0 and ply >= 2:
                        chosen = int(exch_idx[0])
                        saw_exch = True
                    elif not saw_pass and pass_idx.size > 0 and ply >= 2:
                        chosen = int(pass_idx[0])
                        saw_pass = True
                    elif place_idx.size > 0:
                        chosen = int(rng.choice(place_idx))
                    else:
                        chosen = 0

                    # Exercise multi-parent batching (parent_idx=1 with dummy parent 0)
                    pre_bt_2 = np.stack([np.zeros((225,), dtype=np.uint8), obs_pre.board_tiles.reshape(225)])
                    pre_bb_2 = np.stack([np.zeros((225,), dtype=np.uint8), obs_pre.board_is_blank.reshape(225)])

                    as_view = pool.compute(
                        pre_board_tiles=pre_bt_2,
                        pre_board_is_blank=pre_bb_2,
                        parent_idx=np.array([1], dtype=np.int32),
                        move_type=moves.move_type[chosen : chosen + 1],
                        row=moves.row[chosen : chosen + 1],
                        col=moves.col[chosen : chosen + 1],
                        direction=moves.dir[chosen : chosen + 1],
                        tiles_length=moves.tiles_length[chosen : chosen + 1],
                        tiles=moves.tiles[chosen : chosen + 1],
                        tile_is_blank=moves.tile_is_blank[chosen : chosen + 1],
                        copy_output=True,
                    )

                    pre_bt_copy = obs_pre.board_tiles.reshape(225).copy()
                    game.play_move_idx(chosen)
                    obs_post = game.get_obs()

                    np.testing.assert_array_equal(
                        as_view.board_tiles[0], obs_post.board_tiles.reshape(225)
                    )
                    np.testing.assert_array_equal(
                        as_view.board_is_blank[0], obs_post.board_is_blank.reshape(225)
                    )
                    np.testing.assert_array_equal(
                        as_view.cross_sets[0], obs_post.cross_sets.reshape(225, 2).astype(np.uint32)
                    )
                    np.testing.assert_array_equal(
                        as_view.cross_scores[0], obs_post.cross_scores.reshape(225, 2).astype(np.int16)
                    )
                    np.testing.assert_array_equal(
                        as_view.anchors[0], obs_post.anchors.reshape(225, 2)
                    )
                    expected_np = (
                        (pre_bt_copy == 0) & (obs_post.board_tiles.reshape(225) != 0)
                    ).astype(np.uint8)
                    np.testing.assert_array_equal(as_view.newly_placed[0], expected_np)
                    checked += 1

            assert checked >= 60
            assert saw_blank and saw_exch and saw_pass
        finally:
            game.close()


def test_afterstate_pool_rejects_invalid_inputs(ctx: GameContext):
    """AfterstatePool C validator must reject bad parent_idx, bad dir, and placing on occupied squares."""
    bt = np.zeros((1, 225), dtype=np.uint8)
    bt[0, 7 * 15 + 7] = 1  # 'A' at center (7, 7)
    bb = np.zeros((1, 225), dtype=np.uint8)
    tiles = np.zeros((1, 15), dtype=np.uint8)
    tiles[0, 0] = 2  # 'B'
    tblank = np.zeros((1, 15), dtype=np.uint8)

    with AfterstatePool(ctx, num_threads=2) as pool:
        # 1. Out-of-range parent_idx
        with pytest.raises(MagpieRLError):
            pool.compute(
                bt, bb, np.array([2], dtype=np.int32),
                np.array([0], dtype=np.uint8), np.array([7], dtype=np.uint8), np.array([8], dtype=np.uint8),
                np.array([0], dtype=np.uint8), np.array([1], dtype=np.uint8), tiles, tblank,
            )
        # 2. Placing on an already-occupied square (7, 7)
        with pytest.raises(MagpieRLError):
            pool.compute(
                bt, bb, np.array([0], dtype=np.int32),
                np.array([0], dtype=np.uint8), np.array([7], dtype=np.uint8), np.array([7], dtype=np.uint8),
                np.array([0], dtype=np.uint8), np.array([1], dtype=np.uint8), tiles, tblank,
            )
        # 3. Invalid direction (dir=2)
        with pytest.raises(MagpieRLError):
            pool.compute(
                bt, bb, np.array([0], dtype=np.int32),
                np.array([0], dtype=np.uint8), np.array([7], dtype=np.uint8), np.array([8], dtype=np.uint8),
                np.array([2], dtype=np.uint8), np.array([1], dtype=np.uint8), tiles, tblank,
            )


def test_afterstate_transpose_equivariance(ctx: GameContext):
    """Pre-C main-diagonal transpose of (board, move) must equal post-C GPU transpose."""
    perm = get_transpose_sq_perm(torch.device("cpu")).numpy()
    with VecGameEnv(ctx, batch_size=8, num_threads=2, include_diagnostics=False) as vec:
        vec.reset_paired(np.arange(500, 508, dtype=np.uint64), np.zeros((8,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        for _ in range(4):
            live = obs.game_over == 0
            acts = np.full((8,), -1, dtype=np.int32)
            for b in np.flatnonzero(live):
                lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                pl = np.flatnonzero(csr.move_type[lo:hi] == int(MoveType.TILE_PLACEMENT))
                acts[b] = int(pl[0]) if pl.size > 0 else 0
            obs, csr = vec.step_obs_gen_csr(
                acts, auto_reply_policy=Policy.NONE, env_mask=live.astype(np.uint8)
            )

        p_idx, flat_idx = [], []
        for b in range(8):
            lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
            for m in range(lo, min(lo + 3, hi)):
                p_idx.append(b)
                flat_idx.append(m)
        p_idx_arr = np.asarray(p_idx, dtype=np.int32)
        f_arr = np.asarray(flat_idx, dtype=np.int32)

        pre_bt = obs.board_tiles.reshape(8, 225)
        pre_bb = obs.board_is_blank.reshape(8, 225)
        mt = csr.move_type[f_arr]
        rw = csr.row[f_arr]
        cl = csr.col[f_arr]
        dr = csr.dir[f_arr]
        is_pl = mt == 0

        with AfterstatePool(ctx, num_threads=2) as pool:
            v1 = pool.compute(
                pre_bt, pre_bb, p_idx_arr, mt, rw, cl, dr,
                csr.tiles_length[f_arr], csr.tiles[f_arr], csr.tile_is_blank[f_arr], copy_output=True
            )
            v2 = pool.compute(
                pre_bt[:, perm], pre_bb[:, perm], p_idx_arr, mt,
                np.where(is_pl, cl, rw), np.where(is_pl, rw, cl), np.where(is_pl, 1 - dr, dr),
                csr.tiles_length[f_arr], csr.tiles[f_arr], csr.tile_is_blank[f_arr], copy_output=True
            )

        np.testing.assert_array_equal(v2.board_tiles, v1.board_tiles[:, perm])
        np.testing.assert_array_equal(v2.board_is_blank, v1.board_is_blank[:, perm])
        np.testing.assert_array_equal(v2.newly_placed, v1.newly_placed[:, perm])
        np.testing.assert_array_equal(v2.cross_sets, v1.cross_sets[:, perm, ::-1])
        np.testing.assert_array_equal(v2.cross_scores, v1.cross_scores[:, perm, ::-1])
        np.testing.assert_array_equal(v2.anchors, v1.anchors[:, perm, ::-1])


def test_afterstate_reranker_permutation_invariance_partial_live(ctx: GameContext):
    """Shuffling CSR legal move order on midgame boards with partial live_mask must preserve chosen moves & scores."""
    torch.manual_seed(7)
    bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    q_model = ZeroBerryQNet(
        ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, residual_spread=True),
        bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores,
    )
    as_model = ZeroBerryASNet(
        AfterstateModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_head_hidden=64),
        bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores,
    )
    prop = NeuralQPolicy(q_model, device="cpu", use_bf16=False, rank_mode="hybrid", tie_tol=0.0, seed=0)

    with VecGameEnv(ctx, batch_size=6, num_threads=2, include_diagnostics=False) as vec:
        vec.reset_paired(np.arange(10, 16, dtype=np.uint64), np.zeros((6,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        for _ in range(3):
            live_all = obs.game_over == 0
            acts = np.full((6,), -1, dtype=np.int32)
            for b in np.flatnonzero(live_all):
                lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                pl = np.flatnonzero(csr.move_type[lo:hi] == int(MoveType.TILE_PLACEMENT))
                acts[b] = int(pl[0]) if pl.size > 0 else 0
            obs, csr = vec.step_obs_gen_csr(
                acts, auto_reply_policy=Policy.NONE, env_mask=live_all.astype(np.uint8)
            )

        # Partial live_mask exercises the `valid_mask is not None` compact-indexing branch!
        live = np.array([True, False, True, False, True, True], dtype=bool) & (obs.game_over == 0)

        with AfterStateRerankerPolicy(
            ctx, prop, as_model, top_k=6, num_threads=2, device="cpu", use_bf16=False, tie_tol=0.0, seed=0
        ) as pol:
            act1, wdl1, sp1 = pol.best_move_values(obs, csr, live)

            rng = np.random.default_rng(99)
            perm_global = np.arange(csr.total_moves, dtype=np.int64)
            inv_local: list[np.ndarray] = []
            for b in range(6):
                lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                p = rng.permutation(hi - lo)
                perm_global[lo:hi] = lo + p
                inv_local.append(p)

            csr_shuf = CSRMovesView(
                total_moves=csr.total_moves,
                move_offsets=csr.move_offsets.copy(),
                move_env_idx=csr.move_env_idx[perm_global],
                move_type=csr.move_type[perm_global],
                row=csr.row[perm_global],
                col=csr.col[perm_global],
                dir=csr.dir[perm_global],
                tiles_length=csr.tiles_length[perm_global],
                tiles_played=csr.tiles_played[perm_global],
                tiles=csr.tiles[perm_global],
                tile_is_blank=csr.tile_is_blank[perm_global],
                score=csr.score[perm_global],
                leave_counts=csr.leave_counts[perm_global],
                is_bingo=csr.is_bingo[perm_global],
                static_equity=None,
                klv_leave_value=None,
            )
            act2, wdl2, sp2 = pol.best_move_values(obs, csr_shuf, live)

        for b in range(6):
            if live[b]:
                assert int(inv_local[b][act2[b]]) == int(act1[b])
            else:
                assert act1[b] == -1 and act2[b] == -1
        np.testing.assert_allclose(sp1, sp2, atol=1e-4)
        np.testing.assert_allclose(wdl1, wdl2, atol=1e-5)
