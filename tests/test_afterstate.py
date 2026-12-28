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


def test_afterstate_playable_cs_zero_init_warmstart_and_grads(ctx: GameContext):
    """`use_playable_cs=True` warm-started from a baseline model is bit-identical at step 0 and receives non-zero gradients."""
    torch.manual_seed(123)
    bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    base_cfg = AfterstateModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_head_hidden=64, use_playable_cs=False)
    pcs_cfg = AfterstateModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_head_hidden=64, use_playable_cs=True)
    m_base = ZeroBerryASNet(base_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
    m_pcs = ZeroBerryASNet(pcs_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()

    incompat = m_pcs.load_state_dict(m_base.state_dict(), strict=False)
    assert incompat.missing_keys == ["playable_cs_proj.weight"]
    assert incompat.unexpected_keys == []
    assert float(m_pcs.playable_cs_proj.weight.abs().max().item()) == 0.0

    # Synthetic post-move batch including a dead 'S'-hook (unseen['S']==0 & unseen['?']==0)
    N = 4
    board_tiles = torch.zeros((N, 225), dtype=torch.long)
    board_is_blank = torch.zeros((N, 225), dtype=torch.uint8)
    cross_sets = torch.zeros((N, 225, 2), dtype=torch.int32)
    cross_sets[:, 112, 0] = 1 << 19  # only 'S' legal at center
    cross_sets[:, 113, 1] = 0x7FFFFFE  # all A..Z legal
    cross_scores = torch.zeros((N, 225, 2), dtype=torch.int16)
    anchors = torch.zeros((N, 225, 2), dtype=torch.uint8)
    newly_placed = torch.zeros((N, 225), dtype=torch.uint8)
    leave_counts = torch.zeros((N, 27), dtype=torch.uint8)
    leave_counts[:, 19] = 1  # we hold an S
    unseen_counts = torch.zeros((N, 27), dtype=torch.uint8)
    unseen_counts[:, 5] = 4  # unseen has E's only, no S and no blank -> hook at 112 is dead for opp!
    pre_scalars = torch.tensor([[100, 90, 40, 7, 0, 5]] * N, dtype=torch.int16)
    move_type = torch.zeros((N,), dtype=torch.uint8)
    move_score = torch.full((N,), 24, dtype=torch.int16)
    tiles_played = torch.full((N,), 3, dtype=torch.uint8)
    is_bingo = torch.zeros((N,), dtype=torch.uint8)

    with torch.no_grad():
        w0, s0, o0 = m_base(board_tiles, board_is_blank, cross_sets, cross_scores, anchors, newly_placed,
                            leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo)
        w1, s1, o1 = m_pcs(board_tiles, board_is_blank, cross_sets, cross_scores, anchors, newly_placed,
                           leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo)
    assert torch.allclose(w0, w1, atol=1e-6)
    assert torch.allclose(s0, s1, atol=1e-6)
    assert o0 is not None and o1 is not None and torch.allclose(o0, o1, atol=1e-6)

    # Verify non-zero gradient flows into playable_cs_proj.weight
    m_pcs.train()
    w_g, s_g, _ = m_pcs(board_tiles, board_is_blank, cross_sets, cross_scores, anchors, newly_placed,
                        leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo)
    (w_g.sum() + s_g.sum()).backward()
    assert m_pcs.playable_cs_proj.weight.grad is not None
    assert float(m_pcs.playable_cs_proj.weight.grad.abs().sum().item()) > 0.0

    # Occupied squares must produce all-zero playable_cs features even if cross_sets bits are non-zero
    m_pcs.eval()
    with torch.no_grad():
        m_pcs.playable_cs_proj.weight.fill_(0.1)
        m_pcs.sq_feat_proj.weight.zero_()
        m_pcs.sq_feat_proj.bias.zero_()
        bt_occ = board_tiles.clone()
        bt_occ[:, 50] = 5  # occupied square
        cs_a = cross_sets.clone()
        cs_b = cross_sets.clone()
        cs_a[:, 50, :] = 0
        cs_b[:, 50, :] = 0x7FFFFFE
        wa, sa, _ = m_pcs(bt_occ, board_is_blank, cs_a, cross_scores, anchors, newly_placed,
                          leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo)
        wb, sb, _ = m_pcs(bt_occ, board_is_blank, cs_b, cross_scores, anchors, newly_placed,
                          leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo)
    assert torch.allclose(wa, wb, atol=1e-6)
    assert torch.allclose(sa, sb, atol=1e-6)


def test_afterstate_sparse_last_block_exact_parity(ctx: GameContext):
    """Eval-mode exact sparse-readout final block must match dense forward() across n_layers=1 & 3,
    placements, bingos, exchanges, passes, opp_rack, and >7 synthetic newly_placed fallback."""
    torch.manual_seed(42)
    bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    N = 4
    board_tiles = torch.randint(0, 27, (N, 225), dtype=torch.long)
    board_is_blank = torch.zeros((N, 225), dtype=torch.uint8)
    cross_sets = torch.randint(0, 1 << 20, (N, 225, 2), dtype=torch.int32)
    cross_scores = torch.randint(0, 30, (N, 225, 2), dtype=torch.int16)
    anchors = torch.randint(0, 2, (N, 225, 2), dtype=torch.uint8)
    newly_placed = torch.zeros((N, 225), dtype=torch.uint8)
    newly_placed[0, [10, 11, 12, 13]] = 1
    newly_placed[1, [105, 106, 107, 108, 109, 110, 111]] = 1
    leave_counts = torch.zeros((N, 27), dtype=torch.uint8)
    leave_counts[0, [0, 5, 19]] = 1
    leave_counts[2, [1, 5]] = torch.tensor([2, 3], dtype=torch.uint8)
    leave_counts[3, [0, 1, 2, 5, 9, 14, 20]] = 1
    unseen_counts = torch.full((N, 27), 2, dtype=torch.uint8)
    opp_rack = torch.zeros((N, 27), dtype=torch.uint8)
    opp_rack[:, [1, 5, 18]] = 2
    pre_scalars = torch.tensor([[120, 110, 45, 7, 0, 8]] * N, dtype=torch.int16)
    move_type = torch.tensor([0, 0, 1, 2], dtype=torch.uint8)
    move_score = torch.tensor([28, 74, 0, 0], dtype=torch.int16)
    tiles_played = torch.tensor([4, 7, 2, 0], dtype=torch.uint8)
    is_bingo = torch.tensor([0, 1, 0, 0], dtype=torch.uint8)

    for n_layers, use_opp in ((1, False), (3, False), (2, True)):
        cfg = AfterstateModelConfig(
            d_model=64, n_heads=4, n_layers=n_layers, d_ff=192, d_head_hidden=64,
            dropout=0.0, use_playable_cs=True, use_opp_rack=use_opp,
        )
        m = ZeroBerryASNet(cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
        if use_opp:
            assert m.opp_pool_proj is not None
            m.opp_pool_proj.weight.data.normal_(0.0, 0.05)
        or_in = opp_rack if use_opp else None
        with torch.no_grad():
            w_dense, s_dense, o_dense = m(
                board_tiles, board_is_blank, cross_sets, cross_scores, anchors, newly_placed,
                leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo,
                opp_rack=or_in, sparse_last_block=False,
            )
            w_sparse, s_sparse, o_sparse = m(
                board_tiles, board_is_blank, cross_sets, cross_scores, anchors, newly_placed,
                leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo,
                opp_rack=or_in, sparse_last_block=True,
            )
        assert torch.allclose(w_dense, w_sparse, atol=1e-5)
        assert torch.allclose(s_dense, s_sparse, atol=1e-5)
        assert o_dense is not None and o_sparse is not None and torch.allclose(o_dense, o_sparse, atol=1e-5)

    # Synthetic >7 newly_placed squares must safely fall back to dense on CPU
    np_big = newly_placed.clone()
    np_big[0, :12] = 1
    with torch.no_grad():
        wd, sd, _ = m(
            board_tiles, board_is_blank, cross_sets, cross_scores, anchors, np_big,
            leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo,
            opp_rack=opp_rack, sparse_last_block=False,
        )
        ws, ss, _ = m(
            board_tiles, board_is_blank, cross_sets, cross_scores, anchors, np_big,
            leave_counts, unseen_counts, pre_scalars, move_type, move_score, tiles_played, is_bingo,
            opp_rack=opp_rack,
        )
    assert torch.allclose(wd, ws, atol=1e-6)
    assert torch.allclose(sd, ss, atol=1e-6)


def test_afterstate_opp_belief_zero_init_parity_and_delta_conservation():
    """Verify R15 `use_opp_belief=True` (+ Delta[27] zero-init):
    1. Bit-identical step-0 warm-start parity with blind `ZeroBerryASNet`.
    2. Exact uniform neutrality (`delta == 0` matches `delta is None`).
    3. Exact conservation (`sum(Delta) == 0`) & uniform neutrality of `expected_opp_rack_delta`.
    """
    from zeroberry.rack_infer import RackPosterior, enumerate_multiset_leaves, expected_opp_rack_delta, log_hypergeom_leaves

    # 1. expected_opp_rack_delta conservation & exact uniform neutrality
    unseen = np.zeros((27,), dtype=np.uint8)
    unseen[1] = 3; unseen[5] = 4; unseen[18] = 2; unseen[19] = 3; unseen[20] = 2  # 14 tiles (bag=7)
    lvs = enumerate_multiset_leaves(unseen, 3)
    p0 = np.exp(log_hypergeom_leaves(lvs, unseen, 3))
    post_unif = RackPosterior(opp_leaves=lvs, opp_exchanged=None, weights=p0, prior_weights=p0, regrets=np.zeros(len(lvs)), ess=float(len(lvs)))
    d_unif = expected_opp_rack_delta(post_unif, unseen, opp_rack_size=7)
    assert np.allclose(d_unif, 0.0, atol=1e-6), f"Uniform posterior must yield delta==0, got max={np.abs(d_unif).max()}"

    # Tilted posterior (preferring S=19)
    tilt = p0 * np.exp(2.0 * lvs[:, 19].astype(np.float64))
    tilt /= tilt.sum()
    post_tilt = RackPosterior(opp_leaves=lvs, opp_exchanged=None, weights=tilt, prior_weights=p0, regrets=np.zeros(len(lvs)), ess=10.0)
    d_tilt = expected_opp_rack_delta(post_tilt, unseen, opp_rack_size=7)
    assert abs(float(d_tilt.sum())) < 1e-5, f"Delta must sum to 0, got {d_tilt.sum()}"
    assert d_tilt[19] > 0.2, f"Tilted S posterior must have positive Delta[S], got {d_tilt[19]}"

    # Exchange posterior conservation
    exch = np.zeros_like(lvs)
    exch[:, 5] = 1
    exch[:, 1] = 1
    post_ex = RackPosterior(opp_leaves=lvs[:4], opp_exchanged=exch[:4], weights=np.full(4, 0.25), prior_weights=np.full(4, 0.25), regrets=np.zeros(4), ess=4.0)
    d_ex = expected_opp_rack_delta(post_ex, unseen, opp_rack_size=7)
    assert abs(float(d_ex.sum())) < 1e-5

    # 2. Zero-init warm-start parity with blind ZeroBerryASNet
    torch.manual_seed(99)
    cfg_blind = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64, d_head_hidden=32, use_opp_belief=False)
    cfg_bel = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=2, d_ff=64, d_head_hidden=32, use_opp_belief=True)
    m_blind = ZeroBerryASNet(cfg_blind).eval()
    m_bel = ZeroBerryASNet(cfg_bel).eval()
    missing, unexpected = m_bel.load_state_dict(m_blind.state_dict(), strict=False)
    assert missing == ["opp_belief_proj.weight"] and unexpected == []

    B = 4
    bt = torch.zeros((B, 225), dtype=torch.uint8)
    bb = torch.zeros((B, 225), dtype=torch.uint8)
    cs = torch.zeros((B, 225, 2), dtype=torch.int32)
    csc = torch.zeros((B, 225, 2), dtype=torch.int16)
    anc = torch.zeros((B, 225, 2), dtype=torch.uint8)
    np_m = torch.zeros((B, 225), dtype=torch.uint8); np_m[:, 112] = 1
    lv = torch.zeros((B, 27), dtype=torch.uint8); lv[:, 1] = 2
    un = torch.from_numpy(np.repeat(unseen[None, :], B, axis=0))
    sc = torch.tensor([[100, 90, 7, 7, 0, 10]] * B, dtype=torch.float32)
    mt = torch.zeros((B,), dtype=torch.uint8)
    ms = torch.full((B,), 20, dtype=torch.int16)
    tp = torch.full((B,), 3, dtype=torch.uint8)
    bg = torch.zeros((B,), dtype=torch.uint8)
    delta_t = torch.from_numpy(np.repeat(d_tilt[None, :], B, axis=0))

    with torch.no_grad():
        w0, s0, _ = m_blind(bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg)
        w1, s1, _ = m_bel(bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg, opp_belief_delta=delta_t)
        assert torch.allclose(w0, w1, atol=1e-6)
        assert torch.allclose(s0, s1, atol=1e-6)

        # Once opp_belief_proj is non-zero, delta==0 still matches delta is None, while delta_t changes output
        assert m_bel.opp_belief_proj is not None
        m_bel.opp_belief_proj.weight.data.normal_(0.0, 0.2)
        w_none, s_none, _ = m_bel(bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg, opp_belief_delta=None)
        w_zero, s_zero, _ = m_bel(bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg, opp_belief_delta=torch.zeros_like(delta_t))
        w_nz, s_nz, _ = m_bel(bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg, opp_belief_delta=delta_t)
        assert torch.allclose(w_none, w_zero, atol=1e-6)
        assert torch.allclose(s_none, s_zero, atol=1e-6)
        assert not torch.allclose(w_none, w_nz, atol=1e-5)


def test_afterstate_static_kv_parity_and_invariants() -> None:
    """Gate 0 unit parity for Static-All-KV:
    1. L = n_layers - 1 matches sparse_last_block and dense in both streamed and fused modes (FP32).
    2. Fused == streamed at intermediate cutoff L = 2 in FP32.
    3. forward_with_tokens (CachedVLeaf contract) is unaffected by set_static_kv.
    4. Exchanges/passes (all-zero newly_placed) match cleanly.
    """
    torch.manual_seed(77)
    cfg = AfterstateModelConfig(d_model=64, n_heads=4, n_layers=4, d_ff=128, d_head_hidden=64)
    m = ZeroBerryASNet(cfg).eval()

    B = 6
    bt = torch.randint(0, 27, (B, 225), dtype=torch.uint8)
    bb = torch.zeros((B, 225), dtype=torch.uint8)
    cs = torch.randint(0, 1 << 20, (B, 225, 2), dtype=torch.int32)
    csc = torch.randint(0, 30, (B, 225, 2), dtype=torch.int16)
    anc = torch.randint(0, 2, (B, 225, 2), dtype=torch.uint8)
    np_m = torch.zeros((B, 225), dtype=torch.uint8)
    np_m[0, [112, 113, 114]] = 1  # 3-tile placement
    np_m[1, [10, 25, 40, 55, 70, 85, 100]] = 1  # 7-tile bingo
    np_m[2, [112]] = 1  # 1-tile placement
    # rows 3, 4, 5: exchange / pass (all-zero newly_placed!)
    lv = torch.zeros((B, 27), dtype=torch.uint8); lv[:, 1] = 2; lv[:, 5] = 3
    un = torch.full((B, 27), 2, dtype=torch.uint8)
    sc = torch.tensor([[120, 115, 30, 7, 0, 8]] * B, dtype=torch.int16)
    mt = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.uint8)
    ms = torch.tensor([24, 78, 12, 0, 0, 0], dtype=torch.int16)
    tp = torch.tensor([3, 7, 1, 4, 2, 0], dtype=torch.uint8)
    bg = torch.tensor([0, 1, 0, 0, 0, 0], dtype=torch.uint8)
    args = (bt, bb, cs, csc, anc, np_m, lv, un, sc, mt, ms, tp, bg)

    with torch.no_grad():
        wd, sd, od = m(*args, sparse_last_block=False)
        ws, ss, os_ = m(*args, sparse_last_block=True)
        toks_before = m.forward_with_tokens(*args)

        # 1. L = n_layers - 1 (3) must equal sparse_last_block & dense in streamed AND fused!
        m.set_static_kv(3, mode="streamed")
        w3s, s3s, o3s = m(*args)
        m.set_static_kv(3, mode="fused")
        w3f, s3f, o3f = m(*args)
        assert torch.allclose(w3s, ws, atol=1e-5) and torch.allclose(s3s, ss, atol=1e-5)
        assert torch.allclose(w3f, ws, atol=1e-5) and torch.allclose(s3f, ss, atol=1e-5)
        assert torch.allclose(w3s, wd, atol=1e-5)

        # 2. Intermediate L = 2: fused == streamed in FP32
        m.set_static_kv(2, mode="streamed")
        w2s, s2s, _ = m(*args)
        m.set_static_kv(2, mode="fused")
        w2f, s2f, _ = m(*args)
        assert torch.allclose(w2s, w2f, atol=1e-5) and torch.allclose(s2s, s2f, atol=1e-5)

        # 3. live_active mode runs cleanly and matches sparse_last at L=3
        m.set_static_kv(3, mode="live_active")
        w3l, s3l, _ = m(*args)
        assert torch.allclose(w3l, ws, atol=1e-5) and torch.allclose(s3l, ss, atol=1e-5)

        # 4. forward_with_tokens untouched
        m.set_static_kv(2, mode="fused")
        toks_after = m.forward_with_tokens(*args)
        assert isinstance(toks_before, dict) and toks_before.keys() == toks_after.keys()
        for k in toks_before:
            a_t, b_t = toks_before[k], toks_after[k]
            if isinstance(a_t, torch.Tensor):
                assert torch.equal(a_t, b_t)

        # 5. Force-off sentinel (0) overrides instance static_kv_cutoff
        m.set_static_kv(2, mode="streamed")
        w0, s0, _ = m(*args, static_kv_cutoff=0)
        assert torch.equal(w0, ws) and torch.equal(s0, ss)

        # 6. Invalid mode raises ValueError
        try:
            m(*args, static_kv_cutoff=2, static_kv_mode="fuse")
            assert False, "Expected ValueError for invalid static_kv_mode"
        except ValueError:
            pass

        # 7. Fused buffer pre-build survives _get_static_kv_fwd view creation (no .eval() cache wipe)
        m.set_static_kv(None)
        m.invalidate_eval_caches()
        m._build_folded_kv_buffers(2)
        assert m._folded_kv_w is not None and m._folded_kv_cutoff == 2
        w_f_pre, s_f_pre, _ = m(*args, static_kv_cutoff=2, static_kv_mode="fused")
        assert torch.allclose(w_f_pre, w2f, atol=1e-5) and torch.allclose(s_f_pre, s2f, atol=1e-5)

        # 8. Resetting static_kv to None restores exact sparse_last_block
        m.set_static_kv(None)
        wr, sr, _ = m(*args)
        assert torch.equal(wr, ws) and torch.equal(sr, ss)
