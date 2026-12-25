"""Unit tests for strictly zero-prior Bayesian opponent-rack inference & C fork primitives."""

from __future__ import annotations

import pytest
import numpy as np
import torch

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from zeroberry.rack_infer import (
    DEFAULT_LOGIT_Q_BETA_GRID,
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    DEFAULT_SPREAD_Q_BETA_GRID,
    DEFAULT_STACK_SPREAD_W0,
    DEFAULT_STACK_SPREAD_W1,
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    ZeroPriorRackInferrer,
    build_bma_inferrer_from_cfg,
    compute_lagged_neural_log_prior_ratios,
    count_distinct_multiset_leaves,
    enumerate_multiset_leaves,
    extract_public_opp_move,
    log_hypergeom_leaves,
)
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _make_tiny_as_policy(ctx: GameContext) -> AfterStateRerankerPolicy:
    torch.manual_seed(4321)
    bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    q_net = ZeroBerryQNet(
        ModelConfig(d_model=32, n_heads=2, n_layers=1),
        bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores,
    )
    q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False, rank_mode="wp", seed=7)
    q_pol.tie_tol = 0.0
    as_net = ZeroBerryASNet(
        AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1),
        bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores,
    )
    pol = AfterStateRerankerPolicy(
        ctx=ctx, proposal_policy=q_pol, as_model=as_net,
        top_k=6, num_threads=1, device="cpu", use_bf16=False, rank_mode="wp", seed=11,
    )
    pol.tie_tol = 0.0
    return pol


def test_rack_inference_exact_prior_correction_and_conservation():
    """Verify Opus's hypergeometric prior correction (beta=0) and zero unmatched particles."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_041], dtype=np.uint64), np.array([1], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        # Seat 1 (opponent) plays a 2..5 tile placement
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        cands = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 5))
        assert cands.size > 0
        mv_loc = int(cands[0])
        prev_vec.copy_slot_from(vec, 0, 0)
        pub_mv = extract_public_opp_move(obs.board_tiles[0].copy(), int(obs.bag_size[0]), csr, lo + mv_loc)

        obs_after, csr_after = vec.step_obs_gen_csr(
            np.array([mv_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False
        )
        with ZeroPriorRackInferrer(ctx, as_pol.proposal_policy, num_particles=32, beta=25.0, uniform_mix=0.15) as inf:
            post = inf.infer(
                prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]),
                np.random.default_rng(123),
            )
            assert post is not None
            assert post.unmatched_count == 0, f"Placement move must match 100% of particles, missed {post.unmatched_count}"
            assert np.isclose(post.weights.sum(), 1.0, atol=1e-9)
            assert np.isclose(post.prior_weights.sum(), 1.0, atol=1e-9)
            assert np.all(post.regrets <= 1e-9)

            # Verify fork_crn_opp_leave_csr conserves total tiles (board + my_rack + unseen == 100)
            with VecGameEnv(ctx, batch_size=8, num_threads=2) as sim:
                obs_s, _ = sim.fork_crn_opp_leave_csr(
                    vec,
                    np.zeros(8, dtype=np.int32),
                    np.zeros(8, dtype=np.int32),
                    np.arange(1, 9, dtype=np.uint64),
                    post.opp_leaves[:8],
                    post.opp_exchanged[:8] if post.opp_exchanged is not None else None,
                    sort_moves=False,
                    sort_by_equity=False,
                )
                for b in range(8):
                    n_board = int((obs_s.board_tiles[b] > 0).sum())
                    n_my = int(obs_s.my_rack[b].sum())
                    n_unseen = int(obs_s.unseen_counts[b].sum())
                    assert n_board + n_my + n_unseen == 100
        as_pol.close()


def test_rack_inference_hidden_rack_invariance():
    """Astra's regression test extended through rack inference + search:
    varying ONLY the opponent's hidden rack & bag order must yield bit-identical
    RackPosterior weights and OnlineASSearchPolicy chosen move."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as base_vec:
        as_pol = _make_tiny_as_policy(ctx)
        base_vec.reset_paired(np.array([100_055], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs0, csr0 = base_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        # Seat 0 plays 1 move so it's Seat 1's (opponent's) turn
        lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
        pick0 = int(np.argmax(csr0.score[lo0:hi0]))
        obs1, csr1 = base_vec.step_obs_gen_csr(np.array([pick0], dtype=np.int32), sort_moves=False, sort_by_equity=False)
        # Seat 1 plays a 3-tile placement or exchange? Use PASS in two forks so both worlds
        # have IDENTICAL public move & board, DIFFERENT hidden opponent racks!
        with (
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_b,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_a,
            VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_b,
        ):
            # Fork base_vec with PASS so seat 0 keeps the exact same rack while seat 1 gets 2 different hidden racks!
            base_vec.reset_paired(np.array([100_055], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs0, csr0 = base_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
            pass0 = int(np.flatnonzero(csr0.move_type[lo0:hi0] == 2)[0])
            obs_a, csr_a = vec_a.fork_crn_csr(
                base_vec, np.array([0], dtype=np.int32), np.array([pass0], dtype=np.int32),
                np.array([12345], dtype=np.uint64), preserve_opp_leave=False,
            )
            obs_b, csr_b = vec_b.fork_crn_csr(
                base_vec, np.array([0], dtype=np.int32), np.array([pass0], dtype=np.int32),
                np.array([98765], dtype=np.uint64), preserve_opp_leave=False,
            )
            # Save pre-opponent-move snapshots (different hidden opp racks, identical public board!)
            prev_a.copy_slot_from(vec_a, 0, 0)
            prev_b.copy_slot_from(vec_b, 0, 0)
            # Opponent plays PASS in both -> identical public move, identical unseen_after!
            pa = int(np.flatnonzero(csr_a.move_type[csr_a.move_offsets[0]:csr_a.move_offsets[1]] == 2)[0])
            pb = int(np.flatnonzero(csr_b.move_type[csr_b.move_offsets[0]:csr_b.move_offsets[1]] == 2)[0])
            pub_a = extract_public_opp_move(obs_a.board_tiles[0].copy(), int(obs_a.bag_size[0]), csr_a, csr_a.move_offsets[0] + pa)
            pub_b = extract_public_opp_move(obs_b.board_tiles[0].copy(), int(obs_b.bag_size[0]), csr_b, csr_b.move_offsets[0] + pb)

            obs_a2, csr_a2 = vec_a.step_obs_gen_csr(np.array([pa], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            obs_b2, csr_b2 = vec_b.step_obs_gen_csr(np.array([pb], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            assert np.array_equal(obs_a2.my_rack, obs_b2.my_rack)
            assert np.array_equal(obs_a2.unseen_counts, obs_b2.unseen_counts)

            with ZeroPriorRackInferrer(ctx, as_pol.proposal_policy, num_particles=16, beta=30.0) as inf:
                post_a = inf.infer(prev_a, pub_a, obs_a2.unseen_counts[0], int(obs_a2.bag_size[0]), np.random.default_rng(77))
                post_b = inf.infer(prev_b, pub_b, obs_b2.unseen_counts[0], int(obs_b2.bag_size[0]), np.random.default_rng(77))
            assert post_a is not None and post_b is not None
            assert np.array_equal(post_a.opp_leaves, post_b.opp_leaves)
            assert np.allclose(post_a.weights, post_b.weights, atol=1e-7)

            with ZeroPriorLogitBMAInferrer(ctx, as_pol.proposal_policy, num_particles=16, num_threads=1) as inf_bma:
                pbma_a = inf_bma.infer(prev_a, pub_a, obs_a2.unseen_counts[0], int(obs_a2.bag_size[0]), np.random.default_rng(77))
                pbma_b = inf_bma.infer(prev_b, pub_b, obs_b2.unseen_counts[0], int(obs_b2.bag_size[0]), np.random.default_rng(77))
            assert pbma_a is not None and pbma_b is not None
            assert np.array_equal(pbma_a.opp_leaves, pbma_b.opp_leaves)
            assert np.allclose(pbma_a.weights, pbma_b.weights, atol=1e-12)

            cfg = SearchConfig(
                prop_k=6, search_m=4, worlds_r1=4, halve_m2=2, worlds_r2=4,
                early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
                mv_a = search.choose_move(vec_a, obs_a2, csr_a2, det_seed=888, opp_posterior=post_a)
                mv_b = search.choose_move(vec_b, obs_b2, csr_b2, det_seed=888, opp_posterior=post_b)
            assert mv_a == mv_b, f"Rack-inferred search leaked hidden opp rack: {mv_a} != {mv_b}"
        as_pol.close()


def test_as_likelihood_and_sequential_smc_rack_inference():
    """Verify AS-reranked likelihood and multi-turn SMC belief propagation across 2 opponent turns."""
    with (
        GameContext() as ctx,
        VecGameEnv(ctx, batch_size=1, num_threads=1) as vec,
        VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec,
    ):
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_063], dtype=np.uint64), np.array([1], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        with ZeroPriorRackInferrer(
            ctx, as_pol.proposal_policy, as_policy=as_pol, as_top_k=6,
            num_particles=32, beta=25.0, uniform_mix=0.15, sequential=True, num_threads=1,
        ) as inf:
            prev_post = None
            prev_unseen = None
            opp_inferences = 0
            for _ply in range(6):
                if bool(obs.game_over[0]):
                    break
                mover = int(obs.player_on_turn[0])
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                cands = np.flatnonzero(
                    (csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 4)
                )
                mv_loc = int(cands[0]) if cands.size > 0 else 0
                if mover == 1:
                    prev_vec.copy_slot_from(vec, 0, 0)
                    pub_mv = extract_public_opp_move(obs.board_tiles[0].copy(), int(obs.bag_size[0]), csr, lo + mv_loc)
                obs, csr = vec.step_obs_gen_csr(
                    np.array([mv_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
                if mover == 1 and not bool(obs.game_over[0]):
                    post = inf.infer(
                        prev_vec, pub_mv, obs.unseen_counts[0], int(obs.bag_size[0]),
                        np.random.default_rng(700 + _ply),
                        prev_posterior=prev_post, prev_unseen=prev_unseen,
                    )
                    assert post is not None
                    assert post.unmatched_count == 0
                    assert np.isclose(post.weights.sum(), 1.0, atol=1e-9)
                    assert np.all(np.isfinite(post.weights))
                    assert post.ess >= 1.0
                    prev_post = post
                    prev_unseen = obs.unseen_counts[0].copy()
                    opp_inferences += 1
            assert opp_inferences >= 2
        as_pol.close()


def test_multiset_enum_and_hypergeom_exact_normalization():
    """Verify exact multiset counting, exhaustive enumeration, and hypergeometric sum == 1.0."""
    unseen = np.zeros((27,), dtype=np.uint8)
    # 9 unseen tiles (bag==2): e.g. 2 E's, 2 A's, 1 S, 1 T, 1 R, 1 N, 1 ?
    unseen[0] = 1
    unseen[1] = 2
    unseen[5] = 2
    unseen[14] = 1
    unseen[18] = 1
    unseen[19] = 1
    unseen[20] = 1
    for k in (1, 2, 3, 5, 7):
        cnt = count_distinct_multiset_leaves(unseen, k, cap=1024)
        lvs = enumerate_multiset_leaves(unseen, k)
        assert lvs.shape == (cnt, 27)
        assert np.all(lvs.sum(axis=1) == k)
        assert np.all(lvs <= unseen[None, :])
        # All rows strictly unique
        assert np.unique(lvs, axis=0).shape[0] == cnt
        log_p0 = log_hypergeom_leaves(lvs, unseen, k)
        assert np.isclose(np.exp(log_p0).sum(), 1.0, atol=1e-12), f"k={k} sum={np.exp(log_p0).sum()}"


def test_logit_bma_inferrer_exact_floor_hidden_rack_invariance_and_exchange():
    """Verify `ZeroPriorLogitBMAInferrer`:
    1. Exact zero-leak hidden-rack invariance.
    2. Guaranteed pointwise floor `w_i >= eps * P_0(L_i)` on exact enumeration.
    3. Clean support for placement, exchange, and pass with zero unmatched particles.
    """
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_041], dtype=np.uint64), np.array([1], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        cands = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 5))
        mv_loc = int(cands[0])
        prev_vec.copy_slot_from(vec, 0, 0)
        pub_mv = extract_public_opp_move(obs.board_tiles[0].copy(), int(obs.bag_size[0]), csr, lo + mv_loc)
        obs_after, _ = vec.step_obs_gen_csr(np.array([mv_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False)

        eps = 0.2585
        diag: dict = {}
        with ZeroPriorLogitBMAInferrer(
            ctx, as_pol.proposal_policy, num_particles=32, exact_enum_max=64, defensive_eps=eps, num_threads=1
        ) as inf:
            post = inf.infer(
                prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]),
                np.random.default_rng(123), out_diagnostics=diag,
            )
            assert post is not None
            assert post.unmatched_count == 0
            assert np.isclose(post.weights.sum(), 1.0, atol=1e-12)
            assert np.isclose(sum(diag["tier_weights"]), 1.0, atol=1e-12)
            assert post.ess >= 1.0

            # Also verify exchange support
            vec.reset_paired(np.array([100_042], dtype=np.uint64), np.array([1], dtype=np.int32))
            obs_e, csr_e = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo_e, hi_e = int(csr_e.move_offsets[0]), int(csr_e.move_offsets[1])
            ex_cands = np.flatnonzero((csr_e.move_type[lo_e:hi_e] == 1) & (csr_e.tiles_played[lo_e:hi_e] == 3))
            assert ex_cands.size > 0
            prev_vec.copy_slot_from(vec, 0, 0)
            pub_ex = extract_public_opp_move(obs_e.board_tiles[0].copy(), int(obs_e.bag_size[0]), csr_e, lo_e + int(ex_cands[0]))
            obs_ea, _ = vec.step_obs_gen_csr(np.array([int(ex_cands[0])], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            post_ex = inf.infer(
                prev_vec, pub_ex, obs_ea.unseen_counts[0], int(obs_ea.bag_size[0]),
                np.random.default_rng(456),
            )
            assert post_ex is not None
            assert post_ex.opp_exchanged is not None
            assert post_ex.unmatched_count == 0
            assert np.isclose(post_ex.weights.sum(), 1.0, atol=1e-12)

            # Verify exact enumeration + pointwise floor `w_i >= eps * P_0(L_i)` on a small bag==2 CGP
            cgp = "14P/13TI/13RE/11C1OD/10AA1O1/3T5HERTZ1/3OP1JEU2T2F/3ME2ADOBO2U/2V1t1ERODING1N/1WILIER2ET3D/2N1O2RoSEBAYS/2I1L2A3A3/2N1E2V2QUA1M/2G1S2I1HILLOA/7N3K2X AEIIRTU/CEFGNWY 337/375 0 lex NWL23;"
            vec.load_cgp(cgp, slot=0, turn_number=28)
            obs_l, csr_l = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo_l, hi_l = int(csr_l.move_offsets[0]), int(csr_l.move_offsets[1])
            pl_cands = np.flatnonzero((csr_l.move_type[lo_l:hi_l] == 0) & (csr_l.tiles_played[lo_l:hi_l] == 1))
            if pl_cands.size > 0:
                prev_vec.copy_slot_from(vec, 0, 0)
                pub_l = extract_public_opp_move(obs_l.board_tiles[0].copy(), int(obs_l.bag_size[0]), csr_l, lo_l + int(pl_cands[0]))
                obs_la, _ = vec.step_obs_gen_csr(np.array([int(pl_cands[0])], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                if int(obs_la.bag_size[0]) >= 1:
                    diag_l: dict = {}
                    post_l = inf.infer(
                        prev_vec, pub_l, obs_la.unseen_counts[0], int(obs_la.bag_size[0]),
                        np.random.default_rng(789), out_diagnostics=diag_l,
                    )
                    assert post_l is not None and diag_l["exact_enum"] is True
                    p0 = np.exp(log_hypergeom_leaves(post_l.opp_leaves, obs_la.unseen_counts[0], 6))
                    assert np.all(post_l.weights >= eps * p0 - 1e-12), "Defensive floor violated!"
        as_pol.close()


def test_lagged_dp_prior_identity_and_policy_invariance():
    """Verify exact closed-form DP lagged prior against brute-force enumeration (<1e-5)
    and multi-turn `ZeroPriorLaggedBMAPolicy` propagation + `reset()` zero cross-game leak."""
    from zeroberry.models.belief import BeliefModelConfig, NeuralRackBeliefPolicy, PublicHistoryTracker, ZeroBerryBeliefNet

    # 1. Brute-force mathematical identity check for compute_lagged_neural_log_prior_ratios
    u_prev = np.zeros((27,), dtype=np.uint8)
    u_prev[1] = 2; u_prev[5] = 2; u_prev[14] = 1; u_prev[18] = 1; u_prev[19] = 1; u_prev[20] = 2  # 9 tiles
    our_draw = np.zeros((27,), dtype=np.uint8)
    our_draw[5] = 1; our_draw[20] = 1  # drew 2 tiles -> u_bef has 7 tiles
    u_bef = u_prev - our_draw
    k_prev = 3
    rng = np.random.default_rng(2026)
    M = 2
    pi_logits = torch.tensor([[0.3, -0.2]], dtype=torch.float32)
    f_logits = torch.zeros((1, M, 27, 8), dtype=torch.float32)
    f_logits[0, :, :, 1:4] = torch.from_numpy(rng.normal(0.0, 0.6, size=(M, 27, 3)).astype(np.float32))
    # Build log_comb_table on CPU
    tbl = torch.full((13, 8), -1e9, dtype=torch.float32)
    from math import lgamma
    for n_i in range(13):
        for c_i in range(min(n_i, 7) + 1):
            tbl[n_i, c_i] = lgamma(n_i + 1) - lgamma(c_i + 1) - lgamma(n_i - c_i + 1)

    racks = enumerate_multiset_leaves(u_bef, 5)
    for eps_t in (0.0, 0.1102):
        prev_st = {"pi_logits": pi_logits, "f_logits": f_logits, "k_keep": k_prev, "eps": eps_t, "u_after": u_prev}
        lr_dp = compute_lagged_neural_log_prior_ratios(prev_st, u_bef, racks, tbl)
        # Check exact normalization: sum_R P_0(R | u_bef) * exp(lr_dp[R]) == 1.0!
        p0_r = np.exp(log_hypergeom_leaves(racks, u_bef, 5))
        norm = float(np.sum(p0_r * np.exp(lr_dp)))
        assert abs(norm - 1.0) < 1e-5, f"Lagged DP prior normalization failed for eps={eps_t}: {norm}"

    # 2. Multi-turn ZeroPriorLaggedBMAPolicy end-to-end test + reset() determinism
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as pvec:
        as_pol = _make_tiny_as_policy(ctx)
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        b_net = ZeroBerryBeliefNet(
            BeliefModelConfig(d_board=16, n_board_blocks=1, d_tile=16, n_tile_layers=1, n_tile_heads=2, n_mix=2, use_cf=False, use_unif_component=True, hist_len=6),
            bonus_types=bt,
        )
        bel = NeuralRackBeliefPolicy(b_net, ctx, device="cpu", use_bf16=False, num_samples=16, defensive_eps=0.1102, num_threads=1)
        bma = ZeroPriorLogitBMAInferrer(ctx, as_pol.proposal_policy, num_particles=16, num_threads=1)
        pol = ZeroPriorLaggedBMAPolicy(bel, bma)
        try:
            def _run_two_opp_turns() -> tuple[np.ndarray, bool]:
                pol.reset()
                vec.reset_paired(np.array([100_077], dtype=np.uint64), np.array([1], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ht = PublicHistoryTracker(hist_len=6)
                last_w = np.zeros(0)
                used_lag = False
                opp_turns = 0
                for _ply in range(8):
                    if bool(obs.game_over[0]) or opp_turns >= 2:
                        break
                    mover = int(obs.player_on_turn[0])
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    cands = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 4))
                    mv = int(cands[0]) if cands.size > 0 else 0
                    if mover == 1:
                        pvec.copy_slot_from(vec, 0, 0)
                        bt_b = obs.board_tiles[0].copy()
                        pm = extract_public_opp_move(bt_b, int(obs.bag_size[0]), csr, lo + mv)
                        lsc = int(csr.score[lo + mv])
                        lsp = int(obs.my_score[0]) - int(obs.opp_score[0])
                    obs, csr = vec.step_obs_gen_csr(np.array([mv], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                    if mover == 1 and not bool(obs.game_over[0]):
                        diag: dict = {}
                        post = pol.infer(obs, pvec, bt_b, pm, lsc, ht.copy_array(), np.random.default_rng(300 + opp_turns), out_diagnostics=diag)
                        assert post is not None and np.isclose(post.weights.sum(), 1.0, atol=1e-12)
                        last_w = post.weights.copy()
                        used_lag = bool(diag.get("used_lagged_prior", False))
                        kk = max(0, int(obs.opp_rack_size[0]) - min(int(pm.bag_before), int(pm.tiles_played)))
                        ht.push(pm, lsc, lsp, kk)
                        opp_turns += 1
                assert opp_turns == 2
                return last_w, used_lag

            w1, lag1 = _run_two_opp_turns()
            w2, lag2 = _run_two_opp_turns()
            assert lag1 is True and lag2 is True, "Second opponent placement turn must activate lagged DP prior!"
            assert np.allclose(w1, w2, atol=1e-12), "reset() must produce bit-identical posteriors across games!"
        finally:
            pol.close()
            as_pol.close()


def test_conditional_stack_spread_floor_and_interpolation():
    """Verify Gate C bag-linear conditional stacking over Q spread head:
    - exact pointwise w_unif(b) * P_0 floor,
    - exact linear bag interpolation at b=0 (w0), b=43 (0.5*w0+0.5*w1), b=86 (w1),
    - exact finite normalized posteriors on both placement and exchange turns,
    - exact shift-invariance when a constant is added to spread logits.
    """
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
        as_pol = _make_tiny_as_policy(ctx)
        # 1. Exact bag-linear weight interpolation checks
        with ZeroPriorLogitBMAInferrer(
            ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread", num_threads=1
        ) as inf_sp:
            assert np.allclose(inf_sp.beta_grid, DEFAULT_SPREAD_Q_BETA_GRID, atol=1e-12)
            assert np.allclose(inf_sp._stack_weights_for_bag(0), DEFAULT_STACK_SPREAD_W0, atol=1e-12)
            assert np.allclose(inf_sp._stack_weights_for_bag(86), DEFAULT_STACK_SPREAD_W1, atol=1e-12)
            mid_expected = 0.5 * np.asarray(DEFAULT_STACK_SPREAD_W0) + 0.5 * np.asarray(DEFAULT_STACK_SPREAD_W1)
            assert np.allclose(inf_sp._stack_weights_for_bag(43), mid_expected, atol=1e-12)
            assert np.allclose(inf_sp._stack_weights_for_bag(100), DEFAULT_STACK_SPREAD_W1, atol=1e-12)

            # 2. Placement turn: exact floor w >= w_u(b) * P_0(L) and finite normalized posterior
            vec.reset_paired(np.array([100_041], dtype=np.uint64), np.array([1], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            cands = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 5))
            assert cands.size > 0
            mv_loc = int(cands[0])
            prev_vec.copy_slot_from(vec, 0, 0)
            bag_before = int(obs.bag_size[0])
            pub_mv = extract_public_opp_move(obs.board_tiles[0].copy(), bag_before, csr, lo + mv_loc)
            obs_after, _ = vec.step_obs_gen_csr(
                np.array([mv_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False
            )
            diag: dict = {}
            post = inf_sp.infer(
                prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]),
                np.random.default_rng(77), out_diagnostics=diag,
            )
            assert post is not None
            assert post.unmatched_count == 0
            assert np.isfinite(post.weights).all()
            assert np.isclose(post.weights.sum(), 1.0, atol=1e-12)
            assert diag.get("utility_mode") == "spread"
            assert diag.get("aggregation_mode") == "conditional_stack"
            w_u_expected = float(inf_sp._stack_weights_for_bag(bag_before)[0])
            assert np.isclose(diag["defensive_eps"], w_u_expected, atol=1e-12)

            # 3. Pure-uniform stacking edge case: w0 = w1 = (1, 0, ..., 0) gives exact leave-space P_0(L),
            #    and every stacked posterior obeys exact pointwise floor w_i >= w_u(b) * P_0(L_i).
            w_pure_unif = (1.0,) + (0.0,) * len(DEFAULT_SPREAD_Q_BETA_GRID)
            with ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread",
                stack_w0=w_pure_unif, stack_w1=w_pure_unif, num_threads=1,
            ) as inf_unif:
                post_u = inf_unif.infer(
                    prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]),
                    np.random.default_rng(77),
                )
                assert post_u is not None
                assert np.isclose(post_u.weights.sum(), 1.0, atol=1e-12)
                assert np.all(post.weights >= w_u_expected * post_u.weights - 1e-12)

            # 3b. Exact shift invariance: adding a constant to q_sp leaves spread posteriors bit-identical
            orig_fn = as_pol.proposal_policy._score_csr_tensors_with_probs

            def _shifted_score(obs_i, csr_i, live_i, **kw):
                a, wp_t, sp_t, d, e, f = orig_fn(obs_i, csr_i, live_i, **kw)
                return a, wp_t, sp_t + 17.5, d, e, f

            as_pol.proposal_policy._score_csr_tensors_with_probs = _shifted_score  # type: ignore[method-assign]
            try:
                post_shifted = inf_sp.infer(
                    prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]),
                    np.random.default_rng(77),
                )
            finally:
                as_pol.proposal_policy._score_csr_tensors_with_probs = orig_fn  # type: ignore[method-assign]
            assert post_shifted is not None
            assert np.allclose(post.weights, post_shifted.weights, atol=1e-11)

            # 3c. Hand-computed 2-tier conditional stacking verification:
            #     w_bag = (0.3, 0.2, 0.5) => weights == 0.3*P_0 + 0.2*P(beta1) + 0.5*P(beta2)
            b1, b2 = 0.25, 1.0
            with (
                ZeroPriorLogitBMAInferrer(
                    ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread",
                    beta_grid=(b1, b2), stack_w0=(1.0, 0.0, 0.0), stack_w1=(1.0, 0.0, 0.0), num_threads=1,
                ) as i_u,
                ZeroPriorLogitBMAInferrer(
                    ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread",
                    beta_grid=(b1, b2), stack_w0=(0.0, 1.0, 0.0), stack_w1=(0.0, 1.0, 0.0), num_threads=1,
                ) as i_b1,
                ZeroPriorLogitBMAInferrer(
                    ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread",
                    beta_grid=(b1, b2), stack_w0=(0.0, 0.0, 1.0), stack_w1=(0.0, 0.0, 1.0), num_threads=1,
                ) as i_b2,
                ZeroPriorLogitBMAInferrer(
                    ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread",
                    beta_grid=(b1, b2), stack_w0=(0.3, 0.2, 0.5), stack_w1=(0.3, 0.2, 0.5), num_threads=1,
                ) as i_mix,
            ):
                pu = i_u.infer(prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]), np.random.default_rng(77))
                p1 = i_b1.infer(prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]), np.random.default_rng(77))
                p2 = i_b2.infer(prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]), np.random.default_rng(77))
                pmix = i_mix.infer(prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]), np.random.default_rng(77))
                assert pu is not None and p1 is not None and p2 is not None and pmix is not None
                expected_mix = 0.3 * pu.weights + 0.2 * p1.weights + 0.5 * p2.weights
                assert np.allclose(pmix.weights, expected_mix, atol=1e-12)

            # 4. Exchange turn must also produce valid normalized posterior with floor
            vec.reset_paired(np.array([100_041], dtype=np.uint64), np.array([1], dtype=np.int32))
            obs_e, csr_e = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo_e, hi_e = int(csr_e.move_offsets[0]), int(csr_e.move_offsets[1])
            ex_cands = np.flatnonzero((csr_e.move_type[lo_e:hi_e] == 1) & (csr_e.tiles_played[lo_e:hi_e] == 2))
            assert ex_cands.size > 0
            ex_loc = int(ex_cands[0])
            prev_vec.copy_slot_from(vec, 0, 0)
            bag_e = int(obs_e.bag_size[0])
            pub_ex = extract_public_opp_move(obs_e.board_tiles[0].copy(), bag_e, csr_e, lo_e + ex_loc)
            obs_ex_after, _ = vec.step_obs_gen_csr(
                np.array([ex_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False
            )
            post_ex = inf_sp.infer(
                prev_vec, pub_ex, obs_ex_after.unseen_counts[0], int(obs_ex_after.bag_size[0]),
                np.random.default_rng(88),
            )
            assert post_ex is not None
            assert np.isfinite(post_ex.weights).all()
            assert np.isclose(post_ex.weights.sum(), 1.0, atol=1e-12)
            with ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=16, utility_mode="spread",
                stack_w0=w_pure_unif, stack_w1=w_pure_unif, num_threads=1,
            ) as inf_unif_ex:
                post_ex_u = inf_unif_ex.infer(
                    prev_vec, pub_ex, obs_ex_after.unseen_counts[0], int(obs_ex_after.bag_size[0]),
                    np.random.default_rng(88),
                )
                assert post_ex_u is not None
                w_u_ex = float(inf_sp._stack_weights_for_bag(bag_e)[0])
                assert np.all(post_ex.weights >= w_u_ex * post_ex_u.weights - 1e-12)
        as_pol.close()


def test_v13_backward_compat_and_config_validation():
    """Verify v1.3 manifest configs remain 100% bit-identical and invalid stack configs raise cleanly."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
        as_pol = _make_tiny_as_policy(ctx)
        # 1. v1.3 manifest search_config (omits belief_bma_utility and stack keys)
        v13_cfg = {
            "belief_mode": "lagged_bma",
            "belief_bma_particles": 16,
            "belief_bma_eps": DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
            "belief_min_bag": 1,
            "belief_max_bag": 86,
        }
        with (
            build_bma_inferrer_from_cfg(ctx, as_pol.proposal_policy, v13_cfg, num_threads=1) as inf_cfg,
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=16,
                beta_grid=DEFAULT_LOGIT_Q_BETA_GRID,
                defensive_eps=DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
                utility_mode="logit_wp", use_stack=False, num_threads=1,
            ) as inf_legacy,
        ):
            assert inf_cfg.utility_mode == "logit_wp"
            assert inf_cfg.stack_w0 is None and inf_cfg.stack_w1 is None
            assert np.isclose(inf_cfg.defensive_eps, DEFAULT_LOGIT_Q_DEFENSIVE_EPS)
            assert np.allclose(inf_cfg.beta_grid, DEFAULT_LOGIT_Q_BETA_GRID)

            vec.reset_paired(np.array([100_041], dtype=np.uint64), np.array([1], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            mv_loc = int(np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2))[0])
            prev_vec.copy_slot_from(vec, 0, 0)
            pub_mv = extract_public_opp_move(obs.board_tiles[0].copy(), int(obs.bag_size[0]), csr, lo + mv_loc)
            obs_after, _ = vec.step_obs_gen_csr(np.array([mv_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            p_cfg = inf_cfg.infer(prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]), np.random.default_rng(55))
            p_leg = inf_legacy.infer(prev_vec, pub_mv, obs_after.unseen_counts[0], int(obs_after.bag_size[0]), np.random.default_rng(55))
            assert p_cfg is not None and p_leg is not None
            assert np.allclose(p_cfg.weights, p_leg.weights, atol=1e-12)

        # 2. Negative validation tests
        # Different 8-value spread grid without explicit stack weights must fail (never silently attach C1 weights)
        with pytest.raises(ValueError, match="DEFAULT_SPREAD_Q_BETA_GRID"):
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=8, utility_mode="spread",
                beta_grid=(1/64, 1/32, 1/16, 1/8, 0.25, 0.5, 1.0, 2.0), num_threads=1,
            )
        # Mismatched w0/w1 lengths
        with pytest.raises(ValueError, match="length"):
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=8, utility_mode="spread",
                stack_w0=(0.5, 0.5), stack_w1=(0.5, 0.5), num_threads=1,
            )
        # stack_w1 without stack_w0
        with pytest.raises(ValueError, match="stack_w1"):
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=8, utility_mode="logit_wp",
                use_stack=True, stack_w1=(0.2,) + (0.1,) * 8, num_threads=1,
            )
        # use_stack=False combined with stack weights
        with pytest.raises(ValueError, match="use_stack=False"):
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=8, utility_mode="spread",
                use_stack=False, stack_w0=DEFAULT_STACK_SPREAD_W0, num_threads=1,
            )
        # String "false" for belief_bma_use_stack must parse as False (never truthy bool("false"))
        with build_bma_inferrer_from_cfg(
            ctx, as_pol.proposal_policy,
            {"belief_bma_utility": "spread", "belief_bma_use_stack": "false", "belief_bma_particles": 8},
            num_threads=1,
        ) as inf_f:
            assert inf_f.stack_w0 is None and inf_f.stack_w1 is None
        with pytest.raises(ValueError, match="belief_bma_use_stack"):
            build_bma_inferrer_from_cfg(
                ctx, as_pol.proposal_policy,
                {"belief_bma_use_stack": "maybe", "belief_bma_particles": 8},
                num_threads=1,
            )
        as_pol.close()


def test_eval_vs_macondo_parse_args_belief_and_no_belief():
    """Verify eval_vs_macondo.parse_args passes belief_bma_utility/stack flags and --no-belief works on v1.3."""
    import importlib.util
    from pathlib import Path

    ev_path = Path(__file__).resolve().parent.parent / "scripts" / "eval_vs_macondo.py"
    spec = importlib.util.spec_from_file_location("_eval_vs_macondo_test", ev_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    v13_dir = Path(__file__).resolve().parent.parent / "artifacts" / "weights" / "v1.3" / "nwl23"
    if v13_dir.is_dir():
        args_nb = mod.parse_args(["--weights-dir", str(v13_dir), "--macondo-bot", "bestbot-infer", "--no-belief"])
        assert args_nb.belief_checkpoint is None
        assert args_nb.belief_mode == "neural"

        args_sp = mod.parse_args([
            "--weights-dir", str(v13_dir), "--macondo-bot", "bestbot-infer",
            "--belief-bma-utility", "spread",
            "--belief-stack-w0", "0.2", "0.0", "0.0", "0.0", "0.2", "0.1", "0.1", "0.1", "0.3",
        ])
        assert args_sp.belief_bma_utility == "spread"
        assert len(args_sp.belief_stack_w0) == 9

        args_nml = mod.parse_args([
            "--weights-dir", str(v13_dir), "--macondo-bot", "bestbot-infer",
            "--belief-bma-utility", "spread",
            "--belief-bma-agg-mode", "nml3",
            "--belief-eps", "0.0",
        ])
        assert args_nml.belief_bma_agg_mode == "nml3"
        assert args_nml.belief_eps == 0.0


def test_shtarkov_nml_invariants_and_cfg_modes():
    """Verify exact 0-param Shtarkov NML2 (-1.000b) & NML3 (-1.585b) floors, collapse, and zero-prior invariance."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(ctx, batch_size=1, num_threads=1) as prev_vec:
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_077], dtype=np.uint64), np.array([1], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        cands = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 5))
        assert cands.size > 0
        mv_loc = int(cands[0])
        prev_vec.copy_slot_from(vec, 0, 0)
        pub_mv = extract_public_opp_move(obs.board_tiles[0].copy(), int(obs.bag_size[0]), csr, lo + mv_loc)
        obs_after, _ = vec.step_obs_gen_csr(np.array([mv_loc], dtype=np.int32), sort_moves=False, sort_by_equity=False)
        unseen_after = obs_after.unseen_counts[0]
        bag_after = int(obs_after.bag_size[0])

        # Reference exact uniform leaf weights via same RNG seed (N=32)
        with (
            ZeroPriorLogitBMAInferrer(ctx, as_pol.proposal_policy, num_particles=32, utility_mode="spread", aggregation_mode="bma", defensive_eps=1.0, num_threads=1) as inf_unif,
            ZeroPriorLogitBMAInferrer(ctx, as_pol.proposal_policy, num_particles=32, utility_mode="spread", aggregation_mode="nml2", num_threads=1) as inf_nml2,
            ZeroPriorLogitBMAInferrer(ctx, as_pol.proposal_policy, num_particles=32, utility_mode="spread", aggregation_mode="nml3", num_threads=1) as inf_nml3,
        ):
            p_unif = inf_unif.infer(prev_vec, pub_mv, unseen_after, bag_after, np.random.default_rng(99))
            d2: dict = {}
            d3: dict = {}
            p_nml2 = inf_nml2.infer(prev_vec, pub_mv, unseen_after, bag_after, np.random.default_rng(99), out_diagnostics=d2)
            p_nml3 = inf_nml3.infer(prev_vec, pub_mv, unseen_after, bag_after, np.random.default_rng(99), out_diagnostics=d3)
            assert p_unif is not None and p_nml2 is not None and p_nml3 is not None
            assert np.array_equal(p_unif.opp_leaves, p_nml2.opp_leaves)
            # Without lagged prior, nml3 must collapse bit-for-bit to nml2
            assert np.allclose(p_nml2.weights, p_nml3.weights, atol=1e-12)
            assert 1.0 - 1e-12 <= d2["nml_z"] <= 2.0 + 1e-12
            # Exact pointwise floor: log2(w_nml2 / w_unif) >= -log2(Z) >= -1.000 bits on EVERY leaf
            ratios2 = p_nml2.weights / p_unif.weights
            assert np.all(np.log2(ratios2) >= -1.0 - 1e-9)
            assert np.all(ratios2 >= (1.0 / d2["nml_z"]) - 1e-9)

            # With an arbitrary synthetic zero-prior lagged log-ratio function, nml3 must respect -log2(3) = -1.585b floor
            def fake_lag(racks: np.ndarray) -> np.ndarray:
                # Strong non-trivial tilt based only on rack tile counts (zero-prior deterministic)
                return (racks[:, 0].astype(np.float64) * 3.0) - (racks[:, 1].astype(np.float64) * 2.0)

            d2_lag: dict = {}
            d3_lag: dict = {}
            p_nml2_lag = inf_nml2.infer(prev_vec, pub_mv, unseen_after, bag_after, np.random.default_rng(99), extra_log_prior_fn=fake_lag, out_diagnostics=d2_lag)
            p_nml3_lag = inf_nml3.infer(prev_vec, pub_mv, unseen_after, bag_after, np.random.default_rng(99), extra_log_prior_fn=fake_lag, out_diagnostics=d3_lag)
            assert p_nml2_lag is not None and p_nml3_lag is not None
            assert 1.0 - 1e-12 <= d2_lag["nml_z"] <= 2.0 + 1e-12
            assert 1.0 - 1e-12 <= d3_lag["nml_z"] <= 3.0 + 1e-12
            assert np.all(np.log2(p_nml2_lag.weights / p_unif.weights) >= -1.0 - 1e-9)
            assert np.all(np.log2(p_nml3_lag.weights / p_unif.weights) >= -np.log2(3.0) - 1e-9)
            assert np.isclose(p_nml3_lag.weights.sum(), 1.0, atol=1e-12)
            assert d3_lag["aggregation_mode"] == "nml3" and d3_lag["defensive_eps"] == 0.0
            assert d3_lag["nml_k"] == 3 and d3_lag["has_lag"] is True
            assert d2["nml_k"] == 2 and d3["nml_k"] == 2 and d3["has_lag"] is False

            # Exercise pass AND exchange branches (and verify per-leave marginal floor on exchanges!)
            vec.reset_paired(np.array([100_077], dtype=np.uint64), np.array([1], dtype=np.int32))
            obs_e, csr_e = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo_e, hi_e = int(csr_e.move_offsets[0]), int(csr_e.move_offsets[1])
            for mtype_req in (1, 2):
                c_mt = np.flatnonzero(csr_e.move_type[lo_e:hi_e] == mtype_req)
                if c_mt.size == 0:
                    continue
                vec.reset_paired(np.array([100_077], dtype=np.uint64), np.array([1], dtype=np.int32))
                obs_m, csr_m = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                prev_vec.copy_slot_from(vec, 0, 0)
                mv_m = int(c_mt[0])
                pub_m = extract_public_opp_move(obs_m.board_tiles[0].copy(), int(obs_m.bag_size[0]), csr_m, int(csr_m.move_offsets[0]) + mv_m)
                obs_ma, _ = vec.step_obs_gen_csr(np.array([mv_m], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                pu_m = inf_unif.infer(prev_vec, pub_m, obs_ma.unseen_counts[0], int(obs_ma.bag_size[0]), np.random.default_rng(101))
                pn_m = inf_nml3.infer(prev_vec, pub_m, obs_ma.unseen_counts[0], int(obs_ma.bag_size[0]), np.random.default_rng(101))
                assert pu_m is not None and pn_m is not None
                assert np.all(np.log2(pn_m.weights / pu_m.weights) >= -1.0 - 1e-9)

        # Validation checks: conflicting eps/use_stack with nml3
        with pytest.raises(ValueError, match="defensive_eps"):
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=8, utility_mode="spread",
                aggregation_mode="nml3", defensive_eps=0.1, num_threads=1,
            )
        with pytest.raises(ValueError, match="use_stack"):
            ZeroPriorLogitBMAInferrer(
                ctx, as_pol.proposal_policy, num_particles=8, utility_mode="spread",
                aggregation_mode="nml3", use_stack=True, num_threads=1,
            )
        # build_bma_inferrer_from_cfg ignores inherited belief_bma_eps and stack weights (even when use_stack=False)
        with build_bma_inferrer_from_cfg(
            ctx, as_pol.proposal_policy,
            {
                "belief_bma_utility": "spread",
                "belief_bma_agg_mode": "nml3",
                "belief_bma_use_stack": False,
                "belief_stack_w0": DEFAULT_STACK_SPREAD_W0,
                "belief_bma_eps": 0.2585,
                "belief_bma_particles": 16,
            },
            num_threads=1,
        ) as inf_cfg_nml3:
            assert inf_cfg_nml3.aggregation_mode == "nml3"
            assert inf_cfg_nml3.defensive_eps == 0.0
            assert inf_cfg_nml3.stack_w0 is None
        as_pol.close()
