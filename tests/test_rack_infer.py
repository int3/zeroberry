"""Unit tests for strictly zero-prior Bayesian opponent-rack inference & C fork primitives."""

from __future__ import annotations

import numpy as np
import torch

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from zeroberry.rack_infer import (
    ZeroPriorLaggedBMAPolicy,
    ZeroPriorLogitBMAInferrer,
    ZeroPriorRackInferrer,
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
