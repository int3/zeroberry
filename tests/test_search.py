"""Unit tests for `OnlineASSearchPolicy` (`zeroberry/search.py`)."""

from __future__ import annotations

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _make_tiny_as_policy(ctx: GameContext) -> AfterStateRerankerPolicy:
    bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    q_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1)
    q_net = ZeroBerryQNet(q_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
    q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False, rank_mode="wp", seed=7)

    as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1)
    as_net = ZeroBerryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
    return AfterStateRerankerPolicy(
        ctx=ctx,
        proposal_policy=q_pol,
        as_model=as_net,
        top_k=8,
        num_threads=2,
        device="cpu",
        use_bf16=False,
        rank_mode="wp",
        seed=11,
    )


def test_shrinkage_posterior_deltas_properties():
    with GameContext() as ctx:
        as_pol = _make_tiny_as_policy(ctx)
        cfg = SearchConfig(search_m=3, worlds_r1=4, prior_tau_wp=0.04, se_floor_wp=0.005, num_threads=1)
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            prior_wp = np.array([0.55, 0.50, 0.48], dtype=np.float32)
            # High noise, small R -> strongly shrunk toward negative prior delta
            noisy_wp = np.array([
                [0.5, 0.5, 0.5, 0.5],
                [0.9, 0.1, 0.9, 0.2],  # mean 0.525 (+0.025) but huge SE (~0.21)
                [0.5, 0.5, 0.5, 0.5],
            ], dtype=np.float64)
            post_noisy = search._shrinkage_posterior_deltas(prior_wp, noisy_wp)
            assert post_noisy[0] == 0.0
            assert post_noisy[1] < 0.0, "High-SE small-R noise must shrink back toward negative AS prior"

            # Low paired SE, strong consistent CRN win -> overrides negative AS prior
            clean_wp = np.array([
                [0.50, 0.52, 0.48, 0.51] * 8,
                [0.56, 0.58, 0.54, 0.57] * 8,  # exact +0.06 every world!
                [0.45, 0.47, 0.43, 0.46] * 8,
            ], dtype=np.float64)
            post_clean = search._shrinkage_posterior_deltas(prior_wp, clean_wp)
            assert post_clean[1] > 0.04, f"Consistent paired CRN advantage must override prior: {post_clean}"
            assert post_clean[2] < -0.04
        as_pol.close()


def test_online_search_runs_full_game_as_ply1_and_halving():
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        cfg = SearchConfig(
            prop_k=6,
            search_m=4,
            worlds_r1=4,
            halve_m2=2,
            worlds_r2=4,
            leaf_mode="as_ply2",
            opp_as_k=2,
            late_bag_thresh=5,
            late_worlds_cap=2,
            late_eg_solve=True,
            late_eg_soft_sec=0.015,
            late_eg_hard_sec=0.04,
            early_exit_wp_gap=0.5,  # force Stage 2 on nearly every turn
            use_endgame_solver=True,
            eg_soft_sec=0.05,
            eg_hard_sec=0.15,
            eg_margin=0,  # solve even when random weights produce a large score gap
            num_threads=2,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            vec.reset_paired(np.array([100_007], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            # Test 4 midgame turns with OnlineASSearchPolicy
            for t in range(4):
                assert not bool(obs.game_over[0])
                mv = search.choose_move(vec, obs, csr, det_seed=1000 + t)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                assert 0 <= mv < (hi - lo)
                obs, csr = vec.step_obs_gen_csr(
                    np.array([mv], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            assert search.searched_moves >= 2
            # Advance to bag <= 4 via greedy so late-game terminal playout & bag==0 solver run
            while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 4:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            turns = 0
            while not bool(obs.game_over[0]) and turns < 20:
                mv = search.choose_move(vec, obs, csr, det_seed=2000 + turns)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                assert 0 <= mv < (hi - lo)
                obs, csr = vec.step_obs_gen_csr(
                    np.array([mv], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
                turns += 1
            assert bool(obs.game_over[0])
            assert search.eg_solved_moves >= 1
        as_pol.close()
