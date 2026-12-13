"""Unit tests for `OnlineASSearchPolicy` (`zeroberry/search.py`)."""

from __future__ import annotations

import numpy as np
import torch

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _make_tiny_as_policy(ctx: GameContext) -> AfterStateRerankerPolicy:
    torch.manual_seed(1234)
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


def test_exact_bag1_fork_conservation_and_solver():
    """`fork_bag1_exact_csr` preserves exact tile conservation and `use_exact_bag1` solves bag==1 cleanly."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        # Find a real game state with bag_size == 1
        found = False
        for seed in range(100_000, 100_100):
            vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 1:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                mtypes = csr.move_type[lo:hi]
                tplay = csr.tiles_played[lo:hi]
                # Try to land right on bag_size == 1 when bag <= 8
                bsz = int(obs.bag_size[0])
                hit1 = np.flatnonzero((mtypes == 0) & (tplay == (bsz - 1)))
                if bsz <= 8 and hit1.size > 0:
                    pick = int(hit1[0])
                else:
                    pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            if not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 1:
                found = True
                break
        assert found, "Could not reach a bag_size == 1 state"

        unseen = obs.unseen_counts[0].copy()
        assert int(unseen.sum()) == 8
        u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        mtypes = csr.move_type[lo:hi]
        place_mv = int(np.flatnonzero(mtypes == 0)[0])
        pass_mv = int(np.flatnonzero(mtypes == 2)[0])

        # Verify exact bag tile placement & tile conservation for both tile-placement and PASS
        U = int(u_letters.size)
        with VecGameEnv(ctx, batch_size=2 * U, num_threads=2) as sim:
            src_e = np.zeros((2 * U,), dtype=np.int32)
            cands = np.array([place_mv] * U + [pass_mv] * U, dtype=np.int32)
            tiles = np.concatenate([u_letters, u_letters]).astype(np.uint8)
            obs1, _ = sim.fork_bag1_exact_csr(vec, src_e, cands, tiles)
            for j in range(U):
                # Tile placement emptied the bag (unless game ended immediately)
                assert int(obs1.bag_size[j]) == 0
                # PASS kept bag_size == 1 and opponent rack is unseen \ {u_letters[j]}
                assert int(obs1.bag_size[U + j]) == 1
                expected_opp = unseen.copy()
                expected_opp[int(u_letters[j])] -= 1
                np.testing.assert_array_equal(obs1.my_rack[U + j], expected_opp)

        # Verify OnlineASSearchPolicy with use_exact_bag1=True selects a valid move cleanly
        as_pol = _make_tiny_as_policy(ctx)
        cfg = SearchConfig(
            prop_k=6,
            search_m=4,
            worlds_r1=4,
            use_exact_bag1=True,
            bag1_m=4,
            bag1_eg_soft_sec=0.02,
            bag1_eg_hard_sec=0.06,
            eg_margin=0,
            num_threads=2,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            mv = search.choose_move(vec, obs, csr, det_seed=42)
            assert 0 <= mv < (hi - lo)
            assert search.bag1_solved_moves == 1
        # Also test fast Q-only early exit path (`q_early_exit_wp_gap > 0`) on a midgame root
        vec.reset_paired(np.array([100_005], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs_m, csr_m = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        cfg_qexit = SearchConfig(
            prop_k=6,
            search_m=4,
            worlds_r1=4,
            q_early_exit_wp_gap=0.0001,  # tiny gap to exercise Q-only early exit branch
            num_threads=2,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg_qexit) as s_qe:
            mv_q = s_qe.choose_move(vec, obs_m, csr_m, det_seed=7)
            lo_m, hi_m = int(csr_m.move_offsets[0]), int(csr_m.move_offsets[1])
            assert 0 <= mv_q < (hi_m - lo_m)
        as_pol.close()


def test_stage2_runs_when_m_le_halve_m2_and_stage3_shootout():
    """Verify M<=halve_m2 still runs Stage 2 refinement and Stage 2c shootout executes cleanly."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        cfg = SearchConfig(
            prop_k=6,
            search_m=2,
            worlds_r1=4,
            halve_m2=3,
            worlds_r2=4,
            halve_m3=2,
            worlds_r3=4,
            leaf_mode="as_ply2",
            opp_as_k=1,
            early_exit_wp_gap=0.5,
            prune_wp_gap=0.5,
            adaptive_halve_z=0.0,
            num_threads=2,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            vec.reset_paired(np.array([100_011], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            mv = search.choose_move(vec, obs, csr, det_seed=555)
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            assert 0 <= mv < (hi - lo)
            assert search.searched_moves == 1
            assert search.stage2_runs == 1, "Stage 2 must run even when M <= halve_m2!"
            assert search.stage3_runs == 1, "Stage 2c shootout must execute cleanly!"
        as_pol.close()


def test_stage2c_maps_winner_and_adaptive_skip(monkeypatch):
    """Stubbed CRN worlds verify exact winner index mapping through Stage 2a->2b->2c and adaptive skip."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_019], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

        # Get AS top-5 locals so we know exact candidate identities
        _, cloc, _, _, ncand = as_pol.score_top_k(obs, csr, np.array([True]), top_k=6)
        assert int(ncand[0]) >= 5
        expected_winner = int(cloc[0, 3])  # AS #4 wins Stage 2c!

        cfg = SearchConfig(
            prop_k=6, search_m=5, worlds_r1=4, halve_m2=3, worlds_r2=4,
            halve_m3=2, worlds_r3=4, early_exit_wp_gap=0.9, prune_wp_gap=0.9,
            adaptive_halve_z=0.0, prior_tau_wp=0.5, num_threads=1,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            call_num = {"i": 0}
            def _stub_eval(parent_vec, root_mover, bag_size, cand_locals, world_seeds, **kw):
                call_num["i"] += 1
                M, R = len(cand_locals), len(world_seeds)
                wp = np.full((M, R), 0.40, dtype=np.float64)
                for idx, loc in enumerate(cand_locals):
                    if int(loc) == expected_winner:
                        wp[idx] = 0.65 if call_num["i"] == 3 else 0.56
                    elif int(loc) == int(cloc[0, 2]):
                        wp[idx] = 0.55  # close rival through Stage 2a & 2b
                    elif int(loc) == int(cloc[0, 4]):
                        wp[idx] = 0.52  # 3rd place in Stage 2a, cut before Stage 2c
                return wp

            monkeypatch.setattr(search, "_eval_worlds_for_cands", _stub_eval)
            chosen = search.choose_move(vec, obs, csr, det_seed=42)
            assert chosen == expected_winner
            assert search.stage2_runs == 1 and search.stage3_runs == 1
        as_pol.close()


def test_score_selected_moves_matches_score_top_k_1():
    """Verify fast double-estimator score_selected_moves matches score_top_k(top_k=1) exactly."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=4, num_threads=2) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.proposal_policy.tie_tol = 0.0
        as_pol.tie_tol = 0.0
        seeds = np.array([100_021, 100_022, 100_023, 100_024], dtype=np.uint64)
        vec.reset_paired(seeds, np.zeros(4, dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        live = np.ones(4, dtype=bool)

        envs_k, loc_k, wp_k, sp_k, nc_k = as_pol.score_top_k(obs, csr, live, top_k=1)
        assert np.all(nc_k == 1)
        acts = np.zeros(4, dtype=np.int32)
        acts[envs_k] = loc_k[:, 0]
        envs_s, wdl_s, sp_s = as_pol.score_selected_moves(obs, csr, live, acts)
        wp_s = wdl_s[:, 2] + 0.5 * wdl_s[:, 1]
        assert np.array_equal(envs_k, envs_s)
        assert np.allclose(wp_k[:, 0], wp_s, atol=1e-5)
        assert np.allclose(sp_k[:, 0], sp_s, atol=1e-4)
        as_pol.close()


def test_hidden_rack_and_bag_invariance():
    """Hold public state, own rack, and search RNG fixed; vary ONLY the hidden opponent rack
    and bag order via two public CRN forks followed by PASS -> assert bit-identical observations,
    AS logits, and OnlineASSearchPolicy chosen move (zero hidden-info leakage)."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as base_vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.proposal_policy.tie_tol = 0.0
        as_pol.tie_tol = 0.0

        base_vec.reset_paired(np.array([100_033], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs0, csr0 = base_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        # Play 2 moves so we have a non-empty midgame board
        for _ in range(2):
            lo, hi = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
            pick = int(np.argmax(csr0.score[lo:hi]))
            obs0, csr0 = base_vec.step_obs_gen_csr(
                np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
            )
        lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
        pass_idx = int(np.flatnonzero(csr0.move_type[lo0:hi0] == 2)[0])

        # Create two child envs with IDENTICAL public state & own rack, DIFFERENT hidden opponent racks/bags
        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_b:
            obs_a, csr_a = vec_a.fork_crn_csr(
                base_vec, np.array([0], dtype=np.int32), np.array([pass_idx], dtype=np.int32),
                np.array([111111], dtype=np.uint64), preserve_opp_leave=False,
            )
            obs_b, csr_b = vec_b.fork_crn_csr(
                base_vec, np.array([0], dtype=np.int32), np.array([pass_idx], dtype=np.int32),
                np.array([999999], dtype=np.uint64), preserve_opp_leave=False,
            )
            # Now opponent passes in both -> back to seat 0 with identical public state, different hidden opp rack!
            pa = int(np.flatnonzero(csr_a.move_type[csr_a.move_offsets[0]:csr_a.move_offsets[1]] == 2)[0])
            pb = int(np.flatnonzero(csr_b.move_type[csr_b.move_offsets[0]:csr_b.move_offsets[1]] == 2)[0])
            obs_a, csr_a = vec_a.step_obs_gen_csr(np.array([pa], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            obs_b, csr_b = vec_b.step_obs_gen_csr(np.array([pb], dtype=np.int32), sort_moves=False, sort_by_equity=False)

            # Public observations must be bit-identical
            assert np.array_equal(obs_a.board_tiles, obs_b.board_tiles)
            assert np.array_equal(obs_a.my_rack, obs_b.my_rack)
            assert np.array_equal(obs_a.unseen_counts, obs_b.unseen_counts)
            assert np.array_equal(obs_a.scalars, obs_b.scalars)

            # AS scores & search decisions under identical independent det_seed must match exactly
            _, la, wa, sa, na = as_pol.score_top_k(obs_a, csr_a, np.array([True]), top_k=6)
            _, lb, wb, sb, nb = as_pol.score_top_k(obs_b, csr_b, np.array([True]), top_k=6)
            assert np.array_equal(la[:, :int(na[0])], lb[:, :int(nb[0])])
            assert np.allclose(wa[:, :int(na[0])], wb[:, :int(nb[0])], atol=1e-6)

            cfg = SearchConfig(
                prop_k=6, search_m=4, worlds_r1=4, halve_m2=2, worlds_r2=4,
                leaf_mode="q_ply2", early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
                mv_a = search.choose_move(vec_a, obs_a, csr_a, det_seed=7777)
                mv_b = search.choose_move(vec_b, obs_b, csr_b, det_seed=7777)
            assert mv_a == mv_b, f"Hidden-rack invariance violated: {mv_a} != {mv_b}"
        as_pol.close()


def test_as_full_ply2_and_as_ply4_modes():
    """Verify new as_ply2_k1 -> as_full_ply2 and as_ply4 search modes execute cleanly."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_077], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        for mode, s1_mode in [("as_full_ply2", "as_ply2_k1"), ("as_ply4", "")]:
            cfg = SearchConfig(
                prop_k=6, search_m=3, worlds_r1=4, halve_m2=2, worlds_r2=4,
                leaf_mode=mode, stage1_leaf_mode=s1_mode, opp_as_k=3,
                early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
                mv = search.choose_move(vec, obs, csr, det_seed=99)
                assert 0 <= mv < (hi - lo)
                assert search.stage2_runs == 1
        as_pol.close()
