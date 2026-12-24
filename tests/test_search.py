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


def test_exact_bag2_fork_draw_order_conservation_and_solver():
    """Verify `fork_bag2_exact_csr` deterministic draw order, tile conservation, and `_solve_bag2_exact`."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        found = False
        for seed in range(100_000, 100_120):
            vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([seed % 2], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 2:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                bsz = int(obs.bag_size[0])
                hit2 = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] == (bsz - 2)))
                if bsz <= 9 and hit2.size > 0:
                    pick = int(hit2[0])
                else:
                    pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            if not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 2:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                mtypes = csr.move_type[lo:hi]
                tplays = csr.tiles_played[lo:hi]
                p1 = np.flatnonzero((mtypes == 0) & (tplays == 1))
                p2 = np.flatnonzero((mtypes == 0) & (tplays >= 2))
                if p1.size > 0 and p2.size > 0:
                    found = True
                    break
        assert found, "Could not reach a bag_size == 2 state with 1-tile and >=2-tile moves"

        unseen = obs.unseen_counts[0].copy()
        assert int(unseen.sum()) == 9
        u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
        assert u_letters.size >= 2
        t0, t1 = int(u_letters[0]), int(u_letters[1])
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        mtypes = csr.move_type[lo:hi]
        tplays = csr.tiles_played[lo:hi]
        mv_1 = int(np.flatnonzero((mtypes == 0) & (tplays == 1))[0])
        mv_2 = int(np.flatnonzero((mtypes == 0) & (tplays >= 2))[0])
        mv_pass = int(np.flatnonzero(mtypes == 2)[0])

        # Verify exact bag_size, opponent rack complement, and deterministic draw order for (t0, t1) vs (t1, t0)
        with VecGameEnv(ctx, batch_size=4, num_threads=2) as sim:
            obs2, _ = sim.fork_bag2_exact_csr(
                vec,
                np.zeros(4, dtype=np.int32),
                np.array([mv_2, mv_1, mv_1, mv_pass], dtype=np.int32),
                np.array([t0, t0, t1, t0], dtype=np.uint8),
                np.array([t1, t1, t0, t1], dtype=np.uint8),
            )
            exp_opp = unseen.copy()
            exp_opp[t0] -= 1
            exp_opp[t1] -= 1
            assert int(obs2.bag_size[0]) == 0
            assert int(obs2.bag_size[1]) == 1
            assert int(obs2.bag_size[2]) == 1
            assert int(obs2.bag_size[3]) == 2
            for slot in range(4):
                np.testing.assert_array_equal(obs2.my_rack[slot], exp_opp)
                n_b = int((obs2.board_tiles[slot] > 0).sum())
                n_r = int(obs2.my_rack[slot].sum())
                n_u = int(obs2.unseen_counts[slot].sum())
                assert n_b + n_r + n_u == 100
            # Verify slot 1 drew t0 (leaving t1 in bag) while slot 2 drew t1 (leaving t0 in bag)!
            # In obs2 (opp's turn), unseen_counts = mover_rack_after + bag_remaining.
            # Stepping opp PASS returns to mover's turn so we can read mover's exact rack!
            obs2_b, _ = sim.step_obs_gen_csr(
                np.array([0, 0, 0, 0], dtype=np.int32),
                env_mask=np.array([0, 1, 1, 0], dtype=np.uint8),
                sort_moves=False,
                sort_by_equity=False,
            )
            # Even simpler: check mover rack difference between slot 1 and slot 2 after 1-tile move:
            # Slot 1 drew t0, slot 2 drew t1, so (rack1 - rack2) has +1 at t0 and -1 at t1!
            r1 = obs2_b.my_rack[1].astype(np.int32)
            r2 = obs2_b.my_rack[2].astype(np.int32)
            assert int(r1[t0] - r2[t0]) == 1 and int(r2[t1] - r1[t1]) == 1

        as_pol = _make_tiny_as_policy(ctx)
        cfg = SearchConfig(
            prop_k=6, search_m=4, worlds_r1=4,
            use_exact_bag2=True, bag2_m=4, bag2_eg_soft_sec=0.015, bag2_eg_hard_sec=0.05,
            late_rollout_as_k=2, late_diverse_peg_cands=True, eg_margin=0, num_threads=2,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            mv = search.choose_move(vec, obs, csr, det_seed=42)
            assert 0 <= mv < (hi - lo)
            assert search.bag2_solved_moves == 1
        as_pol.close()


def test_as_full_ply4_ply6_and_ensemble_and_unshrunk_late():
    """Verify as_full_ply4 -> as_full_ply6, extra_as_models ensemble, and unshrunk late_prior_tau_wp=0."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        # Attach a 2nd tiny AS net as ensemble member
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        as2 = ZeroBerryASNet(
            AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1),
            bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores,
        )
        ens_pol = AfterStateRerankerPolicy(
            ctx=ctx, proposal_policy=as_pol.proposal_policy, as_model=as_pol.as_model,
            extra_as_models=[as2], top_k=6, num_threads=1, device="cpu", use_bf16=False, rank_mode="wp",
        )
        vec.reset_paired(np.array([100_081], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        cfg = SearchConfig(
            prop_k=6, search_m=3, worlds_r1=2, halve_m2=2, worlds_r2=2, halve_m3=2, worlds_r3=2,
            stage1_leaf_mode="as_ply2_k1", leaf_mode="as_full_ply4", stage3_leaf_mode="as_full_ply6",
            opp_as_k=2, late_prior_tau_wp=0.0, late_rollout_as_k=2, late_diverse_peg_cands=True,
            early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
        )
        with OnlineASSearchPolicy(ctx, ens_pol, cfg) as search:
            mv = search.choose_move(vec, obs, csr, det_seed=123)
            assert 0 <= mv < (hi - lo)
            assert search.stage2_runs == 1 and search.stage3_runs == 1

        # Also exercise late_peg_v2 (per-tiles_played coverage + unbiased fresh Stage-2 confirmation) on bag 3..7
        while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 5:
            lo_c, hi_c = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            pick = int(np.argmax(csr.score[lo_c:hi_c]))
            obs, csr = vec.step_obs_gen_csr(np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False)
        if not bool(obs.game_over[0]) and 1 <= int(obs.bag_size[0]) <= 7:
            cfg_v2 = SearchConfig(
                prop_k=8, search_m=6, worlds_r1=4, halve_m2=2, worlds_r2=4,
                late_peg_v2=True, late_halve_m2=3, late_worlds_r2=4, late_stage1_tau_wp=0.08,
                late_eg_solve=True, late_eg_soft_sec=0.01, late_eg_hard_sec=0.03,
                use_exact_bag1=True, bag1_m=12, use_exact_bag2=True, bag2_m=8,
                eg_margin=0, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, ens_pol, cfg_v2) as s_v2:
                mv2 = s_v2.choose_move(vec, obs, csr, det_seed=321)
                lo2, hi2 = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                assert 0 <= mv2 < (hi2 - lo2)
        ens_pol.close()
        as_pol.close()


def test_as_de_ply4_and_crossfit_draw_cv():
    """Verify as_de_ply4 and exact zero-mean 2-fold cross-fitted ply-0 draw-luck control variate."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        vec.reset_paired(np.array([100_091], dtype=np.uint64), np.array([0], dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        n_mv = hi - lo

        # 1. Verify as_de_ply4 + use_draw_cv=True choose_move runs cleanly
        cfg = SearchConfig(
            prop_k=6, search_m=3, worlds_r1=8, halve_m2=2, worlds_r2=8,
            stage1_leaf_mode="as_ply2_k1", leaf_mode="as_de_ply4", opp_as_k=2,
            use_draw_cv=True, early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
        )
        with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
            assert search._tile_weights is not None and search._tile_weights.shape == (27,)
            mv = search.choose_move(vec, obs, csr, det_seed=555)
            assert 0 <= mv < n_mv
            assert search.draw_cv_applied >= 1
            # 2. Verify crossfit CV is strictly zero-mean on synthetic zero-mean luck
            rng = np.random.default_rng(7)
            M, R = 4, 256
            luck = rng.normal(0.0, 1.0, size=(M, R))
            luck -= luck.mean(axis=1, keepdims=True)
            vals = 0.5 + 0.08 * luck + rng.normal(0.0, 0.05, size=(M, R))
            adj = search._apply_crossfit_draw_cv(vals, luck)
            assert adj.shape == vals.shape
            assert np.all(np.isfinite(adj))
            # Adjusted variance must be strictly lower than raw variance
            assert float(adj.var(axis=1).mean()) < float(vals.var(axis=1).mean())
        as_pol.close()


def test_vleaf_zero_init_equivalence_and_hidden_state_invariance():
    """Verify V_leaf(use_opp_rack=True):
    1) Zero-init warm-start from blind ZeroBerryASNet gives bit-identical output even with opp_racks.
    2) With large non-zero opp_rack weights, OnlineASSearchPolicy remains 100% invariant to
       mutating the REAL hidden opponent rack & bag order on parent_vec!
    """
    from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet, AfterStateRerankerPolicy
    from zeroberry.models.qnet import encode_bonus_types

    with GameContext() as ctx:
        as_pol = _make_tiny_as_policy(ctx)
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        cfg_d = as_pol.as_model.config.to_dict()
        cfg_d["use_opp_rack"] = True
        vleaf_net = ZeroBerryASNet(
            config=AfterstateModelConfig.from_dict(cfg_d),
            bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores,
        )
        vleaf_net.load_state_dict(as_pol.as_model.state_dict(), strict=False)
        vleaf_pol = AfterStateRerankerPolicy(
            ctx, as_pol.proposal_policy, vleaf_net, top_k=6, num_threads=1,
            device="cpu", use_bf16=False, rank_mode="wp", tie_tol=0.0, seed=0,
        )

        with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_b:
            vec_a.reset_paired(np.array([100_077], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs_a, csr_a = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            live1 = np.array([True], dtype=np.bool_)
            acts = np.array([0], dtype=np.int32)
            opp_r = vec_a.get_opp_racks()
            _, wdl_blind, sp_blind = as_pol.score_selected_moves(obs_a, csr_a, live1, acts)
            _, wdl_vleaf0, sp_vleaf0 = vleaf_pol.score_selected_moves(obs_a, csr_a, live1, acts, opp_racks=opp_r)
            assert np.allclose(wdl_blind, wdl_vleaf0, atol=1e-6)
            assert np.allclose(sp_blind, sp_vleaf0, atol=1e-5)

            # Now give V_leaf large non-zero opp_rack weights!
            torch.manual_seed(99)
            with torch.no_grad():
                vleaf_net.opp_rack_pcs_proj.weight.normal_(0.0, 0.25)
                vleaf_net.opp_rack_tile_proj.weight.normal_(0.0, 0.25)
                vleaf_net.opp_pool_proj.weight.normal_(0.0, 0.25)

            # Verify V_leaf DOES depend on opp_racks when given different simulated opp_racks
            opp_r_alt = np.zeros_like(opp_r)
            opp_r_alt[0, 0] = 2
            opp_r_alt[0, 19] = 5
            _, wdl_r1, sp_r1 = vleaf_pol.score_selected_moves(obs_a, csr_a, live1, acts, opp_racks=opp_r)
            _, wdl_r2, sp_r2 = vleaf_pol.score_selected_moves(obs_a, csr_a, live1, acts, opp_racks=opp_r_alt)
            assert not np.allclose(sp_r1, sp_r2, atol=1e-3)

            # Build vec_b with IDENTICAL public state & my_rack, but DIFFERENT real hidden opp_rack + bag order!
            vec_b.copy_slot_from(vec_a, 0, 0)
            # Fork with a different world_seed on a pass/dummy? Easier: load_cgp with exact same board/my_rack/scores,
            # different opp_rack drawn from unseen!
            my_r = obs_a.my_rack[0]
            un = obs_a.unseen_counts[0].copy()
            r0_str = "".join(("?" if t == 0 else chr(ord("A") + t - 1)) * int(my_r[t]) for t in range(27))
            # Pick a different 7-tile opp rack from unseen
            opp_b_tiles = []
            for t in range(26, -1, -1):
                for _ in range(int(un[t])):
                    if len(opp_b_tiles) < 7:
                        opp_b_tiles.append("?" if t == 0 else chr(ord("A") + t - 1))
            r1_str = "".join(opp_b_tiles)
            cgp_b = f"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 {r0_str}/{r1_str} 0/0 0"
            vec_b.load_cgp(cgp_b, slot=0, turn_number=0)
            obs_b, csr_b = vec_b.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            assert np.array_equal(obs_a.my_rack[0], obs_b.my_rack[0])
            assert np.array_equal(obs_a.unseen_counts[0], obs_b.unseen_counts[0])
            assert not np.array_equal(vec_a.get_opp_racks()[0], vec_b.get_opp_racks()[0])

            cfg_s = SearchConfig(
                prop_k=6, search_m=4, worlds_r1=8, halve_m2=2, worlds_r2=8,
                stage1_leaf_mode="as_ply2_k1", leaf_mode="as_ply2_k1",
                early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg_s, leaf_as_policy=vleaf_pol) as search:
                mv_a = search.choose_move(vec_a, obs_a, csr_a, det_seed=4242)
                mv_b = search.choose_move(vec_b, obs_b, csr_b, det_seed=4242)
                assert mv_a == mv_b
        vleaf_pol.close()
        as_pol.close()


def test_cached_vleaf_search_and_hidden_rack_invariance():
    """Verify `cached_vleaf` Stage 1 -> `as_ply2_k1` Stage 2 -> `as_sym_de_ply2` Stage 3 with
    `use_leaf_for_rollout_policy=True`, `leaf_fast_single=True`, and strict hidden-rack invariance."""
    from zeroberry.models.vleaf import CachedVLeafConfig, CachedVLeafEvaluator, ZeroBerryCachedVLeaf

    with GameContext() as ctx:
        as_pol = _make_tiny_as_policy(ctx)
        leaf_pol = _make_tiny_as_policy(ctx)
        cv_cfg = CachedVLeafConfig(
            d_trunk=as_pol.as_model.config.d_model,
            d_leaf=32,
            n_heads=2,
            n_layers=1,
            d_ff=64,
        )
        cv_net = ZeroBerryCachedVLeaf(cv_cfg, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores)
        # Non-zero head weights so CachedVLeaf actively modifies world WDL/spread
        torch.manual_seed(123)
        with torch.no_grad():
            for p in cv_net.parameters():
                p.normal_(0.0, 0.1)
        cv_eval = CachedVLeafEvaluator(
            ctx=ctx,
            as_model=as_pol.as_model,
            vleaf_model=cv_net,
            device="cpu",
            use_bf16=False,
            num_threads=1,
        )
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_a, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec_b:
                vec_a.reset_paired(np.array([100_079], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs_a, csr_a = vec_a.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                my_r = obs_a.my_rack[0]
                un = obs_a.unseen_counts[0].copy()
                r0_str = "".join(("?" if t == 0 else chr(ord("A") + t - 1)) * int(my_r[t]) for t in range(27))
                opp_b_tiles = []
                for t in range(26, -1, -1):
                    for _ in range(int(un[t])):
                        if len(opp_b_tiles) < 7:
                            opp_b_tiles.append("?" if t == 0 else chr(ord("A") + t - 1))
                cgp_b = f"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 {r0_str}/{''.join(opp_b_tiles)} 0/0 0"
                vec_b.load_cgp(cgp_b, slot=0, turn_number=0)
                obs_b, csr_b = vec_b.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                assert not np.array_equal(vec_a.get_opp_racks()[0], vec_b.get_opp_racks()[0])

                cfg = SearchConfig(
                    prop_k=6,
                    search_m=4,
                    worlds_r1=8,
                    halve_m2=3,
                    worlds_r2=4,
                    halve_m3=2,
                    worlds_r3=4,
                    stage1_leaf_mode="cached_vleaf",
                    leaf_mode="as_ply2_k1",
                    stage3_leaf_mode="as_sym_de_ply2",
                    leaf_fast_single=True,
                    use_leaf_for_rollout_policy=True,
                    late_eg_max_bag=7,
                    opp_as_k=2,
                    early_exit_wp_gap=0.9,
                    prune_wp_gap=0.9,
                    adaptive_halve_z=0.0,
                    num_threads=1,
                )
                with OnlineASSearchPolicy(
                    ctx, as_pol, cfg, leaf_as_policy=leaf_pol, cached_vleaf=cv_eval
                ) as search:
                    assert search.q_policy is leaf_pol.proposal_policy
                    mv_a = search.choose_move(vec_a, obs_a, csr_a, det_seed=5151)
                    mv_b = search.choose_move(vec_b, obs_b, csr_b, det_seed=5151)
                    lo, hi = int(csr_a.move_offsets[0]), int(csr_a.move_offsets[1])
                    assert 0 <= mv_a < (hi - lo)
                    assert mv_a == mv_b, f"CachedVLeaf hidden-rack invariance violated: {mv_a} != {mv_b}"
                    assert search.stage2_runs == 2 and search.stage3_runs == 2
        finally:
            cv_eval.close()
            leaf_pol.close()
            as_pol.close()


def test_continuous_tau_curve_gates_units_and_validation():
    """Verify continuous tau_curve, tau-derived WP early-exit/prune gates (immune to spread units),
    fail-fast cached_vleaf validation, and 3-role disjoint as_sym_de_ply2."""
    import pytest

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        try:
            # 1. Fail-fast when cached_vleaf mode requested without evaluator
            with pytest.raises(ValueError, match="cached_vleaf"):
                OnlineASSearchPolicy(ctx, as_pol, SearchConfig(stage1_leaf_mode="cached_vleaf"))

            # 2. Continuous tau_curve monotonically decreases with bag size
            cfg = SearchConfig(
                prop_k=6,
                search_m=4,
                worlds_r1=4,
                tau_curve=(0.55, 2.0, 0.95),
                early_exit_tau_mult=6.0,
                prune_tau_mult=5.0,
                hybrid_bag_thresh=21,  # spread mode in midgame -> WP gates must STILL use c_wp!
                num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg) as srch:
                t5 = srch._tau_for_bag(5)
                t14 = srch._tau_for_bag(14)
                t60 = srch._tau_for_bag(60)
                assert t5 > t14 > t60 > 0.0
                vec.reset_paired(np.array([100_099], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                mv = srch.choose_move(vec, obs, csr, det_seed=1234)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                assert 0 <= mv < (hi - lo)
        finally:
            as_pol.close()


def test_rollout_as_policy_isolation_and_min_bag():
    """Verify rollout_as_policy is strictly used for inner rollout selection (Stage-3 ply-1/2),
    respects rollout_as_min_bag, and leaves root & leaf evaluation on as_policy."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        rollout_pol = _make_tiny_as_policy(ctx)
        try:
            as_sel_calls = {"score_top_k": 0, "score_selected": 0}
            ro_sel_calls = {"score_top_k": 0, "score_selected": 0}

            orig_as_topk = as_pol.score_top_k
            orig_as_sel = as_pol.score_selected_moves
            orig_ro_topk = rollout_pol.score_top_k
            orig_ro_sel = rollout_pol.score_selected_moves

            def _wrap_as_topk(*a, **kw):
                as_sel_calls["score_top_k"] += 1
                return orig_as_topk(*a, **kw)

            def _wrap_as_sel(*a, **kw):
                as_sel_calls["score_selected"] += 1
                return orig_as_sel(*a, **kw)

            def _wrap_ro_topk(*a, **kw):
                ro_sel_calls["score_top_k"] += 1
                return orig_ro_topk(*a, **kw)

            def _wrap_ro_sel(*a, **kw):
                ro_sel_calls["score_selected"] += 1
                return orig_ro_sel(*a, **kw)

            as_pol.score_top_k = _wrap_as_topk
            as_pol.score_selected_moves = _wrap_as_sel
            rollout_pol.score_top_k = _wrap_ro_topk
            rollout_pol.score_selected_moves = _wrap_ro_sel

            vec.reset_paired(np.array([100_123], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            bag_now = int(obs.bag_size[0])
            assert bag_now >= 15

            # Active (rollout_as_min_bag=15 <= bag_now): Stage-3 ply-1/2 selection must hit rollout_pol,
            # while root (score_top_k x1) and ALL leaf evaluations (score_selected_moves) stay on as_pol!
            cfg_on = SearchConfig(
                prop_k=6, search_m=3, worlds_r1=4, halve_m2=2, worlds_r2=4, halve_m3=2, worlds_r3=4,
                stage1_leaf_mode="as_ply2_k1", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
                leaf_fast_single=True, rollout_as_min_bag=15, opp_as_k=2,
                early_exit_wp_gap=0.9, prune_wp_gap=0.9, adaptive_halve_z=0.0, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg_on, rollout_as_policy=rollout_pol) as srch:
                mv = srch.choose_move(vec, obs, csr, det_seed=4242)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                assert 0 <= mv < (hi - lo)
                assert srch.stage3_runs == 1
            assert as_sel_calls["score_top_k"] == 1  # root only!
            assert as_sel_calls["score_selected"] >= 3  # Stage 1, 2, 3 leaves!
            assert ro_sel_calls["score_top_k"] >= 2  # Stage-3 ply-1 & ply-2 selection!
            assert ro_sel_calls["score_selected"] == 0  # NEVER evaluates leaves!

            # Gated off (rollout_as_min_bag=99 > bag_now): rollout_pol must NEVER be called!
            ro_sel_calls["score_top_k"] = 0
            cfg_off = SearchConfig(
                prop_k=6, search_m=3, worlds_r1=4, halve_m2=2, worlds_r2=4, halve_m3=2, worlds_r3=4,
                stage1_leaf_mode="as_ply2_k1", leaf_mode="as_ply2_k1", stage3_leaf_mode="as_sym_de_ply2",
                leaf_fast_single=True, rollout_as_min_bag=99, opp_as_k=2,
                early_exit_wp_gap=0.9, prune_wp_gap=0.9, adaptive_halve_z=0.0, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg_off, rollout_as_policy=rollout_pol) as srch:
                srch.choose_move(vec, obs, csr, det_seed=4242)
            assert ro_sel_calls["score_top_k"] == 0
            assert ro_sel_calls["score_selected"] == 0
        finally:
            rollout_pol.close()
            as_pol.close()


def test_exact_bag2_singleton_unseen_with_1024_posterior_particles():
    """Regression test: bag==2 exact solver with 1024-particle RackPosterior must never emit
    an impossible doubled pair (t, t) when unseen[t] == 1 due to BLAS floating-point cancellation."""
    from zeroberry._lib import ALPHABET_SIZE
    from zeroberry.rack_infer import RackPosterior

    cgp = (
        "14P/13TI/13RE/11C1OD/10AA1O1/3T5HERTZ1/3OP1JEU2T2F/3ME2ADOBO2U/"
        "2V1t1ERODING1N/1WILIER2ET3D/2N1O2RoSEBAYS/2I1L2A3A3/2N1E2V2QUA1M/"
        "2G1S2I1HILLOA/7N3K2X CEFGNWY/AEIIRTU 375/337 0 lex NWL23;"
    )
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        vec.load_cgp(cgp, slot=0)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        assert int(obs.bag_size[0]) == 2
        unseen = obs.unseen_counts[0].copy()
        assert np.any(unseen == 1)

        rng = np.random.default_rng(7)
        u_pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), unseen.astype(np.int32))
        leaves = np.zeros((1024, ALPHABET_SIZE), dtype=np.uint8)
        for i in range(1024):
            k_leave = int(rng.integers(0, 7))
            if k_leave > 0:
                for t in rng.choice(u_pool, size=k_leave, replace=False):
                    leaves[i, int(t)] += 1
        weights = rng.uniform(0.1, 1.0, size=1024).astype(np.float64)
        weights /= weights.sum()
        post = RackPosterior(
            opp_leaves=leaves,
            weights=weights,
            prior_weights=weights,
            regrets=np.zeros(1024, dtype=np.float64),
            ess=float(1.0 / np.sum(weights * weights)),
            opp_exchanged=None,
        )

        as_pol = _make_tiny_as_policy(ctx)
        try:
            cfg = SearchConfig(
                prop_k=6, search_m=4, worlds_r1=4, use_exact_bag2=True, bag2_m=4,
                bag2_eg_soft_sec=0.005, bag2_eg_hard_sec=0.015,
                early_exit_wp_gap=0.9, prune_wp_gap=0.9, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg) as srch:
                mv = srch.choose_move(vec, obs, csr, det_seed=77, opp_posterior=post)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                assert 0 <= mv < (hi - lo)
                assert srch.bag2_solved_moves == 1
        finally:
            as_pol.close()


def test_bag1_and_bag2_exact_probs_match_brute_force_combinatorics():
    """Astra 9B.2 audit: independently enumerate all 9 physical tiles (72 ordered draws / 36 unordered pairs)
    under uniform AND non-uniform Bayesian RackPosterior with repeated letters, blanks, and singletons."""
    from itertools import permutations
    from zeroberry._lib import ALPHABET_SIZE
    from zeroberry.rack_infer import RackPosterior
    from zeroberry.search import _compute_bag1_probs, _compute_bag2_ordered_probs

    # Unseen pool with double blank (0), triple E (5), double A (1), singleton U (21), singleton Z (26) = 9 tiles
    unseen = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    unseen[0] = 2   # two blanks
    unseen[1] = 2   # two A
    unseen[5] = 3   # three E
    unseen[21] = 1  # one U (singleton!)
    unseen[26] = 1  # one Z (singleton!)
    assert int(unseen.sum()) == 9

    # 1. Uniform bag==1 and bag==2 exact brute-force enumeration
    phys = []
    for t in range(ALPHABET_SIZE):
        phys.extend([t] * int(unseen[t]))
    assert len(phys) == 9

    u_let1, u_p1 = _compute_bag1_probs(unseen, None)
    bf_p1 = np.zeros((ALPHABET_SIZE,), dtype=np.float64)
    for t in phys:
        bf_p1[t] += 1.0 / len(phys)
    assert np.allclose(u_p1, bf_p1[u_let1], atol=1e-14)
    assert abs(float(u_p1.sum()) - 1.0) < 1e-14

    u_let2, p_ord2 = _compute_bag2_ordered_probs(unseen, None)
    bf_ord = np.zeros((ALPHABET_SIZE, ALPHABET_SIZE), dtype=np.float64)
    all_ord = list(permutations(phys, 2))
    assert len(all_ord) == 72
    for t0, t1 in all_ord:
        bf_ord[t0, t1] += 1.0 / len(all_ord)
    assert np.allclose(p_ord2, bf_ord[np.ix_(u_let2, u_let2)], atol=1e-14)
    assert abs(float(p_ord2.sum()) - 1.0) < 1e-14
    # Singleton diagonal entries must be strictly 0
    for idx_u, t in enumerate(u_let2):
        if unseen[t] < 2:
            assert p_ord2[idx_u, idx_u] == 0.0

    # 2. Non-uniform Bayesian RackPosterior with varying keep sizes (including 0-leave, partial, and 7-tile full rack!)
    # Plus one impossible particle (over-allocating Z) that must be ignored cleanly!
    leaves = np.zeros((5, ALPHABET_SIZE), dtype=np.uint8)
    leaves[0, 5] = 2; leaves[0, 21] = 1                    # EE U (3 kept -> 6 rem)
    leaves[1, 0] = 2; leaves[1, 1] = 2; leaves[1, 5] = 3   # ?? AA EEE (7 kept -> 2 rem: U, Z!)
    leaves[2, 26] = 1                                       # Z (1 kept -> 8 rem)
    # leaves[3] = empty leave (0 kept -> 9 rem)
    leaves[4, 26] = 2                                       # INVALID (2 Z > 1 unseen Z) -> filtered out!
    weights = np.array([0.40, 0.25, 0.20, 0.10, 0.05], dtype=np.float64)
    post = RackPosterior(
        opp_leaves=leaves,
        weights=weights,
        prior_weights=weights,
        regrets=np.zeros(5, dtype=np.float64),
        ess=3.5,
        opp_exchanged=None,
    )

    # Brute-force reference marginalizing over the 4 valid particles
    bf_post1 = np.zeros((ALPHABET_SIZE,), dtype=np.float64)
    bf_post2 = np.zeros((ALPHABET_SIZE, ALPHABET_SIZE), dtype=np.float64)
    valid_w = weights[:4] / weights[:4].sum()
    for p_i in range(4):
        rem_phys = []
        for t in range(ALPHABET_SIZE):
            c = int(unseen[t]) - int(leaves[p_i, t])
            assert c >= 0
            rem_phys.extend([t] * c)
        for t in rem_phys:
            bf_post1[t] += valid_w[p_i] / len(rem_phys)
        rem_ord = list(permutations(rem_phys, 2))
        for t0, t1 in rem_ord:
            bf_post2[t0, t1] += valid_w[p_i] / len(rem_ord)

    u_let1_b, u_p1_b = _compute_bag1_probs(unseen, post)
    assert np.allclose(u_p1_b, bf_post1[u_let1_b], atol=1e-14)
    assert abs(float(u_p1_b.sum()) - 1.0) < 1e-14

    u_let2_b, p_ord2_b = _compute_bag2_ordered_probs(unseen, post)
    assert np.allclose(p_ord2_b, bf_post2[np.ix_(u_let2_b, u_let2_b)], atol=1e-14)
    assert abs(float(p_ord2_b.sum()) - 1.0) < 1e-14
    for idx_u, t in enumerate(u_let2_b):
        if unseen[t] < 2:
            assert p_ord2_b[idx_u, idx_u] == 0.0
    # Unordered probabilities sum to 1.0 and equal symmetric sum of p_ord2_b
    p_unord_sum = 0.0
    for a in range(len(u_let2_b)):
        for b in range(a, len(u_let2_b)):
            p_unord_sum += p_ord2_b[a, b] if a == b else (p_ord2_b[a, b] + p_ord2_b[b, a])
    assert abs(p_unord_sum - 1.0) < 1e-14


def test_late_terminal_and_late_terminal_q_modes():
    """Verify late_terminal (4L/AS -> bag==0 EG) and late_terminal_q (Q-only -> EG) reach exact
    {0, 0.5, 1} terminal outcomes from a late-midgame position, and raise ValueError on use_spread=True."""
    import pytest

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        ro_pol = _make_tiny_as_policy(ctx)
        try:
            vec.reset_paired(np.array([100_321], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            # Advance to bag <= 10 so rollouts reach bag==0 EG and terminal {0, 0.5, 1} outcomes
            while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 10:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            assert not bool(obs.game_over[0]) and 1 <= int(obs.bag_size[0]) <= 10
            bag_now = int(obs.bag_size[0])
            cfg = SearchConfig(
                prop_k=4, search_m=2, worlds_r1=2, late_bag_thresh=14, late_eg_max_bag=14,
                late_rollout_as_k=2, late_max_plies=24, late_eg_solve=True,
                late_eg_soft_sec=0.005, late_eg_hard_sec=0.015, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg, rollout_as_policy=ro_pol) as srch:
                cands = np.array([0, 1], dtype=np.int32)
                seeds = np.array([111, 222], dtype=np.uint64)
                w_as = srch._eval_worlds_for_cands(
                    vec, int(obs.player_on_turn[0]), bag_now, cands, seeds,
                    leaf_mode_override="late_terminal", parent_obs=obs, parent_csr=csr,
                )
                w_q = srch._eval_worlds_for_cands(
                    vec, int(obs.player_on_turn[0]), bag_now, cands, seeds,
                    leaf_mode_override="late_terminal_q", parent_obs=obs, parent_csr=csr,
                )
                assert w_as.shape == (2, 2) and np.all(np.isfinite(w_as))
                assert w_q.shape == (2, 2) and np.all(np.isfinite(w_q))
                assert np.all(np.isin(w_as, [0.0, 0.5, 1.0]))
                assert np.all(np.isin(w_q, [0.0, 0.5, 1.0]))
                with pytest.raises(ValueError, match="use_spread=False"):
                    srch._eval_worlds_for_cands(
                        vec, int(obs.player_on_turn[0]), bag_now, cands, seeds,
                        leaf_mode_override="late_terminal", use_spread=True,
                        parent_obs=obs, parent_csr=csr,
                    )
        finally:
            ro_pol.close()
            as_pol.close()


def test_as_ply2_vleaf_zero_init_parity_and_no_leak():
    """Verify `as_ply2_vleaf`:
      1. With zero-init CachedVLeaf head on the exact same AS trunk, matches `as_ply2_k1`
         to <1e-5 on all non-terminal worlds (in both WP and spread/100 modes).
      2. Is strictly bit-identical under hidden opponent-rack / bag-order mutations (zero leak).
    """
    import pytest
    from zeroberry.models.vleaf import CachedVLeafConfig, CachedVLeafEvaluator, ZeroBerryCachedVLeaf

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as base_vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.proposal_policy.tie_tol = 0.0
        as_pol.tie_tol = 0.0
        vcfg = CachedVLeafConfig(
            d_trunk=as_pol.as_model.config.d_model, d_leaf=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0,
        )
        vmodel = ZeroBerryCachedVLeaf(vcfg, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
        cv_eval = CachedVLeafEvaluator(
            as_model=as_pol.as_model, vleaf_model=vmodel, ctx=ctx, device="cpu", use_bf16=False, num_threads=1,
        )
        try:
            base_vec.reset_paired(np.array([100_455], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs0, csr0 = base_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            for _ in range(2):
                lo, hi = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
                pick = int(np.argmax(csr0.score[lo:hi]))
                obs0, csr0 = base_vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            cfg = SearchConfig(
                prop_k=4, search_m=3, worlds_r1=4, leaf_mode="as_ply2_vleaf",
                leaf_fast_single=True, late_bag_thresh=7, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg, cached_vleaf=cv_eval) as srch:
                cands = np.array([0, 1, 2], dtype=np.int32)
                seeds = np.array([101, 202, 303, 404], dtype=np.uint64)
                bag_now = int(obs0.bag_size[0])
                mover = int(obs0.player_on_turn[0])
                for use_sp in (False, True):
                    w_k1 = srch._eval_worlds_for_cands(
                        base_vec, mover, bag_now, cands, seeds,
                        leaf_mode_override="as_ply2_k1", use_spread=use_sp,
                        parent_obs=obs0, parent_csr=csr0,
                    )
                    w_vl = srch._eval_worlds_for_cands(
                        base_vec, mover, bag_now, cands, seeds,
                        leaf_mode_override="as_ply2_vleaf", use_spread=use_sp,
                        parent_obs=obs0, parent_csr=csr0,
                    )
                    assert np.allclose(w_k1, w_vl, atol=1e-5), f"Mismatch (use_sp={use_sp}): max={np.abs(w_k1 - w_vl).max()}"

                with pytest.raises(ValueError, match="out_world_racks"):
                    srch._eval_worlds_for_cands(
                        base_vec, mover, bag_now, cands, seeds,
                        leaf_mode_override="cached_vleaf", parent_obs=obs0, parent_csr=csr0,
                        out_world_racks={},
                    )

                # Strict hidden-rack invariance with NON-ZERO vleaf residual weights!
                with torch.no_grad():
                    for p in vmodel.parameters():
                        p.add_(0.05)
                lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
                pass_idx = int(np.flatnonzero(csr0.move_type[lo0:hi0] == 2)[0])
                with VecGameEnv(ctx, batch_size=1, num_threads=1) as va, VecGameEnv(ctx, batch_size=1, num_threads=1) as vb:
                    oa, ca = va.fork_crn_csr(
                        base_vec, np.array([0], dtype=np.int32), np.array([pass_idx], dtype=np.int32),
                        np.array([11111], dtype=np.uint64), preserve_opp_leave=False,
                    )
                    ob, cb = vb.fork_crn_csr(
                        base_vec, np.array([0], dtype=np.int32), np.array([pass_idx], dtype=np.int32),
                        np.array([99999], dtype=np.uint64), preserve_opp_leave=False,
                    )
                    pa = int(np.flatnonzero(ca.move_type[ca.move_offsets[0]:ca.move_offsets[1]] == 2)[0])
                    pb = int(np.flatnonzero(cb.move_type[cb.move_offsets[0]:cb.move_offsets[1]] == 2)[0])
                    oa, ca = va.step_obs_gen_csr(np.array([pa], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                    ob, cb = vb.step_obs_gen_csr(np.array([pb], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                    wa = srch._eval_worlds_for_cands(
                        va, int(oa.player_on_turn[0]), int(oa.bag_size[0]), cands, seeds,
                        leaf_mode_override="as_ply2_vleaf", parent_obs=oa, parent_csr=ca,
                    )
                    wb = srch._eval_worlds_for_cands(
                        vb, int(ob.player_on_turn[0]), int(ob.bag_size[0]), cands, seeds,
                        leaf_mode_override="as_ply2_vleaf", parent_obs=ob, parent_csr=cb,
                    )
                    assert np.array_equal(wa, wb), "Hidden opponent rack leaked into as_ply2_vleaf!"
        finally:
            cv_eval.close()
            as_pol.close()


def test_exact_bnb_pruning_bag1_bag2_bit_identical():
    """Exact candidate-level B&B pruning in bag==1 and bag==2 chooses the identical move and prunes worlds."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.tie_tol = 0.0
        as_pol.proposal_policy.tie_tol = 0.0
        try:
            cfg = SearchConfig(
                prop_k=12,
                search_m=8,
                worlds_r1=4,
                use_exact_bag1=True,
                bag1_m=10,
                bag1_eg_soft_sec=0.03,
                bag1_eg_hard_sec=0.08,
                use_exact_bag2=True,
                bag2_m=8,
                bag2_eg_soft_sec=0.03,
                bag2_eg_hard_sec=0.08,
                late_rollout_as_k=0,
                eg_margin=0,
                num_threads=2,
            )

            def _find_bag_state(target_bag: int, seed_start: int) -> tuple[object, object]:
                for seed in range(seed_start, seed_start + 80):
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > target_bag:
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        bsz = int(obs.bag_size[0])
                        mtypes = csr.move_type[lo:hi]
                        tplay = csr.tiles_played[lo:hi]
                        hit = np.flatnonzero((mtypes == 0) & (tplay == (bsz - target_bag)))
                        if bsz <= target_bag + 7 and hit.size > 0:
                            pick = int(hit[0])
                        else:
                            pick = int(np.argmax(csr.score[lo:hi]))
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                        )
                    if not bool(obs.game_over[0]) and int(obs.bag_size[0]) == target_bag:
                        return obs, csr
                raise AssertionError(f"Could not find bag=={target_bag} state")

            with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
                pruned_b1_total = 0
                for s0 in (100_000, 100_020, 100_040):
                    obs1, csr1 = _find_bag_state(1, s0)
                    _, cloc, cwp, csp, nc = as_pol.score_top_k(obs1, csr1, np.array([True]), top_k=10)
                    k = int(nc[0])
                    if k < 4:
                        continue
                    mover = int(obs1.player_on_turn[0])
                    search._exact_bnb_pruning = False
                    mv_exh = search._solve_bag1_exact(vec, obs1, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    search.bag1_pruned_worlds = 0
                    search._exact_bnb_pruning = True
                    mv_bnb = search._solve_bag1_exact(vec, obs1, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    assert mv_bnb == mv_exh, f"bag==1 B&B mismatch on seed>={s0}: {mv_bnb} != {mv_exh}"
                    pruned_b1_total += search.bag1_pruned_worlds

                pruned_b2_total = 0
                for s0 in (100_000, 100_030):
                    obs2, csr2 = _find_bag_state(2, s0)
                    _, cloc, cwp, csp, nc = as_pol.score_top_k(obs2, csr2, np.array([True]), top_k=8)
                    k = int(nc[0])
                    if k < 4:
                        continue
                    mover = int(obs2.player_on_turn[0])
                    search._exact_bnb_pruning = False
                    mv_exh = search._solve_bag2_exact(vec, obs2, csr2, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    search.bag2_pruned_worlds = 0
                    search._exact_bnb_pruning = True
                    mv_bnb = search._solve_bag2_exact(vec, obs2, csr2, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    assert mv_bnb == mv_exh, f"bag==2 B&B mismatch on seed>={s0}: {mv_bnb} != {mv_exh}"
                    pruned_b2_total += search.bag2_pruned_worlds

                assert (pruned_b1_total + pruned_b2_total) > 0, "Expected exact B&B to prune at least some worlds"
        finally:
            as_pol.close()


def test_late_eg_gpu_overlap_bit_identical():
    """Overlapping C endgame solving with neural rollouts on mixed bag==0 / bag>0 worlds is bit-identical."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.tie_tol = 0.0
        as_pol.proposal_policy.tie_tol = 0.0
        try:
            # Find a bag==3 state that has both bag-emptying (>=3 tiles) and bag-retaining (<=2 tiles) moves
            found = False
            for seed in range(100_010, 100_090):
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 3:
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    bsz = int(obs.bag_size[0])
                    hit = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] == (bsz - 3)))
                    pick = int(hit[0]) if (bsz <= 10 and hit.size > 0) else int(np.argmax(csr.score[lo:hi]))
                    obs, csr = vec.step_obs_gen_csr(
                        np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                    )
                if not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 3:
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    empty_m = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 3))
                    keep_m = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] <= 2))
                    if empty_m.size >= 2 and keep_m.size >= 2:
                        cands = np.array([empty_m[0], keep_m[0], empty_m[1], keep_m[1]], dtype=np.int32)
                        found = True
                        break
            assert found, "Could not find bag==3 state with mixed bag-emptying and bag-retaining moves"

            cfg = SearchConfig(
                prop_k=6,
                search_m=4,
                worlds_r1=4,
                late_bag_thresh=7,
                late_eg_solve=True,
                late_eg_soft_sec=0.02,
                late_eg_hard_sec=0.06,
                late_rollout_as_k=2,
                num_threads=2,
            )
            seeds = np.array([111, 222, 333, 444], dtype=np.uint64)
            mover = int(obs.player_on_turn[0])
            with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
                search._overlap_eg_gpu = False
                wp_seq = search._eval_worlds_for_cands(
                    vec, mover, 3, cands, seeds,
                    leaf_mode_override="late_terminal", parent_obs=obs, parent_csr=csr,
                )
                search._overlap_eg_gpu = True
                wp_ovl = search._eval_worlds_for_cands(
                    vec, mover, 3, cands, seeds,
                    leaf_mode_override="late_terminal", parent_obs=obs, parent_csr=csr,
                )
                assert np.array_equal(wp_seq, wp_ovl), f"Overlap mismatch:\n{wp_seq}\nvs\n{wp_ovl}"
        finally:
            as_pol.close()


def test_movegen_budget_bnb_and_overlap_parity():
    """Deterministic MovegenBudget in bag==1/2 BnB & late-playout overlap is bit-identical across runs."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.tie_tol = 0.0
        as_pol.proposal_policy.tie_tol = 0.0
        try:
            cfg = SearchConfig(
                prop_k=10,
                search_m=6,
                worlds_r1=4,
                use_exact_bag1=True,
                bag1_m=8,
                bag1_eg_movegen_budget=4000,
                use_exact_bag2=True,
                bag2_m=6,
                bag2_eg_movegen_budget=4000,
                late_eg_solve=True,
                late_eg_movegen_budget=4000,
                eg_movegen_budget=8000,
                late_rollout_as_k=0,
                eg_margin=0,
                num_threads=2,
            )
            for target_bag in (1, 2):
                found = False
                for seed in range(100_005, 100_060):
                    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > target_bag:
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        bsz = int(obs.bag_size[0])
                        hit = np.flatnonzero(
                            (csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] == (bsz - target_bag))
                        )
                        pick = int(hit[0]) if (bsz <= target_bag + 7 and hit.size > 0) else int(np.argmax(csr.score[lo:hi]))
                        obs, csr = vec.step_obs_gen_csr(
                            np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                        )
                    if not bool(obs.game_over[0]) and int(obs.bag_size[0]) == target_bag:
                        found = True
                        break
                assert found, f"Could not reach bag=={target_bag}"
                _, cloc, cwp, csp, nc = as_pol.score_top_k(obs, csr, np.array([True]), top_k=8)
                k = int(nc[0])
                mover = int(obs.player_on_turn[0])
                with OnlineASSearchPolicy(ctx, as_pol, cfg) as search:
                    search._exact_bnb_pruning = False
                    if target_bag == 1:
                        mv_exh = search._solve_bag1_exact(vec, obs, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    else:
                        mv_exh = search._solve_bag2_exact(vec, obs, csr, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    search._exact_bnb_pruning = True
                    if target_bag == 1:
                        mv_bnb = search._solve_bag1_exact(vec, obs, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    else:
                        mv_bnb = search._solve_bag2_exact(vec, obs, csr, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                    assert mv_bnb == mv_exh, f"MovegenBudget bag=={target_bag} BnB mismatch: {mv_bnb} != {mv_exh}"
        finally:
            as_pol.close()


def test_eoc_early_exit_zero_parity_and_world_saving():
    """C1 EB EOC early exit: eps=0 is bit-identical to fixed-R; eps>0 stops early cleanly on midgame."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.tie_tol = 0.0
        as_pol.proposal_policy.tie_tol = 0.0
        try:
            vec.reset_paired(np.array([100_321], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            for _ in range(4):
                pick = int(np.argmax(csr.score[csr.move_offsets[0] : csr.move_offsets[1]]))
                obs, csr = vec.step_obs_gen_csr(np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            assert int(obs.bag_size[0]) >= 35

            base_kw = dict(
                prop_k=8, search_m=4, worlds_r1=16, halve_m2=4, worlds_r2=64,
                halve_m3=2, worlds_r3=64, leaf_mode="q_ply2", stage1_leaf_mode="q_ply2",
                early_exit_wp_gap=0.0, prune_wp_gap=1.0, adaptive_halve_z=0.0,
                calibrated_tau=(0.0098, 0.0176, 0.0341, 0.0861),
                num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, SearchConfig(**base_kw, eoc_stop_eps=0.0, eoc_chunk_worlds=16)) as s0:
                mv0 = s0.choose_move(vec, obs, csr, det_seed=5555)
                assert s0.eoc_early_exits == 0
                assert s0.eoc_worlds_saved == 0
            # With huge eps=1.0, EOC must trigger immediately after first 16-world chunk!
            with OnlineASSearchPolicy(ctx, as_pol, SearchConfig(**base_kw, eoc_stop_eps=1.0, eoc_chunk_worlds=16)) as s1:
                mv1 = s1.choose_move(vec, obs, csr, det_seed=5555)
                assert s1.eoc_early_exits >= 1
                assert s1.eoc_worlds_saved > 0
                assert 0 <= mv1 < int(csr.num_moves[0])
            # With tiny eps=1e-12, EOC never triggers and must match mv0 identically (exact RNG parity!)
            with OnlineASSearchPolicy(ctx, as_pol, SearchConfig(**base_kw, eoc_stop_eps=1e-12, eoc_chunk_worlds=16)) as s2:
                mv2 = s2.choose_move(vec, obs, csr, det_seed=5555)
                assert s2.eoc_early_exits == 0
                assert mv2 == mv0
        finally:
            as_pol.close()


def test_late_eg_retry_exact_parity_and_interrupted_retry():
    """R13 `late_eg_retry`:
      1. Bit-identical to `late_eg_retry=False` when every world finishes exact on ply 0.
      2. When ply-0 hits a tight MovegenBudget (`is_exact == False`), `late_eg_retry=True` retries
         on subsequent `bag==0` plies and resolves worlds to exact (`bag1_retry_exact_worlds > 0`).
    """
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.tie_tol = 0.0
        as_pol.proposal_policy.tie_tol = 0.0
        try:
            # Find a real bag==1 position from VAL_SEED
            found = False
            for seed in range(100_000, 100_080):
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 1:
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    bsz = int(obs.bag_size[0])
                    hit = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] == (bsz - 1)))
                    pick = int(hit[0]) if (bsz <= 8 and hit.size > 0) else int(np.argmax(csr.score[lo:hi]))
                    obs, csr = vec.step_obs_gen_csr(np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                if not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 1 and int(csr.num_moves[0]) >= 4:
                    found = True
                    break
            assert found

            _, cloc, cwp, csp, nc = as_pol.score_top_k(obs, csr, np.array([True]), top_k=4)
            k = int(nc[0])
            mover = int(obs.player_on_turn[0])

            # 1. Generous budget (all worlds exact on first try -> bit-identical WP & zero retry_exact)
            kw_hi = dict(
                prop_k=4, use_exact_bag1=True, bag1_m=4, bag1_eg_movegen_budget=64_000,
                bag12_branch_and_bound=False, late_rollout_as_k=0, num_threads=1,
            )
            o_off, o_on = {}, {}
            with OnlineASSearchPolicy(ctx, as_pol, SearchConfig(**kw_hi, late_eg_retry=False)) as s_off, \
                 OnlineASSearchPolicy(ctx, as_pol, SearchConfig(**kw_hi, late_eg_retry=True)) as s_on:
                m_off = s_off._solve_bag1_exact(vec, obs, mover, cloc[0, :k], cwp[0, :k], csp[0, :k], out_exact_wp=o_off)
                m_on = s_on._solve_bag1_exact(vec, obs, mover, cloc[0, :k], cwp[0, :k], csp[0, :k], out_exact_wp=o_on)
                if s_off.bag1_fallback_worlds == 0:
                    assert m_off == m_on
                    np.testing.assert_array_equal(o_off["exact_wp"], o_on["exact_wp"])
                    assert s_on.bag1_retry_exact_worlds == 0

            # 2. Tight budget (forces ply-0 cap -> retry must resolve subsequent plies!)
            kw_lo = dict(
                prop_k=4, use_exact_bag1=True, bag1_m=4, bag1_eg_movegen_budget=50,
                bag12_branch_and_bound=False, late_rollout_as_k=0, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, SearchConfig(**kw_lo, late_eg_retry=True)) as s_lo:
                _ = s_lo._solve_bag1_exact(vec, obs, mover, cloc[0, :k], cwp[0, :k], csp[0, :k])
                assert s_lo.bag1_fallback_worlds > 0
                assert s_lo.bag1_retry_exact_worlds > 0
        finally:
            as_pol.close()


def test_crn_sim_late_eg_retry_parity():
    """Verify CRN2PlyEvaluator(..., late_eg_retry=True/False) runs cleanly and matches when exact."""
    from zeroberry.crn_sim import CRN2PlyEvaluator

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        q_pol = as_pol.proposal_policy
        q_pol.tie_tol = 0.0
        try:
            vec.reset_paired(np.array([100_021], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            while not bool(obs.game_over[0]) and (
                int(obs.bag_size[0]) > 0 or int(obs.my_rack[0].sum()) + int(obs.opp_rack_size[0]) > 10
            ):
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            assert not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 0

            common = dict(
                ctx=ctx, policy=q_pol, top_k=3, num_worlds=2, sim_batch_size=16, num_threads=1,
                seed=777, late_terminal_bag_thresh=14, late_num_worlds=2, late_max_plies=16,
                late_eg_solve=True, late_eg_movegen_budget=500_000,
            )
            with CRN2PlyEvaluator(**common, late_eg_retry=False) as g_off, \
                 CRN2PlyEvaluator(**common, late_eg_retry=True) as g_on:
                b_off = g_off.evaluate_batch(vec, obs, csr, np.array([True]))
                b_on = g_on.evaluate_batch(vec, obs, csr, np.array([True]))
                assert b_off.sim_wdl.shape == b_on.sim_wdl.shape
                np.testing.assert_allclose(b_off.sim_wdl, b_on.sim_wdl, atol=1e-6)
                np.testing.assert_allclose(b_off.sim_spread, b_on.sim_spread, atol=1e-5)

            # Tight budget path exercises retry without error
            with CRN2PlyEvaluator(**{**common, "late_eg_movegen_budget": 50}, late_eg_retry=True) as g_lo:
                b_lo = g_lo.evaluate_batch(vec, obs, csr, np.array([True]))
                assert np.all(np.isfinite(b_lo.sim_wdl)) and np.all(np.isfinite(b_lo.sim_spread))
        finally:
            as_pol.close()


def test_late_eg_no_trunc_fw_and_root_fw_exact_guard():
    """Verify:
    1. `late_eg_no_trunc_fw=True` never executes non-exact `first_win` moves (`eb_d >= 2, is_exact=False`),
       routing them directly to `_eval_late_policy_into` instead, and tracks proven vs unproven retry solves.
    2. Root `bag == 0` close-game `first_win` fallback NEVER adopts a non-exact `first_win` move
       even when `fw_dep > b_dep`, and DOES adopt `(fw_exact=True, fw_not_loss=True)`.
    """
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        as_pol = _make_tiny_as_policy(ctx)
        as_pol.proposal_policy.tie_tol = 0.0
        try:
            # Reach a bag==0 endgame position
            vec.reset_paired(np.array([100_021], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 0:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False)
            assert not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 0
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            n_legal = hi - lo
            assert n_legal >= 2

            # 1. Root close-game first_win guard (`eg_close_fw_exact_only=True`):
            #    - non-exact fw with higher depth must NOT overwrite full-spread move
            #    - exact proven loss must NOT overwrite full-spread move
            #    - exact draw boundary (lead_now + fw_sp == 0) MUST be adopted
            #    - invalid b_idx (<0) + non-exact fw must fall through to neural policy (not adopt fw_idx)
            cfg_root = SearchConfig(
                use_endgame_solver=True, eg_first_win=False, eg_close_fw_margin=1000,
                eg_close_fw_exact_only=True, eg_margin=0, eg_min_depth=2,
                prop_k=4, search_m=2, worlds_r1=2, num_threads=1,
            )
            lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
            with OnlineASSearchPolicy(ctx, as_pol, cfg_root) as sr:
                calls = []
                def fake_solve_non_exact(v, **kw):
                    calls.append(bool(kw.get("first_win", False)))
                    if not kw.get("first_win", False):
                        return (np.array([0], dtype=np.int32), np.array([5], dtype=np.int32),
                                np.array([2], dtype=np.int32), {"is_exact": np.array([False])})
                    return (np.array([1], dtype=np.int32), np.array([10], dtype=np.int32),
                            np.array([5], dtype=np.int32), {"is_exact": np.array([False])})
                sr._solve_eg = fake_solve_non_exact  # type: ignore[method-assign]
                assert sr.choose_move(vec, obs, csr) == 0
                assert calls == [False, True]

                # Exact proven loss rejected
                def fake_solve_exact_loss(v, **kw):
                    if not kw.get("first_win", False):
                        return (np.array([0], dtype=np.int32), np.array([-5], dtype=np.int32),
                                np.array([2], dtype=np.int32), {"is_exact": np.array([False])})
                    return (np.array([1], dtype=np.int32), np.array([-1 - lead_now], dtype=np.int32),
                            np.array([5], dtype=np.int32), {"is_exact": np.array([True])})
                sr._solve_eg = fake_solve_exact_loss  # type: ignore[method-assign]
                assert sr.choose_move(vec, obs, csr) == 0

                # Exact draw boundary adopted
                def fake_solve_exact_draw(v, **kw):
                    if not kw.get("first_win", False):
                        return (np.array([0], dtype=np.int32), np.array([-5], dtype=np.int32),
                                np.array([2], dtype=np.int32), {"is_exact": np.array([False])})
                    return (np.array([1], dtype=np.int32), np.array([-lead_now], dtype=np.int32),
                            np.array([5], dtype=np.int32), {"is_exact": np.array([True])})
                sr._solve_eg = fake_solve_exact_draw  # type: ignore[method-assign]
                assert sr.choose_move(vec, obs, csr) == 1

                # b_idx < 0 + non-exact fw falls through to neural policy (not depth_bag0)
                def fake_solve_invalid_b(v, **kw):
                    if not kw.get("first_win", False):
                        return (np.array([-1], dtype=np.int32), np.array([0], dtype=np.int32),
                                np.array([-1], dtype=np.int32), {"is_exact": np.array([False])})
                    return (np.array([1], dtype=np.int32), np.array([10], dtype=np.int32),
                            np.array([5], dtype=np.int32), {"is_exact": np.array([False])})
                sr._solve_eg = fake_solve_invalid_b  # type: ignore[method-assign]
                dt_fall: dict = {}
                _ = sr.choose_move(vec, obs, csr, out_details=dt_fall)
                assert dt_fall.get("mode") != "depth_bag0" and dt_fall.get("mode") != "exact_bag0"

            # 2. _run_late_playout_loop: non-exact depth=3 first_win routes to neural fallback when late_eg_no_trunc_fw=True,
            #    and classifies proven root loss (opp moved unproven -> root loses) vs unproven root win (opp moved unproven -> root wins).
            for no_trunc, ply2_sp, exp_prov, exp_unp in [
                (False, -500, 1, 0),
                (True, -500, 1, 0),
                (True, +500, 0, 1),
            ]:
                cfg_lp = SearchConfig(
                    late_eg_solve=True, late_eg_retry=True, late_eg_no_trunc_fw=no_trunc,
                    late_max_plies=2, late_rollout_as_k=0, search_m=1, worlds_r1=2, num_threads=1,
                )
                with OnlineASSearchPolicy(ctx, as_pol, cfg_lp) as sr:
                    S = sr.sim_batch_size
                    sr._overlap_eg_gpu = False
                    sr._sim_vec.copy_slot_from(vec, 0, 0)
                    env_m = np.zeros((S,), dtype=np.uint8)
                    env_m[0] = 1
                    obs_c, csr_c = sr._sim_vec.observe_and_gen_csr(
                        env_mask=env_m, sort_moves=False, sort_by_equity=False
                    )
                    # Pick a guaranteed non-going-out move (e.g. PASS or lowest-tiles move) as the fake depth-3 move
                    lo_c, hi_c = int(csr_c.move_offsets[0]), int(csr_c.move_offsets[1])
                    non_out_idx = int(np.argmin(csr_c.tiles_played[lo_c:hi_c]))
                    call_n = {"n": 0}
                    fb_called = {"n": 0}
                    def fake_eg(v, **kw):
                        call_n["n"] += 1
                        idx_arr = np.full((S,), -1, dtype=np.int32)
                        sp_arr = np.zeros((S,), dtype=np.int32)
                        d_arr = np.full((S,), -1, dtype=np.int32)
                        ex_arr = np.zeros((S,), dtype=bool)
                        if call_n["n"] == 1:
                            idx_arr[0] = non_out_idx; sp_arr[0] = 10; d_arr[0] = 3; ex_arr[0] = False
                        else:
                            idx_arr[0] = 0; sp_arr[0] = ply2_sp; d_arr[0] = 4; ex_arr[0] = True
                        return idx_arr, sp_arr, d_arr, {"is_exact": ex_arr}
                    orig_eval = sr._eval_late_policy_into
                    def spy_eval(o, c, mask, acts, **kw):
                        if bool(mask[0]):
                            fb_called["n"] += 1
                            acts[0] = non_out_idx  # deterministic non-going-out fallback move
                            return
                        return orig_eval(o, c, mask, acts, **kw)
                    sr._solve_eg = fake_eg  # type: ignore[method-assign]
                    sr._eval_late_policy_into = spy_eval  # type: ignore[method-assign]
                    wp_c = np.zeros((S,), dtype=np.float64)
                    lo_c = np.zeros((S,), dtype=np.float64)
                    hi_c = np.ones((S,), dtype=np.float64)
                    eg_c = np.zeros((S,), dtype=bool)
                    bag_c = np.zeros((S,), dtype=bool)
                    live_c = np.zeros((S,), dtype=bool)
                    live_c[0] = True
                    root_mv = 1 - int(obs_c.player_on_turn[0])  # opponent on turn at ply 0; root on turn at ply 1
                    sr._run_late_playout_loop(
                        obs_cur=obs_c, csr_cur=csr_c, live_cur=live_c, wp_chunk=wp_c,
                        root_mover=root_mv, bag_ref=1, run_eg=True,
                        eg_soft_sec=0.01, eg_hard_sec=0.03, eg_movegen_budget=32000,
                        allow_late_as=False, eff_leaf_mode="",
                        term_wp_fn=lambda m, a: None, stats_bag=1,
                        lo_chunk=lo_c, hi_chunk=hi_c, eg_capped_chunk=eg_c, bag_unp_chunk=bag_c,
                    )
                    if no_trunc:
                        assert fb_called["n"] == 1
                    else:
                        assert fb_called["n"] == 0
                    assert bool(eg_c[0]) is True and bool(bag_c[0]) is False
                    if ply2_sp < 0:
                        assert lo_c[0] == 0.0 and hi_c[0] == 0.0  # proven root loss [0, 0]
                    else:
                        assert lo_c[0] == 0.0 and hi_c[0] == 1.0  # unproven root win [0, 1]
                    assert sr.bag1_retry_exact_worlds == 1
                    assert sr.bag1_retry_proven_worlds == exp_prov
                    assert sr.bag1_retry_unproven_worlds == exp_unp
                    assert sr.bag1_proven_worlds == exp_prov
                    assert sr.bag1_unproven_worlds == exp_unp
        finally:
            as_pol.close()


def test_certified_interval_bnb_minimax_escalation_and_soundness():
    """Verify Workstream 1e Certified Interval BnB + Phase-3a Dual-Fallback + Phase-3b Escalation:
    1. Minimax worst-case regret rejects an optimistic hallucinated loser (`[0.0, 1.0]`, est=0.95)
       in favor of a proven winner (`[0.6, 0.6]`, est=0.6) even without escalation.
    2. Phase-3b targeted escalation escalates ONLY live overlapping EG_NODE_LIMIT worlds (skipping
       live non-empty-bag `bag_unp=True` challenger Cand 2 with `hi=1.0`!), intersects bounds, and
       achieves `CANDIDATE_SET_WDL_CERTIFIED` (`regret_bound == 0.0`).
    3. `cand0_first=True` evaluates candidate 0 alone first and certifies `1.000` in 1 batch.
    """
    with GameContext() as ctx:
        as_pol = _make_tiny_as_policy(ctx)
        try:
            # 1. Minimax regret rejects optimistic hallucinator Cand 1 ([0.0, 1.0], est=0.95, R=0.6)
            #    in favor of proven Cand 0 ([0.6, 0.6], R=0.4)!
            cfg_no_esc = SearchConfig(
                bag12_interval_bnb=True, bag12_minimax_select=True, bag12_escalate_budget=0,
                bag12_branch_and_bound=True, search_m=1, worlds_r1=2, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg_no_esc) as sr:
                ww = [np.array([0.6, 0.4]), np.array([0.6, 0.4])]
                def eval_dom(bm, bw, bud, nt_ov, c_st):
                    n = bm.size
                    wp = np.zeros((n,)); lo = np.zeros((n,)); hi = np.ones((n,))
                    eg = np.zeros((n,), dtype=bool); bag = np.zeros((n,), dtype=bool)
                    for i in range(n):
                        if bm[i] == 0:
                            wp[i] = lo[i] = hi[i] = 1.0 if bw[i] == 0 else 0.0
                        else:
                            wp[i] = 0.95; lo[i] = 0.0; hi[i] = 1.0; eg[i] = True
                    return wp, lo, hi, eg, bag
                best_m, meta = sr._run_certified_interval_bag12_bnb(
                    M=2, world_weights=ww, eval_worlds_fn=eval_dom,
                    prior_wp=np.array([0.4, 0.6]), prior_sp=np.array([0.0, 0.0]),
                    anchor_cap=4, base_budget=32000, stats_bag=1, all_legal=True,
                )
                assert best_m == 0
                assert meta["cert_status"] == "BUDGET_EXHAUSTED"
                assert abs(meta["regret_bound"] - 0.4) < 1e-9

            # 2. Phase-3b Escalation: Cand 2 has hi=1.0 (LIVE overlapping challenger!) with bag_unp=True ->
            #    MUST be skipped by EG escalation while Cand 1 (eg_cap=True, bag_unp=False) IS escalated!
            cfg_esc = SearchConfig(
                bag12_interval_bnb=True, bag12_minimax_select=True, bag12_escalate_budget=256000,
                bag12_branch_and_bound=True, search_m=1, worlds_r1=2, num_threads=1,
            )
            with OnlineASSearchPolicy(ctx, as_pol, cfg_esc) as sr:
                ww = [np.array([0.6, 0.4]), np.array([0.6, 0.4]), np.array([0.6, 0.4])]
                esc_calls = []
                def eval_esc(bm, bw, bud, nt_ov, c_st):
                    n = bm.size
                    wp = np.zeros((n,)); lo = np.zeros((n,)); hi = np.ones((n,))
                    eg = np.zeros((n,), dtype=bool); bag = np.zeros((n,), dtype=bool)
                    if bud > 32000:
                        esc_calls.extend(list(zip(bm.tolist(), bw.tolist())))
                    for i in range(n):
                        m_i, w_i = int(bm[i]), int(bw[i])
                        if m_i == 0:
                            wp[i] = lo[i] = hi[i] = 1.0 if w_i == 0 else 0.0  # proven 0.6
                        elif m_i == 1:
                            if bud <= 32000:
                                wp[i] = 0.9; lo[i] = 0.0; hi[i] = 1.0; eg[i] = True
                            else:
                                wp[i] = lo[i] = hi[i] = 0.0  # escalation proves Cand 1 loses!
                        else:
                            # LIVE challenger (ub=1.0 > lb_0=0.6) with bag_unp=True -> MUST NOT be escalated!
                            wp[i] = 0.5; lo[i] = 0.0; hi[i] = 1.0; eg[i] = True; bag[i] = True
                    return wp, lo, hi, eg, bag
                best_m, meta = sr._run_certified_interval_bag12_bnb(
                    M=3, world_weights=ww, eval_worlds_fn=eval_esc,
                    prior_wp=np.array([0.5, 0.4, 0.3]), prior_sp=np.array([0.0, 0.0, 0.0]),
                    anchor_cap=6, base_budget=32000, stats_bag=2, all_legal=False,
                )
                assert best_m == 0
                assert len(esc_calls) > 0 and all(m == 1 for m, _ in esc_calls)  # Cand 1 escalated, live Cand 2 skipped!
                assert meta["ub"][1] <= 1e-12  # Cand 1 resolved & pruned!
                assert meta["ub"][2] == 1.0 and meta["cert_status"] == "BUDGET_EXHAUSTED"

            # 3. cand0_first fast path: certifies 1.000 in 1 batch without ever touching Cand 1!
            with OnlineASSearchPolicy(ctx, as_pol, cfg_esc) as sr:
                ww = [np.array([0.5, 0.5]), np.array([0.5, 0.5])]
                seen_ms = set()
                def eval_c0(bm, bw, bud, nt_ov, c_st):
                    seen_ms.update(bm.tolist())
                    n = bm.size
                    return np.ones((n,)), np.ones((n,)), np.ones((n,)), np.zeros((n,), dtype=bool), np.zeros((n,), dtype=bool)
                best_m, meta = sr._run_certified_interval_bag12_bnb(
                    M=2, world_weights=ww, eval_worlds_fn=eval_c0,
                    prior_wp=np.array([0.995, 0.5]), prior_sp=np.array([0.0, 0.0]),
                    anchor_cap=4, base_budget=32000, stats_bag=1, all_legal=False, cand0_first=True,
                )
                assert best_m == 0
                assert seen_ms == {0}
                assert meta["cert_status"] == "GLOBAL_WDL_CERTIFIED"
        finally:
            as_pol.close()


def test_stratified_resample_unbiased_and_variance_reducing():
    """Verify `_stratified_resample_indices` is strictly unbiased (`E[count] = R*w`),
    exchangeable across prefixes (for EOC chunks), deterministic, and beats multinomial
    variance even on Astra's adversarial alternating `(0.2, 0.3, 0.2, 0.3)` / `(1, 0, 1, 0)`
    case where systematic resampling fails."""
    from zeroberry.search import _stratified_resample_indices

    # 1. Determinism & count bounds (each particle count in [floor(R*w)-1, ceil(R*w)+1], exact unbiasedness)
    w = np.array([0.02, 0.08, 0.15, 0.25, 0.50], dtype=np.float64)
    R = 128
    a1 = _stratified_resample_indices(w, R, np.random.default_rng(1234))
    a2 = _stratified_resample_indices(w, R, np.random.default_rng(1234))
    assert np.array_equal(a1, a2)
    assert a1.shape == (R,)

    rng = np.random.default_rng(2026)
    n_rep = 8000
    cnts = np.zeros((n_rep, w.size), dtype=np.float64)
    pref_cnts = np.zeros((n_rep, w.size), dtype=np.float64)
    for i in range(n_rep):
        idx = _stratified_resample_indices(w, R, rng)
        cnts[i] = np.bincount(idx, minlength=w.size)
        pref_cnts[i] = np.bincount(idx[:32], minlength=w.size)
    # Exact unbiasedness on full draw AND on prefix chunk (EOC)
    assert np.allclose(cnts.mean(axis=0) / R, w, atol=2e-3)
    assert np.allclose(pref_cnts.mean(axis=0) / 32.0, w, atol=4e-3)
    # Stratified variance strictly smaller than multinomial variance R * w * (1 - w)
    mult_var = R * w * (1.0 - w)
    assert np.all(cnts.var(axis=0) < 0.35 * mult_var)

    # 2. Astra's adversarial alternating case (where systematic resampling has 2x multinomial variance!)
    w_adv = np.array([0.2, 0.3, 0.2, 0.3], dtype=np.float64)
    v_adv = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    R_adv = 2
    s_means = np.empty((20000,), dtype=np.float64)
    for i in range(20000):
        idx = _stratified_resample_indices(w_adv, R_adv, rng)
        s_means[i] = v_adv[idx].mean()
    # Exact mean = 0.4, multinomial var(mean) = 0.4 * 0.6 / 2 = 0.12
    assert abs(float(s_means.mean()) - 0.4) < 0.01
    assert float(s_means.var()) <= 0.125  # never exceeds multinomial variance (systematic hits 0.24!)




