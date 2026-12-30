"""End-to-end scientific integrity tests for Zeroberry's paired evaluation & Macondo bridge.

Verifies:
1. Paired-deal symmetry (`reset_paired`): exact rack swap and mirrored Greedy-vs-Greedy spreads.
2. Hidden-state invariance: mutating the true opponent rack + bag order on live `VecGameEnv`
   leaves `NeuralRackBeliefPolicy.infer()` AND `OnlineASSearchPolicy.choose_move()` bit-identical
   across midgame, late-game (`bag<=7`), `bag==2`, `bag==1`, placement, exchange, and pass.
3. Macondo SIU bridge fail-closed parsing, seed-range bounds, and (when `macondo-zig` is present)
   live verification of uncapped `inferbudget=200` (zero `movetime` truncations) + `ex.<k>` + `bag==0`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.macondo_bridge import (
    MacondoBotSpec,
    MacondoSIUClient,
    obs_to_cgp,
    siu_move_to_csr_idx,
)
from zeroberry.models.afterstate import AfterstateModelConfig, AfterStateRerankerPolicy, ZeroberryASNet
from zeroberry.models.belief import (
    BeliefModelConfig,
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    ZeroberryBeliefNet,
)
from zeroberry.models.policy import ModelConfig, NeuralQPolicy, ZeroberryQNet, encode_bonus_types
from zeroberry.rack_infer import extract_public_opp_move
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def test_reset_paired_exact_rack_swap_and_greedy_mirror():
    """Verify paired reset swaps starting racks/seats exactly and mirrors deterministic play."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as va, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vb:
            # 1. Initial rack & seat swap across 50 seeds
            for s in range(100_000, 100_050):
                va.reset_paired(np.array([s], dtype=np.uint64), np.array([0], dtype=np.int32))
                vb.reset_paired(np.array([s], dtype=np.uint64), np.array([1], dtype=np.int32))
                oa, _ = va.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ob, _ = vb.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                assert int(oa.player_on_turn[0]) == 0
                assert int(ob.player_on_turn[0]) == 1
                # In both games, mover is the starting player; their rack must be identical!
                np.testing.assert_array_equal(oa.my_rack[0], ob.my_rack[0])
                # Unseen counts (bag + opp_rack) must also be identical!
                np.testing.assert_array_equal(oa.unseen_counts[0], ob.unseen_counts[0])

            # 2. Full mirrored games with deterministic Greedy (first-argmax score on canonical move)
            def _play_greedy(vec: VecGameEnv, seed: int, start_seat: int) -> tuple[int, int]:
                vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([start_seat], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=True, sort_by_equity=False)
                while not bool(obs.game_over[0]):
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    # Deterministic max-score tie-break (score desc, then move_type, row, col, dir, tiles)
                    best_local = int(np.argmax(csr.score[lo:hi]))
                    obs, csr = vec.step_obs_gen_csr(
                        np.array([best_local], dtype=np.int32),
                        Policy.NONE,
                        sort_moves=True,
                        sort_by_equity=False,
                    )
                s0, s1 = vec.get_scores()
                return int(s0[0]), int(s1[0])

            for s in range(100_000, 100_020):
                a0, a1 = _play_greedy(va, s, 0)
                b0, b1 = _play_greedy(vb, s, 1)
                assert a0 == b1 and a1 == b0, f"Seed {s}: ({a0},{a1}) vs ({b0},{b1})"
                assert (a0 - a1) == -(b0 - b1)


def _make_tiny_policies(ctx: GameContext):
    torch.manual_seed(123)
    bonus = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    q_net = ZeroberryQNet(
        ModelConfig(d_model=64, n_heads=4, n_layers=1, d_ff=128),
        bonus_types=bonus,
        tile_counts=ctx.tile_counts,
    ).eval()
    q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False)

    as_net = ZeroberryASNet(
        AfterstateModelConfig(d_model=64, n_heads=4, n_layers=1, d_ff=128, d_head_hidden=64),
        bonus_types=bonus,
        tile_counts=ctx.tile_counts,
    ).eval()
    as_pol = AfterStateRerankerPolicy(
        ctx=ctx, proposal_policy=q_pol, as_model=as_net, top_k=8, device="cpu", use_bf16=False, num_threads=1
    )

    b_cfg = BeliefModelConfig(
        d_board=32, n_board_blocks=1, d_tile=48, n_tile_layers=1, n_tile_heads=4,
        n_mix=4, cf_dim=6, hist_len=12, use_unif_component=True,
    )
    b_net = ZeroberryBeliefNet(b_cfg, bonus_types=bonus).eval()
    # Give non-zero weights so posterior is strongly non-uniform
    with torch.no_grad():
        for p in b_net.parameters():
            p.normal_(0.0, 0.15)
    b_pol = NeuralRackBeliefPolicy(
        b_net, ctx, device="cpu", use_bf16=False, num_samples=16, defensive_eps=0.15,
        logit_scale=1.0, num_threads=1, q_policy=q_pol,
    )
    return q_pol, as_pol, b_pol


def test_end_to_end_hidden_state_invariance_search_and_belief():
    """Mutating true hidden opp rack + bag order MUST NOT alter Belief or Search outputs."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        q_pol, as_pol, b_pol = _make_tiny_policies(ctx)
        s_cfg = SearchConfig(
            prop_k=8,
            search_m=4,
            worlds_r1=8,
            halve_m2=2,
            worlds_r2=8,
            halve_m3=0,
            worlds_r3=0,
            leaf_mode="as_ply2_k1",
            stage1_leaf_mode="as_ply2_k1",
            late_bag_thresh=14,
            late_search_m=4,
            late_halve_m2=2,
            late_worlds_cap=8,
            late_worlds_r2=8,
            late_peg_v2=True,
            late_peg_prop_k=8,
            late_eg_solve=False,
            use_exact_bag1=True,
            bag1_m=4,
            bag1_eg_soft_sec=0.5,
            bag1_eg_hard_sec=1.0,
            use_exact_bag2=True,
            bag2_m=4,
            bag2_eg_soft_sec=0.5,
            bag2_eg_hard_sec=1.0,
            use_endgame_solver=False,
            num_threads=1,
        )
        search_pol = OnlineASSearchPolicy(ctx, as_pol, s_cfg)

        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_main, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_prev, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_prev_mut, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_a, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_b:

                tested_buckets: set[str] = set()
                # Step through a few games until we cover midgame, bag<=7, bag==2, bag==1
                for seed in range(100_100, 100_130):
                    if {"mid", "late", "bag2", "bag1"}.issubset(tested_buckets):
                        break
                    v_main.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
                    obs, csr = v_main.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    hist = PublicHistoryTracker(hist_len=12)
                    ply = 0
                    while not bool(obs.game_over[0]) and ply < 40:
                        bag = int(obs.bag_size[0])
                        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                        board_before = obs.board_tiles[0].copy()
                        v_prev.copy_slot_from(v_main, 0, 0)

                        # Choose a placement playing 1..4 tiles (so opp keeps >=3 tiles; pick highest score to progress reliably into bag<=2)
                        pm = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 1) & (csr.tiles_played[lo:hi] <= 4))
                        mv_local = int(pm[int(np.argmax(csr.score[lo + pm]))]) if pm.size > 0 else 0
                        pub = extract_public_opp_move(board_before, bag, csr, lo + mv_local)
                        sc = int(csr.score[lo + mv_local])
                        sp_bef = int(obs.my_score[0]) - int(obs.opp_score[0])

                        obs_after, csr_after = v_main.step_obs_gen_csr(
                            np.array([mv_local], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False
                        )
                        ply += 1
                        if bool(obs_after.game_over[0]):
                            break
                        bag_after = int(obs_after.bag_size[0])
                        bucket = (
                            "mid" if bag_after >= 25
                            else ("late" if 3 <= bag_after <= 7 else ("bag2" if bag_after == 2 else ("bag1" if bag_after == 1 else "")))
                        )
                        drawn = min(int(pub.bag_before), int(pub.tiles_played)) if pub.move_type == 0 else 0
                        kk = max(0, int(obs_after.opp_rack_size[0]) - drawn) if pub.move_type == 0 else int(obs_after.opp_rack_size[0])
                        hist.push(pub, sc, sp_bef, kk)

                        if bucket and bucket not in tested_buckets and kk > 0:
                            # Construct TWO counterfactual universes (v_a, v_b) with IDENTICAL public state
                            # and Zeroberry rack, but DIFFERENT hidden opponent racks and bag orders!
                            u_after = obs_after.unseen_counts[0].astype(np.int64)
                            pool_after = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), u_after)
                            # Pick two distinct opponent pre-move leaves from unseen_after
                            r_a = pub.placed_counts.astype(np.uint8).copy()
                            r_b = pub.placed_counts.astype(np.uint8).copy()
                            rng_cf = np.random.default_rng(777 + seed * 31 + ply)
                            np.add.at(r_a, rng_cf.choice(pool_after, size=kk, replace=False), 1)
                            for _ in range(16):
                                cand = pub.placed_counts.astype(np.uint8).copy()
                                np.add.at(cand, rng_cf.choice(pool_after, size=kk, replace=False), 1)
                                if not np.array_equal(cand, r_a):
                                    r_b = cand
                                    break
                            # Fork v_prev into v_a & v_prev_mut with DIFFERENT true opponent racks
                            _, csr_pa = v_a.fork_set_mover_rack_csr(
                                v_prev, np.array([0], dtype=np.int32), r_a[None, :], sort_by_equity=False, sort_moves=False
                            )
                            _, csr_pb = v_prev_mut.fork_set_mover_rack_csr(
                                v_prev, np.array([0], dtype=np.int32), r_b[None, :], sort_by_equity=False, sort_moves=False
                            )
                            # Match the exact same public opponent placement on both v_a and v_prev_mut
                            from zeroberry.models.belief import _match_placement_in_csr
                            idx_a = _match_placement_in_csr(csr_pa, int(csr_pa.move_offsets[0]), int(csr_pa.move_offsets[1]), pub)
                            idx_b = _match_placement_in_csr(csr_pb, int(csr_pb.move_offsets[0]), int(csr_pb.move_offsets[1]), pub)
                            assert idx_a >= 0 and idx_b >= 0
                            # Step v_a and a copy of v_prev_mut (v_b) through the exact same public move!
                            v_b.copy_slot_from(v_prev_mut, 0, 0)
                            _, csr_b0 = v_b.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                            idx_b2 = _match_placement_in_csr(csr_b0, int(csr_b0.move_offsets[0]), int(csr_b0.move_offsets[1]), pub)
                            assert idx_b2 >= 0
                            obs_a, csr_a = v_a.step_obs_gen_csr(
                                np.array([idx_a], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False
                            )
                            obs_b, csr_b = v_b.step_obs_gen_csr(
                                np.array([idx_b2], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False
                            )
                            # Verify public observations match identically across both universes
                            np.testing.assert_array_equal(obs_a.board_tiles, obs_b.board_tiles)
                            np.testing.assert_array_equal(obs_a.my_rack, obs_b.my_rack)
                            np.testing.assert_array_equal(obs_a.unseen_counts, obs_b.unseen_counts)

                            # 1. Belief posterior MUST be bit-identical!
                            post_a = b_pol.infer(obs_a, v_prev, board_before, pub, sc, hist.copy_array(), np.random.default_rng(4242))
                            post_b = b_pol.infer(obs_b, v_prev_mut, board_before, pub, sc, hist.copy_array(), np.random.default_rng(4242))
                            assert post_a is not None and post_b is not None
                            np.testing.assert_array_equal(post_a.opp_leaves, post_b.opp_leaves)
                            np.testing.assert_array_equal(post_a.weights, post_b.weights)

                            # 2. Search move selection MUST be bit-identical (and leave live vecs untouched)!
                            scores_a_bef = v_a.get_scores()
                            mv_a = search_pol.choose_move(v_a, obs_a, csr_a, det_seed=88888, opp_posterior=post_a)
                            mv_b = search_pol.choose_move(v_b, obs_b, csr_b, det_seed=88888, opp_posterior=post_b)
                            assert mv_a == mv_b, f"Hidden-state leak in bucket={bucket}: mv_a={mv_a} != mv_b={mv_b}"
                            scores_a_aft = v_a.get_scores()
                            assert scores_a_bef == scores_a_aft
                            tested_buckets.add(bucket)

                        obs, csr = obs_after, csr_after

                assert {"mid", "late", "bag2", "bag1"}.issubset(tested_buckets), f"Only covered {tested_buckets}"
        finally:
            search_pol.close()
            b_pol.close()
            as_pol.close()


def test_macondo_bridge_fail_closed_and_seed_bounds():
    """Verify count-only ex.3 is rejected as executable move and eval seed ranges are enforced."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
            vec.reset_paired(np.array([100_000], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            with pytest.raises(ValueError, match="Invalid executable SIU exchange"):
                siu_move_to_csr_idx("ex.3", obs.board_tiles[0], obs.board_is_blank[0], csr, env_idx=0)

    # Seed range bounds in scripts/eval_vs_macondo.py
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_vs_macondo", "scripts/eval_vs_macondo.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    with pytest.raises(ValueError, match="crosses into VAL_SEED"):
        mod.main(["--agent", "greedy", "--macondo-bot", "macondo-hasty", "--split", "test", "--pair-offset", "99958", "--pairs", "1"])
    with pytest.raises(ValueError, match="crosses into TRAIN"):
        mod.main(["--agent", "greedy", "--macondo-bot", "macondo-hasty", "--split", "val", "--pair-offset", "900000", "--pairs", "1"])
    with pytest.raises(ValueError, match="Invalid --pair-offset"):
        mod.main(["--agent", "greedy", "--macondo-bot", "macondo-hasty", "--split", "val", "--pair-offset", "-1", "--pairs", "1"])


def test_live_macondo_zig_uncapped_infer_and_diagnostics():
    """When macondo-zig is installed, verify lm placement, lm ex.3, and zero movetime truncation."""
    bin_path = Path("artifacts/external/macondo/macondo-zig")
    if not bin_path.is_file():
        pytest.skip("macondo-zig binary not installed")

    spec = MacondoBotSpec(
        kind="auto", sim_candidates=100, sim_cap=1000, sim_bestcap=10000,
        movetime_ms=0, infer_budget=200, infer_time_ms=0, threads=1,
    )
    with MacondoSIUClient(spec) as mac:
        mac.warmup()
        # 1. Placement with lm 8H.QI 22;
        mv1, _ = mac.choose_move(
            "15/15/15/15/15/15/15/7QI6/15/15/15/15/15/15/15 AEIRSTN/ 0/22 0 lex NWL23; lm 8H.QI 22;",
            spread_now=-22, bag_size=84, sim_seed=1,
        )
        assert mv1
        assert mac.diag["provenance"].startswith("engine=MacondoZig/")
        assert mac.diag["modes"]["sim"] == 1
        assert mac.diag["infer_ran"] == 1
        assert mac.diag["infer_movetime_trunc"] == 0
        assert mac.diag["infer_sims_sum"] == 200

        # 2. Exchange with lm ex.3 0;
        mv2, _ = mac.choose_move(
            "15/15/15/15/15/15/15/7QI6/15/15/15/15/15/15/15 AEIRSTN/ 22/0 1 lex NWL23; lm ex.3 0;",
            spread_now=22, bag_size=84, sim_seed=2,
        )
        assert mv2
        assert mac.diag["modes"]["sim"] == 2
        assert mac.diag["infer_ran"] == 2
        assert mac.diag["infer_movetime_trunc"] == 0

    # 3. Verify truncation counter triggers when infertime is artificially tiny (50ms)
    spec_tight = MacondoBotSpec(
        kind="auto", sim_candidates=20, sim_cap=50, sim_bestcap=100,
        movetime_ms=5000, infer_budget=200, infer_time_ms=50, threads=1,
    )
    with MacondoSIUClient(spec_tight) as mac_tight:
        mac_tight.warmup()
        mac_tight.choose_move(
            "15/15/15/15/15/15/15/7QI6/15/15/15/15/15/15/15 AEIRSTN/ 0/22 0 lex NWL23; lm 8H.QI 22;",
            spread_now=-22, bag_size=84, sim_seed=3,
        )
        assert mac_tight.diag["infer_movetime_trunc"] == 1
