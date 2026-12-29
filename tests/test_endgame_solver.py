"""Unit tests & exact self-consistency verification for `VecGameEnv.solve_endgame`."""

from __future__ import annotations

import time
import numpy as np

from zeroberry.env import GameContext, Policy, VecGameEnv


def test_solve_endgame_skips_nonempty_bag():
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=4, num_threads=2) as vec:
        vec.reset_paired(
            np.array([100_001, 100_002, 100_003, 100_004], dtype=np.uint64),
            np.array([0, 0, 0, 0], dtype=np.int32),
        )
        obs, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        assert np.all(obs.bag_size > 0)
        best_idx, delta, depth = vec.solve_endgame(soft_time_limit=0.05, hard_time_limit=0.15)
        assert np.all(best_idx == -1)
        assert np.all(depth == -1)
        assert np.all(delta == 0)


def test_solve_endgame_exact_self_play_consistency_and_speed():
    """When both sides play exact `solve_endgame` from bag==0, realized final spread == lead + delta."""
    n_solved = 0
    lat_ms: list[float] = []
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        for seed in range(100_010, 100_022):
            vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            # Play fast greedy until bag == 0
            while not bool(obs.game_over[0]) and int(obs.bag_size[0]) > 0:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pick = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            if bool(obs.game_over[0]):
                continue

            # Record first bag==0 exact prediction from solver's perspective
            first_mover = int(obs.player_on_turn[0])
            init_lead = int(obs.my_score[0]) - int(obs.opp_score[0])

            t0 = time.perf_counter()
            best_idx, delta, depth, st0 = vec.solve_endgame(
                plies=20, soft_time_limit=0.5, hard_time_limit=1.0, first_win=False, return_stats=True
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            assert int(best_idx[0]) >= 0 and int(depth[0]) >= 1
            if not bool(st0["is_exact"][0]):
                continue
            expected_final_spread = init_lead + int(delta[0])
            n_solved += 1

            # Now play BOTH sides with exact solve_endgame to terminal
            obs, csr = vec.step_obs_gen_csr(
                np.array([int(best_idx[0])], dtype=np.int32),
                sort_moves=False,
                sort_by_equity=False,
            )
            all_exact = True
            while not bool(obs.game_over[0]):
                b_i, _, d_i, st_i = vec.solve_endgame(
                    plies=20, soft_time_limit=0.5, hard_time_limit=1.0, first_win=False, return_stats=True
                )
                assert int(b_i[0]) >= 0 and int(d_i[0]) >= 1
                if not bool(st_i["is_exact"][0]):
                    all_exact = False
                obs, csr = vec.step_obs_gen_csr(
                    np.array([int(b_i[0])], dtype=np.int32),
                    sort_moves=False,
                    sort_by_equity=False,
                )

            if all_exact:
                s0, s1 = vec.get_scores()
                realized_spread = int(s0[0] - s1[0]) if first_mover == 0 else int(s1[0] - s0[0])
                assert realized_spread == expected_final_spread, (
                    f"Seed {seed}: exact endgame predicted final spread {expected_final_spread}, "
                    f"realized {realized_spread}"
                )

    assert n_solved >= 6
    print(
        f"Exact endgame verified on {n_solved} bag==0 games: "
        f"mean={np.mean(lat_ms):.2f} ms, p50={np.median(lat_ms):.2f} ms, max={np.max(lat_ms):.2f} ms"
    )


def test_solve_endgame_parallel_matches_single():
    """Multi-threaded batch solve produces identical deltas to single-env solves."""
    seeds = np.array([100_050, 100_051, 100_052, 100_053, 100_054, 100_055], dtype=np.uint64)
    B = len(seeds)
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=B, num_threads=4) as vec_p, VecGameEnv(
        ctx, batch_size=1, num_threads=1
    ) as vec_s:
        vec_p.reset_paired(seeds, np.zeros(B, dtype=np.int32))
        obs_p, csr_p = vec_p.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        # Advance each env individually via greedy until bag == 0
        for _ in range(40):
            need = (obs_p.game_over == 0) & (obs_p.bag_size > 0)
            if not np.any(need):
                break
            acts = np.full(B, -1, dtype=np.int32)
            for b in np.flatnonzero(need):
                lo, hi = int(csr_p.move_offsets[b]), int(csr_p.move_offsets[b + 1])
                acts[b] = int(np.argmax(csr_p.score[lo:hi]))
            obs_p, csr_p = vec_p.step_obs_gen_csr(
                acts, env_mask=need.astype(np.uint8), sort_moves=False, sort_by_equity=False
            )

        b_idx_p, delta_p, depth_p = vec_p.solve_endgame(
            plies=16, soft_time_limit=1.0, hard_time_limit=2.0
        )

        # Replay each seed identically in batch=1 and verify identical spread delta
        for b in range(B):
            if bool(obs_p.game_over[b]) or int(obs_p.bag_size[b]) != 0:
                continue
            vec_s.reset_paired(np.array([seeds[b]], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs_s, csr_s = vec_s.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            while not bool(obs_s.game_over[0]) and int(obs_s.bag_size[0]) > 0:
                lo, hi = int(csr_s.move_offsets[0]), int(csr_s.move_offsets[1])
                pick = int(np.argmax(csr_s.score[lo:hi]))
                obs_s, csr_s = vec_s.step_obs_gen_csr(
                    np.array([pick], dtype=np.int32), sort_moves=False, sort_by_equity=False
                )
            b_idx_s, delta_s, depth_s = vec_s.solve_endgame(
                plies=16, soft_time_limit=1.0, hard_time_limit=2.0
            )
            assert int(delta_p[b]) == int(delta_s[0]), (
                f"Parallel delta {delta_p[b]} != single {delta_s[0]} on seed {seeds[b]}"
            )
            assert int(b_idx_p[b]) >= 0 and int(depth_p[b]) >= 1


def test_solve_endgame_movegen_budget_determinism_and_guards():
    """Verify deterministic MovegenBudget stopping, exactness flag, cross-thread parity,
    and rejection of mixed wall-clock + movegen_budget."""
    import pytest

    seeds = np.array([100_070, 100_071, 100_072, 100_073, 100_074, 100_075, 100_076, 100_077], dtype=np.uint64)
    B = len(seeds)
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=B, num_threads=4) as vec_p, VecGameEnv(
        ctx, batch_size=B, num_threads=1
    ) as vec_s:
        for vec in (vec_p, vec_s):
            vec.reset_paired(seeds, np.zeros(B, dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            for _ in range(45):
                need = (obs.game_over == 0) & (obs.bag_size > 0)
                if not np.any(need):
                    break
                acts = np.full(B, -1, dtype=np.int32)
                for b in np.flatnonzero(need):
                    lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                    acts[b] = int(np.argmax(csr.score[lo:hi]))
                obs, csr = vec.step_obs_gen_csr(
                    acts, env_mask=need.astype(np.uint8), sort_moves=False, sort_by_equity=False
                )

        # Reject ambiguous combination of movegen_budget > 0 with wall-clock limits
        with pytest.raises(ValueError, match="Cannot combine positive movegen_budget"):
            vec_p.solve_endgame(movegen_budget=5000, soft_time_limit=0.01)
        with pytest.raises(ValueError, match="Cannot combine positive movegen_budget"):
            vec_p.solve_endgame(movegen_budget=5000, hard_time_limit=0.05)

        obs_p = vec_p._obs_pool.view()
        bag0 = (obs_p.game_over == 0) & (obs_p.bag_size == 0)
        assert int(bag0.sum()) >= 1

        # 4-thread vs 1-thread must be 100% bit-identical under deterministic MovegenBudget
        bi4, sp4, d4, st4 = vec_p.solve_endgame(
            bag0, plies=0, movegen_budget=4000, first_win=False, return_stats=True
        )
        bi1, sp1, d1, st1 = vec_s.solve_endgame(
            bag0, plies=0, movegen_budget=4000, first_win=False, return_stats=True
        )
        assert np.array_equal(bi4, bi1)
        assert np.array_equal(sp4, sp1)
        assert np.array_equal(d4, d1)
        assert np.array_equal(st4["is_exact"], st1["is_exact"])
        assert np.array_equal(st4["movegens_spent"], st1["movegens_spent"])
        assert np.array_equal(st4["nodes_searched"], st1["nodes_searched"])

        # Larger budget (200k) must prove exact on all positions whose spent <= 4000 (prefix property)
        _, _, _, st_big = vec_s.solve_endgame(
            bag0, plies=0, movegen_budget=200_000, first_win=False, return_stats=True
        )
        for b in np.flatnonzero(bag0):
            if bool(st_big["is_exact"][b]) and int(st_big["movegens_spent"][b]) <= 4000:
                assert bool(st1["is_exact"][b]), (
                    f"Prefix violation on env {b}: big exact at {st_big['movegens_spent'][b]} <= 4000, "
                    f"but B=4000 exact={st1['is_exact'][b]}"
                )
            if bool(st1["is_exact"][b]):
                assert int(d1[b]) == int(st1["eff_plies"][b])
