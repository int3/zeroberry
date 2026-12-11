"""Unit tests for C-batched multi-threaded VecGameEnv."""

from __future__ import annotations

import numpy as np

from zeroberry import Policy, GameContext, CrosswordGame, VecGameEnv


def test_vec_env_exact_parity_with_single_game(ctx: GameContext):
    """Multi-threaded VecGameEnv must match independent CrosswordGame instances bit-for-bit."""
    batch_size = 16
    seeds = np.arange(1000, 1000 + batch_size, dtype=np.uint64)
    starts = (np.arange(batch_size, dtype=np.int32) % 2).astype(np.int32)

    single_games = [CrosswordGame(ctx, include_diagnostics=False) for _ in range(batch_size)]
    try:
        for b, g in enumerate(single_games):
            g.reset_paired(int(seeds[b]), int(starts[b]))

        # Intentionally small max_moves=32 to also exercise batched MRL_ERR_CAPACITY auto-resize
        with VecGameEnv(
            ctx,
            batch_size=batch_size,
            num_threads=8,
            max_moves=32,
            initial_move_capacity=128,
        ) as vec:
            vec.reset_paired(seeds, starts)
            obs_b, moves_b, num_moves = vec.observe_and_gen(sort_by_equity=False, sort_moves=True)

            step_count = 0
            while np.any(obs_b.game_over == 0):
                actions = np.full((batch_size,), -1, dtype=np.int32)
                for b, g in enumerate(single_games):
                    s_obs = g.get_obs()
                    assert np.array_equal(obs_b.board_tiles[b], s_obs.board_tiles)
                    assert np.array_equal(obs_b.board_is_blank[b], s_obs.board_is_blank)
                    assert np.array_equal(obs_b.cross_sets[b], s_obs.cross_sets)
                    assert np.array_equal(obs_b.cross_scores[b], s_obs.cross_scores)
                    assert np.array_equal(obs_b.my_rack[b], s_obs.my_rack)
                    assert np.array_equal(obs_b.unseen_counts[b], s_obs.unseen_counts)
                    assert np.array_equal(obs_b.scalars[b], s_obs.scalars)

                    if s_obs.game_over == 0:
                        s_moves = g.gen_moves(sort_by_equity=False, sort_moves=True)
                        n = len(s_moves.move_type)
                        assert int(num_moves[b]) == n
                        assert np.array_equal(moves_b.score[b, :n], s_moves.score)
                        assert np.array_equal(moves_b.move_type[b, :n], s_moves.move_type)
                        assert np.array_equal(moves_b.leave_counts[b, :n], s_moves.leave_counts)

                        # Deterministic non-trivial pick
                        pick = (step_count + b) % n
                        actions[b] = pick
                        g.play_move_idx(pick)
                    else:
                        assert int(num_moves[b]) == 0

                obs_b, moves_b, num_moves = vec.step_obs_gen(
                    actions, sort_by_equity=False, sort_moves=True
                )
                step_count += 1

            vec_s0, vec_s1 = vec.get_scores()
            for b, g in enumerate(single_games):
                s0, s1 = g.get_scores()
                assert int(vec_s0[b]) == s0
                assert int(vec_s1[b]) == s1
    finally:
        for g in single_games:
            g.close()


def test_vec_env_auto_reply_policy_and_mask(ctx: GameContext):
    """VecGameEnv with auto_reply_policy=HASTY and partial env_mask matches single games."""
    batch_size = 8
    seeds = np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.uint64)
    starts = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)

    with VecGameEnv(ctx, batch_size=batch_size, num_threads=4) as vec:
        vec.reset_paired(seeds, starts)
        # Let HastyBot play opening move on odd slots where seat 1 starts
        opp_first = (starts == 1).astype(np.uint8)
        vec.play_policy(Policy.HASTY, env_mask=opp_first)
        obs, _moves, _num_moves = vec.observe_and_gen(sort_by_equity=False, sort_moves=True)

        # All active games should now be on seat 0's turn
        assert np.all(obs.player_on_turn == 0)

        while np.any(obs.game_over == 0):
            live = obs.game_over == 0
            # Play Greedy (sorted index 0) as seat 0, with HastyBot auto-replying as seat 1
            actions = np.where(live, 0, -1).astype(np.int32)
            obs, _moves, _num_moves = vec.step_obs_gen(
                actions,
                auto_reply_policy=Policy.HASTY,
                env_mask=live.astype(np.uint8),
                sort_by_equity=False,
                sort_moves=True,
            )

        vec_s0, vec_s1 = vec.get_scores()

    # Cross-check against single CrosswordGame loop
    with CrosswordGame(ctx) as g:
        for b in range(batch_size):
            g.reset_paired(int(seeds[b]), int(starts[b]))
            while g.get_obs().game_over == 0:
                if g.get_obs().player_on_turn == 0:
                    g.play_greedy()
                else:
                    g.play_hasty()
            s0, s1 = g.get_scores()
            assert int(vec_s0[b]) == s0
            assert int(vec_s1[b]) == s1


def test_vec_env_masked_regrowth_preserves_unmasked_moves_and_atomic_validation(
    ctx: GameContext,
):
    """Regrowing move buffers during a masked step must keep masked-out envs intact,
    and an invalid move index must not partially advance other envs."""
    import pytest

    from zeroberry import MagpieRLError, Status

    seeds = np.array([11, 22, 33, 44], dtype=np.uint64)
    starts = np.array([0, 0, 0, 0], dtype=np.int32)

    with VecGameEnv(ctx, batch_size=4, num_threads=2, max_moves=200) as vec:
        vec.reset_paired(seeds, starts)
        obs, moves, num_moves = vec.observe_and_gen(sort_moves=True)
        # Snapshot env 0's moves before masking it out
        n0 = int(num_moves[0])
        env0_scores_before = moves.score[0, :n0].copy()
        env0_turn_before = int(obs.turn_number[0])

        # Invalid move index in env 2 must abort atomically before advancing env 1
        bad_actions = np.array([-1, 0, 999999, 0], dtype=np.int32)
        with pytest.raises(MagpieRLError) as exc:
            vec.step_obs_gen(bad_actions, env_mask=np.array([0, 1, 1, 1], dtype=np.uint8))
        assert exc.value.status == Status.ERR_INVALID_MOVE_IDX
        # Verify env 1 did NOT advance
        obs_check, _, _ = vec.observe_and_gen(sort_moves=True)
        assert int(obs_check.turn_number[1]) == 0

        # Force buffer regrowth on a masked step (env 0 masked out)
        # Advance envs 1..3 several turns until one exceeds initial max_moves=200
        for _ in range(6):
            obs, moves, num_moves = vec.step_obs_gen(
                np.array([-1, 0, 0, 0], dtype=np.int32),
                env_mask=np.array([0, 1, 1, 1], dtype=np.uint8),
                sort_moves=True,
            )
            assert int(num_moves[0]) == n0
            assert np.array_equal(moves.score[0, :n0], env0_scores_before)
            assert int(obs.turn_number[0]) == env0_turn_before


def test_vec_env_csr_exact_parity_with_padded_mode(ctx: GameContext):
    """Flat CSR ragged move extraction must match padded mode bit-for-bit across full games,
    including dynamic capacity regrowth and masked steps."""
    batch_size = 16
    seeds = np.arange(5000, 5000 + batch_size, dtype=np.uint64)
    starts = (np.arange(batch_size, dtype=np.int32) % 2).astype(np.int32)

    with (
        VecGameEnv(ctx, batch_size=batch_size, num_threads=8, max_moves=64) as vec_pad,
        VecGameEnv(
            ctx, batch_size=batch_size, num_threads=8, initial_csr_capacity=128
        ) as vec_csr,
    ):
        vec_pad.reset_paired(seeds, starts)
        vec_csr.reset_paired(seeds, starts)

        obs_p, moves_p, num_p = vec_pad.observe_and_gen(sort_by_equity=False, sort_moves=False)
        obs_c, csr = vec_csr.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

        step = 0
        while np.any(obs_p.game_over == 0):
            assert np.array_equal(obs_p.board_tiles, obs_c.board_tiles)
            assert np.array_equal(obs_p.board_is_blank, obs_c.board_is_blank)
            assert np.array_equal(obs_p.cross_sets, obs_c.cross_sets)
            assert np.array_equal(obs_p.cross_scores, obs_c.cross_scores)
            assert np.array_equal(obs_p.my_rack, obs_c.my_rack)
            assert np.array_equal(obs_p.unseen_counts, obs_c.unseen_counts)
            assert np.array_equal(obs_p.scalars, obs_c.scalars)

            assert csr.total_moves == int(csr.move_offsets[-1])
            assert csr.move_offsets[0] == 0
            assert np.array_equal(csr.num_moves, num_p)

            actions = np.full((batch_size,), -1, dtype=np.int32)
            for b in range(batch_size):
                lo = int(csr.move_offsets[b])
                hi = int(csr.move_offsets[b + 1])
                n = int(num_p[b])
                assert hi - lo == n
                if n > 0:
                    assert np.all(csr.move_env_idx[lo:hi] == b)
                    assert np.array_equal(csr.move_type[lo:hi], moves_p.move_type[b, :n])
                    assert np.array_equal(csr.row[lo:hi], moves_p.row[b, :n])
                    assert np.array_equal(csr.col[lo:hi], moves_p.col[b, :n])
                    assert np.array_equal(csr.dir[lo:hi], moves_p.dir[b, :n])
                    assert np.array_equal(csr.tiles_length[lo:hi], moves_p.tiles_length[b, :n])
                    assert np.array_equal(csr.tiles_played[lo:hi], moves_p.tiles_played[b, :n])
                    assert np.array_equal(csr.tiles[lo:hi], moves_p.tiles[b, :n])
                    assert np.array_equal(csr.tile_is_blank[lo:hi], moves_p.tile_is_blank[b, :n])
                    assert np.array_equal(csr.score[lo:hi], moves_p.score[b, :n])
                    assert np.array_equal(csr.leave_counts[lo:hi], moves_p.leave_counts[b, :n])
                    assert np.array_equal(csr.is_bingo[lo:hi], moves_p.is_bingo[b, :n])
                    actions[b] = (step * 7 + b * 3) % n

            # Exercise partial env_mask on live envs
            live_mask = (obs_p.game_over == 0).astype(np.uint8)
            obs_p, moves_p, num_p = vec_pad.step_obs_gen(
                actions, env_mask=live_mask, sort_by_equity=False, sort_moves=False
            )
            obs_c, csr = vec_csr.step_obs_gen_csr(
                actions, env_mask=live_mask, sort_by_equity=False, sort_moves=False
            )
            # Masked-out terminal envs must have 0 moves in CSR
            for b in range(batch_size):
                if live_mask[b] == 0:
                    assert int(csr.num_moves[b]) == 0
            step += 1

        ps0, ps1 = vec_pad.get_scores()
        cs0, cs1 = vec_csr.get_scores()
        assert np.array_equal(ps0, cs0)
        assert np.array_equal(ps1, cs1)


def test_vec_env_csr_masked_step_and_atomic_validation(ctx: GameContext):
    """Masked-out envs have 0 packed moves in CSR, and invalid move_idx aborts atomically."""
    import pytest

    from zeroberry import MagpieRLError, Status

    seeds = np.array([101, 202, 303, 404], dtype=np.uint64)
    starts = np.array([0, 1, 0, 1], dtype=np.int32)
    with VecGameEnv(ctx, batch_size=4, num_threads=2, initial_csr_capacity=32) as vec:
        vec.reset_paired(seeds, starts)
        obs, csr = vec.observe_and_gen_csr(env_mask=np.array([1, 0, 1, 0], dtype=np.uint8))
        assert int(csr.num_moves[0]) > 0
        assert int(csr.num_moves[1]) == 0
        assert int(csr.num_moves[2]) > 0
        assert int(csr.num_moves[3]) == 0
        assert int(csr.total_moves) == int(csr.num_moves[0] + csr.num_moves[2])

        # Invalid move index in env 2 must abort atomically without advancing env 0
        with pytest.raises(MagpieRLError) as exc:
            vec.step_obs_gen_csr(
                np.array([0, -1, 999999, -1], dtype=np.int32),
                env_mask=np.array([1, 0, 1, 0], dtype=np.uint8),
            )
        assert exc.value.status == Status.ERR_INVALID_MOVE_IDX
        obs2, _ = vec.observe_and_gen_csr(env_mask=np.array([1, 0, 1, 0], dtype=np.uint8))
        assert int(obs2.turn_number[0]) == 0


def test_vec_env_fork_crn_csr_alignment_and_isolation(ctx: GameContext):
    """Verify exact CRN opponent-rack invariance, mover-refill alignment across candidates,
    strict public-pool sampling, inactive slot masking, and parent non-mutation."""
    from zeroberry import MoveType

    seeds = np.array([7001, 7002, 7003, 7004], dtype=np.uint64)
    starts = np.array([0, 1, 0, 1], dtype=np.int32)
    with (
        VecGameEnv(ctx, batch_size=4, num_threads=4, include_diagnostics=False) as parent,
        VecGameEnv(ctx, batch_size=16, num_threads=4, initial_csr_capacity=64, include_diagnostics=False) as child,
    ):
        parent.reset_paired(seeds, starts)
        p_obs, p_csr = parent.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        # Advance 4 plies with highest-scoring moves so boards are populated
        for _ in range(4):
            acts = np.full((4,), -1, dtype=np.int32)
            for b in range(4):
                lo, hi = int(p_csr.move_offsets[b]), int(p_csr.move_offsets[b + 1])
                acts[b] = int(np.argmax(p_csr.score[lo:hi]))
            p_obs, p_csr = parent.step_obs_gen_csr(acts, sort_by_equity=False, sort_moves=False)

        # Snapshot parent state to verify zero mutation
        p_bt_before = p_obs.board_tiles.copy()
        p_rack_before = p_obs.my_rack.copy()
        p_unseen_before = p_obs.unseen_counts.copy()
        p_scalars_before = p_obs.scalars.copy()

        # For env 0 and env 1, pick 3 distinct candidates: a short placement (<=2 tiles),
        # a longer placement (>=4 tiles), and an exchange (if legal, else another placement)
        src_env_idx = np.full((16,), -1, dtype=np.int32)
        cand_move_idx = np.zeros((16,), dtype=np.int32)
        world_seeds = np.zeros((16,), dtype=np.uint64)

        chosen_cands: dict[int, list[int]] = {}
        for b in (0, 1):
            lo, hi = int(p_csr.move_offsets[b]), int(p_csr.move_offsets[b + 1])
            mtypes = p_csr.move_type[lo:hi]
            tplayed = p_csr.tiles_played[lo:hi]
            short_pl = np.flatnonzero((mtypes == int(MoveType.TILE_PLACEMENT)) & (tplayed <= 2))
            long_pl = np.flatnonzero((mtypes == int(MoveType.TILE_PLACEMENT)) & (tplayed >= 4))
            exch = np.flatnonzero(mtypes == int(MoveType.EXCHANGE))
            c0 = int(short_pl[0]) if short_pl.size else 0
            c1 = int(long_pl[0]) if long_pl.size else min(1, hi - lo - 1)
            c2 = int(exch[0]) if exch.size else min(2, hi - lo - 1)
            chosen_cands[b] = [c0, c1, c2]

        # Populate 12 active slots (2 envs x 2 CRN worlds x 3 candidates); slots 12..15 inactive (-1)
        slot = 0
        for b in (0, 1):
            for w_idx, w_seed in enumerate((123456789 + b * 10, 987654321 + b * 10)):
                for c_idx in chosen_cands[b]:
                    src_env_idx[slot] = b
                    cand_move_idx[slot] = c_idx
                    world_seeds[slot] = w_seed
                    slot += 1

        c_obs1, c_csr1 = child.fork_crn_csr(
            parent, src_env_idx, cand_move_idx, world_seeds, sort_by_equity=False, sort_moves=False
        )

        # 1. Inactive slots 12..15 must have 0 packed moves
        for s in range(12, 16):
            assert int(c_csr1.num_moves[s]) == 0

        # 2. For every (env, world), all 3 candidates MUST produce the EXACT same opponent rack
        #    AND that opponent rack must be a strict subset of parent's public unseen_counts!
        for group_start in (0, 3, 6, 9):
            b = int(src_env_idx[group_start])
            r0 = c_obs1.my_rack[group_start]
            r1 = c_obs1.my_rack[group_start + 1]
            r2 = c_obs1.my_rack[group_start + 2]
            assert np.array_equal(r0, r1)
            assert np.array_equal(r0, r2)
            assert np.all(r0 <= p_unseen_before[b])
            assert int(r0.sum()) == int(p_scalars_before[b, 3])  # opp_rack_size

        # 3. Different world seeds should yield different opponent racks (at least one pair differs)
        assert not (
            np.array_equal(c_obs1.my_rack[0], c_obs1.my_rack[3])
            and np.array_equal(c_obs1.my_rack[6], c_obs1.my_rack[9])
        )

        # 4. Step all 12 active slots with opponent PASS -> inspect mover's refilled racks at ply 2!
        #    The tiles mover drew for the short play must be an EXACT subset of the tiles drawn
        #    for the longer play in the SAME CRN world!
        opp_pass = np.full((16,), -1, dtype=np.int32)
        active_mask = (src_env_idx >= 0).astype(np.uint8)
        for s in range(12):
            lo, hi = int(c_csr1.move_offsets[s]), int(c_csr1.move_offsets[s + 1])
            pass_local = np.flatnonzero(c_csr1.move_type[lo:hi] == int(MoveType.PASS))
            assert pass_local.size == 1
            opp_pass[s] = int(pass_local[0])

        c_obs2, _ = child.step_obs_gen_csr(
            opp_pass, env_mask=active_mask, sort_by_equity=False, sort_moves=False
        )
        for group_start in (0, 3, 6, 9):
            b = int(src_env_idx[group_start])
            p_lo = int(p_csr.move_offsets[b])
            c_short = chosen_cands[b][0]
            c_long = chosen_cands[b][1]
            leave_short = p_csr.leave_counts[p_lo + c_short]
            leave_long = p_csr.leave_counts[p_lo + c_long]
            drawn_short = c_obs2.my_rack[group_start].astype(np.int32) - leave_short.astype(np.int32)
            drawn_long = c_obs2.my_rack[group_start + 1].astype(np.int32) - leave_long.astype(np.int32)
            assert np.all(drawn_short >= 0) and np.all(drawn_long >= 0)
            if drawn_short.sum() <= drawn_long.sum():
                assert np.all(drawn_short <= drawn_long), (
                    f"CRN mover refill mismatch: short={drawn_short}, long={drawn_long}"
                )

        # 5. Parent must be completely unmutated
        p_obs_after, _ = parent.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        assert np.array_equal(p_obs_after.board_tiles, p_bt_before)
        assert np.array_equal(p_obs_after.my_rack, p_rack_before)
        assert np.array_equal(p_obs_after.unseen_counts, p_unseen_before)
        assert np.array_equal(p_obs_after.scalars, p_scalars_before)


def test_vec_env_fork_crn_csr_endgame_bag_zero_exact(ctx: GameContext):
    """When bag_size == 0, all unseen tiles ARE opponent's rack: every world_seed must give the
    exact same opponent rack equal to unseen_counts, and an outplay must trigger game_over==1."""
    with (
        VecGameEnv(ctx, batch_size=8, num_threads=4, include_diagnostics=False) as parent,
        VecGameEnv(ctx, batch_size=8, num_threads=4, include_diagnostics=False) as child,
    ):
        parent.reset_paired(np.arange(9000, 9008, dtype=np.uint64), np.zeros((8,), dtype=np.int32))
        obs, csr = parent.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        # Advance with highest-scoring moves until at least one live env reaches bag_size == 0
        found_env = -1
        for _ in range(40):
            live = obs.game_over == 0
            bag0_live = np.flatnonzero(live & (obs.bag_size == 0))
            if bag0_live.size > 0:
                found_env = int(bag0_live[0])
                break
            if not np.any(live):
                break
            acts = np.full((8,), -1, dtype=np.int32)
            for b in np.flatnonzero(live):
                lo, hi = int(csr.move_offsets[b]), int(csr.move_offsets[b + 1])
                acts[b] = int(np.argmax(csr.score[lo:hi]))
            obs, csr = parent.step_obs_gen_csr(acts, env_mask=live.astype(np.uint8))

        assert found_env >= 0, "Failed to reach a live bag==0 endgame position"
        lo, hi = int(csr.move_offsets[found_env]), int(csr.move_offsets[found_env + 1])
        unseen_b = obs.unseen_counts[found_env].copy()
        rack_total = int(obs.my_rack[found_env].sum())

        # Pick a non-outplay move (e.g. PASS) across 3 different world seeds -> opponent rack must
        # equal unseen_b identically for all 3 seeds!
        from zeroberry import MoveType

        pass_local = int(np.flatnonzero(csr.move_type[lo:hi] == int(MoveType.PASS))[0])
        outplays = np.flatnonzero(
            (csr.move_type[lo:hi] == int(MoveType.TILE_PLACEMENT))
            & (csr.tiles_played[lo:hi] == rack_total)
        )

        src_env_idx = np.full((8,), -1, dtype=np.int32)
        cand_move_idx = np.zeros((8,), dtype=np.int32)
        world_seeds = np.zeros((8,), dtype=np.uint64)
        for s, ws in enumerate((111, 222, 333)):
            src_env_idx[s] = found_env
            cand_move_idx[s] = pass_local
            world_seeds[s] = ws
        if outplays.size > 0:
            src_env_idx[3] = found_env
            cand_move_idx[3] = int(outplays[0])
            world_seeds[3] = 444

        c_obs, _ = child.fork_crn_csr(parent, src_env_idx, cand_move_idx, world_seeds)
        for s in range(3):
            if int(c_obs.game_over[s]) == 0:
                assert np.array_equal(c_obs.my_rack[s], unseen_b)
        if outplays.size > 0:
            assert int(c_obs.game_over[3]) == 1




