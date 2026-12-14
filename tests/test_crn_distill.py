"""Unit tests for Stage 3 zero-prior 2-ply CRN simulator and multi-move distillation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from zeroberry._lib import MoveType, Policy
from zeroberry.crn_sim import CRN2PlyEvaluator, evaluate_crn_2ply_paired
from zeroberry.distill import (
    DistillTrainConfig,
    InMemorySimDistillDataset,
    compute_sim_distill_losses,
    generate_sim_distill_data,
    train_sim_distill,
    transpose_sim_batch_torch,
)
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet
from zeroberry.replay import generate_selfplay_data, make_greedy_exploration_policy


def _tiny_model_cfg() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        d_sq_proj=32,
        d_leave_static=32,
        d_leave_ctx=16,
        d_q_hidden=64,
        residual_spread=True,
        use_spatial_aux=True,
        use_opp_reply_aux=True,
    )


def test_crn_2ply_paired_eval_and_distill_end_to_end(ctx: GameContext, tmp_path: Path):
    """Verify CRN2PlyEvaluator, paired eval, shard generation, forward_multi_move exact parity,
    padding-candidate zero-grad masking, transpose involution, and co-training loop."""
    torch.manual_seed(42)
    mcfg = _tiny_model_cfg()
    model = ZeroBerryQNet(config=mcfg)
    pol = NeuralQPolicy(
        model=model,
        device="cpu",
        use_bf16=False,
        rank_mode="hybrid",
        hybrid_bag_threshold=21,
        seed=7,
    )

    # 1. Direct paired eval of CRN2PlyEvaluator vs Greedy (2 pairs = 4 games)
    with CRN2PlyEvaluator(
        ctx=ctx, policy=pol, top_k=4, num_worlds=2, sim_batch_size=32, num_threads=4, seed=11
    ) as crn_eval:
        mres = evaluate_crn_2ply_paired(
            ctx=ctx,
            crn_eval=crn_eval,
            opponent_policy=Policy.GREEDY,
            num_pairs=2,
            master_seed=555,
            parent_batch_size=4,
            num_threads=4,
        )
        assert mres.num_pairs == 2
        assert mres.num_games == 4
        assert mres.behavior is not None and mres.behavior.turns > 10

        # 2. Generate 24 multi-move CRN distillation states
        sim_dir = tmp_path / "sim_shards"
        summary = generate_sim_distill_data(
            ctx=ctx,
            actor_policy=pol,
            crn_eval=crn_eval,
            out_dir=sim_dir,
            target_states=24,
            gen=99,
            worker=0,
            parent_batch_size=6,
            num_threads=4,
            shard_size=16,
            p_sample_midgame=0.5,
            p_sample_endgame=1.0,
            log_every_states=0,
        )
        assert summary.num_states == 24
        assert len(summary.shard_paths) == 2

    # 3. Load multi-move distillation shards & check target validity
    sim_ds = InMemorySimDistillDataset(summary.shard_paths)
    assert len(sim_ds) == 24
    assert sim_ds.top_k == 4
    batch = sim_ds.get_batch_tensors(np.arange(16), device="cpu")

    nc = batch["num_cands"].numpy()
    wdl_np = batch["sim_wdl"].numpy()
    sp_np = batch["sim_spread"].numpy()
    for i in range(16):
        assert 1 <= nc[i] <= 4
        for k in range(nc[i]):
            assert np.isfinite(sp_np[i, k])
            assert abs(float(wdl_np[i, k].sum()) - 1.0) < 1e-4
            assert np.all(wdl_np[i, k] >= -1e-6)

    # 4. Verify transpose_sim_batch_torch exact involution AND parity with transpose_batch_torch
    from zeroberry.models.qnet import transpose_batch_torch

    t_mask = torch.arange(16) % 2 == 0
    b_t = transpose_sim_batch_torch(batch, t_mask)
    b_tt = transpose_sim_batch_torch(b_t, t_mask)
    for k in batch:
        assert torch.equal(b_tt[k], batch[k]), f"Sim transpose involution failed on {k}"

    single_k0 = {
        k: (batch[k][:, 0] if k in ("move_type", "row", "col", "dir", "tiles_length", "tiles_played", "tiles", "tile_is_blank", "score", "leave_counts", "is_bingo") else batch[k])
        for k in ("board_tiles", "board_is_blank", "cross_sets", "cross_scores", "anchors", "my_rack", "unseen_counts", "scalars", "move_type", "row", "col", "dir", "tiles_length", "tiles_played", "tiles", "tile_is_blank", "score", "leave_counts", "is_bingo")
    }
    single_k0_t = transpose_batch_torch(single_k0, t_mask)
    for k in ("board_tiles", "board_is_blank", "cross_sets", "cross_scores", "anchors"):
        assert torch.equal(b_t[k], single_k0_t[k])
    for k in ("move_type", "row", "col", "dir"):
        assert torch.equal(b_t[k][:, 0], single_k0_t[k])

    # 5. Verify forward_multi_move produces exact parity with forward_played AND is permutation-invariant over K
    model.eval()
    with torch.no_grad():
        mm_wdl, mm_sp, mm_opp = model.forward_multi_move(batch)
        assert mm_wdl.shape == (16, 4, 3)
        assert mm_sp.shape == (16, 4)
        assert mm_opp is not None and mm_opp.shape == (16, 4)

        # Permuting candidate order K must permute outputs identically (zero cross-move leakage)
        perm_k = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        batch_perm = dict(batch)
        for mk in ("move_type", "row", "col", "dir", "tiles_length", "tiles_played", "tiles", "tile_is_blank", "score", "leave_counts", "is_bingo"):
            batch_perm[mk] = batch[mk][:, perm_k]
        p_wdl, p_sp, p_opp = model.forward_multi_move(batch_perm)
        assert torch.allclose(mm_wdl[:, perm_k], p_wdl, atol=1e-5)
        assert torch.allclose(mm_sp[:, perm_k], p_sp, atol=1e-5)
        assert p_opp is not None and torch.allclose(mm_opp[:, perm_k], p_opp, atol=1e-5)

        for k in range(4):
            single_batch = {
                "board_tiles": batch["board_tiles"],
                "board_is_blank": batch["board_is_blank"],
                "cross_sets": batch["cross_sets"],
                "cross_scores": batch["cross_scores"],
                "anchors": batch["anchors"],
                "my_rack": batch["my_rack"],
                "unseen_counts": batch["unseen_counts"],
                "scalars": batch["scalars"],
                "move_type": batch["move_type"][:, k],
                "row": batch["row"][:, k],
                "col": batch["col"][:, k],
                "dir": batch["dir"][:, k],
                "tiles_length": batch["tiles_length"][:, k],
                "tiles_played": batch["tiles_played"][:, k],
                "tiles": batch["tiles"][:, k],
                "tile_is_blank": batch["tile_is_blank"][:, k],
                "score": batch["score"][:, k],
                "leave_counts": batch["leave_counts"][:, k],
                "is_bingo": batch["is_bingo"][:, k],
            }
            sw, ss, _, so = model.forward_played_full_aux(single_batch)
            assert torch.allclose(mm_wdl[:, k], sw, atol=1e-5)
            assert torch.allclose(mm_sp[:, k], ss, atol=1e-5)
            assert so is not None and torch.allclose(mm_opp[:, k], so, atol=1e-5)

    # 6. Verify invalid padding candidates (k >= num_cands) get EXACTLY ZERO gradient
    fake_nc = torch.tensor([1, 2, 3, 4] * 4, dtype=torch.uint8)
    wdl_p = mm_wdl.detach().clone().requires_grad_(True)
    sp_p = mm_sp.detach().clone().requires_grad_(True)
    opp_p = mm_opp.detach().clone().requires_grad_(True)
    losses = compute_sim_distill_losses(
        wdl_logits=wdl_p,
        spread_pred=sp_p,
        opp_reply_pred=opp_p,
        num_cands=fake_nc,
        sim_spread=batch["sim_spread"],
        sim_wdl=batch["sim_wdl"],
        sim_opp_reply_score=batch["sim_opp_reply_score"],
        sim_has_opp_reply=batch["sim_has_opp_reply"],
    )
    tot_l = sum(losses.values())
    tot_l.backward()
    for i in range(16):
        c = int(fake_nc[i])
        if c < 4:
            assert torch.all(wdl_p.grad[i, c:] == 0.0)
            assert torch.all(sp_p.grad[i, c:] == 0.0)
            assert torch.all(opp_p.grad[i, c:] == 0.0)

    # 7. Generate tiny real-game replay shard & run 5 steps of co-training
    rep_dir = tmp_path / "rep_shards"
    g_pol = make_greedy_exploration_policy(epsilon=0.1, exchange_boost=0.2, random_opening_plies=2, seed=3)
    rep_sum = generate_selfplay_data(
        ctx=ctx, policy_fn=g_pol, out_dir=rep_dir, num_games=12, gen=0, worker=9,
        samples_per_game=2, batch_size=6, num_threads=4, shard_size=50, log_every_games=0,
    )
    dcfg = DistillTrainConfig(
        run_id="_test_crn_distill",
        gen=1,
        sim_shard_paths=tuple(summary.shard_paths),
        replay_shard_paths=tuple(rep_sum.shard_paths),
        sim_batch_size=8,
        replay_batch_size=8,
        max_steps=5,
        lr=1e-3,
        ema_decay=0.9,
        aux_warmup_steps=2,
        aux_balance_every=2,
        log_every=2,
        eval_val_pairs=0,
        use_bf16=False,
        use_compile=False,
        use_wandb=False,
        device="cpu",
    )
    try:
        res = train_sim_distill(dcfg, model_cfg=mcfg, ctx=ctx)
        assert res.total_steps == 5
        assert res.best_ckpt.exists()
        assert np.isfinite(res.last_loss)
    finally:
        import shutil
        from zeroberry._lib import repo_root

        shutil.rmtree(repo_root() / "runs" / "_test_crn_distill", ignore_errors=True)
        shutil.rmtree(repo_root() / "artifacts" / "checkpoints" / "_test_crn_distill", ignore_errors=True)


def test_crn_4ply_pre_endgame_extension(ctx: GameContext):
    """Verify endgame_4ply_bag_thresh runs 4-ply CRN cleanly (including ply-3/4 terminals and ply-4 leaves)."""
    torch.manual_seed(17)
    mcfg = _tiny_model_cfg()
    model = ZeroBerryQNet(config=mcfg)
    pol = NeuralQPolicy(model=model, device="cpu", use_bf16=False, rank_mode="hybrid", seed=5)
    with CRN2PlyEvaluator(
        ctx=ctx,
        policy=pol,
        top_k=3,
        num_worlds=2,
        sim_batch_size=24,
        num_threads=4,
        seed=23,
        endgame_4ply_bag_thresh=100,  # trigger 4-ply on all states
    ) as crn_4ply:
        mres = evaluate_crn_2ply_paired(
            ctx=ctx,
            crn_eval=crn_4ply,
            opponent_policy=Policy.GREEDY,
            num_pairs=1,
            master_seed=777,
            parent_batch_size=2,
            num_threads=4,
        )
        assert mres.num_pairs == 1
        assert mres.num_games == 2
        assert mres.behavior is not None and mres.behavior.turns > 5


def _assert_tile_conservation(ctx: GameContext, obs, slot: int) -> None:
    """Assert board + opp_rack (obs.my_rack) + obs.unseen_counts == full 100-tile distribution."""
    counts = obs.my_rack[slot].astype(np.int32) + obs.unseen_counts[slot].astype(np.int32)
    b_tiles = obs.board_tiles[slot].reshape(-1)
    b_blank = obs.board_is_blank[slot].reshape(-1)
    for sq in range(b_tiles.size):
        t = int(b_tiles[sq])
        if t > 0:
            counts[0 if b_blank[sq] else t] += 1
    assert np.array_equal(counts, ctx.tile_counts.astype(np.int32)), (
        f"Tile conservation violated: diff={counts - ctx.tile_counts.astype(np.int32)}"
    )


def test_crn_preserve_opp_leave_exact_invariants(ctx: GameContext, tmp_path: Path):
    """Verify leave-preserving CRN (`preserve_opp_leave=True`) across all edge cases:
    turn 0, partial tile placement, 7-tile bingo, exchange exclusion, pass, bag==0,
    CRN alignment across candidates, tile conservation, and end-to-end distillation."""
    # 1. Turn 0: opponent has never moved -> preserve_opp_leave=True == False bit-for-bit
    with VecGameEnv(ctx, batch_size=2, num_threads=2) as src, VecGameEnv(
        ctx, batch_size=8, num_threads=2
    ) as dst_u, VecGameEnv(ctx, batch_size=8, num_threads=2) as dst_l:
        src.reset_paired(np.array([101, 202], dtype=np.uint64), np.array([0, 0], dtype=np.int32))
        obs0, csr0 = src.observe_and_gen_csr()
        se = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
        cm = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        ws = np.array([11, 11, 22, 22, 33, 33, 44, 44], dtype=np.uint64)
        ou, _ = dst_u.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=False)
        ol, _ = dst_l.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=True)
        assert np.array_equal(ou.my_rack, ol.my_rack)
        assert np.array_equal(ou.unseen_counts, ol.unseen_counts)

        # 2. Partial tile placement (1..5 tiles): opp keeps exact leave L, refills vary, CRN aligned
        # Pick a partial placement for env 0 and a pass move for env 1
        lo0, hi0 = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
        lo1, hi1 = int(csr0.move_offsets[1]), int(csr0.move_offsets[2])
        partial_idx = next(
            i - lo0
            for i in range(lo0, hi0)
            if csr0.move_type[i] == int(MoveType.TILE_PLACEMENT) and 2 <= csr0.tiles_played[i] <= 5
        )
        pass_idx = next(
            i - lo1 for i in range(lo1, hi1) if csr0.move_type[i] == int(MoveType.PASS)
        )
        # Compute exact leave for env 0's partial placement and env 1's pass
        expected_leave0 = obs0.my_rack[0].copy()
        g0 = lo0 + partial_idx
        for ti in range(int(csr0.tiles_length[g0])):
            t = int(csr0.tiles[g0, ti])
            if t != 0:
                expected_leave0[0 if csr0.tile_is_blank[g0, ti] else t] -= 1
        assert int(expected_leave0.sum()) == 7 - int(csr0.tiles_played[g0])
        expected_leave1 = obs0.my_rack[1].copy()

        obs_after, csr_after = src.step_obs_gen_csr(
            np.array([partial_idx, pass_idx], dtype=np.int32),
            auto_reply_policy=Policy.NONE,
        )
        # Now player 1 is on turn; player 0 is opponent whose leave we must preserve!
        # Test 2 candidates x 4 world seeds for env 0 (slots 0..7)
        se0 = np.zeros((8,), dtype=np.int32)
        cm0 = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
        ws0 = np.array([1001, 1001, 2002, 2002, 3003, 3003, 4004, 4004], dtype=np.uint64)
        ol0, _ = dst_l.fork_crn_csr(src, se0, cm0, ws0, preserve_opp_leave=True)
        for s in range(8):
            assert np.all(ol0.my_rack[s] >= expected_leave0), "Kept leave missing from opp rack!"
            assert int(ol0.my_rack[s].sum()) == 7
            _assert_tile_conservation(ctx, ol0, s)
        # CRN alignment: pairs (0,1), (2,3), (4,5), (6,7) share world_seed -> identical opp rack
        for pair_base in (0, 2, 4, 6):
            assert np.array_equal(ol0.my_rack[pair_base], ol0.my_rack[pair_base + 1])
        # Refill tiles must actually vary across distinct world seeds
        unique_racks = {tuple(ol0.my_rack[s].tolist()) for s in (0, 2, 4, 6)}
        assert len(unique_racks) >= 2

        # Env 1 passed -> opponent kept ALL 7 tiles identically across all world seeds
        se1 = np.ones((8,), dtype=np.int32)
        ol1, _ = dst_l.fork_crn_csr(src, se1, cm0, ws0, preserve_opp_leave=True)
        for s in range(8):
            assert np.array_equal(ol1.my_rack[s], expected_leave1)
            _assert_tile_conservation(ctx, ol1, s)

    # 3. Exchange move: kept leave preserved AND just-exchanged unique tile NEVER redrawn by opponent
    with VecGameEnv(ctx, batch_size=1, num_threads=2) as src, VecGameEnv(
        ctx, batch_size=32, num_threads=2
    ) as dst:
        # Find a seed whose opening rack contains a 1-copy unique tile (J=10, K=11, Q=17, X=24, Z=26)
        unique_mls = [ml for ml in range(27) if int(ctx.tile_counts[ml]) == 1]
        found_unique_exch = False
        for seed in range(300, 400):
            src.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs0, csr0 = src.observe_and_gen_csr()
            rack0 = obs0.my_rack[0].astype(np.int32)
            held_unique = [ml for ml in unique_mls if rack0[ml] == 1]
            if not held_unique:
                continue
            target_ml = held_unique[0]
            lo, hi = int(csr0.move_offsets[0]), int(csr0.move_offsets[1])
            ex_idx = None
            for i in range(lo, hi):
                if csr0.move_type[i] == int(MoveType.EXCHANGE) and 3 <= csr0.tiles_played[i] <= 5:
                    if int(csr0.leave_counts[i, target_ml]) == 0:
                        ex_idx = i - lo
                        break
            if ex_idx is None:
                continue
            ex_g = lo + ex_idx
            kept_counts = csr0.leave_counts[ex_g].astype(np.int32)
            exch_counts = rack0 - kept_counts
            assert exch_counts[target_ml] == 1 and kept_counts[target_ml] == 0

            obs_after, _ = src.step_obs_gen_csr(
                np.array([ex_idx], dtype=np.int32), auto_reply_policy=Policy.NONE
            )
            unseen_p1 = obs_after.unseen_counts[0].astype(np.int32)
            assert unseen_p1[target_ml] == 1  # thrown back into bag, now unseen to p1
            se = np.zeros((32,), dtype=np.int32)
            cm = np.array([0, 1] * 16, dtype=np.int32)
            ws = np.repeat(np.arange(5001, 5017, dtype=np.uint64), 2)
            ol, _ = dst.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=True)
            for s in range(32):
                rack_s = ol.my_rack[s].astype(np.int32)
                assert int(rack_s.sum()) == 7
                assert np.all(rack_s >= kept_counts), "Kept leave after exchange not preserved!"
                assert rack_s[target_ml] == 0, "Opponent redrew unique exchanged tile!"
                assert np.all(rack_s <= unseen_p1 - exch_counts), "Opponent redrew exchanged tiles!"
                _assert_tile_conservation(ctx, ol, s)
            for pair_base in range(0, 32, 2):
                assert np.array_equal(ol.my_rack[pair_base], ol.my_rack[pair_base + 1])
            found_unique_exch = True
            break
        assert found_unique_exch, "Failed to find opening rack with a unique tile to exchange"

    # 4. 7-tile bingo (empty leave -> identical to uniform) AND endgame bag==0 (identical to uniform)
    with VecGameEnv(ctx, batch_size=1, num_threads=2) as src, VecGameEnv(
        ctx, batch_size=4, num_threads=2
    ) as dst_u, VecGameEnv(ctx, batch_size=4, num_threads=2) as dst_l:
        # Play greedy until bag == 0 (while non-terminal) and also catch a 7-tile bingo if one occurs
        checked_bingo = False
        checked_bag0 = False
        for seed in range(400, 440):
            src.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = src.observe_and_gen_csr()
            while obs.game_over[0] == 0:
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                if not checked_bingo and obs.bag_size[0] > 7:
                    bingos = [
                        i - lo
                        for i in range(lo, hi)
                        if csr.move_type[i] == int(MoveType.TILE_PLACEMENT) and csr.tiles_played[i] == 7
                    ]
                    if bingos:
                        obs, csr = src.step_obs_gen_csr(
                            np.array([bingos[0]], dtype=np.int32), auto_reply_policy=Policy.NONE
                        )
                        if obs.game_over[0] == 0:
                            se = np.zeros((4,), dtype=np.int32)
                            cm = np.array([0, 0, 0, 0], dtype=np.int32)
                            ws = np.array([71, 72, 73, 74], dtype=np.uint64)
                            ou, _ = dst_u.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=False)
                            ol, _ = dst_l.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=True)
                            assert np.array_equal(ou.my_rack, ol.my_rack)
                            assert np.array_equal(ou.unseen_counts, ol.unseen_counts)
                            checked_bingo = True
                        continue
                if not checked_bag0 and obs.bag_size[0] == 0:
                    se = np.zeros((4,), dtype=np.int32)
                    cm = np.array([0, 0, 0, 0], dtype=np.int32)
                    ws = np.array([81, 82, 83, 84], dtype=np.uint64)
                    ou, _ = dst_u.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=False)
                    ol, _ = dst_l.fork_crn_csr(src, se, cm, ws, preserve_opp_leave=True)
                    assert np.array_equal(ou.my_rack, ol.my_rack)
                    assert np.array_equal(ou.unseen_counts, ol.unseen_counts)
                    checked_bag0 = True
                    break
                best = int(np.argmax(csr.score[lo:hi]))
                obs, csr = src.step_obs_gen_csr(
                    np.array([best], dtype=np.int32), auto_reply_policy=Policy.NONE
                )
            if checked_bingo and checked_bag0:
                break
        assert checked_bag0, "Failed to reach bag == 0 state"
        assert checked_bingo, "Failed to encounter a 7-tile bingo state"

    # 5. End-to-end CRN2PlyEvaluator(preserve_opp_leave=True) shard generation smoke test
    torch.manual_seed(9)
    mcfg = _tiny_model_cfg()
    model = ZeroBerryQNet(config=mcfg)
    pol = NeuralQPolicy(model=model, device="cpu", use_bf16=False, rank_mode="hybrid", seed=13)
    with CRN2PlyEvaluator(
        ctx=ctx,
        policy=pol,
        top_k=3,
        num_worlds=2,
        sim_batch_size=24,
        num_threads=4,
        seed=31,
        endgame_4ply_bag_thresh=7,
        preserve_opp_leave=True,
    ) as crn_lp:
        summary = generate_sim_distill_data(
            ctx=ctx,
            actor_policy=pol,
            crn_eval=crn_lp,
            out_dir=tmp_path / "sim_lp",
            target_states=12,
            gen=98,
            worker=0,
            parent_batch_size=4,
            num_threads=4,
            shard_size=12,
            p_sample_midgame=0.5,
            p_sample_endgame=1.0,
            log_every_states=0,
        )
        assert summary.num_states == 12
        ds_lp = InMemorySimDistillDataset(summary.shard_paths)
        assert ds_lp.shard_metadata.get("preserve_opp_leave") == [1]
        assert ds_lp.shard_metadata.get("endgame_4ply_bag_thresh") == [7]
        assert ds_lp.shard_metadata.get("candidate_mode_id") == [0]
        # Verify new CRN uncertainty moments (sim_spread_std, sim_diff_se, sim_terminal_frac)
        b_lp = ds_lp.get_batch_tensors(np.arange(len(ds_lp)), device="cpu")
        assert torch.all(torch.isfinite(b_lp["sim_spread_std"]))
        assert torch.all(b_lp["sim_spread_std"] >= 0.0)
        assert torch.all(torch.isfinite(b_lp["sim_diff_se"]))
        assert torch.all(b_lp["sim_diff_se"][:, 0] == 0.0)
        assert torch.all((b_lp["sim_terminal_frac"] >= 0.0) & (b_lp["sim_terminal_frac"] <= 1.0))
        # Verify DDP rank-sharding splits states disjointly across ranks
        ds_r0 = InMemorySimDistillDataset(summary.shard_paths, rank=0, world_size=2)
        ds_r1 = InMemorySimDistillDataset(summary.shard_paths, rank=1, world_size=2)
        assert ds_r0.global_num_samples == 12 and ds_r1.global_num_samples == 12
        assert len(ds_r0) + len(ds_r1) == 12
        assert np.array_equal(ds_r0.data["sim_spread"], ds_lp.data["sim_spread"][0::2])
        assert np.array_equal(ds_r1.data["sim_spread"], ds_lp.data["sim_spread"][1::2])

    # 6. Verify neural_plus_explore candidate mode runs cleanly
    with CRN2PlyEvaluator(
        ctx=ctx,
        policy=pol,
        top_k=6,
        num_worlds=2,
        sim_batch_size=24,
        num_threads=4,
        seed=41,
        candidate_mode="neural_plus_explore",
    ) as crn_exp:
        s_exp = generate_sim_distill_data(
            ctx=ctx,
            actor_policy=pol,
            crn_eval=crn_exp,
            out_dir=tmp_path / "sim_exp",
            target_states=8,
            gen=97,
            worker=0,
            parent_batch_size=4,
            num_threads=4,
            shard_size=8,
            p_sample_midgame=0.5,
            p_sample_endgame=1.0,
            log_every_states=0,
        )
        assert s_exp.num_states == 8
        assert InMemorySimDistillDataset(s_exp.shard_paths).shard_metadata.get("candidate_mode_id") == [1]


def test_crn_deep_horizon_and_exact_eg_peg(ctx: GameContext, tmp_path: Path):
    """Verify Gen-9 deep-horizon CRN (4-ply/6-ply AS-leaf + late exact-EG terminal +
    per-tiles_played PEG diversity + search-guided actor) and exact bag==0 minimax parity."""
    from zeroberry.models.afterstate import (
        AfterStateRerankerPolicy,
        AfterstateModelConfig,
        ZeroBerryASNet,
    )
    from zeroberry.models.qnet import encode_bonus_types

    torch.manual_seed(101)
    q_model = ZeroBerryQNet(config=_tiny_model_cfg())
    q_pol = NeuralQPolicy(
        model=q_model, device="cpu", use_bf16=False, rank_mode="wp", seed=17
    )
    as_cfg = AfterstateModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128, d_head_hidden=64
    )
    as_model = ZeroBerryASNet(
        config=as_cfg,
        bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    with AfterStateRerankerPolicy(
        ctx=ctx,
        proposal_policy=q_pol,
        as_model=as_model,
        top_k=16,
        num_threads=2,
        device="cpu",
        use_bf16=False,
        rank_mode="wp",
        seed=23,
    ) as as_pol:
        # 1. End-to-end 4-ply midgame + bag<=12 exact-EG terminal + bag<=7 PEG diversity
        with CRN2PlyEvaluator(
            ctx=ctx,
            policy=q_pol,
            top_k=10,
            num_worlds=2,
            sim_batch_size=40,
            num_threads=2,
            seed=31,
            candidate_mode="as_broad",
            midgame_plies=4,
            late_terminal_bag_thresh=12,
            late_max_plies=16,
            late_eg_solve=True,
            late_eg_soft_sec=0.010,
            late_eg_hard_sec=0.025,
            peg_diverse_bag_thresh=7,
            as_leaf_policy=as_pol,
            as_prop_k=16,
        ) as crn_deep:
            summary = generate_sim_distill_data(
                ctx=ctx,
                actor_policy=q_pol,
                crn_eval=crn_deep,
                out_dir=tmp_path / "sim_deep",
                target_states=16,
                gen=96,
                worker=0,
                parent_batch_size=4,
                num_threads=2,
                shard_size=16,
                p_sample_midgame=0.5,
                p_sample_endgame=1.0,
                endgame_bag_thresh=12,
                actor_follow_teacher_prob=0.75,
                log_every_states=0,
            )
            assert summary.num_states == 16
            ds = InMemorySimDistillDataset(summary.shard_paths)
            assert ds.shard_metadata.get("midgame_plies") == [4]
            assert ds.shard_metadata.get("late_terminal_bag_thresh") == [12]
            assert ds.shard_metadata.get("peg_diverse_bag_thresh") == [7]
            assert ds.shard_metadata.get("late_eg_solve") == [1]
            b = ds.get_batch_tensors(np.arange(16), device="cpu")
            assert torch.all(torch.isfinite(b["sim_spread"]))
            assert torch.all(torch.isfinite(b["sim_wdl"]))

            # 2. Reach real batched (L>=2) bag<=7 PEG states and bag==0 states via fast GREEDY play,
            # verifying batched include_per_tp_k diversity (incl. PASS) and exact bag==0 minimax outcomes!
            with VecGameEnv(ctx, batch_size=8, num_threads=2, include_diagnostics=False) as pvec:
                seeds = ctx.xoshiro_seeds(777, 8)
                pvec.reset_paired(seeds, np.zeros((8,), dtype=np.int32))
                obs, csr = pvec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                checked_peg_batched = False
                checked_bag0 = False
                for _step in range(30):
                    live = obs.game_over == 0
                    if not np.any(live):
                        break
                    peg_live = live & (obs.bag_size >= 1) & (obs.bag_size <= 7)
                    if int(np.sum(peg_live)) >= 2 and not checked_peg_batched:
                        res_p = crn_deep.evaluate_batch(pvec, obs, csr, peg_live)
                        assert res_p.live_envs.size >= 2
                        for row_i in range(int(res_p.live_envs.size)):
                            nc_i = int(res_p.num_cands[row_i])
                            assert nc_i >= 1
                            assert np.all(np.isfinite(res_p.sim_spread[row_i, :nc_i]))
                            assert np.allclose(res_p.sim_wdl[row_i, :nc_i].sum(axis=-1), 1.0, atol=1e-4)
                            e_i = int(res_p.live_envs[row_i])
                            lo_i = int(csr.move_offsets[e_i])
                            hi_i = int(csr.move_offsets[e_i + 1])
                            # When batched (L >= 2) and PASS is legal with K >= 10, PEG diversity MUST include PASS!
                            has_pass = np.any(csr.move_type[lo_i:hi_i] == int(MoveType.PASS))
                            sel_mtypes = csr.move_type[lo_i + res_p.cand_local_idx[row_i, :nc_i]]
                            if has_pass and nc_i >= 10:
                                assert np.any(sel_mtypes == int(MoveType.PASS)), (
                                    "Batched PEG diversity failed to include PASS when L >= 2"
                                )
                            avail_tp = set(int(x) for x in csr.tiles_played[lo_i:hi_i])
                            sel_tp = set(int(csr.tiles_played[lo_i + int(c)]) for c in res_p.cand_local_idx[row_i, :nc_i])
                            if len(avail_tp) >= 4 and nc_i >= 8:
                                assert len(sel_tp) >= 4
                        checked_peg_batched = True

                    b0_live = live & (obs.bag_size == 0)
                    if np.any(b0_live) and not checked_bag0:
                        res_0 = crn_deep.evaluate_batch(pvec, obs, csr, b0_live)
                        nc0 = int(res_0.num_cands[0])
                        assert nc0 >= 1
                        assert np.all(np.isfinite(res_0.sim_spread[0, :nc0]))
                        assert np.allclose(res_0.sim_wdl[0, :nc0].sum(axis=-1), 1.0, atol=1e-4)
                        # Terminal/exact-solved candidates must have pure {0, 1} WDL
                        term_c = res_0.sim_terminal_frac[0, :nc0] == 1.0
                        assert np.any(term_c), "Expected at least one exact/terminal candidate at bag==0"
                        assert np.all(
                            (res_0.sim_wdl[0, :nc0][term_c] == 0.0)
                            | (res_0.sim_wdl[0, :nc0][term_c] == 1.0)
                        )
                        checked_bag0 = True
                        if checked_peg_batched:
                            break

                    pvec.play_policy(Policy.GREEDY, env_mask=live.astype(np.uint8))
                    obs, csr = pvec.observe_and_gen_csr(
                        env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False
                    )
                assert checked_peg_batched, "Expected to visit at least one batched (L>=2) bag 1..7 PEG state"
                assert checked_bag0, "Expected to visit at least one bag == 0 state"

        # 3. Smoke-check midgame_plies=6 with AS-leaf
        with CRN2PlyEvaluator(
            ctx=ctx,
            policy=q_pol,
            top_k=6,
            num_worlds=2,
            sim_batch_size=24,
            num_threads=2,
            seed=43,
            candidate_mode="as_broad",
            midgame_plies=6,
            as_leaf_policy=as_pol,
            as_prop_k=12,
        ) as crn_p6:
            with VecGameEnv(ctx, batch_size=2, num_threads=2, include_diagnostics=False) as pvec6:
                pvec6.reset_paired(ctx.xoshiro_seeds(888, 2), np.zeros((2,), dtype=np.int32))
                obs6, csr6 = pvec6.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
                res6 = crn_p6.evaluate_batch(pvec6, obs6, csr6, np.ones((2,), dtype=bool))
                assert res6.live_envs.size == 2
                assert np.all(np.isfinite(res6.sim_spread))
                assert np.allclose(res6.sim_wdl[0, : int(res6.num_cands[0])].sum(axis=-1), 1.0, atol=1e-4)



