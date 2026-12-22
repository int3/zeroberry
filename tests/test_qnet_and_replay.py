"""Mandatory Rung 1 unit tests: permutation invariance, zero-prior hygiene, replay masks, and ranking."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from zeroberry._lib import MoveType
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, compute_rank_score, encode_bonus_types
from zeroberry.replay import (
    InMemoryReplayDataset,
    generate_selfplay_data,
    make_greedy_exploration_policy,
    unpack_placed_mask,
)


def _permute_csr_within_envs(csr, rng: np.random.Generator):
    """Return a new CSRMovesView with moves randomly shuffled inside each env's slice."""
    offsets = csr.move_offsets.copy()
    perm = np.arange(csr.total_moves, dtype=np.int64)
    for b in range(len(offsets) - 1):
        lo, hi = int(offsets[b]), int(offsets[b + 1])
        if hi - lo > 1:
            perm[lo:hi] = lo + rng.permutation(hi - lo)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(csr.total_moves, dtype=np.int64)
    permuted = replace(
        csr,
        move_offsets=offsets,
        move_env_idx=csr.move_env_idx[perm].copy(),
        move_type=csr.move_type[perm].copy(),
        row=csr.row[perm].copy(),
        col=csr.col[perm].copy(),
        dir=csr.dir[perm].copy(),
        tiles_length=csr.tiles_length[perm].copy(),
        tiles_played=csr.tiles_played[perm].copy(),
        tiles=csr.tiles[perm].copy(),
        tile_is_blank=csr.tile_is_blank[perm].copy(),
        score=csr.score[perm].copy(),
        leave_counts=csr.leave_counts[perm].copy(),
        is_bingo=csr.is_bingo[perm].copy(),
        static_equity=(csr.static_equity[perm].copy() if csr.static_equity is not None else None),
        klv_leave_value=(
            csr.klv_leave_value[perm].copy() if csr.klv_leave_value is not None else None
        ),
    )
    return permuted, perm, inv_perm


def test_qnet_permutation_invariance_over_csr_move_order(ctx: GameContext):
    """Shuffling CSR move order within each env must yield identical Q(s, a) outputs."""
    torch.manual_seed(42)
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64)
    model = ZeroBerryQNet(
        config=mcfg,
        bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    pol = NeuralQPolicy(model=model, device="cpu", use_bf16=False, seed=0)

    with VecGameEnv(ctx, batch_size=8, num_threads=4, include_diagnostics=False) as vec:
        seeds = np.arange(700, 708, dtype=np.uint64)
        starts = np.zeros((8,), dtype=np.int32)
        vec.reset_paired(seeds, starts)
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        # Advance 3 plies so board is non-empty and played-through tiles & exchanges exist
        rng = np.random.default_rng(123)
        for _ in range(3):
            actions = np.array([int(rng.integers(0, n)) for n in csr.num_moves], dtype=np.int32)
            obs, csr = vec.step_obs_gen_csr(actions, sort_by_equity=False, sort_moves=False)

        live = obs.game_over == 0
        rank_orig, wp_orig, sp_orig = pol.score_all_moves(obs, csr, live)

        csr_perm, perm, _ = _permute_csr_within_envs(csr, rng)
        rank_perm, wp_perm, sp_perm = pol.score_all_moves(obs, csr_perm, live)

        assert np.allclose(rank_orig[perm], rank_perm, atol=1e-5, rtol=1e-5)
        assert np.allclose(wp_orig[perm], wp_perm, atol=1e-5, rtol=1e-5)
        assert np.allclose(sp_orig[perm], sp_perm, atol=1e-4, rtol=1e-4)


def test_qnet_strictly_zero_prior_ignores_klv_and_static_equity(ctx: GameContext):
    """Model forward pass & policy must never touch KLV leave values or static equity."""
    torch.manual_seed(7)
    mcfg = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64)
    model = ZeroBerryQNet(config=mcfg)
    pol = NeuralQPolicy(model=model, device="cpu", use_bf16=False, seed=0)

    with VecGameEnv(ctx, batch_size=4, num_threads=2, include_diagnostics=True) as vec:
        vec.reset_paired(np.arange(900, 904, dtype=np.uint64), np.zeros((4,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
        live = obs.game_over == 0

        r1, w1, s1 = pol.score_all_moves(obs, csr, live)

        # Poison KLV and static_equity with NaNs and huge numbers; outputs must be bit-identical
        poisoned = replace(
            csr,
            static_equity=np.full_like(csr.static_equity, np.nan),
            klv_leave_value=np.full_like(csr.klv_leave_value, 1e9),
        )
        r2, w2, s2 = pol.score_all_moves(obs, poisoned, live)
        assert np.array_equal(r1, r2)
        assert np.array_equal(w1, w2)
        assert np.array_equal(s1, s2)

        # Also verify None diagnostics work identically
        stripped = replace(csr, static_equity=None, klv_leave_value=None)
        r3, w3, s3 = pol.score_all_moves(obs, stripped, live)
        assert np.array_equal(r1, r3)


def test_compute_rank_score_blowout_tiebreak_and_monotonicity():
    """Verify expected WP ranking in normal band and spread tie-break in saturated blowouts."""
    # Construct logits with exact known win probabilities (draw logit = -50 -> P(draw) ~ 0)
    # Row 0: wp ~ 0.999, spread = +0.5 (+50 pts)
    # Row 1: wp ~ 0.999, spread = +2.5 (+250 pts)  -> should beat Row 0!
    # Row 2: wp ~ 0.95,  spread = +5.0 (+500 pts)  -> unsaturated; must lose to both Row 0 & Row 1!
    # Row 3: wp ~ 0.60,  spread = -1.0             -> unsaturated; beats Row 4 (wp ~ 0.55) despite lower spread
    # Row 4: wp ~ 0.55,  spread = +2.0
    # Row 5: wp ~ 0.001, spread = -0.5             -> saturated loss; should beat Row 6 (spread = -3.0)
    # Row 6: wp ~ 0.001, spread = -3.0
    wdl = torch.tensor(
        [
            [-6.9, -50.0, 0.0],   # wp ~ 0.999
            [-6.9, -50.0, 0.0],   # wp ~ 0.999
            [-2.944, -50.0, 0.0], # wp ~ 0.95
            [-0.405, -50.0, 0.0], # wp ~ 0.60
            [-0.201, -50.0, 0.0], # wp ~ 0.55
            [0.0, -50.0, -6.9],   # wp ~ 0.001
            [0.0, -50.0, -6.9],   # wp ~ 0.001
        ],
        dtype=torch.float32,
    )
    spread = torch.tensor([0.5, 2.5, 5.0, -1.0, 2.0, -0.5, -3.0], dtype=torch.float32)
    ranks = compute_rank_score(wdl, spread, saturation_threshold=0.94)

    assert ranks[1] > ranks[0]
    assert ranks[0] > ranks[2]
    assert ranks[2] > ranks[3] > ranks[4]
    assert ranks[4] > ranks[5] > ranks[6]


def test_replay_generation_masks_and_dataset_roundtrip(ctx: GameContext, tmp_path: Path):
    """Generate compact self-play shards and validate Rung-2 spatial masks & WDL/spread targets."""
    pol = make_greedy_exploration_policy(epsilon=0.15, exchange_boost=0.35, random_opening_plies=2, seed=7)
    summary = generate_selfplay_data(
        ctx=ctx,
        policy_fn=pol,
        out_dir=tmp_path,
        num_games=40,
        gen=0,
        worker=0,
        samples_per_game=2,
        batch_size=16,
        num_threads=4,
        shard_size=50,
        log_every_games=0,
    )
    assert summary.num_games == 40
    assert summary.num_samples == 80  # Every crossword game has >= 2 plies
    assert len(summary.shard_paths) == 2  # 50 + 30
    assert summary.exchange_rate > 0.0  # Exploration ensures exchanges are observed

    ds = InMemoryReplayDataset(summary.shard_paths, include_rung2_masks=True)
    assert len(ds) == 80
    d = ds.data

    # Validate WDL <-> spread consistency (mover's perspective)
    wdl = d["wdl"]
    sp = d["spread"]
    assert np.all((sp > 0) == (wdl == 2))
    assert np.all((sp == 0) == (wdl == 1))
    assert np.all((sp < 0) == (wdl == 0))

    # Validate my_placed_mask matches newly placed tiles count and board emptiness
    my_masks = unpack_placed_mask(d["my_placed_mask"])  # [N, 15, 15]
    opp_masks = unpack_placed_mask(d["opp_reply_mask"])
    for i in range(len(ds)):
        bt = d["board_tiles"][i].reshape(15, 15)
        m = my_masks[i]
        if d["move_type"][i] == int(MoveType.TILE_PLACEMENT):
            assert int(m.sum()) == int(d["tiles_played"][i])
            # Newly placed squares must have been empty on the pre-move board!
            assert np.all(bt[m == 1] == 0)
        else:
            assert int(m.sum()) == 0

        if d["has_opp_reply"][i] == 0:
            assert int(opp_masks[i].sum()) == 0
        else:
            # Opponent cannot place tiles on squares occupied by pre-move board OR our move
            assert np.all(bt[opp_masks[i] == 1] == 0)
            assert np.all(m[opp_masks[i] == 1] == 0)

    # Validate forward_played on a minibatch (including CUDA BF16 if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ZeroBerryQNet(
        config=ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64)
    ).to(device)
    batch = ds.get_batch_tensors(np.arange(16), device=device)
    wdl_logits, spread_pred = model.forward_played(batch)
    assert wdl_logits.shape == (16, 3)
    assert spread_pred.shape == (16,)
    assert torch.isfinite(wdl_logits).all()
    assert torch.isfinite(spread_pred).all()


def test_residual_spread_permutation_invariance_and_topk_hybrid(ctx: GameContext):
    """Residual spread skip connection must be permutation-invariant, and hybrid+top_k must return valid moves."""
    torch.manual_seed(99)
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True,
    )
    model = ZeroBerryQNet(config=mcfg)
    pol = NeuralQPolicy(model=model, device="cpu", use_bf16=False, rank_mode="hybrid", top_k=6, top_k_prob=0.5, seed=1)

    with VecGameEnv(ctx, batch_size=8, num_threads=4, include_diagnostics=False) as vec:
        vec.reset_paired(np.arange(800, 808, dtype=np.uint64), np.zeros((8,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        live = obs.game_over == 0
        r1, w1, s1 = pol.score_all_moves(obs, csr, live)
        rng = np.random.default_rng(7)
        csr_p, perm, _ = _permute_csr_within_envs(csr, rng)
        r2, w2, s2 = pol.score_all_moves(obs, csr_p, live)
        assert np.allclose(r1[perm], r2, atol=1e-5)
        assert np.allclose(w1[perm], w2, atol=1e-5)
        assert np.allclose(s1[perm], s2, atol=1e-4)

        acts = pol(obs, csr, live)
        assert np.all(acts[live] >= 0)
        assert np.all(acts[live] < csr.num_moves[live])


def test_rung2_spatial_aux_heads_unpack_masking_and_grad_balance(ctx: GameContext, tmp_path: Path):
    """Verify GPU bit-unpacking parity, empty/outcome masking, permutation invariance, and
    finite trunk gradients for the 4 Rung 2 per-square spatial auxiliary heads."""
    from zeroberry.models.qnet import compute_spatial_aux_losses, unpack_packed_mask_torch

    pol = make_greedy_exploration_policy(epsilon=0.1, exchange_boost=0.3, random_opening_plies=2, seed=5)
    summary = generate_selfplay_data(
        ctx=ctx,
        policy_fn=pol,
        out_dir=tmp_path,
        num_games=30,
        gen=0,
        worker=7,
        samples_per_game=2,
        batch_size=16,
        num_threads=4,
        shard_size=100,
        log_every_games=0,
    )
    ds = InMemoryReplayDataset(summary.shard_paths, include_rung2_masks=True)
    batch = ds.get_batch_tensors(np.arange(len(ds)), device="cpu")

    # 1. Bit-for-bit unpack parity vs NumPy unpack_placed_mask
    my_np = unpack_placed_mask(ds.data["my_placed_mask"]).reshape(len(ds), 225)
    my_pt = unpack_packed_mask_torch(batch["my_placed_mask"]).numpy()
    assert np.array_equal(my_np, my_pt)

    opp_np = unpack_placed_mask(ds.data["opp_reply_mask"]).reshape(len(ds), 225)
    opp_pt = unpack_packed_mask_torch(batch["opp_reply_mask"]).numpy()
    assert np.array_equal(opp_np, opp_pt)

    # 2. Forward with spatial aux + masked losses + finite trunk gradients
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_spatial_aux=True,
    )
    model = ZeroBerryQNet(config=mcfg)
    wdl_logits, spread_pred, spatial_logits = model.forward_played_with_aux(batch)
    assert spatial_logits.shape == (len(ds), 225, 4)

    losses = compute_spatial_aux_losses(
        spatial_logits=spatial_logits,
        board_tiles=batch["board_tiles"],
        my_placed_packed=batch["my_placed_mask"],
        opp_reply_packed=batch["opp_reply_mask"],
        has_opp_reply=batch["has_opp_reply"],
        wdl_target=batch["wdl"].long(),
    )
    assert len(losses) == 4
    trunk_w = model.blocks[-1].fc2.weight
    for l_h in losses:
        assert torch.isfinite(l_h)
        g = torch.autograd.grad(l_h, trunk_w, retain_graph=True)[0]
        assert torch.isfinite(g).all() and g.norm().item() > 0.0

    # 3. Verify occupied squares contribute zero gradient to spatial_logits
    sp_test = spatial_logits.detach().clone().requires_grad_(True)
    l_sum = sum(
        compute_spatial_aux_losses(
            sp_test, batch["board_tiles"], batch["my_placed_mask"],
            batch["opp_reply_mask"], batch["has_opp_reply"], batch["wdl"].long()
        )
    )
    l_sum.backward()
    occ = batch["board_tiles"].reshape(len(ds), 225) > 0
    assert torch.all(sp_test.grad[occ] == 0.0)


def test_transpose_augmentation_pack_involution_and_tta_symmetry(ctx: GameContext, tmp_path: Path):
    """Verify bit-packing round-trip, batch transpose involution, and exact TTA symmetry on real boards."""
    from dataclasses import replace

    from zeroberry.models.qnet import (
        compute_opp_reply_score_loss,
        get_transpose_sq_perm,
        pack_mask_torch,
        transpose_batch_torch,
        unpack_packed_mask_torch,
    )

    pol_g = make_greedy_exploration_policy(epsilon=0.1, exchange_boost=0.3, random_opening_plies=2, seed=11)
    summary = generate_selfplay_data(
        ctx=ctx,
        policy_fn=pol_g,
        out_dir=tmp_path,
        num_games=20,
        gen=0,
        worker=8,
        samples_per_game=2,
        batch_size=8,
        num_threads=4,
        shard_size=100,
        log_every_games=0,
    )
    ds = InMemoryReplayDataset(summary.shard_paths, include_rung2_masks=True)
    batch = ds.get_batch_tensors(np.arange(len(ds)), device="cpu")

    # 1. Exact bit-packing round-trip
    for key in ("my_placed_mask", "opp_reply_mask"):
        repacked = pack_mask_torch(unpack_packed_mask_torch(batch[key]))
        assert torch.equal(repacked, batch[key])

    # 2. Exact involution on random 50% mask + spatial mask / move placement consistency
    mask = torch.arange(len(ds)) % 2 == 0
    b_t = transpose_batch_torch(batch, mask)
    b_tt = transpose_batch_torch(b_t, mask)
    for k in batch:
        assert torch.equal(b_tt[k], batch[k]), f"Involution failed for key {k}"

    # Verify transposed my_placed_mask matches transposed (row, col, dir, tiles)
    my_bits_t = unpack_packed_mask_torch(b_t["my_placed_mask"]).numpy().reshape(-1, 15, 15)
    for i in range(len(ds)):
        if int(b_t["move_type"][i]) == 0:
            r0 = int(b_t["row"][i])
            c0 = int(b_t["col"][i])
            d0 = int(b_t["dir"][i])
            tiles_i = b_t["tiles"][i].numpy()
            expected = np.zeros((15, 15), dtype=np.float32)
            for k in range(15):
                if tiles_i[k] != 0:
                    expected[r0 + k * d0, c0 + k * (1 - d0)] = 1.0
            assert np.array_equal(my_bits_t[i], expected)

    # 3. Verify TTA policy is strictly invariant under board+move main-diagonal transpose
    torch.manual_seed(123)
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_spatial_aux=True, use_opp_reply_aux=True,
    )
    model = ZeroBerryQNet(config=mcfg)
    tta_pol = NeuralQPolicy(model=model, device="cpu", use_bf16=False, rank_mode="hybrid", tta_transpose=True, seed=0)

    # Advance a real game batch 8 plies so boards are richly asymmetric
    with VecGameEnv(ctx, batch_size=6, num_threads=4, include_diagnostics=False) as vec:
        vec.reset_paired(np.arange(1200, 1206, dtype=np.uint64), np.zeros((6,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        for _ in range(8):
            live = obs.game_over == 0
            acts = pol_g(obs, csr, live)
            obs, csr = vec.step_obs_gen_csr(move_indices=acts, sort_by_equity=False, sort_moves=False)
        live = obs.game_over == 0
        assert np.any(live)

        r1, w1, s1 = tta_pol.score_all_moves(obs, csr, live)

        # Build transposed ObsView and CSRMovesView in NumPy
        perm_np = get_transpose_sq_perm("cpu").numpy()
        obs_t = replace(
            obs,
            board_tiles=obs.board_tiles.reshape(-1, 225)[:, perm_np].reshape(-1, 15, 15).copy(),
            board_is_blank=obs.board_is_blank.reshape(-1, 225)[:, perm_np].reshape(-1, 15, 15).copy(),
            cross_sets=obs.cross_sets.reshape(-1, 225, 2)[:, perm_np, ::-1].reshape(-1, 15, 15, 2).copy(),
            cross_scores=obs.cross_scores.reshape(-1, 225, 2)[:, perm_np, ::-1].reshape(-1, 15, 15, 2).copy(),
            anchors=obs.anchors.reshape(-1, 225, 2)[:, perm_np, ::-1].reshape(-1, 15, 15, 2).copy(),
        )
        is_pl = csr.move_type == 0
        csr_t = replace(
            csr,
            row=np.where(is_pl, csr.col, csr.row).copy(),
            col=np.where(is_pl, csr.row, csr.col).copy(),
            dir=np.where(is_pl, 1 - csr.dir, csr.dir).copy(),
        )
        r2, w2, s2 = tta_pol.score_all_moves(obs_t, csr_t, live)
        assert np.allclose(r1, r2, atol=1e-5)
        assert np.allclose(w1, w2, atol=1e-5)
        assert np.allclose(s1, s2, atol=1e-4)

        # Semantic check (independent of model): every legal placement in the transposed frame
        # must place new tiles on empty squares whose transposed cross_sets[r, c, dir_t] allow
        # the placed letter, play through occupied squares, and hit >= 1 anchor in dir_t.
        checked_placements = 0
        for env_i in np.flatnonzero(live):
            lo, hi = int(csr_t.move_offsets[env_i]), int(csr_t.move_offsets[env_i + 1])
            bt_env = obs_t.board_tiles[env_i]
            cs_env = obs_t.cross_sets[env_i]
            anc_env = obs_t.anchors[env_i]
            for f_i in range(lo, hi):
                if int(csr_t.move_type[f_i]) != 0:
                    continue
                r0, c0, d0 = int(csr_t.row[f_i]), int(csr_t.col[f_i]), int(csr_t.dir[f_i])
                tlen = int(csr_t.tiles_length[f_i])
                hit_anchor = False
                for k in range(tlen):
                    rr = r0 + k * d0
                    cc = c0 + k * (1 - d0)
                    letter = int(csr_t.tiles[f_i, k])
                    if anc_env[rr, cc, d0] != 0:
                        hit_anchor = True
                    if letter == 0:
                        assert bt_env[rr, cc] != 0
                    else:
                        assert bt_env[rr, cc] == 0
                        assert (int(cs_env[rr, cc, d0]) & (1 << letter)) != 0
                assert hit_anchor
                checked_placements += 1
        assert checked_placements > 50

    # 4. Verify move-conditioned opp_reply_score_head forward & finite Q-head gradient
    wdl_l, sp_p, sp_aux, opp_p = model.forward_played_full_aux(b_t)
    assert sp_aux is not None and opp_p is not None
    assert opp_p.shape == (len(ds),)
    l_opp_sc = compute_opp_reply_score_loss(opp_p, b_t["opp_reply_score"], b_t["has_opp_reply"])
    assert torch.isfinite(l_opp_sc)
    g_q = torch.autograd.grad(l_opp_sc, model.q_fc2.weight, retain_graph=True)[0]
    assert torch.isfinite(g_q).all() and g_q.norm().item() > 0.0


def test_move_perimeter_pooling_invariance_symmetry_and_zero_init_warmstart(ctx: GameContext):
    """Verify use_move_perimeter=True is permutation-invariant, main-diagonal transpose
    symmetric under TTA, receives finite gradients, and matches base Q identically at step 0
    when zero-init warm-started from a non-perimeter model."""
    from dataclasses import replace

    from zeroberry.models.qnet import get_transpose_sq_perm

    torch.manual_seed(77)
    base_cfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_spatial_aux=True, use_opp_reply_aux=True,
        use_move_perimeter=False,
    )
    perim_cfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_spatial_aux=True, use_opp_reply_aux=True,
        use_move_perimeter=True,
    )
    base_m = ZeroBerryQNet(config=base_cfg).eval()
    perim_m = ZeroBerryQNet(config=perim_cfg).eval()

    # Zero-init warm-start from base_m into perim_m -> must produce identical scores at step 0!
    sd = dict(base_m.state_dict())
    old_w = sd["q_move_fc1.weight"]
    split = 2 * perim_cfg.d_sq_proj
    sd["q_move_fc1.weight"] = torch.cat(
        [old_w[:, :split], torch.zeros((old_w.shape[0], split), dtype=old_w.dtype), old_w[:, split:]],
        dim=1,
    )
    perim_m.load_state_dict(sd, strict=False)

    pol_g = make_greedy_exploration_policy(epsilon=0.1, exchange_boost=0.2, random_opening_plies=2, seed=9)
    with VecGameEnv(ctx, batch_size=6, num_threads=4, include_diagnostics=False) as vec:
        vec.reset_paired(np.arange(1500, 1506, dtype=np.uint64), np.zeros((6,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        for _ in range(8):
            live = obs.game_over == 0
            acts = pol_g(obs, csr, live)
            obs, csr = vec.step_obs_gen_csr(move_indices=acts, sort_by_equity=False, sort_moves=False)
        live = obs.game_over == 0
        assert np.any(live)

        base_pol = NeuralQPolicy(model=base_m, device="cpu", use_bf16=False, rank_mode="hybrid")
        perim_pol0 = NeuralQPolicy(model=perim_m, device="cpu", use_bf16=False, rank_mode="hybrid")
        r0, w0, s0 = base_pol.score_all_moves(obs, csr, live)
        rp0, wp0, sp0 = perim_pol0.score_all_moves(obs, csr, live)
        assert np.allclose(r0, rp0, atol=1e-5)
        assert np.allclose(w0, wp0, atol=1e-5)
        assert np.allclose(s0, sp0, atol=1e-4)

        # Now test randomly initialized perimeter model for permutation invariance + TTA symmetry
        perim_rand = ZeroBerryQNet(config=perim_cfg).eval()
        pol_tta = NeuralQPolicy(
            model=perim_rand, device="cpu", use_bf16=False, rank_mode="hybrid", tta_transpose=True
        )
        r1, w1, s1 = pol_tta.score_all_moves(obs, csr, live)

        # Permutation invariance
        rng = np.random.default_rng(19)
        csr_p, perm, _ = _permute_csr_within_envs(csr, rng)
        r_perm, w_perm, s_perm = pol_tta.score_all_moves(obs, csr_p, live)
        assert np.allclose(r1[perm], r_perm, atol=1e-5)
        assert np.allclose(w1[perm], w_perm, atol=1e-5)
        assert np.allclose(s1[perm], s_perm, atol=1e-4)

        # Transpose TTA exact symmetry
        perm_np = get_transpose_sq_perm("cpu").numpy()
        obs_t = replace(
            obs,
            board_tiles=obs.board_tiles.reshape(-1, 225)[:, perm_np].reshape(-1, 15, 15).copy(),
            board_is_blank=obs.board_is_blank.reshape(-1, 225)[:, perm_np].reshape(-1, 15, 15).copy(),
            cross_sets=obs.cross_sets.reshape(-1, 225, 2)[:, perm_np, ::-1].reshape(-1, 15, 15, 2).copy(),
            cross_scores=obs.cross_scores.reshape(-1, 225, 2)[:, perm_np, ::-1].reshape(-1, 15, 15, 2).copy(),
            anchors=obs.anchors.reshape(-1, 225, 2)[:, perm_np, ::-1].reshape(-1, 15, 15, 2).copy(),
        )
        is_pl = csr.move_type == 0
        csr_t = replace(
            csr,
            row=np.where(is_pl, csr.col, csr.row).copy(),
            col=np.where(is_pl, csr.row, csr.col).copy(),
            dir=np.where(is_pl, 1 - csr.dir, csr.dir).copy(),
        )
        r2, w2, s2 = pol_tta.score_all_moves(obs_t, csr_t, live)
        assert np.allclose(r1, r2, atol=1e-5)
        assert np.allclose(w1, w2, atol=1e-5)
        assert np.allclose(s1, s2, atol=1e-4)

        # Direct non-TTA geometric equivariance test: feed transposed (sq_q, sq_perim, board_empty)
        # + transposed (row, col, dir) into _score_moves_chunk -> must match original identically
        # (ignoring only the explicit dir==1 scalar by zeroing its column in q_move_fc1 for this check).
        with torch.no_grad():
            le_eq = np.flatnonzero(live)
            b_n = le_eq.size
            perm_t = get_transpose_sq_perm("cpu")
            cls_fake = torch.randn((b_n, perim_cfg.d_q_hidden))
            sq_q_fake = torch.randn((b_n, 225, perim_cfg.d_sq_proj))
            sq_p_fake = torch.randn((b_n, 225, perim_cfg.d_sq_proj))
            tc_fake = torch.randn((b_n, 27, perim_cfg.d_leave_ctx))
            b_emp = torch.from_numpy(obs.board_tiles[le_eq].reshape(b_n, 225) == 0)
            # Temporarily zero the last scalar weight (is_vertical indicator) to test pure square+perimeter geometry
            saved_col = perim_rand.q_move_fc1.weight[:, -1].clone()
            perim_rand.q_move_fc1.weight[:, -1].zero_()
            try:
                ei_t = torch.from_numpy(csr.move_env_idx).long()
                mt_t = torch.from_numpy(csr.move_type)
                rw_t = torch.from_numpy(csr.row)
                cl_t = torch.from_numpy(csr.col)
                dr_t = torch.from_numpy(csr.dir)
                tl_t = torch.from_numpy(csr.tiles_length)
                tp_t = torch.from_numpy(csr.tiles_played)
                ti_t = torch.from_numpy(csr.tiles)
                tb_t = torch.from_numpy(csr.tile_is_blank)
                sc_t = torch.from_numpy(csr.score)
                lv_t = torch.from_numpy(csr.leave_counts)
                bg_t = torch.from_numpy(csr.is_bingo)
                lead_t = torch.from_numpy((obs.my_score[le_eq] - obs.opp_score[le_eq]).astype(np.float32))
                w_a, s_a = perim_rand._score_moves_chunk(
                    cls_fake, sq_q_fake, tc_fake, ei_t, mt_t, rw_t, cl_t, dr_t,
                    tl_t, tp_t, ti_t, tb_t, sc_t, lv_t, bg_t,
                    cur_lead=lead_t, sq_perim=sq_p_fake, board_empty=b_emp,
                )
                is_p_t = mt_t == 0
                w_b, s_b = perim_rand._score_moves_chunk(
                    cls_fake, sq_q_fake[:, perm_t], tc_fake, ei_t, mt_t,
                    torch.where(is_p_t, cl_t, rw_t),
                    torch.where(is_p_t, rw_t, cl_t),
                    torch.where(is_p_t, 1 - dr_t, dr_t),
                    tl_t, tp_t, ti_t, tb_t, sc_t, lv_t, bg_t,
                    cur_lead=lead_t, sq_perim=sq_p_fake[:, perm_t], board_empty=b_emp[:, perm_t],
                )
                assert torch.allclose(w_a, w_b, atol=1e-5)
                assert torch.allclose(s_a, s_b, atol=1e-5)
            finally:
                perim_rand.q_move_fc1.weight[:, -1].copy_(saved_col)

        # Verify finite gradients into sq_perim_proj and perim_tile_emb on actual tile placements
        perim_rand.train()
        le = np.flatnonzero(live)
        sel_flat = np.array(
            [
                int(csr.move_offsets[e])
                + int(np.argmax(csr.score[int(csr.move_offsets[e]) : int(csr.move_offsets[e + 1])]))
                for e in le
            ],
            dtype=np.int64,
        )
        assert np.all(csr.move_type[sel_flat] == 0)
        b_dict = {
            "board_tiles": torch.from_numpy(obs.board_tiles[le].reshape(le.size, 225).copy()),
            "board_is_blank": torch.from_numpy(obs.board_is_blank[le].reshape(le.size, 225).copy()),
            "cross_sets": torch.from_numpy(obs.cross_sets[le].reshape(le.size, 225, 2).astype(np.int32)),
            "cross_scores": torch.from_numpy(obs.cross_scores[le].reshape(le.size, 225, 2).copy()),
            "anchors": torch.from_numpy(obs.anchors[le].reshape(le.size, 225, 2).copy()),
            "my_rack": torch.from_numpy(obs.my_rack[le].copy()),
            "unseen_counts": torch.from_numpy(obs.unseen_counts[le].copy()),
            "scalars": torch.from_numpy(obs.scalars[le, :6].copy()),
            "move_type": torch.from_numpy(csr.move_type[sel_flat].copy()),
            "row": torch.from_numpy(csr.row[sel_flat].copy()),
            "col": torch.from_numpy(csr.col[sel_flat].copy()),
            "dir": torch.from_numpy(csr.dir[sel_flat].copy()),
            "tiles_length": torch.from_numpy(csr.tiles_length[sel_flat].copy()),
            "tiles_played": torch.from_numpy(csr.tiles_played[sel_flat].copy()),
            "tiles": torch.from_numpy(csr.tiles[sel_flat].copy()),
            "tile_is_blank": torch.from_numpy(csr.tile_is_blank[sel_flat].copy()),
            "score": torch.from_numpy(csr.score[sel_flat].copy()),
            "leave_counts": torch.from_numpy(csr.leave_counts[sel_flat].copy()),
            "is_bingo": torch.from_numpy(csr.is_bingo[sel_flat].copy()),
        }
        wl, sp, _, _ = perim_rand.forward_played_full_aux(b_dict)
        (wl.sum() + sp.sum()).backward()
        assert perim_rand.sq_perim_proj is not None and perim_rand.sq_perim_proj.weight.grad is not None
        assert perim_rand.sq_perim_proj.weight.grad.norm().item() > 0.0
        assert perim_rand.perim_tile_emb is not None and perim_rand.perim_tile_emb.weight.grad is not None
        assert perim_rand.perim_tile_emb.weight.grad.norm().item() > 0.0


def test_sq_tile_interaction_warmstart_binding_and_ddp_sharding(ctx: GameContext, tmp_path: Path):
    """Verify ZeroBerryQNet multiplicative square-letter interaction:
    1) Exact zero-init warm-start parity vs non-interaction model.
    2) Non-zero interaction distinguishes swapped letters on identical squares.
    3) Exact legal-move permutation invariance.
    4) InMemoryReplayDataset DDP rank-sharding covers 100% of samples disjointly."""
    torch.manual_seed(77)
    base_cfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_spatial_aux=True, use_opp_reply_aux=True,
        use_sq_tile_interaction=False,
    )
    inter_cfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_spatial_aux=True, use_opp_reply_aux=True,
        use_sq_tile_interaction=True, d_sq_interact=16,
    )
    base_m = ZeroBerryQNet(config=base_cfg).eval()
    inter_m = ZeroBerryQNet(config=inter_cfg).eval()
    incompat = inter_m.load_state_dict(base_m.state_dict(), strict=False)
    assert not incompat.unexpected_keys
    assert set(incompat.missing_keys) == {
        "sq_inter_proj.weight", "tile_inter_proj.weight", "sq_inter_out.weight"
    }

    pol_g = make_greedy_exploration_policy(epsilon=0.1, exchange_boost=0.2, random_opening_plies=2, seed=5)
    summary = generate_selfplay_data(
        ctx=ctx, policy_fn=pol_g, out_dir=tmp_path, num_games=15, gen=0, worker=7,
        samples_per_game=2, batch_size=6, num_threads=4, shard_size=100, log_every_games=0,
    )
    ds_all = InMemoryReplayDataset(summary.shard_paths, include_rung2_masks=True)
    # DDP rank-sharding check across world_size=3
    rank_sets = []
    for r in range(3):
        ds_r = InMemoryReplayDataset(summary.shard_paths, include_rung2_masks=True, rank=r, world_size=3)
        assert ds_r.global_num_samples == len(ds_all)
        rank_sets.append(ds_r)
    assert sum(len(d) for d in rank_sets) == len(ds_all)
    for r, ds_r in enumerate(rank_sets):
        expected_scores = ds_all.data["score"][r::3]
        assert np.array_equal(ds_r.data["score"], expected_scores)

    batch = ds_all.get_batch_tensors(np.arange(min(16, len(ds_all))), device="cpu")
    with torch.no_grad():
        w0, s0, _, o0 = base_m.forward_played_full_aux(batch)
        w1, s1, _, o1 = inter_m.forward_played_full_aux(batch)
        assert torch.allclose(w0, w1, atol=1e-6)
        assert torch.allclose(s0, s1, atol=1e-6)
        assert o0 is not None and o1 is not None and torch.allclose(o0, o1, atol=1e-6)

        # Enable non-zero sq_inter_out and test swapped-letter sensitivity on identical squares
        assert inter_m.sq_inter_out is not None
        torch.nn.init.normal_(inter_m.sq_inter_out.weight, std=0.2)
        b_swap_a = {k: v[:1].clone() for k, v in batch.items()}
        b_swap_b = {k: v[:1].clone() for k, v in batch.items()}
        for b_s, t_pair in ((b_swap_a, (1, 20)), (b_swap_b, (20, 1))):
            b_s["move_type"].fill_(0)
            b_s["row"].fill_(7)
            b_s["col"].fill_(7)
            b_s["dir"].fill_(0)
            b_s["tiles_length"].fill_(2)
            b_s["tiles_played"].fill_(2)
            b_s["tiles"].zero_()
            b_s["tiles"][0, 0] = t_pair[0]
            b_s["tiles"][0, 1] = t_pair[1]
            b_s["tile_is_blank"].zero_()
            b_s["score"].fill_(10)
            b_s["is_bingo"].fill_(0)
        _, sa, _, _ = inter_m.forward_played_full_aux(b_swap_a)
        _, sb, _, _ = inter_m.forward_played_full_aux(b_swap_b)
        assert not torch.allclose(sa, sb, atol=1e-5), "Square-letter interaction failed to distinguish swapped letters!"

        # Check gradients flow into interaction projections
    inter_m.train()
    wl, sp, _, _ = inter_m.forward_played_full_aux(batch)
    (wl.sum() + sp.sum()).backward()
    assert inter_m.sq_inter_proj is not None and inter_m.sq_inter_proj.weight.grad is not None
    assert inter_m.sq_inter_proj.weight.grad.norm().item() > 0.0
    assert inter_m.tile_inter_proj is not None and inter_m.tile_inter_proj.weight.grad is not None
    assert inter_m.tile_inter_proj.weight.grad.norm().item() > 0.0


def test_score_moves_chunk_empty_and_trimmed_parity(ctx: GameContext):
    """Verify `_score_moves_chunk` handles empty chunks (`t_n == 0`) and matches untrimmed outputs when sliced."""
    from zeroberry._lib import Policy

    for use_perim in (False, True):
        cfg = ModelConfig(
            d_model=64, n_heads=4, n_layers=2, d_ff=128,
            d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
            residual_spread=True, use_sq_tile_interaction=True, d_sq_interact=16,
            use_move_perimeter=use_perim,
        )
        m = ZeroBerryQNet(config=cfg).eval()
        with torch.inference_mode():
            cls_h, sq_q, tile_ctx, sq_perim, board_empty = m.encode_board_with_perim(
                board_tiles=torch.zeros((2, 225), dtype=torch.uint8),
                board_is_blank=torch.zeros((2, 225), dtype=torch.uint8),
                cross_sets=torch.zeros((2, 225, 2), dtype=torch.int32),
                cross_scores=torch.zeros((2, 225, 2), dtype=torch.int16),
                anchors=torch.zeros((2, 225, 2), dtype=torch.uint8),
                my_rack=torch.zeros((2, 27), dtype=torch.uint8),
                unseen_counts=torch.ones((2, 27), dtype=torch.uint8),
                scalars=torch.zeros((2, 6), dtype=torch.int16),
            )
            empty_i = torch.empty((0,), dtype=torch.long)
            w0, s0 = m._score_moves_chunk(
                cls_h, sq_q, tile_ctx,
                empty_i, empty_i, empty_i, empty_i, empty_i, empty_i, empty_i,
                torch.empty((0, 15), dtype=torch.long),
                torch.empty((0, 15), dtype=torch.long),
                torch.empty((0,), dtype=torch.int16),
                torch.empty((0, 27), dtype=torch.uint8),
                torch.empty((0,), dtype=torch.uint8),
                cur_lead=torch.zeros((2,), dtype=torch.float32),
                sq_perim=sq_perim,
                board_empty=board_empty,
            )
            assert w0.shape == (0, 3) and s0.shape == (0,)

    # Real midgame moves (placements, play-throughs, exchanges, passes): verify padding invariant & trimmed parity.
    cfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        residual_spread=True, use_sq_tile_interaction=True, d_sq_interact=16,
    )
    m = ZeroBerryQNet(config=cfg).eval()
    assert m.sq_inter_out is not None
    torch.nn.init.normal_(m.sq_inter_out.weight, std=0.2)
    with VecGameEnv(ctx, batch_size=8, num_threads=2) as vec:
        vec.reset_paired(np.arange(9001, 9009, dtype=np.uint64), np.zeros((8,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        for _ in range(5):
            acts = np.array(
                [int(np.argmax(csr.score[csr.move_offsets[i] : csr.move_offsets[i + 1]])) for i in range(8)],
                dtype=np.int32,
            )
            obs, csr = vec.step_obs_gen_csr(acts, auto_reply_policy=Policy.NONE, sort_by_equity=False, sort_moves=False)
        pos_idx = np.arange(15)[None, :]
        assert not np.any((pos_idx >= csr.tiles_length[:, None]) & (csr.tiles > 0))
        assert not np.any((pos_idx >= csr.tiles_length[:, None]) & (csr.tile_is_blank > 0))
        max_ml = max(1, min(15, int(csr.tiles_length.max())))
        assert max_ml < 15

        with torch.inference_mode():
            cls_h, sq_q, tile_ctx, _, _ = m.encode_board_with_perim(
                torch.from_numpy(obs.board_tiles).reshape(8, 225),
                torch.from_numpy(obs.board_is_blank).reshape(8, 225),
                torch.from_numpy(obs.cross_sets.astype(np.int32, copy=False)).reshape(8, 225, 2),
                torch.from_numpy(obs.cross_scores).reshape(8, 225, 2),
                torch.from_numpy(obs.anchors).reshape(8, 225, 2),
                torch.from_numpy(obs.my_rack),
                torch.from_numpy(obs.unseen_counts),
                torch.from_numpy(obs.scalars[:, :6]),
            )
            cur_lead = torch.from_numpy((obs.my_score - obs.opp_score).astype(np.float32))
            common = (
                cls_h, sq_q, tile_ctx,
                torch.from_numpy(csr.move_env_idx),
                torch.from_numpy(csr.move_type),
                torch.from_numpy(csr.row),
                torch.from_numpy(csr.col),
                torch.from_numpy(csr.dir),
                torch.from_numpy(csr.tiles_length),
                torch.from_numpy(csr.tiles_played),
                torch.from_numpy(csr.tiles),
                torch.from_numpy(csr.tile_is_blank),
                torch.from_numpy(csr.score),
                torch.from_numpy(csr.leave_counts),
                torch.from_numpy(csr.is_bingo),
            )
            w_full, s_full = m._score_moves_chunk(*common, cur_lead=cur_lead, max_move_len=None)
            w_trim, s_trim = m._score_moves_chunk(*common, cur_lead=cur_lead, max_move_len=max_ml)
            assert torch.allclose(w_full, w_trim, atol=1e-6)
            assert torch.allclose(s_full, s_trim, atol=1e-6)


def test_coarse_q_head_permutation_invariance_optin_isolation_and_pass_retention(ctx: GameContext):
    """Verify A2 CoarseQHead: exact opt-in isolation, permutation invariance of logits & survivors,
    pass force-retention, skewed blank-board CSR top-K, and zero-prior hygiene."""
    from zeroberry.models.qnet import CoarseQHead, select_coarse_topk

    torch.manual_seed(101)
    mcfg = ModelConfig(
        d_model=64, n_heads=4, n_layers=2, d_ff=128,
        d_sq_proj=32, d_leave_static=32, d_leave_ctx=16, d_q_hidden=64,
        use_sq_tile_interaction=True,
    )
    model = ZeroBerryQNet(
        config=mcfg,
        bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    coarse = CoarseQHead(d_q_hidden=64, d_sq=32, d_tc=16, r_sq=8, n_lv=4, d_h=16)
    pol_plain = NeuralQPolicy(model=model, device="cpu", use_bf16=False, seed=0, tie_tol=0.0)
    pol_a2 = NeuralQPolicy(
        model=model, device="cpu", use_bf16=False, seed=0, tie_tol=0.0,
        coarse_head=coarse, coarse_filter_k=16,
    )

    with VecGameEnv(ctx, batch_size=6, num_threads=2, include_diagnostics=False) as vec:
        vec.reset_paired(np.arange(9200, 9206, dtype=np.uint64), np.zeros((6,), dtype=np.int32))
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
        rng = np.random.default_rng(77)
        for _ in range(4):
            acts = np.array([int(rng.integers(0, max(1, n))) for n in csr.num_moves], dtype=np.int32)
            obs, csr = vec.step_obs_gen_csr(acts, sort_by_equity=False, sort_moves=False)
        live = obs.game_over == 0

        # 1) Strict opt-in isolation: default use_coarse_filter=False is bit-identical to plain Q!
        r_plain, w_plain, s_plain = pol_plain.score_all_moves(obs, csr, live)
        r_iso, w_iso, s_iso = pol_a2.score_all_moves(obs, csr, live, use_coarse_filter=False)
        assert np.array_equal(r_plain, r_iso)
        assert np.array_equal(w_plain, w_iso)
        assert np.array_equal(s_plain, s_iso)

        # 2) Coarse filter retains exact Q11-S scores on survivors, masks pruned moves to -1e9,
        #    and ALWAYS retains legal pass (move_type == 2)!
        r_c, w_c, s_c = pol_a2.score_all_moves(obs, csr, live, use_coarse_filter=True)
        surv = r_c > -1e8
        assert np.any(surv)
        assert np.allclose(r_c[surv], r_plain[surv], atol=1e-5)
        assert np.allclose(w_c[surv], w_plain[surv], atol=1e-5)
        assert np.allclose(s_c[surv], s_plain[surv], atol=1e-4)
        pass_mask = csr.move_type == 2
        assert np.all(surv[pass_mask]), "Legal pass was pruned by CoarseQHead!"

        # 3) Exact permutation invariance of BOTH coarse-filtered scores AND survivor identities!
        csr_perm, perm, _ = _permute_csr_within_envs(csr, rng)
        r_cp, w_cp, s_cp = pol_a2.score_all_moves(obs, csr_perm, live, use_coarse_filter=True)
        surv_p = r_cp > -1e8
        assert np.array_equal(surv[perm], surv_p), "Survivor set changed under move permutation!"
        assert np.allclose(r_c[perm][surv_p], r_cp[surv_p], atol=1e-5)
        assert np.allclose(w_c[perm][surv_p], w_cp[surv_p], atol=1e-5)

        # 4) select_coarse_topk handles skewed board counts (1 huge board + tiny boards + <K boards)
        scores_skew = torch.arange(520, dtype=torch.float32)
        env_skew = torch.cat([
            torch.full((500,), 0, dtype=torch.long),
            torch.full((5,), 1, dtype=torch.long),
            torch.full((15,), 3, dtype=torch.long),  # env 2 has 0 moves!
        ])
        sel_skew = select_coarse_topk(scores_skew, env_skew, b_cnt=4, k=10)
        assert int(sel_skew.numel()) == 10 + 5 + 10
        assert set(sel_skew.tolist()) == set(range(490, 500)) | set(range(500, 505)) | set(range(510, 520))

        # 5) bag==0 safety guard: CoarseQHead (trained on bag>=1) must fall back to exact Q when bag==0!
        sc_b0 = obs.scalars.copy()
        sc_b0[:, 2] = 0
        obs_bag0 = replace(obs, scalars=sc_b0)
        r_p0, w_p0, _ = pol_plain.score_all_moves(obs_bag0, csr, live)
        r_b0, w_b0, _ = pol_a2.score_all_moves(obs_bag0, csr, live, use_coarse_filter=True)
        assert np.array_equal(r_b0, r_p0)
        assert np.array_equal(w_b0, w_p0)








