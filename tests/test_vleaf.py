"""Unit tests for board-cached late-fusion ZeroBerryCachedVLeaf."""

from __future__ import annotations

import numpy as np
import torch

from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.vleaf import CachedVLeafConfig, ZeroBerryCachedVLeaf, sample_crn_world_racks


def _make_dummy_inputs(n: int = 4, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return dict(
        board_tiles=torch.randint(0, 27, (n, 225), generator=g),
        board_is_blank=torch.randint(0, 2, (n, 225), generator=g, dtype=torch.uint8),
        cross_sets=torch.randint(0, 1 << 26, (n, 225, 2), generator=g, dtype=torch.int32),
        cross_scores=torch.randint(0, 20, (n, 225, 2), generator=g, dtype=torch.int16),
        anchors=torch.randint(0, 2, (n, 225, 2), generator=g, dtype=torch.uint8),
        newly_placed=torch.randint(0, 2, (n, 225), generator=g, dtype=torch.uint8),
        leave_counts=torch.randint(0, 2, (n, 27), generator=g, dtype=torch.uint8),
        unseen_counts=torch.randint(1, 5, (n, 27), generator=g, dtype=torch.uint8),
        pre_scalars=torch.tensor([[150, 140, 40, 7, 0, 10]] * n, dtype=torch.int16),
        move_type=torch.zeros((n,), dtype=torch.uint8),
        move_score=torch.randint(10, 40, (n,), generator=g, dtype=torch.int16),
        tiles_played=torch.randint(1, 7, (n,), generator=g, dtype=torch.uint8),
        is_bingo=torch.zeros((n,), dtype=torch.uint8),
    )


def test_forward_with_tokens_matches_forward():
    as_net = ZeroBerryASNet(
        AfterstateModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_head_hidden=64, use_playable_cs=True)
    ).eval()
    inp = _make_dummy_inputs(4, seed=1)
    with torch.no_grad():
        w1, s1, _ = as_net(**inp)
        tout = as_net.forward_with_tokens(**inp)
    assert torch.allclose(w1, tout["base_wdl_logits"], atol=1e-5)
    assert torch.allclose(s1, tout["base_spread_pred"], atol=1e-5)


def test_cached_vleaf_zero_init_parity_and_batch_invariance():
    as_net = ZeroBerryASNet(
        AfterstateModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_head_hidden=64, use_playable_cs=True)
    ).eval()
    vleaf = ZeroBerryCachedVLeaf(
        CachedVLeafConfig(d_trunk=64, d_leaf=32, n_heads=4, n_layers=2, d_ff=64)
    ).eval()
    inp = _make_dummy_inputs(3, seed=2)
    g = torch.Generator().manual_seed(3)
    opp_r = torch.randint(0, 2, (3, 16, 27), generator=g, dtype=torch.uint8)
    my_r = torch.randint(0, 2, (3, 16, 27), generator=g, dtype=torch.uint8)

    with torch.no_grad():
        tout = as_net.forward_with_tokens(**inp)
        cache = vleaf.encode_cache(tout)
        w_mr, s_mr, _ = vleaf.score_worlds(cache, opp_r, my_r)

    # Zero-init heads must match frozen base AS bit-identically across all R worlds
    assert torch.allclose(w_mr, tout["base_wdl_logits"].unsqueeze(1).expand_as(w_mr), atol=1e-6)
    assert torch.allclose(s_mr, tout["base_spread_pred"].unsqueeze(1).expand_as(s_mr), atol=1e-6)

    # Perturb residual heads and verify R=16 batched matches R=1 per-world exactly (zero cross-world bleed!)
    with torch.no_grad():
        vleaf.delta_wdl_head.weight.normal_(0.0, 0.1)
        vleaf.delta_spread_head.weight.normal_(0.0, 0.1)
        w_bat, s_bat, o_bat = vleaf.score_worlds(cache, opp_r, my_r)
        for r_i in (0, 7, 15):
            w_one, s_one, o_one = vleaf.score_worlds(cache, opp_r[:, r_i : r_i + 1], my_r[:, r_i : r_i + 1])
            assert torch.allclose(w_bat[:, r_i], w_one[:, 0], atol=1e-5)
            assert torch.allclose(s_bat[:, r_i], s_one[:, 0], atol=1e-5)
            assert o_bat is not None and o_one is not None
            assert torch.allclose(o_bat[:, r_i], o_one[:, 0], atol=1e-5)


def test_sample_crn_world_racks_invariants():
    unseen = np.zeros(27, dtype=np.uint8)
    unseen[1:16] = 2  # 30 unseen tiles = 23 bag + 7 opp rack
    cand_mt = np.array([0, 0, 1, 2], dtype=np.uint8)
    cand_tp = np.array([4, 7, 3, 0], dtype=np.uint8)
    cand_lv = np.zeros((4, 27), dtype=np.uint8)
    cand_lv[0, 1] = 3
    cand_lv[2, 2] = 4
    cand_lv[3, 3] = 7
    seeds = np.arange(10, 42, dtype=np.uint64)

    # Uniform worlds
    opp_mr, my_mr = sample_crn_world_racks(unseen, 23, 7, cand_mt, cand_tp, cand_lv, seeds)
    assert opp_mr.shape == (4, 32, 27) and my_mr.shape == (4, 32, 27)
    assert np.all(opp_mr.sum(axis=-1) == 7)
    assert np.all(my_mr.sum(axis=-1) == 7)
    # CRN: opponent rack identical across all candidates in each world
    for m in range(1, 4):
        assert np.array_equal(opp_mr[0], opp_mr[m])
    # Drawn + opp_rack never exceeds unseen pool
    drawn = my_mr.astype(np.int32) - cand_lv[:, None, :].astype(np.int32)
    assert np.all(drawn >= 0)
    assert np.all(drawn + opp_mr.astype(np.int32) <= unseen[None, None, :].astype(np.int32))

    # Belief worlds with opp_leave and opp_exch
    lv_b = np.zeros((32, 27), dtype=np.uint8)
    lv_b[:, 5] = 2  # opp kept two 'E's
    ex_b = np.zeros((32, 27), dtype=np.uint8)
    ex_b[:, 10] = 2  # opp exchanged two 'J's -> guaranteed NOT in opp_rack!
    opp_b, my_b = sample_crn_world_racks(unseen, 23, 7, cand_mt, cand_tp, cand_lv, seeds, lv_b, ex_b)
    assert np.all(opp_b[:, :, 5] >= 2)
    assert np.all(opp_b[:, :, 10] == 0)
    assert np.all(opp_b.sum(axis=-1) == 7)
    assert np.all(my_b.sum(axis=-1) == 7)


def test_cached_vleaf_eval_explicit_racks_parity():
    """Verify `CachedVLeafEvaluator.eval_explicit_racks` matches `eval_worlds_for_cands`
    when passed identical world racks (both WP and spread/100 modes)."""
    from zeroberry.env import GameContext, VecGameEnv
    from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
    from zeroberry.models.qnet import encode_bonus_types
    from zeroberry.models.vleaf import CachedVLeafConfig, CachedVLeafEvaluator, ZeroBerryCachedVLeaf, sample_crn_world_racks

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec:
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_head_hidden=32)
        as_net = ZeroBerryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
        v_cfg = CachedVLeafConfig(d_trunk=32, d_leaf=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0)
        v_net = ZeroBerryCachedVLeaf(v_cfg, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
        with torch.no_grad():
            for p in v_net.parameters():
                p.add_(0.03)
        ev = CachedVLeafEvaluator(ctx, as_net, v_net, device="cpu", use_bf16=False, num_threads=1)
        try:
            vec.reset_paired(np.array([100_777], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            cands = np.array([0, 1, 2], dtype=np.int32)
            seeds = np.array([11, 22, 33, 44], dtype=np.uint64)
            lo = int(csr.move_offsets[0])
            flat = lo + cands
            opp_mr, my_mr = sample_crn_world_racks(
                obs.unseen_counts[0], int(obs.bag_size[0]), int(obs.opp_rack_size[0]),
                csr.move_type[flat], csr.tiles_played[flat], csr.leave_counts[flat], seeds,
            )
            for use_sp in (False, True):
                a = ev.eval_worlds_for_cands(obs, csr, cands, seeds, use_spread=use_sp)
                b = ev.eval_explicit_racks(obs, csr, cands, opp_mr, my_mr, use_spread=use_sp)
                assert a.shape == (3, 4) and b.shape == (3, 4)
                assert np.allclose(a, b, atol=1e-6)
        finally:
            ev.close()


def test_cached_vleaf_from_checkpoint_sibling_fallback(tmp_path):
    """When embedded `base_as_ckpt` path does not exist, resolve sibling by filename."""
    from zeroberry.env import GameContext
    from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
    from zeroberry.models.qnet import encode_bonus_types
    from zeroberry.models.vleaf import CachedVLeafConfig, CachedVLeafEvaluator, ZeroBerryCachedVLeaf

    with GameContext() as ctx:
        bt = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_head_hidden=32)
        as_net = ZeroBerryASNet(as_cfg, bonus_types=bt, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()
        v_cfg = CachedVLeafConfig(d_trunk=32, d_leaf=32, n_heads=2, n_layers=1, d_ff=64, dropout=0.0)
        v_net = ZeroBerryCachedVLeaf(v_cfg, tile_counts=ctx.tile_counts, tile_scores=ctx.tile_scores).eval()

        rel_dir = tmp_path / "v1.1" / "nwl23"
        rel_dir.mkdir(parents=True)
        as_path = rel_dir / "zeroberry-as-7.2m-a.pt"
        vleaf_path = rel_dir / "zeroberry-cached-vleaf-0.9m.pt"
        torch.save({"model_config": as_cfg.to_dict(), "model_state_dict": as_net.state_dict()}, as_path)
        torch.save(
            {
                "base_as_ckpt": "nonexistent/v1.0/nwl23/zeroberry-as-7.2m-a.pt",
                "vleaf_config": v_cfg.to_dict(),
                "vleaf_state_dict": v_net.state_dict(),
            },
            vleaf_path,
        )
        ev = CachedVLeafEvaluator.from_checkpoint(vleaf_path, ctx, device="cpu", use_bf16=False, num_threads=1)
        try:
            assert ev.as_model is not None and ev.vleaf_model is not None
        finally:
            ev.close()
