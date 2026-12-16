"""Strict mathematical & zero-prior invariance unit tests for ZeroBerry-Belief."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.belief import (
    BeliefModelConfig,
    CF_FEAT_DIM,
    HIST_FEAT_DIM,
    HIST_LEN,
    PublicHistoryTracker,
    SCALAR_DIM,
    ZeroBerryBeliefNet,
    _LOG_COMB_NP,
    compute_counterfactual_27,
    dp_multiset_log_prob,
    sample_multiset_dp_numpy,
)
from zeroberry.models.policy import encode_bonus_types
from zeroberry.rack_infer import extract_public_opp_move


def _enumerate_multisets(unseen: np.ndarray, k: int) -> list[np.ndarray]:
    """Brute-force enumerate all multisets L with sum(L)==k, 0<=L<=unseen (for small unseen)."""
    nz = np.flatnonzero(unseen > 0)
    res: list[np.ndarray] = []

    def rec(idx: int, rem: int, cur: np.ndarray) -> None:
        if rem == 0:
            res.append(cur.copy())
            return
        if idx == len(nz):
            return
        t = int(nz[idx])
        cmax = min(rem, int(unseen[t]))
        for c in range(cmax + 1):
            cur[t] = c
            rec(idx + 1, rem - c, cur)
        cur[t] = 0

    rec(0, k, np.zeros((ALPHABET_SIZE,), dtype=np.int64))
    return res


def test_dp_exact_matches_brute_force_and_hypergeom():
    """Verify exact DP partition function & mixture log-probs match brute-force enumeration."""
    rng = np.random.default_rng(42)
    log_comb_t = torch.from_numpy(_LOG_COMB_NP.copy())

    # Small unseen pool (5 active tile types, total 11 tiles) so brute-force is exact & fast
    unseen_np = np.zeros((ALPHABET_SIZE,), dtype=np.int64)
    unseen_np[0] = 2
    unseen_np[5] = 4
    unseen_np[12] = 2
    unseen_np[19] = 2
    unseen_np[26] = 1

    M = 4
    k = 4
    multisets = _enumerate_multisets(unseen_np, k)
    assert len(multisets) > 10

    pi_logits = torch.from_numpy(rng.normal(0.0, 0.7, size=(1, M)).astype(np.float32))
    f_logits = torch.from_numpy(rng.normal(0.0, 0.6, size=(1, M, ALPHABET_SIZE, 8)).astype(np.float32))
    f_logits = f_logits - f_logits[..., :1]

    # Brute-force log probs over all multisets
    pi_probs = torch.softmax(pi_logits[0], dim=-1).numpy()
    bf_scores = np.zeros((len(multisets), M), dtype=np.float64)
    for i, lv in enumerate(multisets):
        for m in range(M):
            sc = 0.0
            for t in range(ALPHABET_SIZE):
                u_t = int(unseen_np[t])
                c_t = int(lv[t])
                if c_t > 0:
                    sc += float(_LOG_COMB_NP[u_t, c_t]) + float(f_logits[0, m, t, c_t])
            bf_scores[i, m] = sc
    # Normalize each mixture component over all multisets
    bf_log_z = np.array([
        np.max(bf_scores[:, m]) + math.log(np.sum(np.exp(bf_scores[:, m] - np.max(bf_scores[:, m]))))
        for m in range(M)
    ])
    bf_probs = np.zeros((len(multisets),), dtype=np.float64)
    for i in range(len(multisets)):
        bf_probs[i] = float(np.sum(pi_probs * np.exp(bf_scores[i] - bf_log_z)))
    assert abs(float(bf_probs.sum()) - 1.0) < 1e-6

    # Compare against dp_multiset_log_prob in ONE batch
    B = len(multisets)
    tgt_t = torch.from_numpy(np.stack(multisets, axis=0))
    u_t = torch.from_numpy(np.broadcast_to(unseen_np[None, :], (B, ALPHABET_SIZE)).copy())
    k_t = torch.full((B,), k, dtype=torch.long)
    lp_model, lp_unif = dp_multiset_log_prob(
        pi_logits.expand(B, M), f_logits.expand(B, M, ALPHABET_SIZE, 8), u_t, tgt_t, k_t, log_comb_t
    )
    np.testing.assert_allclose(np.exp(lp_model.numpy()), bf_probs, rtol=1e-4, atol=1e-5)

    # Zero potentials must collapse identically to exact uniform hypergeometric!
    lp_zero, lp_u2 = dp_multiset_log_prob(
        torch.zeros((B, M)), torch.zeros((B, M, ALPHABET_SIZE, 8)), u_t, tgt_t, k_t, log_comb_t
    )
    np.testing.assert_allclose(lp_zero.numpy(), lp_u2.numpy(), rtol=1e-5, atol=1e-5)
    assert abs(float(np.exp(lp_u2.numpy()).sum()) - 1.0) < 1e-5

    # Verify exact backward-DP sampler matches brute-force distribution!
    samples = sample_multiset_dp_numpy(
        pi_probs, f_logits[0].numpy().astype(np.float64), unseen_np, k, 25000, 0.0, np.random.default_rng(7)
    )
    assert np.all(samples.sum(axis=1) == k)
    assert np.all(samples <= unseen_np[None, :])
    key_to_idx = {tuple(lv.tolist()): i for i, lv in enumerate(multisets)}
    emp = np.zeros((len(multisets),), dtype=np.float64)
    for row in samples:
        emp[key_to_idx[tuple(row.tolist())]] += 1.0
    emp /= len(samples)
    max_diff = float(np.max(np.abs(emp - bf_probs)))
    assert max_diff < 0.015, f"Sampler empirical max diff {max_diff:.4f} too large"


def test_dp_gradients_finite_and_zero_init_uniform():
    """Verify backward gradients are 100% finite and zero-init net starts at exact uniform prior."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    cfg = BeliefModelConfig(d_board=64, n_board_blocks=2, d_tile=96, n_tile_layers=2, n_tile_heads=4, n_mix=4)
    net = ZeroBerryBeliefNet(cfg, bonus_types=bonus_types)

    B = 8
    rng = np.random.default_rng(123)
    bt = torch.from_numpy(rng.integers(0, ALPHABET_SIZE + 1, size=(B, 225), dtype=np.uint8))
    bb = torch.zeros((B, 225), dtype=torch.uint8)
    lpm = torch.zeros((B, 225), dtype=torch.uint8)
    unseen = torch.zeros((B, ALPHABET_SIZE), dtype=torch.long)
    tgt = torch.zeros((B, ALPHABET_SIZE), dtype=torch.long)
    ks = torch.tensor([1, 2, 3, 4, 5, 6, 7, 3], dtype=torch.long)
    for b in range(B):
        # Random valid unseen pool + valid target multiset of size k
        u_b = rng.integers(0, 4, size=(ALPHABET_SIZE,))
        u_b[0] = 2
        u_b[5] = 5
        unseen[b] = torch.from_numpy(u_b)
        pool = np.repeat(np.arange(ALPHABET_SIZE), u_b)
        pick = rng.choice(pool, size=int(ks[b]), replace=False)
        for p in pick:
            tgt[b, p] += 1

    my_rack = torch.zeros((B, ALPHABET_SIZE), dtype=torch.uint8)
    scalars = torch.randn((B, SCALAR_DIM))
    hist = torch.randn((B, HIST_LEN, HIST_FEAT_DIM))
    cf = torch.randn((B, ALPHABET_SIZE, CF_FEAT_DIM))

    out = net(bt, bb, lpm, unseen, my_rack, scalars, hist, cf)
    lp_m, lp_u = dp_multiset_log_prob(
        out["pi_logits"], out["f_keep"], unseen, tgt, ks, net.log_comb_table
    )
    # Zero-initialized final layers -> exact uniform at step 0
    np.testing.assert_allclose(lp_m.detach().numpy(), lp_u.detach().numpy(), rtol=1e-5, atol=1e-5)

    loss = -lp_m.mean()
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad)), f"Non-finite grad in {name}"

    # Non-zero heads + U_t=12 ('E') + k=1 & k=7 + exchange head gradients must all be finite & non-zero upstream!
    net.zero_grad()
    with torch.no_grad():
        net.pi_head.weight.normal_(0.0, 0.05)
        net.keep_head.weight.normal_(0.0, 0.05)
        net.exch_head.weight.normal_(0.0, 0.05)
    unseen_edge = unseen.clone()
    unseen_edge[0, 5] = 12  # E=12
    tgt_edge = tgt.clone()
    tgt_edge[0] = 0
    tgt_edge[0, 5] = 7
    ks_edge = ks.clone()
    ks_edge[0] = 7
    ks_edge[1] = 1
    tgt_edge[1] = 0
    tgt_edge[1, 0] = 1
    out2 = net(bt, bb, lpm, unseen_edge, my_rack, scalars, hist, cf)
    lp2, _ = dp_multiset_log_prob(out2["pi_logits"], out2["f_keep"], unseen_edge, tgt_edge, ks_edge, net.log_comb_table)
    (-lp2.mean() + 0.1 * out2["f_exch"].pow(2).mean() + 0.05 * out2["aux_pres_logits"].pow(2).mean()).backward()
    upstream_nonzero = False
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad)), f"Bad grad in {name}"
        if "board_blocks" in name and float(p.grad.abs().max()) > 0.0:
            upstream_nonzero = True
    assert upstream_nonzero, "Upstream board ResNet received zero gradient!"

    # Verify defensive_eps and logit_scale + exchange grouping
    unseen_ex = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    unseen_ex[0] = 2
    unseen_ex[5] = 12
    unseen_ex[19] = 4
    unseen_ex[17] = 3
    pi_p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    f_huge = np.zeros((4, ALPHABET_SIZE, 8), dtype=np.float64)
    f_huge[:, 0, 1:] = 20.0  # Strongly prefers blank under model
    s_mix = sample_multiset_dp_numpy(pi_p, f_huge, unseen_ex, 2, 2000, 0.5, np.random.default_rng(77), logit_scale=0.5)
    assert np.all(s_mix.sum(axis=1) == 2)
    assert np.all(s_mix <= unseen_ex[None, :])
    # With eps=0.5, ~50% uniform (low blank rate ~0.18) + ~50% model (blank rate ~1.0) -> mean blank count in (0.5, 1.3)
    mean_blanks = float(s_mix[:, 0].mean())
    assert 0.5 < mean_blanks < 1.5, f"Unexpected defensive mixture blank mean: {mean_blanks}"


def test_counterfactual_27_strictly_invariant_to_hidden_opp_rack():
    """Mutating the true hidden opponent rack in prev_vec MUST NOT change counterfactual features."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v1, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v2, \
             VecGameEnv(ctx, batch_size=ALPHABET_SIZE, num_threads=2, include_diagnostics=False) as cf_vec:
            v1.reset_paired(np.array([12345], dtype=np.uint64), np.array([0], dtype=np.int32))
            v2.reset_paired(np.array([12345], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs1, csr1 = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            obs2, csr2 = v2.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

            # Play 4 turns identically so board is non-empty
            for _ in range(4):
                lo = int(csr1.move_offsets[0])
                hi = int(csr1.move_offsets[1])
                pm = np.flatnonzero((csr1.move_type[lo:hi] == 0) & (csr1.tiles_played[lo:hi] <= 5))
                mv = int(pm[0]) if pm.size > 0 else 0
                obs1, csr1 = v1.step_obs_gen_csr(np.array([mv], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                obs2, csr2 = v2.step_obs_gen_csr(np.array([mv], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)

            # Pick a 1..5 tile placement on v1 (turn 5)
            lo = int(csr1.move_offsets[0])
            hi = int(csr1.move_offsets[1])
            pm = np.flatnonzero((csr1.move_type[lo:hi] == 0) & (csr1.tiles_played[lo:hi] >= 1) & (csr1.tiles_played[lo:hi] <= 5))
            assert pm.size > 0
            mv = int(pm[0])
            pub = extract_public_opp_move(obs1.board_tiles[0], int(obs1.bag_size[0]), csr1, lo + mv)
            sc = int(csr1.score[lo + mv])

            # Step a copy to get unseen_after
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_after:
                v_after.copy_slot_from(v1, 0, 0)
                v_after.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                obs_a, _ = v_after.step_obs_gen_csr(np.array([mv], dtype=np.int32), Policy.NONE, sort_by_equity=False, sort_moves=False)
                unseen_after = obs_a.unseen_counts[0].copy()

            # Mutate v2's hidden mover rack to a COMPLETELY DIFFERENT rack while keeping placed_counts legal!
            # (Pick any 7-tile rack from v2's bag + mover rack; cf must ignore v2's mover rack completely!)
            rng = np.random.default_rng(999)
            u_bef = unseen_after.astype(np.int64) + pub.placed_counts.astype(np.int64)
            pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), u_bef)
            rand_r = np.zeros((1, ALPHABET_SIZE), dtype=np.uint8)
            np.add.at(rand_r[0], rng.choice(pool, size=7, replace=False), 1)
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v2_mut:
                v2_mut.fork_set_mover_rack_csr(v2, np.array([0], dtype=np.int32), rand_r, sort_by_equity=False, sort_moves=False)
                cf1 = compute_counterfactual_27(cf_vec, v1, pub, sc, unseen_after)
                cf2 = compute_counterfactual_27(cf_vec, v2_mut, pub, sc, unseen_after)
                np.testing.assert_array_equal(cf1, cf2)
                assert np.any(cf1 != 0.0), "Counterfactual features should be non-trivial"

                # Also verify cf_dim=6 with a real NeuralQPolicy is 100% invariant to hidden opp rack!
                from zeroberry.models.policy import ModelConfig, NeuralQPolicy, ZeroBerryQNet
                q_net = ZeroBerryQNet(
                    ModelConfig(d_model=64, n_heads=4, n_layers=1, d_ff=128),
                    bonus_types=encode_bonus_types(ctx.letter_mult, ctx.word_mult),
                    tile_counts=ctx.tile_counts,
                )
                q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False)
                cf1_q = compute_counterfactual_27(cf_vec, v1, pub, sc, unseen_after, q_policy=q_pol, cf_dim=6)
                cf2_q = compute_counterfactual_27(cf_vec, v2_mut, pub, sc, unseen_after, q_policy=q_pol, cf_dim=6)
                np.testing.assert_array_equal(cf1_q, cf2_q)
                assert cf1_q.shape == (ALPHABET_SIZE, 6)
                assert np.all(np.isfinite(cf1_q))


def test_v2_learned_uniform_component_and_hist12():
    """Verify v2 use_unif_component=True prepends exact f_0==0 uniform component and trains cleanly."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    cfg = BeliefModelConfig(
        d_board=64, n_board_blocks=2, d_tile=96, n_tile_layers=2, n_tile_heads=4,
        n_mix=4, cf_dim=6, hist_len=12, use_unif_component=True,
    )
    net = ZeroBerryBeliefNet(cfg, bonus_types=bonus_types)
    B = 4
    rng = np.random.default_rng(321)
    bt = torch.from_numpy(rng.integers(0, ALPHABET_SIZE + 1, size=(B, 225), dtype=np.uint8))
    bb = torch.zeros((B, 225), dtype=torch.uint8)
    lpm = torch.zeros((B, 225), dtype=torch.uint8)
    unseen = torch.zeros((B, ALPHABET_SIZE), dtype=torch.long)
    tgt = torch.zeros((B, ALPHABET_SIZE), dtype=torch.long)
    ks = torch.tensor([1, 3, 5, 7], dtype=torch.long)
    for b in range(B):
        u_b = rng.integers(0, 4, size=(ALPHABET_SIZE,))
        u_b[5] = 8
        unseen[b] = torch.from_numpy(u_b)
        pool = np.repeat(np.arange(ALPHABET_SIZE), u_b)
        for p in rng.choice(pool, size=int(ks[b]), replace=False):
            tgt[b, p] += 1
    out = net(
        bt, bb, lpm, unseen, torch.zeros((B, ALPHABET_SIZE), dtype=torch.uint8),
        torch.randn((B, SCALAR_DIM)), torch.randn((B, 12, HIST_FEAT_DIM)), torch.randn((B, ALPHABET_SIZE, 6)),
    )
    assert out["pi_logits"].shape == (B, 5)
    assert out["f_keep"].shape == (B, 5, ALPHABET_SIZE, 8)
    # Component 0 must be identically zero (exact hypergeometric prior!)
    assert torch.all(out["f_keep"][:, 0] == 0.0)
    assert torch.all(out["f_exch"][:, 0] == 0.0)
    # Force pi_0 -> 1.0 and verify exact collapse to uniform hypergeometric even with large non-zero f_{1..4}!
    pi_only_unif = torch.tensor([[100.0, -100.0, -100.0, -100.0, -100.0]]).expand(B, 5)
    f_wild = out["f_keep"].clone()
    f_wild[:, 1:] = 5.0
    lp_m, lp_u = dp_multiset_log_prob(pi_only_unif, f_wild, unseen, tgt, ks, net.log_comb_table)
    np.testing.assert_allclose(lp_m.detach().numpy(), lp_u.detach().numpy(), rtol=1e-5, atol=1e-5)


def test_belief_v3_rerank_zero_init_dedup_and_hidden_rack_invariance():
    """Verify Belief v3 zero-init, dedup-weighted set-context exactness, and hidden-rack invariance."""
    from zeroberry.models.belief import NeuralRackBeliefPolicy
    from zeroberry.models.belief_rerank import (
        RERANK_FEAT_DIM,
        BeliefRerankConfig,
        BeliefRerankNet,
    )
    from zeroberry.models.policy import ModelConfig, NeuralQPolicy, ZeroBerryQNet

    # 1. Zero-init -> g === 0 identically
    rr_net = BeliefRerankNet(BeliefRerankConfig(in_dim=RERANK_FEAT_DIM, d_hidden=32, n_layers=2, dropout=0.0)).eval()
    x_raw = torch.randn((2, 5, RERANK_FEAT_DIM))
    g0 = rr_net(x_raw)
    assert torch.all(g0 == 0.0)

    # 2. Non-zero weights: duplicated elements vs deduplicated + set_weights MUST be bit-identical!
    with torch.no_grad():
        for p in rr_net.parameters():
            p.normal_(0.0, 0.2)
    u_feats = torch.randn((1, 3, RERANK_FEAT_DIM))
    # Duplicated sequence: [0, 0, 0, 1, 2, 2] -> counts [3, 1, 2]
    dup_feats = u_feats[:, [0, 0, 0, 1, 2, 2], :]
    g_dup = rr_net(dup_feats)
    g_dedup = rr_net(u_feats, set_weights=torch.tensor([[3.0, 1.0, 2.0]]))
    np.testing.assert_allclose(
        g_dup[0, [0, 3, 4]].detach().numpy(), g_dedup[0].detach().numpy(), rtol=1e-5, atol=1e-5
    )

    # 3. End-to-end NeuralRackBeliefPolicy + BeliefRerankNet hidden-rack invariance!
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        q_net = ZeroBerryQNet(
            ModelConfig(d_model=64, n_heads=4, n_layers=1, d_ff=128),
            bonus_types=bonus,
            tile_counts=ctx.tile_counts,
        ).eval()
        q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False)
        b_net = ZeroBerryBeliefNet(
            BeliefModelConfig(
                d_board=32, n_board_blocks=1, d_tile=48, n_tile_layers=1, n_tile_heads=4,
                n_mix=4, cf_dim=6, hist_len=12, use_unif_component=True,
            ),
            bonus_types=bonus,
        ).eval()
        with torch.no_grad():
            for p in b_net.parameters():
                p.normal_(0.0, 0.1)
        b_pol = NeuralRackBeliefPolicy(
            b_net, ctx, device="cpu", use_bf16=False, num_samples=32, defensive_eps=0.15,
            num_threads=1, q_policy=q_pol, rerank_model=rr_net, rerank_batch_size=32,
        )
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v1, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_prev, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v_prev_mut:
                v1.reset_paired(np.array([12345], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                hist = PublicHistoryTracker(hist_len=12)
                for _ in range(3):
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    pm = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] <= 4))
                    mv = int(pm[0]) if pm.size > 0 else 0
                    obs, csr = v1.step_obs_gen_csr(np.array([mv], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                v_prev.copy_slot_from(v1, 0, 0)
                board_bef = obs.board_tiles[0].copy()
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pm = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 1) & (csr.tiles_played[lo:hi] <= 4))
                mv = int(pm[0])
                pub = extract_public_opp_move(board_bef, int(obs.bag_size[0]), csr, lo + mv)
                sc = int(csr.score[lo + mv])
                obs_aft, _ = v1.step_obs_gen_csr(np.array([mv], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                hist.push(pub, sc, 0, max(1, 7 - int(pub.tiles_played)))

                # Mutate v_prev's true mover rack into v_prev_mut!
                u_bef = obs_aft.unseen_counts[0].astype(np.int64) + pub.placed_counts.astype(np.int64)
                pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), u_bef)
                rand_r = np.zeros((1, ALPHABET_SIZE), dtype=np.uint8)
                np.add.at(rand_r[0], np.random.default_rng(777).choice(pool, size=7, replace=False), 1)
                v_prev_mut.fork_set_mover_rack_csr(v_prev, np.array([0], dtype=np.int32), rand_r, sort_by_equity=False, sort_moves=False)

                post1 = b_pol.infer(obs_aft, v_prev, board_bef, pub, sc, hist.copy_array(), np.random.default_rng(42))
                post2 = b_pol.infer(obs_aft, v_prev_mut, board_bef, pub, sc, hist.copy_array(), np.random.default_rng(42))
                assert post1 is not None and post2 is not None
                np.testing.assert_array_equal(post1.opp_leaves, post2.opp_leaves)
                assert abs(post1.ess - post2.ess) < 1e-6
        finally:
            b_pol.close()
