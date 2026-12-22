"""Unit tests for Rung 13 belief exact audit scoring and paired 9-cell Dirichlet VOI math."""

from __future__ import annotations

import math

import numpy as np
import torch

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.belief import (
    BeliefModelConfig,
    NeuralRackBeliefPolicy,
    PublicHistoryTracker,
    ZeroBerryBeliefNet,
)
from zeroberry.models.policy import encode_bonus_types
from zeroberry.rack_infer import extract_public_opp_move


def test_belief_out_params_and_score_leave_exact():
    """Verify out_params does not perturb infer() and score_leave_exact matches log-mixture exact math."""
    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        b_cfg = BeliefModelConfig(
            d_board=32, n_board_blocks=1, d_tile=48, n_tile_layers=1, n_tile_heads=4,
            n_mix=4, cf_dim=6, hist_len=8, use_unif_component=True, use_cf=False,
        )
        torch.manual_seed(7)
        b_net = ZeroBerryBeliefNet(b_cfg, bonus_types=bonus).eval()
        b_pol = NeuralRackBeliefPolicy(
            b_net, ctx, device="cpu", use_bf16=False, num_samples=32, defensive_eps=0.15,
            logit_scale=1.0, num_threads=1,
        )
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as pv:
                vec.reset_paired(np.array([100001], dtype=np.uint64), np.array([0], dtype=np.int32))
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                pm = np.flatnonzero((csr.move_type[lo:hi] == 0) & (csr.tiles_played[lo:hi] >= 2) & (csr.tiles_played[lo:hi] <= 4))
                mv_local = int(pm[0])
                board_bef = obs.board_tiles[0].copy()
                pv.copy_slot_from(vec, 0, 0)
                pub = extract_public_opp_move(board_bef, int(obs.bag_size[0]), csr, lo + mv_local)
                true_lv = csr.leave_counts[lo + mv_local].copy()
                sc = int(csr.score[lo + mv_local])
                obs_aft, _ = vec.step_obs_gen_csr(np.array([mv_local], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                hist = PublicHistoryTracker(hist_len=8)
                hist.push(pub, sc, 0, int(true_lv.sum()))

                p1 = b_pol.infer(obs_aft, pv, board_bef, pub, sc, hist.copy_array(), np.random.default_rng(99))
                out_p: dict = {}
                p2 = b_pol.infer(obs_aft, pv, board_bef, pub, sc, hist.copy_array(), np.random.default_rng(99), out_params=out_p)
                assert p1 is not None and p2 is not None
                np.testing.assert_array_equal(p1.opp_leaves, p2.opp_leaves)
                res = b_pol.score_leave_exact(out_p, obs_aft.unseen_counts[0], true_lv)
                assert res["k_keep"] == int(true_lv.sum())
                # Verify exact mixture identity: exp(lp_def) == 0.85 * exp(lp_pure) + 0.15 * exp(lp_unif)
                lhs = math.exp(res["lp_model_def"])
                rhs = 0.85 * math.exp(res["lp_model_pure"]) + 0.15 * math.exp(res["lp_unif"])
                assert abs(lhs - rhs) <= 1e-6 * max(lhs, rhs, 1e-12)
        finally:
            b_pol.close()


def test_paired_dirichlet_voi_monotonicity():
    """Verify paired 9-cell Dirichlet MLE and VOI decrease monotonically as leader dominates."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("r13_phase2_voi_gate", "scripts/r13_phase2_voi_gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _dirichlet_pair_eoc_and_voi = mod._dirichlet_pair_eoc_and_voi
    _fit_dirichlet_alpha_mle = mod._fit_dirichlet_alpha_mle

    rng = np.random.default_rng(42)
    # Synthetic heterogeneous tune counts across 40 pairs (realistic root-to-root variation!)
    p0_true = np.array([0.20, 0.02, 0.06, 0.02, 0.02, 0.02, 0.06, 0.02, 0.58])
    ps = rng.dirichlet(12.0 * p0_true, size=40)
    cnts = np.array([rng.multinomial(64, p) for p in ps], dtype=np.int64)
    conc, alpha_9 = _fit_dirichlet_alpha_mle(cnts)
    assert 2.0 < conc < 50.0 and alpha_9.shape == (9,) and np.all(alpha_9 > 0.0)
    # Verify exact swap-symmetry (E_prior[d] == 0.0!)
    assert abs(float((alpha_9 / alpha_9.sum()) @ mod._CELL_DIFF)) < 1e-12

    # Clear blowout (cand 0 wins every world, cand 1 loses every world) -> tiny EOC/VOI
    w_clear = np.vstack([np.full((64,), 2, dtype=np.int64), np.full((64,), 0, dtype=np.int64)])
    # Dead tie (both win half, split 32/32) -> large EOC/VOI
    w_tie = np.vstack([
        np.concatenate([np.full((32,), 2), np.full((32,), 0)]),
        np.concatenate([np.full((32,), 0), np.full((32,), 2)]),
    ]).astype(np.int64)
    v0 = np.array([0.5, 0.5], dtype=np.float64)
    c_cl, eoc_cl, voi_cl = _dirichlet_pair_eoc_and_voi(v0, w_clear, 0.08, alpha_9, 256, 32, np.random.default_rng(1))
    c_ti, eoc_ti, voi_ti = _dirichlet_pair_eoc_and_voi(v0, w_tie, 0.08, alpha_9, 256, 32, np.random.default_rng(1))
    assert c_cl == 0
    assert eoc_cl < 1e-4
    assert eoc_ti > 0.01 and voi_ti > 0.001
    assert eoc_ti > eoc_cl and voi_ti > voi_cl
