"""Unit tests for Rung 20 honest bag==2 1-tile re-verification and public-info-set inner exact bag 1/2 mode.

Includes Astra 6.3's mandatory anti-clairvoyance regression test: holding the acting player's
observable information fixed while permuting the hidden opponent rack and bag tiles MUST produce
the exact same public CGP and exact same selected inner move.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroberryASNet
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroberryQNet
from zeroberry.search import (
    OnlineASSearchPolicy,
    SearchConfig,
    _match_move_sig_in_slot,
    _obs_slot_to_public_cgp,
)


def _make_tiny_policies(ctx: GameContext) -> tuple[AfterStateRerankerPolicy, AfterStateRerankerPolicy]:
    torch.manual_seed(1234)
    q_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_q_hidden=32)
    q_net = ZeroberryQNet(q_cfg).eval()
    q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False)

    as_cfg = AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_head_hidden=32)
    as_net = ZeroberryASNet(as_cfg).eval()
    as_pol = AfterStateRerankerPolicy(
        ctx=ctx,
        proposal_policy=q_pol,
        as_model=as_net,
        top_k=16,
        device="cpu",
        use_bf16=False,
        rank_mode="wp",
        tta_transpose=False,
        num_threads=1,
    )
    return as_pol, as_pol


# Two real-shaped late-game CGPs (bag==1 and bag==2) with DIFFERENT hidden opponent racks drawn from
# the EXACT SAME 8-tile / 9-tile unseen pool!
# Board has 85 tiles placed -> 15 unseen + mover rack: 7 on mover rack, 7 on opp rack, 1 in bag (total 100).
# Easier & 100% exact: play a deterministic game down to bag==2 / bag==1, then construct two CGPs with
# different 7-tile subsets of the identical unseen pool on the opponent's rack!
def _harvest_late_cgps(ctx: GameContext, target_bags: tuple[int, ...]) -> dict[int, tuple[str, list[str]]]:
    """Play one deterministic seed to reach target bag sizes and return `(orig_cgp, [permuted_opp_cgps])`."""
    ALPHA = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    found: dict[int, tuple[str, list[str]]] = {}
    with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
        for seed in range(100, 140):
            vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            for _ in range(60):
                if int(obs.game_over[0]) != 0:
                    break
                bg = int(obs.bag_size[0])
                n_leg = int(csr.move_offsets[1] - csr.move_offsets[0])
                if bg in target_bags and bg not in found and n_leg >= 4:
                    base_cgp = _obs_slot_to_public_cgp(obs, 0)
                    # Extract unseen pool list and build 3 distinct 7-tile opp racks from the SAME unseen pool
                    unseen_tiles: list[str] = []
                    for t in range(27):
                        unseen_tiles.extend([ALPHA[t]] * int(obs.unseen_counts[0, t]))
                    opp_sz = int(obs.opp_rack_size[0])
                    assert len(unseen_tiles) == opp_sz + bg
                    parts = base_cgp.split(" ")
                    my_rk = parts[1].split("/")[0]
                    # Build distinct opp racks by rotating / reversing unseen_tiles
                    perms = [
                        "".join(unseen_tiles[:opp_sz]),
                        "".join(unseen_tiles[-opp_sz:]),
                        "".join(unseen_tiles[1 : 1 + opp_sz]),
                    ]
                    cgps = [f"{parts[0]} {my_rk}/{op} {parts[2]} {parts[3]}" for op in perms]
                    found[bg] = (base_cgp, cgps)
                    if len(found) == len(target_bags):
                        return found
                # Pick highest-scoring legal move to advance quickly
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                best_k = int(np.argmax(csr.score[lo:hi])) if hi > lo else 0
                obs, csr = vec.step_obs_gen_csr(
                    np.array([best_k], dtype=np.int32), 0, sort_by_equity=False, sort_moves=False
                )
    return found


def test_config_validation_bag2_honest_1tile() -> None:
    with GameContext() as ctx:
        as_pol, roll_pol = _make_tiny_policies(ctx)
        try:
            with pytest.raises(ValueError, match="bag2_honest_1tile"):
                OnlineASSearchPolicy(
                    ctx=ctx,
                    as_policy=as_pol,
                    rollout_as_policy=roll_pol,
                    cfg=SearchConfig(bag2_honest_1tile=True, bag12_interval_bnb=True),
                )
            with pytest.raises(ValueError, match="inner_exact_bag12_proposer"):
                OnlineASSearchPolicy(
                    ctx=ctx,
                    as_policy=as_pol,
                    rollout_as_policy=roll_pol,
                    cfg=SearchConfig(inner_exact_bag12_proposer="invalid"),
                )
        finally:
            as_pol.close()


def test_match_move_sig_miss_raises_and_bnb_parity_and_verified_mask() -> None:
    """Verify signature miss raises RuntimeError, BnB matches non-BnB under bag2_honest_1tile,
    and out_exact_wp exports bag2_honest_verified."""
    with GameContext() as ctx:
        found = _harvest_late_cgps(ctx, target_bags=(2,))
        assert 2 in found
        as_pol, roll_pol = _make_tiny_policies(ctx)
        cfg_bnb = SearchConfig(
            use_exact_bag2=True, bag2_m=4, bag2_eg_movegen_budget=300,
            bag2_honest_1tile=True, bag2_honest_opp_k=3, bag2_honest_opp_budget=300,
            bag12_branch_and_bound=True, late_max_plies=6, num_threads=2, seed=42,
        )
        cfg_unp = SearchConfig(
            use_exact_bag2=True, bag2_m=4, bag2_eg_movegen_budget=300,
            bag2_honest_1tile=True, bag2_honest_opp_k=3, bag2_honest_opp_budget=300,
            bag12_branch_and_bound=False, late_max_plies=6, num_threads=2, seed=42,
        )
        s_bnb = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=roll_pol, cfg=cfg_bnb)
        s_unp = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=roll_pol, cfg=cfg_unp)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v1:
                v1.load_cgp(found[2][0], slot=0, turn_number=24)
                obs, csr = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                # 1. Impossible signature must raise RuntimeError (never silently return move 0)
                with pytest.raises(RuntimeError, match="Failed to match move signature"):
                    _match_move_sig_in_slot(csr, 0, (99, 99, 99, 99, 99, 9999, b"", b""))

                # 2. Construct mixed candidate set (2 bag-emptying + 2 non-emptying if available)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                emp = [k for k in range(hi - lo) if csr.move_type[lo + k] == 0 and csr.tiles_played[lo + k] >= 2]
                non_emp = [k for k in range(hi - lo) if not (csr.move_type[lo + k] == 0 and csr.tiles_played[lo + k] >= 2)]
                cands = np.asarray((emp[:2] + non_emp[:2])[:4], dtype=np.int32)
                p_wp = np.linspace(0.6, 0.4, cands.size, dtype=np.float32)
                p_sp = np.zeros((cands.size,), dtype=np.float32)

                out_bnb: dict = {}
                out_unp: dict = {}
                m_bnb = s_bnb._solve_bag2_exact(v1, obs, csr, int(obs.player_on_turn[0]), cands, p_wp, p_sp, out_exact_wp=out_bnb)
                m_unp = s_unp._solve_bag2_exact(v1, obs, csr, int(obs.player_on_turn[0]), cands, p_wp, p_sp, out_exact_wp=out_unp)
                assert m_bnb == m_unp, f"BnB ({m_bnb}) != non-BnB ({m_unp}): {out_bnb} vs {out_unp}"
                assert "bag2_honest_verified" in out_bnb
                assert out_bnb["bag2_honest_verified"].shape == (cands.size,)
        finally:
            s_bnb.close(); s_unp.close(); as_pol.close()


def test_hidden_rack_permutation_invariance_public_cgp_and_inner_exact() -> None:
    """Astra 6.3 mandatory anti-clairvoyance test: permuting hidden opponent rack & bag tiles
    while keeping observable info fixed MUST yield identical public CGP and identical inner move."""
    with GameContext() as ctx:
        found = _harvest_late_cgps(ctx, target_bags=(1, 2, 4))
        assert 1 in found and 2 in found, f"Failed to harvest bag 1/2 states: {list(found.keys())}"

        as_pol, roll_pol = _make_tiny_policies(ctx)
        cfg = SearchConfig(
            search_m=2,
            late_search_m=2,
            worlds_r1=2,
            late_worlds_cap=2,
            late_max_plies=6,
            use_exact_bag1=True,
            use_exact_bag2=True,
            bag1_m=3,
            bag2_m=3,
            bag1_eg_movegen_budget=300,
            bag2_eg_movegen_budget=300,
            bag2_honest_1tile=True,
            bag2_honest_opp_k=3,
            bag2_honest_opp_budget=300,
            inner_exact_bag12=True,
            inner_exact_bag12_k=3,
            inner_exact_bag12_eg_budget=300,
            late_eg_solve=True,
            late_eg_movegen_budget=300,
            num_threads=2,
            seed=42,
        )
        srch = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=roll_pol, cfg=cfg)
        try:
            with VecGameEnv(ctx, batch_size=3, num_threads=1, include_diagnostics=False) as v3, \
                 VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v1:
                for bg in (1, 2):
                    _, perm_cgps = found[bg]
                    for slot, cgp in enumerate(perm_cgps):
                        v3.load_cgp(cgp, slot=slot, turn_number=24)
                    obs3, csr3 = v3.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

                    # 1. Public CGP must be 100% bit-identical across all 3 hidden rack splits!
                    pub_cgps = [_obs_slot_to_public_cgp(obs3, s) for s in range(3)]
                    assert pub_cgps[0] == pub_cgps[1] == pub_cgps[2], f"Public CGP leaked hidden rack: {pub_cgps}"

                    # 2. Inner exact bag 1/2 policy must choose the EXACT SAME move across all 3 hidden rack splits!
                    acts = np.full((3,), -1, dtype=np.int32)
                    srch._inner_b12_cache = None  # Disable cache so each slot is solved independently from scratch!
                    srch._eval_late_policy_into(
                        obs3, csr3, np.array([True, True, True], dtype=bool), acts,
                        bag_ref=5, allow_late_as=True, eff_leaf_mode="",
                    )
                    assert acts[0] == acts[1] == acts[2], f"Inner exact bag={bg} leaked hidden rack: acts={acts}"

                # 3. Root bag==2 with bag2_honest_1tile=True must also be 100% invariant to hidden opp rack split!
                picks_b2 = []
                for cgp in found[2][1]:
                    v1.load_cgp(cgp, slot=0, turn_number=24)
                    obs1, csr1 = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    mv = srch.choose_move(v1, obs1, csr1, det_seed=12345)
                    picks_b2.append(int(mv))
                assert picks_b2[0] == picks_b2[1] == picks_b2[2], f"bag2_honest_1tile leaked hidden rack: {picks_b2}"

                # 4. Smoke test inner_exact_bag12=True at root bag==4 and verify cache cleanup!
                if 4 in found:
                    v1.load_cgp(found[4][0], slot=0, turn_number=20)
                    obs4, csr4 = v1.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    mv4 = srch.choose_move(v1, obs4, csr4, det_seed=12345)
                    n4 = int(csr4.move_offsets[1] - csr4.move_offsets[0])
                    assert 0 <= mv4 < n4
                    assert srch._inner_b12_cache is None
        finally:
            srch.close()
            assert srch._inner_solver is None
            assert srch._inner_root_vec is None
            as_pol.close()
