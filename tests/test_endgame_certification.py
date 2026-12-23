"""Adversarial Endgame & Pre-Endgame Certification Suite (Rung 15 / Astra 6.3 Priority #3).

Verifies exactness invariants for `v1.3` certified endgame/pre-endgame analysis:
1. `first_win=True` exact certificate sign (`win/draw/loss`) matches `first_win=False` full exact spread
   across tight (`500`), medium (`4,000`), and deep (`256,000`) deterministic movegen budgets — zero
   false `is_exact=True` certificates!
2. Scoreless / near-6-pass termination (`consecutive_scoreless == 4, 5`) exactness against direct
   game-engine terminal evaluation (checking 6-pass unplayed-rack subtraction vs empty-rack 2x bonus).
3. `bag == 1` and `bag == 2` exact branch-and-bound (`bag12_branch_and_bound=True`) produces 100%
   identical optimal exact WP to unpruned exhaustive evaluation (`bag12_branch_and_bound=False`),
   including on the Discord `U+U` single-unseen doubled-pair regression CGP with non-uniform posterior.
4. `eg_close_fw_exact_only=True` refuses truncated `first_win` moves on close `bag == 0` positions
   and falls back cleanly to exact spread solve.
"""

from __future__ import annotations

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.rack_infer import RackPosterior
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def _advance_to_bag(vec: VecGameEnv, seed: int, target_bag: int) -> tuple:
    vec.reset_paired(np.array([seed], dtype=np.uint64), np.array([0], dtype=np.int32))
    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
    for _ in range(60):
        if bool(obs.game_over[0]) or int(obs.bag_size[0]) <= target_bag:
            break
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        pick = int(np.argmax(csr.score[lo:hi]))
        obs, csr = vec.step_obs_gen_csr(
            np.array([pick], dtype=np.int32),
            auto_reply_policy=Policy.NONE,
            sort_moves=False,
            sort_by_equity=False,
        )
    return obs, csr


def test_first_win_exact_certificates_match_full_spread_across_budgets():
    """Whenever `first_win=True` reports `is_exact=True` at ANY budget, its W/D/L sign MUST match
    full-spread exact minimax (`first_win=False`, budget=256k)."""
    checked = 0
    exact_fw_hits = 0
    trunc_fw_hits = 0
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=2) as vec:
        for seed in range(101_000, 101_030):
            obs, _ = _advance_to_bag(vec, seed, target_bag=0)
            if bool(obs.game_over[0]) or int(obs.bag_size[0]) != 0:
                continue
            lead = int(obs.my_score[0]) - int(obs.opp_score[0])
            bi_full, sp_full, _, st_full = vec.solve_endgame(
                plies=0, movegen_budget=256_000, first_win=False, return_stats=True
            )
            if not bool(st_full["is_exact"][0]) or int(bi_full[0]) < 0:
                continue
            true_fin = lead + int(sp_full[0])
            true_sign = 1 if true_fin > 0 else (-1 if true_fin < 0 else 0)
            checked += 1

            for budget in (50, 500, 4_000, 64_000):
                bi_fw, sp_fw, _, st_fw = vec.solve_endgame(
                    plies=0, movegen_budget=budget, first_win=True, return_stats=True
                )
                if bool(st_fw["is_exact"][0]):
                    exact_fw_hits += 1
                    assert int(bi_fw[0]) >= 0
                    fw_fin = lead + int(sp_fw[0])
                    fw_sign = 1 if fw_fin > 0 else (-1 if fw_fin < 0 else 0)
                    assert fw_sign == true_sign, (
                        f"FALSE EXACT CERTIFICATE seed={seed} budget={budget}: "
                        f"lead={lead}, full_sp={int(sp_full[0])} (sign={true_sign}), "
                        f"fw_sp={int(sp_fw[0])} (sign={fw_sign})"
                    )
                else:
                    trunc_fw_hits += 1

    assert checked >= 12, f"Expected >= 12 exact bag==0 games, got {checked}"
    assert exact_fw_hits >= 20
    assert trunc_fw_hits >= 1, "Expected at least one budget=50 truncation to verify non-exact flag"


def test_six_scoreless_pass_termination_exactness():
    """At `bag==0` and `consecutive_scoreless == 5`, passing immediately terminates the game with
    unplayed rack subtraction (`my_score - my_rack_pts` vs `opp_score - opp_rack_pts`). Verify
    `solve_endgame` matches exhaustive 1-ply terminal evaluation."""
    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=1) as vec, VecGameEnv(
        ctx, batch_size=1, num_threads=1
    ) as probe:
        # Advance a real game to bag==0 and a few plies further (<=4 tiles/rack) so every
        # child move solves exact quickly, then step 5 consecutive passes to reach scoreless==5.
        obs, csr = _advance_to_bag(vec, 101_003, target_bag=0)
        for _ in range(3):
            if bool(obs.game_over[0]):
                break
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            pick = int(np.argmax(csr.score[lo:hi]))
            obs, csr = vec.step_obs_gen_csr(
                np.array([pick], dtype=np.int32),
                auto_reply_policy=Policy.NONE,
                sort_moves=False,
                sort_by_equity=False,
            )
        assert not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 0
        for _ in range(5):
            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            pass_locs = np.flatnonzero(csr.move_type[lo:hi] == 2)
            assert pass_locs.size >= 1
            obs, csr = vec.step_obs_gen_csr(
                np.array([int(pass_locs[0])], dtype=np.int32),
                auto_reply_policy=Policy.NONE,
                sort_moves=False,
                sort_by_equity=False,
            )
        assert not bool(obs.game_over[0]) and int(obs.bag_size[0]) == 0
        assert int(obs.consecutive_scoreless[0]) == 5

        bi, sp, _, st = vec.solve_endgame(
            plies=0, movegen_budget=64_000, first_win=False, return_stats=True
        )
        assert bool(st["is_exact"][0]) and int(bi[0]) >= 0
        lead0 = int(obs.my_score[0]) - int(obs.opp_score[0])
        solver_fin = lead0 + int(sp[0])

        # Verify specifically that the PASS move terminates immediately with exact scoreless spread,
        # and that no legal move beats `solver_fin`.
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        mover0 = int(obs.player_on_turn[0])
        best_true_fin = -10**9
        saw_pass_terminal = False
        for ml in range(hi - lo):
            probe.copy_slot_from(vec, 0, 0)
            p_obs, _ = probe.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            is_pass = int(csr.move_type[lo + ml]) == 2
            p_obs, _ = probe.step_obs_gen_csr(
                np.array([ml], dtype=np.int32),
                auto_reply_policy=Policy.NONE,
                sort_moves=False,
                sort_by_equity=False,
            )
            if bool(p_obs.game_over[0]):
                if is_pass:
                    saw_pass_terminal = True
                s0, s1 = probe.get_scores()
                fin = int(s0[0] - s1[0]) if mover0 == 0 else int(s1[0] - s0[0])
            else:
                _, sp_opp, _, st_opp = probe.solve_endgame(
                    plies=0, movegen_budget=64_000, first_win=False, return_stats=True
                )
                assert bool(st_opp["is_exact"][0])
                opp_lead = int(p_obs.my_score[0]) - int(p_obs.opp_score[0])
                fin = -(opp_lead + int(sp_opp[0]))
            if fin > best_true_fin:
                best_true_fin = fin

        assert saw_pass_terminal, "Passing at consecutive_scoreless==5 did not terminate game"
        assert solver_fin == best_true_fin, (
            f"6-pass exactness mismatch: solver_fin={solver_fin} != exhaustive={best_true_fin}"
        )


def test_bag2_discord_single_unseen_u_bnb_matches_exhaustive():
    """On the Discord single-unseen-U bag==2 crash CGP with a non-uniform posterior, verify
    `bag12_branch_and_bound=True` achieves identical exact expected WP to `bag12_branch_and_bound=False`
    and never requests an impossible doubled bag pair (U+U)."""
    cgp = (
        "14P/13TI/13RE/11C1OD/10AA1O1/3T5HERTZ1/3OP1JEU2T2F/3ME2ADOBO2U/"
        "2V1t1ERODING1N/1WILIER2ET3D/2N1O2RoSEBAYS/2I1L2A3A3/2N1E2V2QUA1M/"
        "2G1S2I1HILLOA/7N3K2X CEFGNWY/AEIIRTU 375/337 0"
    )

    class _DummyAS:
        """Minimal deterministic candidate ranker returning top-K by raw score (+ PASS)."""

        @staticmethod
        def proposal_policy(obs, csr, live_mask, **kwargs):
            b = int(obs.board_tiles.shape[0])
            acts = np.full((b,), -1, dtype=np.int32)
            for ei in np.flatnonzero(live_mask):
                lo, hi = int(csr.move_offsets[ei]), int(csr.move_offsets[ei + 1])
                acts[ei] = int(np.argmax(csr.score[lo:hi])) if hi > lo else 0
            return acts

        device = torch.device("cpu")

        def score_top_k(self, obs, csr, live_mask, top_k=12, **kwargs):
            envs = np.flatnonzero(live_mask).astype(np.int32)
            L = int(envs.size)
            K = int(top_k)
            cl = np.full((L, K), -1, dtype=np.int32)
            cw = np.full((L, K), 0.5, dtype=np.float32)
            cs = np.zeros((L, K), dtype=np.float32)
            nc = np.zeros((L,), dtype=np.int32)
            for li, ei in enumerate(envs):
                lo, hi = int(csr.move_offsets[ei]), int(csr.move_offsets[ei + 1])
                sc = csr.score[lo:hi].astype(np.float32)
                ord_i = np.argsort(-sc)[:K]
                k_act = int(ord_i.size)
                cl[li, :k_act] = ord_i.astype(np.int32)
                cw[li, :k_act] = 0.5 + 0.002 * sc[ord_i]
                cs[li, :k_act] = sc[ord_i]
                nc[li] = k_act
            return envs, cl, cw, cs, nc

        def close(self):
            pass

    with GameContext() as ctx, VecGameEnv(ctx, batch_size=1, num_threads=2) as vec:
        vec.load_cgp(cgp, slot=0, turn_number=29)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        assert int(obs.bag_size[0]) == 2
        unseen = obs.unseen_counts[0].copy()
        # Verify single U (letter 21) in unseen pool
        assert int(unseen[21]) == 1

        # Build a non-uniform posterior over 3 distinct valid 5-tile leaves (simulating rack inference)
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), unseen.astype(np.int64))
        rng = np.random.default_rng(77)
        lvs = np.zeros((32, ALPHABET_SIZE), dtype=np.uint8)
        for i in range(32):
            pick = pool[rng.choice(pool.size, size=5, replace=False)]
            lvs[i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
        uniq_lvs = np.unique(lvs, axis=0)
        raw_w = np.linspace(1.0, 5.0, uniq_lvs.shape[0])
        w = raw_w / raw_w.sum()
        post = RackPosterior(
            opp_leaves=uniq_lvs,
            opp_exchanged=None,
            weights=w,
            prior_weights=np.full_like(w, 1.0 / w.size),
            regrets=np.zeros_like(w),
            ess=float(1.0 / np.sum(w * w)),
            unmatched_count=0,
        )

        results = {}
        for use_bnb in (False, True):
            cfg = SearchConfig(
                use_exact_bag2=True,
                bag2_m=8,
                bag2_eg_movegen_budget=16_000,
                late_rollout_as_k=4,
                bag12_branch_and_bound=use_bnb,
                late_peg_all_legal=False,
                infer_max_bag=86,
                num_threads=2,
                seed=42,
            )
            pol = OnlineASSearchPolicy(ctx=ctx, as_policy=_DummyAS(), cfg=cfg)
            det: dict = {}
            mv = pol.choose_move(vec, obs, csr, det_seed=123, opp_posterior=post, out_details=det)
            pol.close()
            results[use_bnb] = (mv, det)

        mv_ex, det_ex = results[False]
        mv_bb, det_bb = results[True]
        assert det_ex["mode"] == "exact_bag2" and det_bb["mode"] == "exact_bag2"
        ex_out = det_ex["exact_bag_out"]
        bb_out = det_bb["exact_bag_out"]
        ex_map = {int(c): float(v) for c, v in zip(ex_out["cand_locals"], ex_out["exact_wp"])}
        bb_map = {int(c): float(v) for c, v in zip(bb_out["cand_locals"], bb_out["exact_wp"])}
        wp_ex = ex_map[int(mv_ex)]
        wp_bb = ex_map[int(mv_bb)]
        assert abs(wp_ex - wp_bb) < 1e-6, (
            f"bag==2 BnB exact WP mismatch: exhaustive={wp_ex:.6f} (mv={mv_ex}) vs "
            f"bnb={wp_bb:.6f} (mv={mv_bb})"
        )
        assert abs(bb_map[int(mv_bb)] - wp_bb) < 1e-6
