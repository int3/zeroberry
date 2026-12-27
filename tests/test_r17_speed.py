"""Unit tests for Rung 17 Tier-1 exact speedups and Tier-2 EOC/pruning/retry controls."""
from __future__ import annotations

import numpy as np
import torch

from zeroberry._lib import Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.policy import _wrap_cuda_batch_bucket
from zeroberry.search import OnlineASSearchPolicy, SearchConfig


def test_cuda_batch_bucket_exact_parity() -> None:
    torch.manual_seed(0)
    layer = torch.nn.Sequential(
        torch.nn.LayerNorm(16),
        torch.nn.Linear(16, 8),
        torch.nn.GELU(),
        torch.nn.Linear(8, 3),
    ).eval()

    def fn(x: torch.Tensor, scale: float = 1.0):
        out = layer(x) * scale
        return out, out.sum(dim=-1)

    wrapped = _wrap_cuda_batch_bucket(fn)
    for n in [1, 2, 3, 7, 8, 9, 15, 16, 17, 33, 64, 100]:
        x = torch.randn(n, 16)
        ref_a, ref_b = fn(x, scale=0.5)
        got_a, got_b = wrapped(x, scale=0.5)
        assert got_a.shape == ref_a.shape
        assert got_b.shape == ref_b.shape
        torch.testing.assert_close(got_a, ref_a, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(got_b, ref_b, atol=1e-6, rtol=1e-6)


def test_weighted_rem_scale_reduces_to_uniform() -> None:
    """Fable §2: weighted (W_rem/W_tot)^2 * (1/ESS_now + 1/ESS_rem) == (R-r)/(n_now*n_tot) for uniform weights."""
    for n_p in [0, 64]:
        for R in [64, 160, 256]:
            for r_done in [16, 48, 96]:
                if r_done >= R:
                    continue
                n_now = float(n_p + r_done)
                n_tot = float(n_p + R)
                unif_scale = float(R - r_done) / (n_now * n_tot)

                w_now = np.full((int(n_now),), 1.0 / n_tot, dtype=np.float64)
                w_rem = np.full((int(R - r_done),), 1.0 / n_tot, dtype=np.float64)
                W_now = float(w_now.sum())
                W_rem = float(w_rem.sum())
                W_tot = W_now + W_rem
                wn = w_now / W_now
                wr = w_rem / W_rem
                ess_now = float(1.0 / np.sum(wn * wn))
                ess_rem = float(1.0 / np.sum(wr * wr))
                rem_frac = W_rem / W_tot
                w_scale = (rem_frac * rem_frac) * (1.0 / ess_now + 1.0 / ess_rem)
                assert abs(w_scale - unif_scale) < 1e-12


class _DummyEOCSearch:
    def __init__(self, wp_table: np.ndarray, *, chunk: int = 16) -> None:
        self.cfg = SearchConfig(
            eoc_stop_eps=0.0002,
            eoc_chunk_worlds=chunk,
            eoc_prune_cands=True,
            se_floor_wp=0.005,
            prior_tau_wp=0.08,
            use_draw_cv=False,
        )
        self.eoc_early_exits = 0
        self.eoc_worlds_saved = 0
        self._last_eoc_eval_worlds = 0
        self._wp_table = wp_table
        self.eval_calls: list[tuple[list[int], int]] = []

    _shrinkage_posterior_deltas = OnlineASSearchPolicy._shrinkage_posterior_deltas
    _eval_worlds_with_eoc = OnlineASSearchPolicy._eval_worlds_with_eoc

    def _eval_worlds_for_cands(self, parent_vec, root_mover, bag_sz, cand_locals, world_seeds, **kw):
        c_idx = cand_locals.tolist()
        w_idx = world_seeds.astype(np.int64)
        self.eval_calls.append((c_idx, int(w_idx.size)))
        return self._wp_table[c_idx][:, w_idx]


def test_eoc_prune_cands_drops_dominated_and_keeps_incumbent() -> None:
    rng = np.random.default_rng(42)
    M, R = 8, 64
    wp_tab = np.zeros((M, R), dtype=np.float64)
    wp_tab[0] = (rng.random(R) < 0.05).astype(np.float64)
    wp_tab[1] = (rng.random(R) < 0.92).astype(np.float64)
    wp_tab[2] = (rng.random(R) < 0.90).astype(np.float64)
    priors = np.array([0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4, 0.4], dtype=np.float64)

    # Case 1: whole-stage early stop when ALL below ref_rank=2 are far behind
    dummy = _DummyEOCSearch(wp_tab)
    wp_out, _, act = dummy._eval_worlds_with_eoc(
        None, 0, 5, np.arange(M, dtype=np.int32), priors, np.arange(R, dtype=np.uint64),
        tau_override=0.08, chunk_worlds_override=16, ref_rank=2,
        prune_cands=True, keep_incumbent=True, return_active_idx=True,
    )
    assert dummy.eoc_early_exits == 1
    assert wp_out.shape[1] < R
    assert dummy._last_eoc_eval_worlds == sum(len(c) * nw for c, nw in dummy.eval_calls)

    # Case 2: cand 3 close to cand 2 -> no whole-stage stop, cands 4..7 pruned, incumbent 0 kept!
    wp_tab2 = wp_tab.copy()
    wp_tab2[3] = (rng.random(R) < 0.88).astype(np.float64)
    dummy2 = _DummyEOCSearch(wp_tab2)
    wp_out2, _, act2 = dummy2._eval_worlds_with_eoc(
        None, 0, 5, np.arange(M, dtype=np.int32), priors, np.arange(R, dtype=np.uint64),
        tau_override=0.08, chunk_worlds_override=16, ref_rank=2,
        prune_cands=True, keep_incumbent=True, return_active_idx=True,
    )
    for k in (0, 1, 2, 3):
        assert k in act2.tolist()
    assert act2.size < M
    assert dummy2.eoc_worlds_saved > 0
    assert wp_out2.shape[0] == act2.size
    assert dummy2._last_eoc_eval_worlds == sum(len(c) * nw for c, nw in dummy2.eval_calls)


def test_stop_on_top1_only_preserves_pooled_stage23_worlds() -> None:
    """Verify stop_on_top1_only=True prunes #4..#6 below #3 but does NOT stop whole stage when #1 and #2 are tied."""
    rng = np.random.default_rng(7)
    M, R = 6, 160
    wp_tab = np.zeros((M, R), dtype=np.float64)
    wp_tab[0] = (rng.random(R) < 0.85).astype(np.float64)
    wp_tab[1] = (rng.random(R) < 0.84).astype(np.float64)
    wp_tab[2] = (rng.random(R) < 0.83).astype(np.float64)
    # cands 3, 4, 5 = 0.0 (far below #3!)
    priors = np.array([0.55, 0.54, 0.53, 0.45, 0.44, 0.43], dtype=np.float64)

    dummy = _DummyEOCSearch(wp_tab, chunk=64)
    wp_out, _, act = dummy._eval_worlds_with_eoc(
        None, 0, 10, np.arange(M, dtype=np.int32), priors, np.arange(R, dtype=np.uint64),
        tau_override=0.0341, chunk_worlds_override=64, ref_rank=3,
        prune_cands=True, stop_on_top1_only=True, return_active_idx=True,
    )
    # Must NOT have stopped early at 64 worlds (must evaluate all 160 worlds for #1..#3!)
    assert wp_out.shape[1] == R
    assert sorted(act.tolist()) == [0, 1, 2]
    assert dummy.eoc_worlds_saved == 3 * (R - 64)

    # Now if #1 dominates EVERYONE (#2..#5 all 0.0), stop_on_top1_only=True SHOULD stop early at 64 worlds!
    wp_dom = np.zeros((M, R), dtype=np.float64)
    wp_dom[0] = 1.0
    dummy_dom = _DummyEOCSearch(wp_dom, chunk=64)
    wp_out_d, _, _ = dummy_dom._eval_worlds_with_eoc(
        None, 0, 10, np.arange(M, dtype=np.int32), priors, np.arange(R, dtype=np.uint64),
        tau_override=0.0341, chunk_worlds_override=64, ref_rank=3,
        prune_cands=True, stop_on_top1_only=True, return_active_idx=True,
    )
    assert wp_out_d.shape[1] == 64
    assert dummy_dom.eoc_early_exits == 1


def test_move_eg_cache_exact_parity() -> None:
    """Verify _move_eg_cache ON vs OFF produces bit-identical wp_chunk, lo/hi, and eg_capped on duplicate bag==0 worlds."""
    ctx = GameContext()
    S = 16
    # Advance 4 distinct games to bag==0, then replicate each 4x into a 16-slot batch!
    with VecGameEnv(ctx, batch_size=4, num_threads=2) as src, \
         VecGameEnv(ctx, batch_size=S, num_threads=2) as sim_a, \
         VecGameEnv(ctx, batch_size=S, num_threads=2) as sim_b:
        src.reset_paired(np.arange(310000, 310004, dtype=np.uint64), np.zeros((4,), dtype=np.int32))
        obs_s, _ = src.observe_and_gen_csr(sort_moves=True, sort_by_equity=False)
        for _ in range(45):
            lv = (obs_s.game_over == 0) & (obs_s.bag_size > 0)
            if not np.any(lv):
                break
            obs_s, _ = src.step_obs_gen_csr(
                np.zeros((4,), dtype=np.int32), auto_reply_policy=Policy.NONE,
                env_mask=lv.astype(np.uint8), sort_moves=True, sort_by_equity=False,
            )
        valid_src = np.flatnonzero((obs_s.game_over == 0) & (obs_s.bag_size == 0))
        assert valid_src.size >= 1
        src_ids = np.array([valid_src[i % valid_src.size] for i in range(S)], dtype=np.int32)

        def _run_loop(sim_vec: VecGameEnv, enable_cache: bool):
            sim_vec.reset_paired(np.arange(S, dtype=np.uint64) + 1, np.zeros((S,), dtype=np.int32))
            for bi in range(S):
                sim_vec.copy_slot_from(src, bi, int(src_ids[bi]))
            obs_c, csr_c = sim_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)

            class _Stub:
                def __init__(self) -> None:
                    self.sim_batch_size = S
                    self._sim_vec = sim_vec
                    self._overlap_eg_gpu = False
                    self.cfg = SearchConfig(late_eg_retry=True, late_eg_no_trunc_fw=True, late_max_plies=8)
                    self.eg_cache_hits = 0
                    self._move_eg_cache = {} if enable_cache else None
                    self._blood_solver = None
                    self.eg0_inner = None

                _solve_eg = OnlineASSearchPolicy._solve_eg
                _run_late_playout_loop = OnlineASSearchPolicy._run_late_playout_loop

                def _eval_late_policy_into(self, obs_cur, csr_cur, mask, acts_cur, **kw):
                    # Deterministic fallback policy (local move 0)
                    acts_cur[mask] = 0

            stub = _Stub()
            wp = np.zeros((S,), dtype=np.float64)
            lo = np.zeros((S,), dtype=np.float64)
            hi = np.ones((S,), dtype=np.float64)
            cap = np.zeros((S,), dtype=bool)
            live = (obs_c.game_over == 0).copy()

            def _twp(tm, arr):
                if not np.any(tm):
                    return
                s0, s1 = sim_vec.get_scores()
                ti = np.flatnonzero(tm)
                sp = s0[ti] - s1[ti]
                arr[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

            stub._run_late_playout_loop(
                obs_cur=obs_c, csr_cur=csr_c, live_cur=live, wp_chunk=wp,
                root_mover=0, bag_ref=3, run_eg=True,
                eg_soft_sec=0.0, eg_hard_sec=0.0, eg_movegen_budget=2000,
                allow_late_as=False, eff_leaf_mode="", term_wp_fn=_twp,
                stats_bag=0, no_trunc_fw_override=True,
                lo_chunk=lo, hi_chunk=hi, eg_capped_chunk=cap,
            )
            return wp, lo, hi, cap, stub.eg_cache_hits

        wp_off, lo_off, hi_off, cap_off, hits_off = _run_loop(sim_a, False)
        wp_on, lo_on, hi_on, cap_on, hits_on = _run_loop(sim_b, True)
        assert hits_off == 0
        assert hits_on >= (S - int(valid_src.size))
        np.testing.assert_array_equal(wp_on, wp_off)
        np.testing.assert_array_equal(lo_on, lo_off)
        np.testing.assert_array_equal(hi_on, hi_off)
        np.testing.assert_array_equal(cap_on, cap_off)
