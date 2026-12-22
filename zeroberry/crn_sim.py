"""Zero-prior 2-ply Common-Random-Number (CRN) Neural Simulation engine.

Uses ONLY crossword game rules + our own zero-prior NeuralQPolicy (zero KLV/static equity):
  1. Score all legal moves at parent state s with Q(s, a), select Top-K candidates.
  2. For each parent state and CRN world w in 0..R-1:
       - Return opponent's hidden rack to the bag (strictly public unseen pool).
       - Seed & shuffle the unseen pool deterministically with world_seed(b, w).
       - Draw opponent's rack from opponent's side of the bag (IDENTICAL across all K moves).
       - Play candidate move a_k (mover refills from the opposite side of the bag, aligned
         across candidates even when tile counts differ!).
       - Opponent plays greedy neural reply b* = argmax_b Q(s', b).
       - Evaluate mover's resulting ply-2 state s'' with max_c Q(s'', c) (or exact terminal
         outcome if the game ended at ply 1 or ply 2).
  3. Average (spread, WDL_probs, opp_reply_score) over the R CRN worlds (R_eff=1 when bag==0,
     since all unseen tiles are deterministically the opponent's rack).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from zeroberry._lib import MoveType, Policy
from zeroberry.env import CSRMovesView, ObsView, GameContext, VecGameEnv
from zeroberry.eval import (
    PairedEvalSummary,
    _BehaviorAccumulator,
    summarize_paired_scores,
)
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import compute_rank_score_from_wp


@dataclass
class CRNBatchResult:
    """2-ply CRN evaluation output for a batch of `live_envs`."""

    live_envs: np.ndarray            # [L] int32 parent env indices
    cand_local_idx: np.ndarray       # [L, K] int32 (-1 for unused slots when num_moves < K)
    num_cands: np.ndarray            # [L] int32 in [1, K]
    sim_spread: np.ndarray           # [L, K] float32 (points, mover perspective)
    sim_wdl: np.ndarray              # [L, K, 3] float32 ([P(L), P(D), P(W)], mover perspective)
    sim_opp_reply_score: np.ndarray  # [L, K] float32 (mean opponent reply score when non-terminal)
    sim_has_opp_reply: np.ndarray    # [L, K] float32 (fraction of worlds with opponent reply)
    sim_spread_std: np.ndarray       # [L, K] float32 (sample std of ply-2/4 leaf spread across worlds)
    sim_diff_se: np.ndarray          # [L, K] float32 (exact paired CRN SE of cand_k - cand_0 spread)
    sim_terminal_frac: np.ndarray    # [L, K] float32 (fraction of worlds reaching exact terminal state)
    best_local_action: np.ndarray    # [L] int32 chosen local move index in parent_csr


class CRN2PlyEvaluator:
    """Reusable C+GPU 2-ply CRN neural simulator backed by a persistent child VecGameEnv."""

    def __init__(
        self,
        ctx: GameContext,
        policy: NeuralQPolicy,
        top_k: int = 8,
        num_worlds: int = 8,
        sim_batch_size: int = 1024,
        num_threads: int = 20,
        seed: int = 12345,
        include_greedy_and_exch: bool | None = None,
        candidate_mode: str = "neural_topk",
        endgame_4ply_bag_thresh: int = -1,
        midgame_plies: int = 2,
        late_terminal_bag_thresh: int = -1,
        late_num_worlds: int = 0,
        late_max_plies: int = 20,
        late_eg_solve: bool = True,
        late_eg_soft_sec: float = 0.010,
        late_eg_hard_sec: float = 0.025,
        late_eg_movegen_budget: int = 0,
        late_eg_retry: bool = False,
        peg_diverse_bag_thresh: int = -1,
        rollout_as_k: int = 0,
        preserve_opp_leave: bool = False,
        as_leaf_policy: Any = None,
        as_prop_k: int = 48,
    ) -> None:
        if top_k < 1 or num_worlds < 1:
            raise ValueError("top_k and num_worlds must be >= 1")
        if midgame_plies not in (2, 4, 6):
            raise ValueError(f"midgame_plies must be 2, 4, or 6; got {midgame_plies!r}")
        if late_max_plies < 2:
            raise ValueError(f"late_max_plies must be >= 2; got {late_max_plies!r}")
        if rollout_as_k < 0:
            raise ValueError(f"rollout_as_k must be >= 0; got {rollout_as_k!r}")
        if rollout_as_k > 0 and as_leaf_policy is None:
            raise ValueError("rollout_as_k > 0 requires as_leaf_policy")
        if include_greedy_and_exch is True and candidate_mode == "neural_topk":
            candidate_mode = "legacy_reserved"
        if candidate_mode not in ("neural_topk", "neural_plus_explore", "legacy_reserved", "as_broad"):
            raise ValueError(f"Unsupported candidate_mode: {candidate_mode!r}")
        if candidate_mode == "as_broad" and as_leaf_policy is None:
            raise ValueError("candidate_mode='as_broad' requires as_leaf_policy")
        if candidate_mode == "as_broad" and top_k < 6:
            raise ValueError("candidate_mode='as_broad' requires top_k >= 6")
        if as_prop_k < 1:
            raise ValueError("as_prop_k must be >= 1")
        min_slots = top_k * num_worlds
        if sim_batch_size < min_slots:
            sim_batch_size = min_slots
        self.ctx = ctx
        self.policy = policy
        self.top_k = int(top_k)
        self.num_worlds = int(num_worlds)
        self.sim_batch_size = int(sim_batch_size)
        self.candidate_mode = str(candidate_mode)
        self.include_greedy_and_exch = self.candidate_mode == "legacy_reserved"
        self.endgame_4ply_bag_thresh = int(endgame_4ply_bag_thresh)
        self.midgame_plies = int(midgame_plies)
        self.late_terminal_bag_thresh = int(late_terminal_bag_thresh)
        self.late_num_worlds = int(late_num_worlds)
        self.late_max_plies = int(late_max_plies)
        self.late_eg_solve = bool(late_eg_solve)
        self.late_eg_soft_sec = float(late_eg_soft_sec)
        self.late_eg_hard_sec = float(late_eg_hard_sec)
        self.late_eg_movegen_budget = int(late_eg_movegen_budget)
        self.late_eg_retry = bool(late_eg_retry)
        self.peg_diverse_bag_thresh = int(peg_diverse_bag_thresh)
        self.rollout_as_k = int(rollout_as_k)
        self.preserve_opp_leave = bool(preserve_opp_leave)
        self.as_leaf_policy = as_leaf_policy
        self.as_prop_k = int(as_prop_k)
        self._rng = np.random.default_rng(seed)
        self._sim_vec = VecGameEnv(
            ctx,
            batch_size=self.sim_batch_size,
            num_threads=num_threads,
            include_diagnostics=False,
        )

    def close(self) -> None:
        if getattr(self, "_sim_vec", None) is not None:
            self._sim_vec.close()
            self._sim_vec = None

    def __enter__(self) -> CRN2PlyEvaluator:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _select_candidates(
        self,
        parent_obs: ObsView,
        parent_csr: CSRMovesView,
        live_envs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select up to `top_k` candidate local move indices per env in `live_envs`."""
        L = int(live_envs.size)
        K = self.top_k
        cand_local = np.full((L, K), -1, dtype=np.int32)
        num_cands = np.zeros((L,), dtype=np.int32)

        with torch.inference_mode():
            rank_t, _, sp_pts_t, _, ei_compact, valid_mask = (
                self.policy._score_csr_tensors_with_probs(parent_obs, parent_csr, live_envs)
            )
            if self.policy.rank_mode == "spread":
                base_t = sp_pts_t
            elif self.policy.rank_mode == "hybrid":
                bag_gt = torch.from_numpy(
                    (parent_obs.bag_size[live_envs] > self.policy.hybrid_bag_threshold)
                ).to(self.policy.device)
                base_t = torch.where(bag_gt[ei_compact], sp_pts_t, rank_t)
            else:
                base_t = rank_t
            # Add tiny tie-breaking jitter so move-list order never leaks into top-K selection
            jitter = (
                torch.rand(
                    (base_t.shape[0],),
                    generator=self.policy._torch_gen,
                    device=self.policy.device,
                    dtype=torch.float32,
                )
                * self.policy.tie_tol
            )
            scores_sel = (base_t + jitter).cpu().numpy()

        offsets = parent_csr.move_offsets
        mtypes_all = parent_csr.move_type
        raw_scores_all = parent_csr.score

        # Map compact scores back to per-env segments
        if valid_mask is None:
            seg_starts = offsets[live_envs]
            seg_ends = offsets[live_envs + 1]
        else:
            counts_c = np.bincount(ei_compact.cpu().numpy(), minlength=L)
            c_offs = np.zeros((L + 1,), dtype=np.int64)
            np.cumsum(counts_c, out=c_offs[1:])
            seg_starts = c_offs[:-1]
            seg_ends = c_offs[1:]

        # Optional AS-broad root candidate scoring (scores Q's top as_prop_k with AS).
        # When peg_diverse_bag_thresh >= 0, split PEG envs so only bag <= thresh pays include_per_tp_k=1.
        as_cand_rows: list[np.ndarray] | None = None
        if self.candidate_mode == "as_broad" and self.as_leaf_policy is not None and L > 0:
            as_cand_rows = [np.empty((0,), dtype=np.int32) for _ in range(L)]
            env_to_ci = {int(env_i): ci for ci, env_i in enumerate(live_envs)}
            n_envs_total = parent_obs.board_tiles.shape[0]
            peg_mask = np.zeros((n_envs_total,), dtype=bool)
            std_mask = np.zeros((n_envs_total,), dtype=bool)
            if self.peg_diverse_bag_thresh >= 0:
                is_peg_live = parent_obs.bag_size[live_envs] <= self.peg_diverse_bag_thresh
                peg_mask[live_envs[is_peg_live]] = True
                std_mask[live_envs[~is_peg_live]] = True
            else:
                std_mask[live_envs] = True

            if np.any(std_mask):
                s_envs, s_loc, _, _, s_nc = self.as_leaf_policy.score_top_k(
                    parent_obs, parent_csr, std_mask, top_k=max(K, self.as_prop_k)
                )
                for row_i, env_i in enumerate(s_envs):
                    nc_i = int(s_nc[row_i])
                    as_cand_rows[env_to_ci[int(env_i)]] = s_loc[row_i, :nc_i]
            if np.any(peg_mask):
                p_envs, p_loc, _, _, p_nc = self.as_leaf_policy.score_top_k(
                    parent_obs,
                    parent_csr,
                    peg_mask,
                    top_k=max(K, self.as_prop_k),
                    include_per_tp_k=1,
                )
                for row_i, env_i in enumerate(p_envs):
                    nc_i = int(p_nc[row_i])
                    as_cand_rows[env_to_ci[int(env_i)]] = p_loc[row_i, :nc_i]

        tplayed_all = parent_csr.tiles_played

        for ci, env_i in enumerate(live_envs):
            lo = int(offsets[env_i])
            hi = int(offsets[env_i + 1])
            n = hi - lo
            if n <= 0:
                continue
            seg = scores_sel[int(seg_starts[ci]) : int(seg_ends[ci])]
            if n <= K:
                if self.candidate_mode == "as_broad" and as_cand_rows is not None and as_cand_rows[ci].size > 0:
                    as_row = as_cand_rows[ci]
                    nc_a = min(int(as_row.size), K)
                    cand_local[ci, :nc_a] = as_row[:nc_a]
                    num_cands[ci] = nc_a
                else:
                    order = np.argsort(-seg)
                    cand_local[ci, :n] = order.astype(np.int32)
                    num_cands[ci] = n
                continue

            # Top-K sorted descending by base_score
            top_part = np.argpartition(seg, n - K)[n - K :]
            top_sorted = top_part[np.argsort(-seg[top_part])]

            selected: list[int] = []
            used: set[int] = set()

            if self.candidate_mode == "as_broad" and as_cand_rows is not None and K >= 6:
                as_row = as_cand_rows[ci]
                is_peg_env = (
                    self.peg_diverse_bag_thresh >= 0
                    and int(parent_obs.bag_size[env_i]) <= self.peg_diverse_bag_thresh
                )
                if is_peg_env:
                    # PEG-diverse zero-prior coverage: top (K-8) AS moves (at least 1, keeping AS #1 at slot 0)
                    # + best AS move per distinct tiles_played bucket (PASS=0, placements 1..7)
                    # so sticking/emptying/tempo moves are all represented in K candidates!
                    n_as_core = max(1, K - 8)
                    for idx in as_row[:n_as_core]:
                        ii = int(idx)
                        if ii >= 0 and ii not in used:
                            selected.append(ii)
                            used.add(ii)
                    seen_tp: set[int] = set()
                    for ii in selected:
                        mt_i = int(mtypes_all[lo + ii])
                        if mt_i == int(MoveType.PASS):
                            seen_tp.add(0)
                        elif mt_i == int(MoveType.TILE_PLACEMENT):
                            seen_tp.add(int(tplayed_all[lo + ii]))
                    # Walk as_row in AS-ranked order to grab best move for each missing bucket 0..7
                    for idx in as_row:
                        if len(selected) >= K or len(seen_tp) >= 8:
                            break
                        ii = int(idx)
                        if ii < 0 or ii in used:
                            continue
                        mt_i = int(mtypes_all[lo + ii])
                        if mt_i == int(MoveType.PASS):
                            bkt = 0
                        elif mt_i == int(MoveType.TILE_PLACEMENT):
                            bkt = int(tplayed_all[lo + ii])
                        else:
                            continue
                        if bkt not in seen_tp:
                            seen_tp.add(bkt)
                            selected.append(ii)
                            used.add(ii)
                    # Optional best exchange when legal (bag >= 7) if still room
                    if len(selected) < K:
                        exch_local = np.flatnonzero(mtypes_all[lo:hi] == int(MoveType.EXCHANGE))
                        if exch_local.size > 0:
                            best_ex = int(exch_local[int(np.argmax(seg[exch_local]))])
                            if best_ex not in used:
                                selected.append(best_ex)
                                used.add(best_ex)
                else:
                    # Broad zero-prior coverage: top (K-4) AS from Q top-48 + up to 2 Q-disagreement
                    # moves + best neural exchange + 1 lower-rank exploratory move.
                    n_as_core = K - 4
                    for idx in as_row[:n_as_core]:
                        ii = int(idx)
                        if ii >= 0 and ii not in used:
                            selected.append(ii)
                            used.add(ii)
                    q_added = 0
                    for idx in top_sorted:
                        if q_added >= 2 or len(selected) >= K:
                            break
                        ii = int(idx)
                        if ii not in used:
                            selected.append(ii)
                            used.add(ii)
                            q_added += 1
                    if len(selected) < K:
                        exch_local = np.flatnonzero(mtypes_all[lo:hi] == int(MoveType.EXCHANGE))
                        if exch_local.size > 0:
                            best_ex = int(exch_local[int(np.argmax(seg[exch_local]))])
                            if best_ex not in used:
                                selected.append(best_ex)
                                used.add(best_ex)
                    if len(selected) < K:
                        pool_k = min(n, max(48, K + 16))
                        if pool_k > K:
                            wide = np.argpartition(seg, n - pool_k)[n - pool_k :]
                            pool = [int(i) for i in wide if int(i) not in used]
                            if pool:
                                pick = int(self._rng.choice(pool))
                                selected.append(pick)
                                used.add(pick)
                for idx in as_row:
                    if len(selected) >= K:
                        break
                    ii = int(idx)
                    if ii >= 0 and ii not in used:
                        selected.append(ii)
                        used.add(ii)
                for idx in top_sorted:
                    if len(selected) >= K:
                        break
                    ii = int(idx)
                    if ii not in used:
                        selected.append(ii)
                        used.add(ii)
            elif self.candidate_mode == "legacy_reserved" and K >= 3:
                # Legacy mode: reserve up to 2 slots (best legal exchange + highest raw-score play)
                n_core = K - 2
                for idx in top_sorted[:n_core]:
                    ii = int(idx)
                    selected.append(ii)
                    used.add(ii)

                # Best exchange by neural score
                exch_local = np.flatnonzero(mtypes_all[lo:hi] == int(MoveType.EXCHANGE))
                if exch_local.size > 0:
                    best_ex = int(exch_local[int(np.argmax(seg[exch_local]))])
                    if best_ex not in used:
                        selected.append(best_ex)
                        used.add(best_ex)

                # Highest raw-score move (random tie-break via tiny jitter)
                raw_seg = raw_scores_all[lo:hi]
                max_raw = raw_seg.max()
                best_raw_cands = np.flatnonzero(raw_seg == max_raw)
                best_raw = int(
                    best_raw_cands[0]
                    if best_raw_cands.size == 1
                    else self._rng.choice(best_raw_cands)
                )
                if best_raw not in used and len(selected) < K:
                    selected.append(best_raw)
                    used.add(best_raw)

                # Fill remaining slots from top_sorted
                for idx in top_sorted:
                    if len(selected) >= K:
                        break
                    ii = int(idx)
                    if ii not in used:
                        selected.append(ii)
                        used.add(ii)
            elif self.candidate_mode == "neural_plus_explore" and K >= 4:
                # Zero-prior proposal diversity: keep top-(K-1) neural moves + 1 exploratory
                # slot (50% best neural exchange if unseen, else random neural rank K-1..min(n, max(24, K+8))).
                for idx in top_sorted[: K - 1]:
                    ii = int(idx)
                    selected.append(ii)
                    used.add(ii)
                extra_idx: int | None = None
                if float(self._rng.random()) < 0.5:
                    exch_local = np.flatnonzero(mtypes_all[lo:hi] == int(MoveType.EXCHANGE))
                    if exch_local.size > 0:
                        best_ex = int(exch_local[int(np.argmax(seg[exch_local]))])
                        if best_ex not in used:
                            extra_idx = best_ex
                if extra_idx is None:
                    pool_k = min(n, max(24, K + 8))
                    if pool_k > K:
                        wide = np.argpartition(seg, n - pool_k)[n - pool_k :]
                        pool = [int(i) for i in wide if int(i) not in used]
                        if pool:
                            extra_idx = int(self._rng.choice(pool))
                if extra_idx is not None:
                    selected.append(extra_idx)
                    used.add(extra_idx)
                for idx in top_sorted:
                    if len(selected) >= K:
                        break
                    ii = int(idx)
                    if ii not in used:
                        selected.append(ii)
                        used.add(ii)
            else:
                selected = [int(x) for x in top_sorted[:K]]

            m = len(selected)
            cand_local[ci, :m] = selected
            num_cands[ci] = m

        return cand_local, num_cands

    def evaluate_batch(
        self,
        parent_vec: VecGameEnv,
        parent_obs: ObsView,
        parent_csr: CSRMovesView,
        live_mask: np.ndarray,
    ) -> CRNBatchResult:
        """Run 2-ply CRN neural simulation for all live envs in `parent_vec`."""
        live_envs = np.flatnonzero(live_mask).astype(np.int32)
        L = int(live_envs.size)
        K = self.top_k
        R = self.num_worlds

        cand_local, num_cands = self._select_candidates(parent_obs, parent_csr, live_envs)
        sim_spread = np.zeros((L, K), dtype=np.float32)
        sim_wdl = np.zeros((L, K, 3), dtype=np.float32)
        sim_opp_sc = np.zeros((L, K), dtype=np.float32)
        sim_has_opp = np.zeros((L, K), dtype=np.float32)
        sim_spread_std = np.zeros((L, K), dtype=np.float32)
        sim_diff_se = np.zeros((L, K), dtype=np.float32)
        sim_term_frac = np.zeros((L, K), dtype=np.float32)
        best_actions = np.full((L,), -1, dtype=np.int32)

        if L == 0:
            return CRNBatchResult(
                live_envs=live_envs,
                cand_local_idx=cand_local,
                num_cands=num_cands,
                sim_spread=sim_spread,
                sim_wdl=sim_wdl,
                sim_opp_reply_score=sim_opp_sc,
                sim_has_opp_reply=sim_has_opp,
                sim_spread_std=sim_spread_std,
                sim_diff_se=sim_diff_se,
                sim_terminal_frac=sim_term_frac,
                best_local_action=best_actions,
            )

        # Flat vectorized accumulators over CRN worlds (length L * K)
        lk = L * K
        sum_spread_f = np.zeros((lk,), dtype=np.float64)
        sum_spread2_f = np.zeros((lk,), dtype=np.float64)
        sum_diff0_f = np.zeros((lk,), dtype=np.float64)
        sum_diff0_2_f = np.zeros((lk,), dtype=np.float64)
        sum_wdl_f = np.zeros((lk, 3), dtype=np.float64)
        sum_opp_sc_f = np.zeros((lk,), dtype=np.float64)
        cnt_opp_f = np.zeros((lk,), dtype=np.int32)
        cnt_worlds_f = np.zeros((lk,), dtype=np.int32)
        cnt_term_f = np.zeros((lk,), dtype=np.int32)

        # Pack `(ci, w, k)` tasks into sim_batch_size chunks so sim_vec runs near 100% fill
        S = self.sim_batch_size
        src_env_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        seed_buf = np.zeros((S,), dtype=np.uint64)
        # Metadata to scatter results back to (ci, k)
        slot_ci = np.zeros((S,), dtype=np.int32)
        slot_k = np.zeros((S,), dtype=np.int32)
        slot_mover = np.zeros((S,), dtype=np.int32)
        slot_want_late = np.zeros((S,), dtype=bool)
        slot_target_plies = np.zeros((S,), dtype=np.int32)

        def _record_terminal(
            term_mask: np.ndarray,
            leaf_sp: np.ndarray,
            leaf_wdl: np.ndarray,
            is_term: np.ndarray,
        ) -> None:
            if not np.any(term_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            t_idx = np.flatnonzero(term_mask)
            mv = slot_mover[t_idx]
            my_f = np.where(mv == 0, s0[t_idx], s1[t_idx])
            op_f = np.where(mv == 0, s1[t_idx], s0[t_idx])
            sp = my_f - op_f
            leaf_sp[t_idx] = sp.astype(np.float32)
            leaf_wdl[t_idx, 2] = (sp > 0).astype(np.float32)
            leaf_wdl[t_idx, 1] = (sp == 0).astype(np.float32)
            leaf_wdl[t_idx, 0] = (sp < 0).astype(np.float32)
            is_term[t_idx] = True

        def _flush_chunk(n_used: int) -> None:
            if n_used == 0:
                return
            if n_used < S:
                src_env_buf[n_used:] = -1

            obs_cur, csr_cur = self._sim_vec.fork_crn_csr(
                parent_vec,
                src_env_buf,
                cand_buf,
                seed_buf,
                sort_by_equity=False,
                sort_moves=False,
                preserve_opp_leave=self.preserve_opp_leave,
            )

            leaf_sp = np.zeros((n_used,), dtype=np.float32)
            leaf_wdl = np.zeros((n_used, 3), dtype=np.float32)
            opp_sc = np.zeros((n_used,), dtype=np.float32)
            has_opp = np.zeros((n_used,), dtype=np.uint8)
            is_term = np.zeros((n_used,), dtype=bool)

            active_1 = np.zeros((S,), dtype=bool)
            active_1[:n_used] = True
            term1 = active_1 & (obs_cur.game_over == 1)
            live_cur = active_1 & (obs_cur.game_over == 0)

            _record_terminal(term1, leaf_sp, leaf_wdl, is_term)

            if np.any(live_cur):
                tried_eg = np.zeros((S,), dtype=bool)
                max_plies = int(slot_target_plies[:n_used].max())
                for ply in range(1, max_plies + 1):
                    if not np.any(live_cur):
                        break

                    acts_cur = np.full((S,), -1, dtype=np.int32)
                    has_preset_act = np.zeros((S,), dtype=bool)

                    # 1. Exact minimax endgame solving (1-shot per slot) for late-terminal worlds reaching bag==0.
                    # Uses first_win=False so both exact final spread AND exact WDL are preserved for training!
                    if self.late_eg_solve:
                        eg_m = live_cur & slot_want_late & (obs_cur.bag_size == 0) & (
                            True if self.late_eg_retry else (~tried_eg)
                        )
                        if np.any(eg_m):
                            tried_eg[eg_m] = True
                            if self.late_eg_movegen_budget > 0:
                                eb_i, eb_sp, eb_d, eb_st = self._sim_vec.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    movegen_budget=self.late_eg_movegen_budget,
                                    first_win=False,
                                    return_stats=True,
                                )
                            else:
                                eb_i, eb_sp, eb_d, eb_st = self._sim_vec.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    soft_time_limit=self.late_eg_soft_sec,
                                    hard_time_limit=self.late_eg_hard_sec,
                                    first_win=False,
                                    return_stats=True,
                                )
                            for b_i in np.flatnonzero(eg_m):
                                bi = int(b_i)
                                if int(eb_i[bi]) < 0:
                                    continue
                                if bool(eb_st["is_exact"][bi]):
                                    if ply == 1:
                                        flat_op = int(csr_cur.move_offsets[bi]) + int(eb_i[bi])
                                        opp_sc[bi] = float(csr_cur.score[flat_op])
                                        has_opp[bi] = 1
                                    fin_mover_sp = (
                                        int(obs_cur.my_score[bi])
                                        - int(obs_cur.opp_score[bi])
                                        + int(eb_sp[bi])
                                    )
                                    root_sp = (
                                        fin_mover_sp
                                        if int(obs_cur.player_on_turn[bi]) == int(slot_mover[bi])
                                        else -fin_mover_sp
                                    )
                                    leaf_sp[bi] = float(root_sp)
                                    leaf_wdl[bi, 2] = 1.0 if root_sp > 0 else 0.0
                                    leaf_wdl[bi, 1] = 1.0 if root_sp == 0 else 0.0
                                    leaf_wdl[bi, 0] = 1.0 if root_sp < 0 else 0.0
                                    is_term[bi] = True
                                    live_cur[bi] = False
                                elif int(eb_d[bi]) >= 2:
                                    acts_cur[bi] = int(eb_i[bi])
                                    has_preset_act[bi] = True

                    if not np.any(live_cur):
                        break

                    # 2. Separate midgame slots reaching their even target leaf ply vs slots still stepping
                    leaf_now = live_cur & (~slot_want_late) & (slot_target_plies == ply)
                    step_now = live_cur & (~leaf_now)
                    # Use AS rollout ONLY on late-terminal slots (where Oracle X-ray showed -43%..-100% regret cut);
                    # midgame stepping plies stay fast Q + double-estimator AS leaf!
                    step_as = (
                        (step_now & (~has_preset_act) & slot_want_late)
                        if (self.rollout_as_k > 0 and self.as_leaf_policy is not None)
                        else np.zeros((S,), dtype=bool)
                    )
                    need_q = leaf_now | (step_now & (~has_preset_act) & (~step_as))

                    q_acts = None
                    q_wdl = None
                    q_sp = None
                    if np.any(need_q):
                        q_acts, q_wdl, q_sp = self.policy.best_move_values(obs_cur, csr_cur, need_q)
                        nq_idx = np.flatnonzero(need_q)
                        if np.any(q_acts[nq_idx] < 0):
                            raise RuntimeError(f"best_move_values returned -1 at ply {ply}")

                    if np.any(leaf_now):
                        lf_idx = np.flatnonzero(leaf_now)
                        if not np.all(obs_cur.player_on_turn[lf_idx] == slot_mover[lf_idx]):
                            raise RuntimeError(f"Perspective mismatch at ply-{ply} leaf")
                        assert q_acts is not None and q_wdl is not None and q_sp is not None
                        if self.as_leaf_policy is not None:
                            _, as_wdl_l, as_sp_l = self.as_leaf_policy.score_selected_moves(
                                obs_cur, csr_cur, leaf_now, q_acts
                            )
                            leaf_sp[lf_idx] = as_sp_l
                            leaf_wdl[lf_idx] = as_wdl_l
                        else:
                            leaf_sp[lf_idx] = q_sp[lf_idx]
                            leaf_wdl[lf_idx] = q_wdl[lf_idx]
                        live_cur[leaf_now] = False

                    if np.any(step_now):
                        fill_q = step_now & (~has_preset_act) & (~step_as)
                        if np.any(fill_q):
                            assert q_acts is not None
                            acts_cur[fill_q] = q_acts[fill_q]
                        if np.any(step_as):
                            assert self.as_leaf_policy is not None
                            st_envs, st_loc, _, _, st_nc = self.as_leaf_policy.score_top_k(
                                obs_cur, csr_cur, step_as, top_k=self.rollout_as_k,
                                fast_single=True,
                            )
                            for row_i, env_i in enumerate(st_envs):
                                acts_cur[int(env_i)] = (
                                    int(st_loc[row_i, 0]) if int(st_nc[row_i]) > 0 else 0
                                )
                        if ply == 1:
                            # Read opponent reply score BEFORE step_obs_gen_csr overwrites shared buffers
                            st1_idx = np.flatnonzero(step_now)
                            flat_opp = csr_cur.move_offsets[st1_idx] + acts_cur[st1_idx]
                            opp_sc[st1_idx] = csr_cur.score[flat_opp].astype(np.float32)
                            has_opp[st1_idx] = 1
                        obs_cur, csr_cur = self._sim_vec.step_obs_gen_csr(
                            move_indices=acts_cur,
                            auto_reply_policy=Policy.NONE,
                            env_mask=step_now.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term_now = step_now & (obs_cur.game_over == 1)
                        _record_terminal(term_now, leaf_sp, leaf_wdl, is_term)
                        live_cur = step_now & (obs_cur.game_over == 0)

                # 3. Rare fallback if any late-terminal world is still live after late_max_plies
                if np.any(live_cur):
                    rem_idx = np.flatnonzero(live_cur)
                    q_acts_r, q_wdl_r, q_sp_r = self.policy.best_move_values(obs_cur, csr_cur, live_cur)
                    if self.as_leaf_policy is not None:
                        _, r_wdl, r_sp = self.as_leaf_policy.score_selected_moves(
                            obs_cur, csr_cur, live_cur, q_acts_r
                        )
                    else:
                        r_sp = q_sp_r[rem_idx]
                        r_wdl = q_wdl_r[rem_idx]
                    same_side = obs_cur.player_on_turn[rem_idx] == slot_mover[rem_idx]
                    leaf_sp[rem_idx] = np.where(same_side, r_sp, -r_sp)
                    leaf_wdl[rem_idx] = np.where(same_side[:, None], r_wdl, r_wdl[:, ::-1])

            # Vectorized scatter reduction into (ci, k) + exact within-world CRN diff moments
            ci_u = slot_ci[:n_used]
            k_u = slot_k[:n_used]
            flat_ck = ci_u * K + k_u
            sp64 = leaf_sp.astype(np.float64)
            # Every (ci, w) block packs k=0..nc-1 contiguously, so slot (s - k) is cand 0 in same world
            k0_slots = np.arange(n_used, dtype=np.int32) - k_u
            diff0 = sp64 - sp64[k0_slots]

            sum_spread_f[:] += np.bincount(flat_ck, weights=sp64, minlength=lk)
            sum_spread2_f[:] += np.bincount(flat_ck, weights=sp64 * sp64, minlength=lk)
            sum_diff0_f[:] += np.bincount(flat_ck, weights=diff0, minlength=lk)
            sum_diff0_2_f[:] += np.bincount(flat_ck, weights=diff0 * diff0, minlength=lk)
            for c_idx in range(3):
                sum_wdl_f[:, c_idx] += np.bincount(
                    flat_ck, weights=leaf_wdl[:, c_idx].astype(np.float64), minlength=lk
                )
            cnt_worlds_f[:] += np.bincount(flat_ck, minlength=lk).astype(np.int32)
            cnt_term_f[:] += np.bincount(
                flat_ck, weights=is_term.astype(np.int32), minlength=lk
            ).astype(np.int32)
            opp_f = has_opp.astype(np.float64)
            sum_opp_sc_f[:] += np.bincount(
                flat_ck, weights=opp_sc.astype(np.float64) * opp_f, minlength=lk
            )
            cnt_opp_f[:] += np.bincount(
                flat_ck, weights=has_opp.astype(np.int32), minlength=lk
            ).astype(np.int32)

        used = 0
        for ci, env_i in enumerate(live_envs):
            nc = int(num_cands[ci])
            if nc <= 0:
                continue
            # When bag == 0, all unseen tiles ARE opponent's rack -> 1 deterministic world is exact!
            bag_i = int(parent_obs.bag_size[env_i])
            want_late = bag_i <= self.late_terminal_bag_thresh
            if bag_i == 0:
                r_eff = 1
            elif want_late and self.late_num_worlds > 0:
                r_eff = min(R, self.late_num_worlds)
            else:
                r_eff = R
            if want_late:
                target_p = self.late_max_plies
            elif bag_i <= self.endgame_4ply_bag_thresh:
                target_p = max(4, self.midgame_plies)
            else:
                target_p = self.midgame_plies
            mv = int(parent_obs.player_on_turn[env_i])
            w_seeds = self._rng.integers(1, np.uint64(2**63 - 1), size=r_eff, dtype=np.uint64)

            for w in range(r_eff):
                if used + nc > S:
                    _flush_chunk(used)
                    used = 0
                ws = np.uint64(w_seeds[w])
                for k in range(nc):
                    src_env_buf[used] = int(env_i)
                    cand_buf[used] = int(cand_local[ci, k])
                    seed_buf[used] = ws
                    slot_ci[used] = ci
                    slot_k[used] = k
                    slot_mover[used] = mv
                    slot_want_late[used] = want_late
                    slot_target_plies[used] = target_p
                    used += 1

        _flush_chunk(used)

        # Reshape flat accumulators back to (L, K)
        sum_spread = sum_spread_f.reshape(L, K)
        sum_spread2 = sum_spread2_f.reshape(L, K)
        sum_diff0 = sum_diff0_f.reshape(L, K)
        sum_diff0_2 = sum_diff0_2_f.reshape(L, K)
        sum_wdl = sum_wdl_f.reshape(L, K, 3)
        sum_opp_sc = sum_opp_sc_f.reshape(L, K)
        cnt_opp = cnt_opp_f.reshape(L, K)
        cnt_worlds = cnt_worlds_f.reshape(L, K)
        cnt_term = cnt_term_f.reshape(L, K)

        # Normalize over worlds and pick best move per env
        for ci, env_i in enumerate(live_envs):
            nc = int(num_cands[ci])
            if nc <= 0:
                continue
            cw_int = cnt_worlds[ci, :nc]
            cw = np.maximum(cw_int, 1).astype(np.float64)
            sp_avg = (sum_spread[ci, :nc] / cw).astype(np.float32)
            wdl_avg = (sum_wdl[ci, :nc] / cw[:, None]).astype(np.float32)
            # Ensure WDL probabilities sum to 1 cleanly
            wdl_sum = np.maximum(wdl_avg.sum(axis=-1, keepdims=True), 1e-8)
            wdl_avg = wdl_avg / wdl_sum

            sim_spread[ci, :nc] = sp_avg
            sim_wdl[ci, :nc] = wdl_avg
            sim_has_opp[ci, :nc] = (cnt_opp[ci, :nc] / cw).astype(np.float32)
            sim_opp_sc[ci, :nc] = (
                sum_opp_sc[ci, :nc] / np.maximum(cnt_opp[ci, :nc], 1)
            ).astype(np.float32)
            sim_term_frac[ci, :nc] = (cnt_term[ci, :nc] / cw).astype(np.float32)

            multi = cw_int > 1
            if np.any(multi):
                n_m = cw[multi]
                s1 = sum_spread[ci, :nc][multi]
                s2 = sum_spread2[ci, :nc][multi]
                var_sp = np.maximum((s2 - (s1 * s1) / n_m) / (n_m - 1.0), 0.0)
                std_arr = np.zeros((nc,), dtype=np.float32)
                std_arr[multi] = np.sqrt(var_sp).astype(np.float32)
                sim_spread_std[ci, :nc] = std_arr

                d1 = sum_diff0[ci, :nc][multi]
                d2 = sum_diff0_2[ci, :nc][multi]
                var_d = np.maximum((d2 - (d1 * d1) / n_m) / (n_m - 1.0), 0.0)
                se_arr = np.zeros((nc,), dtype=np.float32)
                se_arr[multi] = np.sqrt(var_d / n_m).astype(np.float32)
                se_arr[0] = 0.0
                sim_diff_se[ci, :nc] = se_arr

            if self.policy.rank_mode == "spread" or (
                self.policy.rank_mode == "hybrid"
                and int(parent_obs.bag_size[env_i]) > self.policy.hybrid_bag_threshold
            ):
                scores_k = sp_avg
            else:
                wp_k = torch.from_numpy(wdl_avg[:, 2] + 0.5 * wdl_avg[:, 1])
                sp_k = torch.from_numpy(sp_avg / 100.0)
                scores_k = compute_rank_score_from_wp(wp_k, sp_k).numpy()

            best_k = int(np.argmax(scores_k))
            best_actions[ci] = int(cand_local[ci, best_k])

        return CRNBatchResult(
            live_envs=live_envs,
            cand_local_idx=cand_local,
            num_cands=num_cands,
            sim_spread=sim_spread,
            sim_wdl=sim_wdl,
            sim_opp_reply_score=sim_opp_sc,
            sim_has_opp_reply=sim_has_opp,
            sim_spread_std=sim_spread_std,
            sim_diff_se=sim_diff_se,
            sim_terminal_frac=sim_term_frac,
            best_local_action=best_actions,
        )


def evaluate_crn_2ply_paired(
    ctx: GameContext,
    crn_eval: CRN2PlyEvaluator,
    opponent_policy: Policy = Policy.HASTY,
    num_pairs: int = 200,
    master_seed: int = 100_000,
    parent_batch_size: int = 32,
    num_threads: int = 20,
) -> PairedEvalSummary:
    """Evaluate `CRN2PlyEvaluator` directly against a built-in C opponent using paired seeds."""
    if crn_eval.preserve_opp_leave:
        raise ValueError(
            "evaluate_crn_2ply_paired forbids preserve_opp_leave=True (privileged offline teacher mode)"
        )
    seeds = ctx.xoshiro_seeds(master_seed, num_pairs)
    # Schedule all starting_player=0 legs before starting_player=1 legs so paired opposite-seat
    # racks from the same deal never coexist in the same batch.
    p0_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    p1_scores = np.zeros((num_pairs, 2), dtype=np.int32)
    beh_acc = _BehaviorAccumulator()

    eff_batch = min(int(parent_batch_size), num_pairs)
    t0 = time.perf_counter()
    with VecGameEnv(
        ctx, batch_size=eff_batch, num_threads=num_threads, include_diagnostics=False
    ) as parent_vec:
        for start_p in (0, 1):
            active = np.ones((eff_batch,), dtype=np.uint8)
            slot_pid = np.arange(eff_batch, dtype=np.int64)
            next_pid = eff_batch
            init_starts = np.full((eff_batch,), start_p, dtype=np.int32)

            parent_vec.reset_paired(seeds[:eff_batch], init_starts, env_mask=active)
            if start_p == 1:
                parent_vec.play_policy(opponent_policy, env_mask=active)
            obs, csr = parent_vec.observe_and_gen_csr(
                env_mask=active, sort_by_equity=False, sort_moves=False
            )

            while np.any(active):
                live_bool = (active == 1) & (obs.game_over == 0)
                actions = np.full((eff_batch,), -1, dtype=np.int32)
                if np.any(live_bool):
                    res_batch = crn_eval.evaluate_batch(parent_vec, obs, csr, live_bool)
                    actions[res_batch.live_envs] = res_batch.best_local_action
                    beh_acc.update_csr(csr, actions, live_bool)

                obs, csr = parent_vec.step_obs_gen_csr(
                    move_indices=actions,
                    auto_reply_policy=opponent_policy,
                    env_mask=active,
                    sort_by_equity=False,
                    sort_moves=False,
                )

                finished = (active == 1) & (obs.game_over == 1)
                if np.any(finished):
                    s0, s1 = parent_vec.get_scores()
                    reset_mask = np.zeros((eff_batch,), dtype=np.uint8)
                    new_seeds = np.zeros((eff_batch,), dtype=np.uint64)
                    new_starts = np.full((eff_batch,), start_p, dtype=np.int32)

                    for b in np.flatnonzero(finished):
                        pid = int(slot_pid[b])
                        p0_scores[pid, start_p] = s0[b]
                        p1_scores[pid, start_p] = s1[b]
                        if next_pid < num_pairs:
                            slot_pid[b] = next_pid
                            new_seeds[b] = seeds[next_pid]
                            reset_mask[b] = 1
                            next_pid += 1
                        else:
                            active[b] = 0

                    if np.any(reset_mask):
                        parent_vec.reset_paired(new_seeds, new_starts, env_mask=reset_mask)
                        if start_p == 1:
                            parent_vec.play_policy(opponent_policy, env_mask=reset_mask)
                        obs, _ = parent_vec.observe_and_gen_csr(
                            env_mask=reset_mask, sort_by_equity=False, sort_moves=False
                        )
                        csr = parent_vec.repack_moves_csr(env_mask=active)
                    elif np.any(active):
                        csr = parent_vec.repack_moves_csr(env_mask=active)

    elapsed = time.perf_counter() - t0
    beh = beh_acc.finalize()
    return summarize_paired_scores(
        p0_scores.reshape(-1),
        p1_scores.reshape(-1),
        total_turns=beh.turns,
        elapsed_sec=elapsed,
        behavior=beh,
    )
