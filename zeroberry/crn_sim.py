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
        include_greedy_and_exch: bool = True,
        endgame_4ply_bag_thresh: int = -1,
        preserve_opp_leave: bool = False,
    ) -> None:
        if top_k < 1 or num_worlds < 1:
            raise ValueError("top_k and num_worlds must be >= 1")
        min_slots = top_k * num_worlds
        if sim_batch_size < min_slots:
            sim_batch_size = min_slots
        self.ctx = ctx
        self.policy = policy
        self.top_k = int(top_k)
        self.num_worlds = int(num_worlds)
        self.sim_batch_size = int(sim_batch_size)
        self.include_greedy_and_exch = bool(include_greedy_and_exch)
        self.endgame_4ply_bag_thresh = int(endgame_4ply_bag_thresh)
        self.preserve_opp_leave = bool(preserve_opp_leave)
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

        for ci, env_i in enumerate(live_envs):
            lo = int(offsets[env_i])
            hi = int(offsets[env_i + 1])
            n = hi - lo
            if n <= 0:
                continue
            seg = scores_sel[int(seg_starts[ci]) : int(seg_ends[ci])]
            if n <= K:
                order = np.argsort(-seg)
                cand_local[ci, :n] = order.astype(np.int32)
                num_cands[ci] = n
                continue

            # Top-K sorted descending by base_score
            top_part = np.argpartition(seg, n - K)[n - K :]
            top_sorted = top_part[np.argsort(-seg[top_part])]

            selected: list[int] = []
            used: set[int] = set()

            if self.include_greedy_and_exch and K >= 3:
                # Reserve up to 2 diversity slots (best legal exchange + highest raw-score play)
                # if not already in the top-(K-2) neural moves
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
                best_local_action=best_actions,
            )

        # Accumulators over CRN worlds
        sum_spread = np.zeros((L, K), dtype=np.float64)
        sum_wdl = np.zeros((L, K, 3), dtype=np.float64)
        sum_opp_sc = np.zeros((L, K), dtype=np.float64)
        cnt_opp = np.zeros((L, K), dtype=np.int32)
        cnt_worlds = np.zeros((L, K), dtype=np.int32)

        # Pack `(ci, w, k)` tasks into sim_batch_size chunks so sim_vec runs near 100% fill
        S = self.sim_batch_size
        src_env_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        seed_buf = np.zeros((S,), dtype=np.uint64)
        # Metadata to scatter results back to (ci, k)
        slot_ci = np.zeros((S,), dtype=np.int32)
        slot_k = np.zeros((S,), dtype=np.int32)
        slot_mover = np.zeros((S,), dtype=np.int32)
        slot_want_4ply = np.zeros((S,), dtype=bool)

        def _record_terminal(term_mask: np.ndarray, leaf_sp: np.ndarray, leaf_wdl: np.ndarray) -> None:
            if not np.any(term_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            for s in np.flatnonzero(term_mask):
                mv = int(slot_mover[s])
                my_f = int(s0[s] if mv == 0 else s1[s])
                op_f = int(s1[s] if mv == 0 else s0[s])
                sp = my_f - op_f
                leaf_sp[s] = float(sp)
                leaf_wdl[s, 2 if sp > 0 else (1 if sp == 0 else 0)] = 1.0

        def _flush_chunk(n_used: int) -> None:
            if n_used == 0:
                return
            if n_used < S:
                src_env_buf[n_used:] = -1

            obs1, csr1 = self._sim_vec.fork_crn_csr(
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

            active_1 = np.zeros((S,), dtype=bool)
            active_1[:n_used] = True
            term1 = active_1 & (obs1.game_over == 1)
            live1 = active_1 & (obs1.game_over == 0)

            _record_terminal(term1, leaf_sp, leaf_wdl)

            if np.any(live1):
                # Ply 1: Opponent plays greedy neural reply.
                # Note: read opp_sc from csr1 BEFORE step_obs_gen_csr overwrites sim_vec's
                # shared obs/csr buffers.
                opp_acts, _, _ = self.policy.best_move_values(obs1, csr1, live1)
                live1_idx = np.flatnonzero(live1)
                if np.any(opp_acts[live1_idx] < 0):
                    raise RuntimeError("best_move_values returned -1 for a non-terminal slot")
                flat_opp = csr1.move_offsets[live1_idx] + opp_acts[live1_idx]
                opp_sc[live1_idx] = csr1.score[flat_opp].astype(np.float32)
                has_opp[live1_idx] = 1

                live1_u8 = live1.astype(np.uint8)
                obs2, csr2 = self._sim_vec.step_obs_gen_csr(
                    move_indices=opp_acts,
                    auto_reply_policy=Policy.NONE,
                    env_mask=live1_u8,
                    sort_by_equity=False,
                    sort_moves=False,
                )

                term2 = live1 & (obs2.game_over == 1)
                live2 = live1 & (obs2.game_over == 0)
                _record_terminal(term2, leaf_sp, leaf_wdl)

                if np.any(live2):
                    # Ply 2: Mover is back on turn; compute best move & leaf values once for all live2.
                    act2, wdl2, sp2 = self.policy.best_move_values(obs2, csr2, live2)
                    step_4ply = live2 & slot_want_4ply
                    eval_2ply = live2 & (~slot_want_4ply)

                    if np.any(eval_2ply):
                        e2_idx = np.flatnonzero(eval_2ply)
                        if not np.all(obs2.player_on_turn[e2_idx] == slot_mover[e2_idx]):
                            raise RuntimeError("Perspective mismatch at ply-2 leaf")
                        leaf_sp[e2_idx] = sp2[e2_idx]
                        leaf_wdl[e2_idx] = wdl2[e2_idx]

                    if np.any(step_4ply):
                        # Extend pre-endgame / endgame slots 2 more plies (Ply 3 mover -> Ply 4 opp -> leaf)
                        s4_idx = np.flatnonzero(step_4ply)
                        if np.any(act2[s4_idx] < 0):
                            raise RuntimeError("best_move_values returned -1 at ply 2")
                        obs3, csr3 = self._sim_vec.step_obs_gen_csr(
                            move_indices=act2,
                            auto_reply_policy=Policy.NONE,
                            env_mask=step_4ply.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term3 = step_4ply & (obs3.game_over == 1)
                        live3 = step_4ply & (obs3.game_over == 0)
                        _record_terminal(term3, leaf_sp, leaf_wdl)

                        if np.any(live3):
                            act3, _, _ = self.policy.best_move_values(obs3, csr3, live3)
                            l3_idx = np.flatnonzero(live3)
                            if np.any(act3[l3_idx] < 0):
                                raise RuntimeError("best_move_values returned -1 at ply 3")
                            obs4, csr4 = self._sim_vec.step_obs_gen_csr(
                                move_indices=act3,
                                auto_reply_policy=Policy.NONE,
                                env_mask=live3.astype(np.uint8),
                                sort_by_equity=False,
                                sort_moves=False,
                            )
                            term4 = live3 & (obs4.game_over == 1)
                            live4 = live3 & (obs4.game_over == 0)
                            _record_terminal(term4, leaf_sp, leaf_wdl)

                            if np.any(live4):
                                _, wdl4, sp4 = self.policy.best_move_values(obs4, csr4, live4)
                                l4_idx = np.flatnonzero(live4)
                                if not np.all(obs4.player_on_turn[l4_idx] == slot_mover[l4_idx]):
                                    raise RuntimeError("Perspective mismatch at ply-4 leaf")
                                leaf_sp[l4_idx] = sp4[l4_idx]
                                leaf_wdl[l4_idx] = wdl4[l4_idx]

            # Accumulate chunk results into (ci, k)
            for s in range(n_used):
                ci = int(slot_ci[s])
                k = int(slot_k[s])
                sum_spread[ci, k] += float(leaf_sp[s])
                sum_wdl[ci, k] += leaf_wdl[s]
                cnt_worlds[ci, k] += 1
                if has_opp[s]:
                    sum_opp_sc[ci, k] += float(opp_sc[s])
                    cnt_opp[ci, k] += 1

        used = 0
        for ci, env_i in enumerate(live_envs):
            nc = int(num_cands[ci])
            if nc <= 0:
                continue
            # When bag == 0, all unseen tiles ARE opponent's rack -> 1 deterministic world is exact!
            bag_i = int(parent_obs.bag_size[env_i])
            r_eff = 1 if bag_i == 0 else R
            want_4 = bag_i <= self.endgame_4ply_bag_thresh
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
                    slot_want_4ply[used] = want_4
                    used += 1

        _flush_chunk(used)

        # Normalize over worlds and pick best move per env
        for ci, env_i in enumerate(live_envs):
            nc = int(num_cands[ci])
            if nc <= 0:
                continue
            cw = np.maximum(cnt_worlds[ci, :nc], 1).astype(np.float32)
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
    seeds = ctx.xoshiro_seeds(master_seed, num_pairs)
    total_games = 2 * num_pairs
    game_seeds = np.repeat(seeds, 2)
    game_starts = np.tile(np.array([0, 1], dtype=np.int32), num_pairs)

    p0_scores = np.zeros((total_games,), dtype=np.int32)
    p1_scores = np.zeros((total_games,), dtype=np.int32)
    beh_acc = _BehaviorAccumulator()

    eff_batch = min(int(parent_batch_size), total_games)
    active = np.ones((eff_batch,), dtype=np.uint8)
    slot_gid = np.arange(eff_batch, dtype=np.int64)
    next_gid = eff_batch

    t0 = time.perf_counter()
    with VecGameEnv(
        ctx, batch_size=eff_batch, num_threads=num_threads, include_diagnostics=False
    ) as parent_vec:
        parent_vec.reset_paired(game_seeds[:eff_batch], game_starts[:eff_batch], env_mask=active)
        opp_first = (game_starts[:eff_batch] == 1).astype(np.uint8)
        if np.any(opp_first):
            parent_vec.play_policy(opponent_policy, env_mask=opp_first)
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
                opp_first_reset = np.zeros((eff_batch,), dtype=np.uint8)
                new_seeds = np.zeros((eff_batch,), dtype=np.uint64)
                new_starts = np.zeros((eff_batch,), dtype=np.int32)

                for b in np.flatnonzero(finished):
                    gid = int(slot_gid[b])
                    p0_scores[gid] = s0[b]
                    p1_scores[gid] = s1[b]
                    if next_gid < total_games:
                        slot_gid[b] = next_gid
                        new_seeds[b] = game_seeds[next_gid]
                        new_starts[b] = game_starts[next_gid]
                        reset_mask[b] = 1
                        if game_starts[next_gid] == 1:
                            opp_first_reset[b] = 1
                        next_gid += 1
                    else:
                        active[b] = 0

                if np.any(reset_mask):
                    parent_vec.reset_paired(new_seeds, new_starts, env_mask=reset_mask)
                    if np.any(opp_first_reset):
                        parent_vec.play_policy(opponent_policy, env_mask=opp_first_reset)
                    obs, _ = parent_vec.observe_and_gen_csr(
                        env_mask=reset_mask, sort_by_equity=False, sort_moves=False
                    )
                    csr = parent_vec.repack_moves_csr(env_mask=active)
                elif np.any(active):
                    csr = parent_vec.repack_moves_csr(env_mask=active)

    elapsed = time.perf_counter() - t0
    beh = beh_acc.finalize()
    return summarize_paired_scores(
        p0_scores,
        p1_scores,
        total_turns=beh.turns,
        elapsed_sec=elapsed,
        behavior=beh,
    )
