"""Online GPU-batched CRN search wrapping `ZeroBerry-AS` + exact `bag == 0` solver.

Strictly zero-prior (zero KLV2, zero static equity, strictly public CRN resampling
with `preserve_opp_leave=False`). Implements the Fable + Astra 6.3 joint search design:
  1. `bag == 0`: exact pure-rules minimax via `VecGameEnv.solve_endgame`.
  2. Root Stage 1: `ZeroBerry-Q` proposes top-`prop_k`, `ZeroBerry-AS` evaluates
     all `prop_k` after-states and provides calibrated Bayesian prior `prior_wp(a)`.
     Smart early exit skips search on forced/decided turns.
  3. Stage 2 (CRN Rollouts with Bayesian Shrinkage):
     - Forks `M * R` shared-world child games in one C thread-pooled call.
     - Midgame (`bag > late_bag_thresh`):
       - `leaf_mode="as_ply1"` (Astra S2): opponent's top-`opp_as_k` Q proposals
         are evaluated by `ZeroBerry-AS`, picking `b* = argmax V_AS(opp_after)`
         and reusing `1 - wp_opp(b*)` as the root leaf value in a single pass!
       - `leaf_mode="q_ply2"`: opponent plays `ZeroBerry-Q` best reply; leaf is
         root's ply-2 `ZeroBerry-Q` value.
     - Late game (`bag <= late_bag_thresh`): plays live worlds out to terminal
       with batched `ZeroBerry-Q` (and optional exact `bag == 0` solves) so
       endgame/pre-endgame candidates are scored by real `0 / 0.5 / 1` win outcomes.
     - Combines paired CRN difference `d_bar[k] = mean(Y[k] - Y[0])` with the
       `ZeroBerry-AS` prior `mu_0[k] = prior_wp[k] - prior_wp[0]` via precision-
       weighted Empirical Bayes shrinkage (`w_k = tau^2 / (tau^2 + SE_diff[k]^2)`),
       eliminating winner's curse at small `R` while letting large `R` override.
     - Optional Stage 2b sequential halving concentrates `worlds_r2` additional
       shared worlds on the top `halve_m2` contenders.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, Policy
from zeroberry.env import CSRMovesView, GameContext, ObsView, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.qnet import compute_rank_score_from_wp
from zeroberry.rack_infer import RackPosterior
import torch


@dataclass
class SearchConfig:
    prop_k: int = 12
    search_m: int = 4
    worlds_r1: int = 16
    halve_m2: int = 0
    worlds_r2: int = 0
    halve_m3: int = 0
    worlds_r3: int = 0
    leaf_mode: str = "q_ply2"  # "q_ply2", "q_ply4", "as_ply2", "as_ply2_k1", "as_full_ply2", "as_ply4", "as_ply1"
    stage1_leaf_mode: str = ""  # if set (e.g. "as_ply2_k1"), use for Stage 2a screening and leaf_mode for Stage 2b/2c!
    opp_as_k: int = 4  # top-K ply-2 mover moves scored by AS in "as_ply2" mode
    late_bag_thresh: int = 7
    hybrid_bag_thresh: int = 0  # if >0 (e.g. 21), maximize CRN spread (/100) for bag > thresh and WP for bag <= thresh!
    late_worlds_cap: int = 0  # if >0, cap R1/R2 on bag <= late_bag_thresh to control p95 latency
    late_max_plies: int = 20
    late_include_stick: bool = False  # force-include pass & 1-in-the-bag sticking move when 1<=bag<=late_bag_thresh
    prior_tau_wp: float = 0.045
    se_floor_wp: float = 0.005
    q_early_exit_wp_gap: float = 0.0  # if >0 and bag>late_bag_thresh, exit on confident Q before AS/search!
    early_exit_wp_gap: float = 0.08
    decided_wp_thresh: float = 0.99
    prune_wp_gap: float = 0.07
    adaptive_halve_z: float = 0.0  # if >0, skip Stage 2b when Stage 2a #1-#2 gap >= z * paired SE
    use_endgame_solver: bool = True
    eg_plies: int = 0
    eg_soft_sec: float = 0.05
    eg_hard_sec: float = 0.15
    eg_first_win: bool = False
    eg_close_fw_margin: int = 0  # if >0 and not eg_first_win, fallback to first_win only when |lead|<=margin & unsolved!
    eg_margin: int = 100
    eg_min_depth: int = 2
    late_eg_solve: bool = False
    late_eg_soft_sec: float = 0.008
    late_eg_hard_sec: float = 0.025
    use_exact_bag1: bool = False  # exact pure-rules hypergeometric enumeration over all <=8 bag tiles when bag==1!
    bag1_m: int = 10
    bag1_eg_soft_sec: float = 0.030
    bag1_eg_hard_sec: float = 0.100
    num_threads: int = 4
    seed: int = 20261212


class OnlineASSearchPolicy:
    """Online single-game search driver over `AfterStateRerankerPolicy` + `VecGameEnv`."""

    def __init__(
        self,
        ctx: GameContext,
        as_policy: AfterStateRerankerPolicy,
        cfg: SearchConfig,
    ) -> None:
        valid_modes = ("q_ply2", "q_ply4", "as_ply2", "as_ply2_k1", "as_full_ply2", "as_ply4", "as_ply1")
        if cfg.leaf_mode not in valid_modes:
            raise ValueError(f"Unsupported leaf_mode: {cfg.leaf_mode!r}")
        if cfg.stage1_leaf_mode and cfg.stage1_leaf_mode not in valid_modes:
            raise ValueError(f"Unsupported stage1_leaf_mode: {cfg.stage1_leaf_mode!r}")
        self.ctx = ctx
        self.as_policy = as_policy
        self.q_policy = as_policy.proposal_policy
        self.cfg = cfg
        self._rng = np.random.default_rng(cfg.seed)

        max_slots = max(
            1,
            cfg.search_m * max(1, cfg.worlds_r1),
            max(1, cfg.halve_m2) * max(1, cfg.worlds_r2),
            max(1, cfg.halve_m3) * max(1, cfg.worlds_r3),
        )
        # Keep sim_vec sized to exact worst-case batch (cap at 2048 and chunk if larger)
        self.sim_batch_size = min(max_slots, 2048)
        self._sim_vec = VecGameEnv(
            ctx,
            batch_size=self.sim_batch_size,
            num_threads=max(1, int(cfg.num_threads)),
            include_diagnostics=False,
        )
        # Telemetry counters
        self.total_moves = 0
        self.eg_solved_moves = 0
        self.bag1_solved_moves = 0
        self.bag1_exact_worlds = 0
        self.bag1_fallback_worlds = 0
        self.early_exit_moves = 0
        self.searched_moves = 0
        self.stage2_runs = 0
        self.stage3_runs = 0
        self.flip_moves = 0

    def close(self) -> None:
        if getattr(self, "_sim_vec", None) is not None:
            self._sim_vec.close()
            self._sim_vec = None

    def __enter__(self) -> OnlineASSearchPolicy:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _eval_worlds_for_cands(
        self,
        parent_vec: VecGameEnv,
        root_mover: int,
        bag_size: int,
        cand_locals: np.ndarray,
        world_seeds: np.ndarray,
        *,
        leaf_mode_override: str | None = None,
        use_spread: bool = False,
        world_opp_leaves: np.ndarray | None = None,
        world_opp_exch: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate `M` candidates across `R` shared worlds; returns `[M, R]` root WP (or spread/100 if use_spread)."""
        eff_leaf_mode = leaf_mode_override if leaf_mode_override else self.cfg.leaf_mode
        M = int(cand_locals.size)
        R = int(world_seeds.size)
        out_wp = np.empty((M, R), dtype=np.float64)
        S = self.sim_batch_size

        # Build flat list of `(m_idx, w_idx)` pairs ordered by world then candidate
        total = M * R
        src_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        seed_buf = np.zeros((S,), dtype=np.uint64)
        lv_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_leaves is not None else None
        ex_buf = np.zeros((S, ALPHABET_SIZE), dtype=np.uint8) if world_opp_exch is not None else None

        is_late = (not use_spread) and (bag_size <= self.cfg.late_bag_thresh)

        def _terminal_wp_for_mask(term_mask: np.ndarray, wp_arr: np.ndarray) -> None:
            if not np.any(term_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            t_idx = np.flatnonzero(term_mask)
            my_s = s0[t_idx] if root_mover == 0 else s1[t_idx]
            op_s = s1[t_idx] if root_mover == 0 else s0[t_idx]
            sp = my_s - op_s
            if use_spread:
                wp_arr[t_idx] = sp.astype(np.float64) / 100.0
            else:
                wp_arr[t_idx] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

        for start in range(0, total, S):
            end = min(start + S, total)
            n_used = end - start
            src_buf[:n_used] = 0
            if n_used < S:
                src_buf[n_used:] = -1

            flat_indices = np.arange(start, end, dtype=np.int32)
            w_ids = flat_indices // M
            m_ids = flat_indices % M
            cand_buf[:n_used] = cand_locals[m_ids]
            seed_buf[:n_used] = world_seeds[w_ids]

            # Strictly public CRN (`preserve_opp_leave=False` or publicly inferred leave posterior)
            if lv_buf is not None and world_opp_leaves is not None:
                lv_buf[:n_used] = world_opp_leaves[w_ids]
                if ex_buf is not None and world_opp_exch is not None:
                    ex_buf[:n_used] = world_opp_exch[w_ids]
                obs1, csr1 = self._sim_vec.fork_crn_opp_leave_csr(
                    parent_vec,
                    src_buf,
                    cand_buf,
                    seed_buf,
                    lv_buf,
                    ex_buf,
                    sort_by_equity=False,
                    sort_moves=False,
                )
            else:
                obs1, csr1 = self._sim_vec.fork_crn_csr(
                    parent_vec,
                    src_buf,
                    cand_buf,
                    seed_buf,
                    sort_by_equity=False,
                    sort_moves=False,
                    preserve_opp_leave=False,
                )

            wp_chunk = np.zeros((n_used,), dtype=np.float64)
            active = np.zeros((S,), dtype=bool)
            active[:n_used] = True
            term1 = active & (obs1.game_over == 1)
            live1 = active & (obs1.game_over == 0)
            _terminal_wp_for_mask(term1, wp_chunk)

            if np.any(live1):
                if is_late:
                    # Late game (bag <= late_bag_thresh): roll out live worlds to terminal with fast Q
                    # (and optional 1-shot exact bag==0 first_win solve in deep BestBot tier).
                    obs_cur, csr_cur, live_cur = obs1, csr1, live1.copy()
                    for _ply in range(self.cfg.late_max_plies):
                        if not np.any(live_cur):
                            break
                        acts_cur = np.full((S,), -1, dtype=np.int32)
                        need_q = live_cur.copy()
                        if self.cfg.late_eg_solve:
                            eg_m = live_cur & (obs_cur.bag_size == 0)
                            if np.any(eg_m):
                                eb_i, eb_sp, eb_d = self._sim_vec.solve_endgame(
                                    env_mask=eg_m.astype(np.uint8),
                                    soft_time_limit=self.cfg.late_eg_soft_sec,
                                    hard_time_limit=self.cfg.late_eg_hard_sec,
                                    first_win=True,
                                )
                                for b_i in np.flatnonzero(eg_m):
                                    bi = int(b_i)
                                    if int(eb_i[bi]) < 0:
                                        continue
                                    n_r0 = int(obs_cur.my_rack[bi].sum())
                                    n_r1 = int(obs_cur.opp_rack_size[bi])
                                    eff_pl = min(24, n_r0 + n_r1 + 5)
                                    if int(eb_d[bi]) >= eff_pl:
                                        # Proven exact win/draw/loss via 1-shot first_win solve (pure-rules PEG!)
                                        fin_mover_sp = (
                                            int(obs_cur.my_score[bi])
                                            - int(obs_cur.opp_score[bi])
                                            + int(eb_sp[bi])
                                        )
                                        root_sp = (
                                            fin_mover_sp
                                            if int(obs_cur.player_on_turn[bi]) == root_mover
                                            else -fin_mover_sp
                                        )
                                        wp_chunk[bi] = (
                                            1.0 if root_sp > 0 else (0.5 if root_sp == 0 else 0.0)
                                        )
                                        live_cur[bi] = False
                                        need_q[bi] = False
                                    elif int(eb_d[bi]) >= 2:
                                        acts_cur[bi] = int(eb_i[bi])
                                        need_q[bi] = False
                        if not np.any(live_cur):
                            break
                        if np.any(need_q):
                            q_acts = self.q_policy(obs_cur, csr_cur, need_q)
                            acts_cur[need_q] = q_acts[need_q]
                        obs_cur, csr_cur = self._sim_vec.step_obs_gen_csr(
                            move_indices=acts_cur,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live_cur.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term_now = live_cur & (obs_cur.game_over == 1)
                        _terminal_wp_for_mask(term_now, wp_chunk)
                        live_cur = live_cur & (obs_cur.game_over == 0)

                    # Any still-live world after late_max_plies gets Q value from mover perspective
                    if np.any(live_cur):
                        _, wdl_rem, _ = self.q_policy.best_move_values(obs_cur, csr_cur, live_cur)
                        rem_idx = np.flatnonzero(live_cur)
                        wp_mover = wdl_rem[rem_idx, 2] + 0.5 * wdl_rem[rem_idx, 1]
                        same_side = obs_cur.player_on_turn[rem_idx] == root_mover
                        wp_chunk[rem_idx] = np.where(same_side, wp_mover, 1.0 - wp_mover)
                elif eff_leaf_mode in ("as_ply2", "as_ply2_k1", "as_full_ply2"):
                    # Even-ply AS leaf:
                    # - as_ply2_k1 / as_ply2(opp_as_k==1): Q picks ply-1 & ply-2, AS scores single ply-2 after-state.
                    # - as_ply2(opp_as_k>1): Q picks ply-1, AS scores top-K ply-2 replies.
                    # - as_full_ply2: AS top-K picks ply-1 opponent reply AND AS top-K picks/scores ply-2 reply!
                    if eff_leaf_mode == "as_full_ply2":
                        opp_envs, opp_loc, _, _, opp_nc = self.as_policy.score_top_k(
                            obs1, csr1, live1, top_k=max(1, self.cfg.opp_as_k)
                        )
                        opp_acts = np.full((S,), -1, dtype=np.int32)
                        for row_i, env_i in enumerate(opp_envs):
                            opp_acts[int(env_i)] = int(opp_loc[row_i, 0]) if int(opp_nc[row_i]) > 0 else 0
                    else:
                        opp_acts = self.q_policy(obs1, csr1, live1)
                    obs2, csr2 = self._sim_vec.step_obs_gen_csr(
                        move_indices=opp_acts,
                        auto_reply_policy=Policy.NONE,
                        env_mask=live1.astype(np.uint8),
                        sort_by_equity=False,
                        sort_moves=False,
                    )
                    term2 = live1 & (obs2.game_over == 1)
                    live2 = live1 & (obs2.game_over == 0)
                    _terminal_wp_for_mask(term2, wp_chunk)
                    if np.any(live2):
                        if eff_leaf_mode == "as_ply2_k1" or (eff_leaf_mode == "as_ply2" and self.cfg.opp_as_k == 1):
                            # Pure double-estimator leaf: Q picks 1 ply-2 move, AS scores its single after-state
                            q_acts2 = self.q_policy(obs2, csr2, live2)
                            l2_envs, l2_wdl, l2_sp = self.as_policy.score_selected_moves(
                                obs2, csr2, live2, q_acts2
                            )
                            if use_spread:
                                wp_chunk[l2_envs] = l2_sp.astype(np.float64) / 100.0
                            else:
                                wp_chunk[l2_envs] = (
                                    l2_wdl[:, 2].astype(np.float64) + 0.5 * l2_wdl[:, 1].astype(np.float64)
                                )
                        else:
                            l2_envs, _, l2_wp, l2_sp, l2_nc = self.as_policy.score_top_k(
                                obs2, csr2, live2, top_k=max(1, self.cfg.opp_as_k)
                            )
                            wp_chunk[l2_envs] = 0.0 if use_spread else 0.5
                            for row_i, env_i in enumerate(l2_envs):
                                nc_i = int(l2_nc[row_i])
                                if nc_i > 0:
                                    if use_spread:
                                        wp_chunk[env_i] = float(np.max(l2_sp[row_i, :nc_i])) / 100.0
                                    else:
                                        wp_chunk[env_i] = float(np.max(l2_wp[row_i, :nc_i]))
                elif eff_leaf_mode == "as_ply4":
                    # 4-ply Q rollout (opp -> us -> opp) + double-estimator AS ply-4 leaf!
                    obs_c, csr_c, live_c = obs1, csr1, live1.copy()
                    for _step in range(3):
                        if not np.any(live_c):
                            break
                        acts_c = self.q_policy(obs_c, csr_c, live_c)
                        obs_c, csr_c = self._sim_vec.step_obs_gen_csr(
                            move_indices=acts_c,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live_c.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term_now = live_c & (obs_c.game_over == 1)
                        _terminal_wp_for_mask(term_now, wp_chunk)
                        live_c = live_c & (obs_c.game_over == 0)
                    if np.any(live_c):
                        q_acts4 = self.q_policy(obs_c, csr_c, live_c)
                        l4_envs, l4_wdl, l4_sp = self.as_policy.score_selected_moves(
                            obs_c, csr_c, live_c, q_acts4
                        )
                        same_side = obs_c.player_on_turn[l4_envs] == root_mover
                        if use_spread:
                            sp_mover = l4_sp.astype(np.float64) / 100.0
                            wp_chunk[l4_envs] = np.where(same_side, sp_mover, -sp_mover)
                        else:
                            wp_mover = l4_wdl[:, 2].astype(np.float64) + 0.5 * l4_wdl[:, 1].astype(np.float64)
                            wp_chunk[l4_envs] = np.where(same_side, wp_mover, 1.0 - wp_mover)
                elif eff_leaf_mode == "as_ply1":
                    # Astra S2: ZeroBerry-AS evaluates opponent's top-opp_as_k replies;
                    # opponent picks max win probability -> root leaf value = 1 - max(opp_wp)!
                    live1_envs, _, opp_wp, _, opp_nc = self.as_policy.score_top_k(
                        obs1, csr1, live1, top_k=self.cfg.opp_as_k
                    )
                    wp_chunk[live1_envs] = 0.5
                    for row_i, env_i in enumerate(live1_envs):
                        nc_i = int(opp_nc[row_i])
                        if nc_i > 0:
                            best_opp_wp = float(np.max(opp_wp[row_i, :nc_i]))
                            wp_chunk[env_i] = 1.0 - best_opp_wp
                else:
                    # Even-ply Q rollouts ("q_ply2" = 1 step, "q_ply4" = 3 steps):
                    # evaluates from root's perspective with refilled rack (preserves leave & bingos!).
                    n_roll_steps = 3 if eff_leaf_mode == "q_ply4" else 1
                    obs_c, csr_c, live_c = obs1, csr1, live1.copy()
                    for _step in range(n_roll_steps):
                        if not np.any(live_c):
                            break
                        acts_c = self.q_policy(obs_c, csr_c, live_c)
                        obs_c, csr_c = self._sim_vec.step_obs_gen_csr(
                            move_indices=acts_c,
                            auto_reply_policy=Policy.NONE,
                            env_mask=live_c.astype(np.uint8),
                            sort_by_equity=False,
                            sort_moves=False,
                        )
                        term_now = live_c & (obs_c.game_over == 1)
                        _terminal_wp_for_mask(term_now, wp_chunk)
                        live_c = live_c & (obs_c.game_over == 0)
                    if np.any(live_c):
                        _, wdl_l, sp_l = self.q_policy.best_move_values(obs_c, csr_c, live_c)
                        l_idx = np.flatnonzero(live_c)
                        same_side = obs_c.player_on_turn[l_idx] == root_mover
                        if use_spread:
                            sp_mover = sp_l[l_idx].astype(np.float64) / 100.0
                            wp_chunk[l_idx] = np.where(same_side, sp_mover, -sp_mover)
                        else:
                            wp_mover = wdl_l[l_idx, 2] + 0.5 * wdl_l[l_idx, 1]
                            wp_chunk[l_idx] = np.where(same_side, wp_mover, 1.0 - wp_mover)

            out_wp[m_ids, w_ids] = wp_chunk

        return out_wp

    def _solve_bag1_exact(
        self,
        parent_vec: VecGameEnv,
        obs: ObsView,
        root_mover: int,
        cand_locals: np.ndarray,
        prior_wp: np.ndarray,
        prior_sp: np.ndarray,
    ) -> int:
        """Exact pure-rules bag==1 pre-endgame solver: enumerates every distinct unseen tile
        in the 1-tile bag weighted by exact hypergeometric multiplicity, solves every
        resulting bag==0 position via exact first_win endgame solving, and returns the
        single root move maximizing expected win probability (tie-broken by AS prior)."""
        unseen = obs.unseen_counts[0]
        u_total = int(unseen.sum())
        if u_total <= 0:
            return int(cand_locals[0])
        u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
        u_probs = unseen[u_letters].astype(np.float64) / float(u_total)
        M = int(cand_locals.size)
        U = int(u_letters.size)
        wp_mat = np.zeros((M, U), dtype=np.float64)

        S = self.sim_batch_size
        total = M * U
        src_buf = np.full((S,), -1, dtype=np.int32)
        cand_buf = np.zeros((S,), dtype=np.int32)
        tile_buf = np.zeros((S,), dtype=np.uint8)

        def _term_wp(t_mask: np.ndarray, out_arr: np.ndarray) -> None:
            if not np.any(t_mask):
                return
            s0, s1 = self._sim_vec.get_scores()
            ti = np.flatnonzero(t_mask)
            my_s = s0[ti] if root_mover == 0 else s1[ti]
            op_s = s1[ti] if root_mover == 0 else s0[ti]
            sp = my_s - op_s
            out_arr[ti] = (sp > 0).astype(np.float64) + 0.5 * (sp == 0).astype(np.float64)

        for start in range(0, total, S):
            end = min(start + S, total)
            n_used = end - start
            src_buf[:n_used] = 0
            if n_used < S:
                src_buf[n_used:] = -1
            flat = np.arange(start, end, dtype=np.int32)
            u_ids = flat // M
            m_ids = flat % M
            cand_buf[:n_used] = cand_locals[m_ids]
            tile_buf[:n_used] = u_letters[u_ids]

            obs_cur, csr_cur = self._sim_vec.fork_bag1_exact_csr(
                parent_vec, src_buf, cand_buf, tile_buf, sort_by_equity=False, sort_moves=False
            )
            wp_chunk = np.zeros((n_used,), dtype=np.float64)
            active = np.zeros((S,), dtype=bool)
            active[:n_used] = True
            term = active & (obs_cur.game_over == 1)
            live_cur = active & (obs_cur.game_over == 0)
            _term_wp(term, wp_chunk)

            for _ply in range(self.cfg.late_max_plies):
                if not np.any(live_cur):
                    break
                acts_cur = np.full((S,), -1, dtype=np.int32)
                need_q = live_cur.copy()
                # Solve bag==0 worlds on ply 0 (all tile placements) and ply 1 (PASS after opp empties bag);
                # avoid 20x repeated hard-limit timeouts on rare unprovable trees.
                eg_m = live_cur & (obs_cur.bag_size == 0) if _ply <= 1 else np.zeros((S,), dtype=bool)
                if np.any(eg_m):
                    eb_i, eb_sp, eb_d = self._sim_vec.solve_endgame(
                        env_mask=eg_m.astype(np.uint8),
                        soft_time_limit=self.cfg.bag1_eg_soft_sec,
                        hard_time_limit=self.cfg.bag1_eg_hard_sec,
                        first_win=True,
                    )
                    for b_i in np.flatnonzero(eg_m):
                        bi = int(b_i)
                        if int(eb_i[bi]) < 0:
                            self.bag1_fallback_worlds += 1
                            continue
                        eff_pl = min(24, int(obs_cur.my_rack[bi].sum()) + int(obs_cur.opp_rack_size[bi]) + 5)
                        if int(eb_d[bi]) >= eff_pl:
                            fin_mover_sp = (
                                int(obs_cur.my_score[bi])
                                - int(obs_cur.opp_score[bi])
                                + int(eb_sp[bi])
                            )
                            root_sp = (
                                fin_mover_sp
                                if int(obs_cur.player_on_turn[bi]) == root_mover
                                else -fin_mover_sp
                            )
                            wp_chunk[bi] = 1.0 if root_sp > 0 else (0.5 if root_sp == 0 else 0.0)
                            live_cur[bi] = False
                            need_q[bi] = False
                            self.bag1_exact_worlds += 1
                        else:
                            self.bag1_fallback_worlds += 1
                            if int(eb_d[bi]) >= 2:
                                acts_cur[bi] = int(eb_i[bi])
                                need_q[bi] = False
                if not np.any(live_cur):
                    break
                if np.any(need_q):
                    q_acts = self.q_policy(obs_cur, csr_cur, need_q)
                    acts_cur[need_q] = q_acts[need_q]
                obs_cur, csr_cur = self._sim_vec.step_obs_gen_csr(
                    move_indices=acts_cur,
                    auto_reply_policy=Policy.NONE,
                    env_mask=live_cur.astype(np.uint8),
                    sort_by_equity=False,
                    sort_moves=False,
                )
                term_now = live_cur & (obs_cur.game_over == 1)
                _term_wp(term_now, wp_chunk)
                live_cur = live_cur & (obs_cur.game_over == 0)

            if np.any(live_cur):
                _, wdl_rem, _ = self.q_policy.best_move_values(obs_cur, csr_cur, live_cur)
                rem_idx = np.flatnonzero(live_cur)
                wp_mover = wdl_rem[rem_idx, 2] + 0.5 * wdl_rem[rem_idx, 1]
                same_side = obs_cur.player_on_turn[rem_idx] == root_mover
                wp_chunk[rem_idx] = np.where(same_side, wp_mover, 1.0 - wp_mover)

            wp_mat[m_ids, u_ids] = wp_chunk

        exact_wp = wp_mat @ u_probs  # [M]
        # Primary: exact hypergeometric win probability; tiny tie-breaker: AS prior WP & spread
        tie_key = exact_wp + 1e-5 * prior_wp + 1e-8 * prior_sp
        best_m = int(np.argmax(tie_key))
        return int(cand_locals[best_m])

    def _shrinkage_posterior_deltas(
        self,
        prior_wp: np.ndarray,
        world_wp: np.ndarray,
        *,
        deterministic_world: bool = False,
    ) -> np.ndarray:
        """Precision-weighted Empirical Bayes posterior delta vs candidate 0 (`[M]`)."""
        M, R = world_wp.shape
        tau2 = float(self.cfg.prior_tau_wp) ** 2
        se_floor2 = float(self.cfg.se_floor_wp) ** 2
        post = np.zeros((M,), dtype=np.float64)
        for k in range(1, M):
            diffs = world_wp[k] - world_wp[0]
            d_bar = float(diffs.mean())
            if tau2 <= 0.0:
                post[k] = d_bar
                continue
            if deterministic_world:
                s2 = se_floor2
            elif R > 1:
                # 1/R variance floor prevents small-R zero-variance collapse on discrete 0/0.5/1 outcomes
                s2 = max(float(diffs.var(ddof=1)) / R, 0.01 / R, se_floor2)
            else:
                s2 = max(0.04, se_floor2)
            w_emp = tau2 / (tau2 + s2)
            mu0 = float(prior_wp[k] - prior_wp[0])
            post[k] = w_emp * d_bar + (1.0 - w_emp) * mu0
        return post

    def choose_move(
        self,
        parent_vec: VecGameEnv,
        obs: ObsView,
        csr: CSRMovesView,
        *,
        det_seed: int | None = None,
        opp_posterior: RackPosterior | None = None,
    ) -> int:
        """Select a local move index for env 0 of `parent_vec` (batch_size must be 1)."""
        if parent_vec.batch_size != 1:
            raise ValueError(f"OnlineASSearchPolicy requires batch_size==1, got {parent_vec.batch_size}")
        self.total_moves += 1
        lo = int(csr.move_offsets[0])
        hi = int(csr.move_offsets[1])
        n_moves = hi - lo
        if n_moves <= 1:
            self.early_exit_moves += 1
            return 0

        bag_sz = int(obs.bag_size[0])
        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])

        # 1. Exact pure-rules bag==0 endgame solver (with optional close-game first_win fallback)
        if (
            self.cfg.use_endgame_solver
            and bag_sz == 0
            and (self.cfg.eg_margin <= 0 or abs(lead_now) <= self.cfg.eg_margin)
        ):
            b_idx, _, b_dep = parent_vec.solve_endgame(
                plies=self.cfg.eg_plies,
                soft_time_limit=self.cfg.eg_soft_sec,
                hard_time_limit=self.cfg.eg_hard_sec,
                first_win=self.cfg.eg_first_win,
            )
            eff_pl0 = min(24, int(obs.my_rack[0].sum()) + int(obs.opp_rack_size[0]) + 5)
            if (
                (not self.cfg.eg_first_win)
                and self.cfg.eg_close_fw_margin > 0
                and abs(lead_now) <= self.cfg.eg_close_fw_margin
                and (int(b_idx[0]) < 0 or int(b_dep[0]) < eff_pl0)
            ):
                fw_idx, _, fw_dep = parent_vec.solve_endgame(
                    plies=self.cfg.eg_plies,
                    soft_time_limit=self.cfg.eg_soft_sec,
                    hard_time_limit=self.cfg.eg_hard_sec,
                    first_win=True,
                )
                if int(fw_idx[0]) >= 0 and int(fw_dep[0]) > int(b_dep[0]):
                    b_idx, b_dep = fw_idx, fw_dep
            if int(b_idx[0]) >= 0 and int(b_dep[0]) >= self.cfg.eg_min_depth:
                self.eg_solved_moves += 1
                return int(b_idx[0])

        # 2. Root Stage 1: Q proposals -> ZeroBerry-AS prior ranking (with optional fast Q early exit)
        live1 = np.array([True], dtype=np.bool_)
        force_inc = None
        if (self.cfg.late_include_stick or (self.cfg.use_exact_bag1 and bag_sz == 1)) and 1 <= bag_sz <= self.cfg.late_bag_thresh:
            extras: list[int] = []
            mtypes = csr.move_type[lo:hi]
            pass_idx = np.flatnonzero(mtypes == 2)
            if pass_idx.size > 0:
                extras.append(int(pass_idx[0]))
            # Include highest-scoring move that leaves exactly 1 tile in the bag (classic PEG sticking move!)
            if bag_sz >= 2:
                stick_mask = (mtypes == 0) & (csr.tiles_played[lo:hi] == (bag_sz - 1))
                stick_idx = np.flatnonzero(stick_mask)
                if stick_idx.size > 0:
                    best_stick = int(stick_idx[int(np.argmax(csr.score[lo + stick_idx]))])
                    extras.append(best_stick)
            if extras:
                force_inc = np.asarray(extras, dtype=np.int32)

        q_exit_gap = self.cfg.q_early_exit_wp_gap if bag_sz > self.cfg.late_bag_thresh else 0.0
        _, cand_local_2d, cand_wp_2d, cand_sp_2d, num_cands = self.as_policy.score_top_k(
            obs,
            csr,
            live1,
            top_k=self.cfg.prop_k,
            q_early_exit_wp_gap=q_exit_gap,
            q_decided_wp_thresh=self.cfg.decided_wp_thresh,
            force_include_local=force_inc,
        )
        nc = int(num_cands[0])
        if nc <= 1:
            self.early_exit_moves += 1
            return int(cand_local_2d[0, 0]) if nc == 1 else 0

        c_loc = cand_local_2d[0, :nc]
        c_wp = cand_wp_2d[0, :nc]
        c_sp = cand_sp_2d[0, :nc]

        # Re-sort Stage 1 by spread (if hybrid midgame) or pure WP + decided spread tie-break
        use_spread = (self.cfg.hybrid_bag_thresh > 0) and (bag_sz > self.cfg.hybrid_bag_thresh)
        if use_spread:
            ord0 = np.argsort(-c_sp)
        else:
            rank_sc = compute_rank_score_from_wp(
                torch.from_numpy(c_wp), torch.from_numpy(c_sp / 100.0)
            ).numpy()
            ord0 = np.argsort(-rank_sc)
        c_loc = c_loc[ord0]
        c_wp = c_wp[ord0]
        c_sp = c_sp[ord0]
        c_val = (c_sp / 100.0) if use_spread else c_wp

        best_as_local = int(c_loc[0])

        # 2b. Exact pure-rules bag==1 hypergeometric enumeration (zero-prior PEG!)
        if (
            self.cfg.use_exact_bag1
            and bag_sz == 1
            and float(c_wp[0]) < self.cfg.decided_wp_thresh
            and float(c_wp[0]) > (1.0 - self.cfg.decided_wp_thresh)
            and (self.cfg.eg_margin <= 0 or abs(lead_now) <= self.cfg.eg_margin)
        ):
            m_b1 = min(int(self.cfg.bag1_m), nc)
            keep_b1 = np.arange(m_b1, dtype=np.int64)
            if force_inc is not None and force_inc.size > 0:
                f_set = set(int(x) for x in force_inc)
                keep_b1_set = set(keep_b1.tolist())
                f_pos = [i for i in range(nc) if int(c_loc[i]) in f_set and i not in keep_b1_set]
                if f_pos:
                    keep_b1 = np.concatenate([keep_b1, np.asarray(f_pos, dtype=np.int64)])
            self.bag1_solved_moves += 1
            chosen = self._solve_bag1_exact(
                parent_vec, obs, int(obs.player_on_turn[0]),
                c_loc[keep_b1], c_wp[keep_b1], c_sp[keep_b1],
            )
            if chosen != best_as_local:
                self.flip_moves += 1
            return chosen

        # Smart early exit on decided games or clear Stage-1 winners
        # (Skip early-gap exit on bag <= 5 when late_include_stick is enabled so sticking/pass moves get rolled out)
        skip_gap_exit = self.cfg.late_include_stick and (1 <= bag_sz <= min(5, self.cfg.late_bag_thresh))
        if (
            self.cfg.search_m <= 1
            or self.cfg.worlds_r1 <= 0
            or float(c_wp[0]) >= self.cfg.decided_wp_thresh
            or float(c_wp[0]) <= (1.0 - self.cfg.decided_wp_thresh)
            or (not skip_gap_exit and float(c_val[0] - c_val[1]) >= self.cfg.early_exit_wp_gap)
        ):
            self.early_exit_moves += 1
            return best_as_local

        # Prune contenders far below AS #1 (always keeping anchor 0 and at least 2 candidates)
        keep_idx = np.flatnonzero((c_val[0] - c_val) <= self.cfg.prune_wp_gap)
        if keep_idx.size < 2:
            keep_idx = np.arange(min(2, nc), dtype=np.int64)
        keep_idx = keep_idx[: self.cfg.search_m]
        if force_inc is not None and force_inc.size > 0:
            forced_set = set(int(x) for x in force_inc)
            keep_idx_set = set(keep_idx.tolist())
            forced_pos = [i for i in range(nc) if int(c_loc[i]) in forced_set and i not in keep_idx_set]
            if forced_pos:
                keep_idx = np.concatenate([keep_idx, np.asarray(forced_pos, dtype=np.int64)])
        M = int(keep_idx.size)
        if M <= 1:
            self.early_exit_moves += 1
            return best_as_local

        c_loc_m = c_loc[keep_idx]
        c_val_m = c_val[keep_idx]
        root_mover = int(obs.player_on_turn[0])

        rng = np.random.default_rng(det_seed) if det_seed is not None else self._rng
        opp_rng = (
            np.random.default_rng((int(det_seed) ^ 0x4F505049) & 0x7FFFFFFF)
            if det_seed is not None
            else self._rng
        )
        is_late_root = (not use_spread) and (bag_sz > 0) and (bag_sz <= self.cfg.late_bag_thresh)
        R1 = 1 if bag_sz == 0 else int(self.cfg.worlds_r1)
        if is_late_root and self.cfg.late_worlds_cap > 0:
            R1 = min(R1, int(self.cfg.late_worlds_cap))
        seeds_r1 = rng.integers(1, (1 << 63) - 1, size=R1, dtype=np.uint64)

        def _sample_opp_for_worlds(n_w: int) -> tuple[np.ndarray | None, np.ndarray | None]:
            if opp_posterior is None or bag_sz <= 0:
                return None, None
            w = opp_posterior.weights
            if w.size == 0 or not np.all(np.isfinite(w)):
                return None, None
            p_idx = opp_rng.choice(w.size, size=n_w, replace=True, p=w)
            lv_w = opp_posterior.opp_leaves[p_idx]
            ex_w = (
                opp_posterior.opp_exchanged[p_idx]
                if opp_posterior.opp_exchanged is not None
                else None
            )
            return lv_w, ex_w

        lv_r1, ex_r1 = _sample_opp_for_worlds(R1)
        self.searched_moves += 1
        s1_mode = self.cfg.stage1_leaf_mode if self.cfg.stage1_leaf_mode else self.cfg.leaf_mode
        wp_r1 = self._eval_worlds_for_cands(
            parent_vec, root_mover, bag_sz, c_loc_m, seeds_r1,
            leaf_mode_override=s1_mode, use_spread=use_spread,
            world_opp_leaves=lv_r1, world_opp_exch=ex_r1,
        )
        post1 = self._shrinkage_posterior_deltas(
            c_val_m, wp_r1, deterministic_world=(bag_sz == 0)
        )

        # Optional adaptive early stop before Stage 2b if Stage 2a leader is clearly separated
        run_stage2 = (
            bag_sz > 0
            and self.cfg.halve_m2 >= 2
            and self.cfg.worlds_r2 > 0
            and M >= 2
        )
        if run_stage2 and self.cfg.adaptive_halve_z > 0.0 and R1 > 1 and M >= 2:
            ord1 = np.argsort(-post1)
            b0, b1 = int(ord1[0]), int(ord1[1])
            d01 = wp_r1[b0] - wp_r1[b1]
            se01 = max(float(d01.std(ddof=1)) / np.sqrt(R1), float(self.cfg.se_floor_wp))
            thresh = float(self.cfg.adaptive_halve_z) * se01
            if float(d01.mean()) >= thresh and float(post1[b0] - post1[b1]) >= thresh:
                run_stage2 = False

        # Optional Stage 2b sequential halving on surviving contenders
        if run_stage2:
            self.stage2_runs += 1
            M2 = min(int(self.cfg.halve_m2), M)
            # True top-M2 ordered by Stage 2a posterior (leader at index 0 is paired reference)
            sub_idx = np.argsort(-post1)[:M2].astype(np.int32)

            R2 = int(self.cfg.worlds_r2)
            if is_late_root and self.cfg.late_worlds_cap > 0:
                R2 = min(R2, int(self.cfg.late_worlds_cap))
            seeds_r2 = rng.integers(1, (1 << 63) - 1, size=R2, dtype=np.uint64)
            lv_r2, ex_r2 = _sample_opp_for_worlds(R2)
            wp_r2 = self._eval_worlds_for_cands(
                parent_vec, root_mover, bag_sz, c_loc_m[sub_idx], seeds_r2,
                leaf_mode_override=self.cfg.leaf_mode, use_spread=use_spread,
                world_opp_leaves=lv_r2, world_opp_exch=ex_r2,
            )
            # Only pool Stage 2a + 2b worlds if both used the same leaf depth (avoid mixing 2-ply & 4-ply!)
            if s1_mode == self.cfg.leaf_mode or is_late_root:
                wp_eval = np.concatenate([wp_r1[sub_idx], wp_r2], axis=1)
            else:
                wp_eval = wp_r2
            post2 = self._shrinkage_posterior_deltas(c_val_m[sub_idx], wp_eval)

            # Optional Stage 2c final shootout on top halve_m3 contenders
            run_stage3 = (
                bag_sz > 0
                and self.cfg.halve_m3 >= 2
                and self.cfg.worlds_r3 > 0
                and sub_idx.size >= 2
            )
            R_cur = int(wp_eval.shape[1])
            if run_stage3 and self.cfg.adaptive_halve_z > 0.0 and R_cur > 1:
                ord2 = np.argsort(-post2)
                b0, b1 = int(ord2[0]), int(ord2[1])
                d01 = wp_eval[b0] - wp_eval[b1]
                se01 = max(float(d01.std(ddof=1)) / np.sqrt(R_cur), float(self.cfg.se_floor_wp))
                thresh = float(self.cfg.adaptive_halve_z) * se01
                if float(d01.mean()) >= thresh and float(post2[b0] - post2[b1]) >= thresh:
                    run_stage3 = False

            if run_stage3:
                self.stage3_runs += 1
                M3 = min(int(self.cfg.halve_m3), int(sub_idx.size))
                # True top-M3 ordered by Stage 2b posterior (leader at index 0 is paired reference)
                sub3 = np.argsort(-post2)[:M3].astype(np.int32)
                final_idx = sub_idx[sub3]

                R3 = int(self.cfg.worlds_r3)
                if is_late_root and self.cfg.late_worlds_cap > 0:
                    R3 = min(R3, int(self.cfg.late_worlds_cap))
                seeds_r3 = rng.integers(1, (1 << 63) - 1, size=R3, dtype=np.uint64)
                lv_r3, ex_r3 = _sample_opp_for_worlds(R3)
                wp_r3 = self._eval_worlds_for_cands(
                    parent_vec, root_mover, bag_sz, c_loc_m[final_idx], seeds_r3,
                    leaf_mode_override=self.cfg.leaf_mode, use_spread=use_spread,
                    world_opp_leaves=lv_r3, world_opp_exch=ex_r3,
                )
                wp_eval3 = np.concatenate([wp_eval[sub3], wp_r3], axis=1)
                post3 = self._shrinkage_posterior_deltas(c_val_m[final_idx], wp_eval3)
                win_sub3 = int(np.argmax(post3))
                chosen = int(c_loc_m[final_idx[win_sub3]])
            else:
                win_sub = int(np.argmax(post2))
                chosen = int(c_loc_m[sub_idx[win_sub]])
        else:
            win_idx = int(np.argmax(post1))
            chosen = int(c_loc_m[win_idx])

        if chosen != best_as_local:
            self.flip_moves += 1
        return chosen
