"""Strictly zero-prior Bayesian opponent-rack inference using `ZeroBerry-Q`.

Given ONLY public game information:
  - Saved pre-opponent-move state `prev_vec` (whose hidden opponent rack is immediately
    erased into the bag by `fork_set_mover_rack_csr`)
  - The opponent's publicly observed move `PublicOppMove` (placed tiles + coords, OR
    exchange count `k` ONLY — never private exchanged tiles, OR pass)
  - Public unseen pool `unseen_after[27]` after the opponent's move (excluding our own rack)

Samples `N` candidate kept leaves `L_j` (and for exchanges, disjoint `(L_j, E_j)`) from
`unseen_after`, constructs hypothetical pre-move opponent racks `R_j`, scores all legal
moves for each `R_j` in ONE batched forward pass of `ZeroBerry-Q`, computes each rack's
regret `r_j = Q_wp(s_prev, a_opp; R_j) - max_{a'} Q_wp(s_prev, a'; R_j) <= 0`, and
returns importance weights `w_j = (1 - alpha) * softmax(beta * r_j) + alpha / N`.

100% strictly zero-prior (zero KLV2, zero hidden-rack leakage, invariant to true hidden rack).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM
from zeroberry.env import CSRMovesView, GameContext, VecGameEnv
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.policy import NeuralQPolicy

# Precomputed log-factorial table for n in 0..127 (exact hypergeometric & SMC weights!)
_LOG_FACT = np.array([math.lgamma(n + 1) for n in range(128)], dtype=np.float64)

# Precomputed log C(n, k) table for n, k in 0..7 (exact hypergeometric prior correction!)
_LOG_COMB = np.zeros((8, 8), dtype=np.float64)
for _n in range(8):
    for _k in range(_n + 1):
        _LOG_COMB[_n, _k] = _LOG_FACT[_n] - _LOG_FACT[_k] - _LOG_FACT[_n - _k]


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -1e9
    return float(_LOG_FACT[n] - _LOG_FACT[k] - _LOG_FACT[n - k])


@dataclass(frozen=True)
class PublicOppMove:
    """Strictly public summary of the opponent's last move (zero private rack info)."""

    move_type: int  # 0=placement, 1=exchange, 2=pass
    tiles_played: int  # placement tiles count OR exchange count (1..7) OR 0 for pass
    bag_before: int
    row: int = 0
    col: int = 0
    direction: int = 0
    tiles_length: int = 0
    tiles: np.ndarray | None = None          # [15] uint8 (for placement only)
    tile_is_blank: np.ndarray | None = None  # [15] uint8 (for placement only)
    placed_counts: np.ndarray | None = None  # [27] uint8 (exact tiles taken from opp rack)


def extract_public_opp_move(
    board_tiles_before: np.ndarray,
    bag_before: int,
    csr: CSRMovesView,
    global_move_idx: int,
) -> PublicOppMove:
    """Extract strictly public fields of an opponent move from pre-move board + CSR."""
    mtype = int(csr.move_type[global_move_idx])
    tplayed = int(csr.tiles_played[global_move_idx])
    if mtype != 0:
        # Exchange (only count `tiles_played`!) or Pass: ZERO private tile identities!
        return PublicOppMove(move_type=mtype, tiles_played=tplayed, bag_before=int(bag_before))

    r0 = int(csr.row[global_move_idx])
    c0 = int(csr.col[global_move_idx])
    d = int(csr.dir[global_move_idx])
    tlen = int(csr.tiles_length[global_move_idx])
    tiles = csr.tiles[global_move_idx].copy()
    blanks = csr.tile_is_blank[global_move_idx].copy()
    bt2d = board_tiles_before.reshape(BOARD_DIM, BOARD_DIM)
    placed_counts = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    for k in range(tlen):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (k if d == 0 else 0)
        if int(bt2d[r, c]) == 0:
            tid = 0 if int(blanks[k]) != 0 else int(tiles[k])
            placed_counts[tid] += 1
    assert int(placed_counts.sum()) == tplayed, (
        f"placed_counts sum {int(placed_counts.sum())} != tiles_played {tplayed}"
    )
    return PublicOppMove(
        move_type=0,
        tiles_played=tplayed,
        bag_before=int(bag_before),
        row=r0,
        col=c0,
        direction=d,
        tiles_length=tlen,
        tiles=tiles,
        tile_is_blank=blanks,
        placed_counts=placed_counts,
    )


@dataclass
class RackPosterior:
    """Weighted particle approximation over opponent's kept leave (and exchanged tiles)."""

    opp_leaves: np.ndarray             # [N, 27] uint8
    opp_exchanged: np.ndarray | None   # [N, 27] uint8 or None
    weights: np.ndarray                # [N] float64 summing to 1.0
    prior_weights: np.ndarray          # [N] float64 exact hypergeometric prior weights
    regrets: np.ndarray                # [N] float64 (<= 0)
    ess: float                         # Effective sample size 1 / sum(w^2)
    unmatched_count: int = 0


class ZeroPriorRackInferrer:
    """Strictly zero-prior Bayesian rack inferrer backed by `ZeroBerry-Q` (and optional `ZeroBerry-AS`)."""

    def __init__(
        self,
        ctx: GameContext,
        q_policy: NeuralQPolicy,
        *,
        as_policy: AfterStateRerankerPolicy | None = None,
        as_top_k: int = 12,
        num_particles: int = 64,
        beta: float = 25.0,
        uniform_mix: float = 0.15,
        use_logsumexp: bool = True,
        sequential: bool = False,
        num_threads: int = 2,
    ) -> None:
        self.ctx = ctx
        self.q_policy = q_policy
        self.as_policy = as_policy
        self.as_top_k = int(as_top_k)
        self.num_particles = int(num_particles)
        self.beta = float(beta)
        self.uniform_mix = float(uniform_mix)
        self.use_logsumexp = bool(use_logsumexp)
        self.sequential = bool(sequential)
        self._infer_vec = VecGameEnv(
            ctx,
            batch_size=self.num_particles,
            num_threads=max(1, int(num_threads)),
            include_diagnostics=False,
        )

    def close(self) -> None:
        if getattr(self, "_infer_vec", None) is not None:
            self._infer_vec.close()
            self._infer_vec = None

    def __enter__(self) -> ZeroPriorRackInferrer:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def infer(
        self,
        prev_vec: VecGameEnv,
        public_move: PublicOppMove,
        unseen_after: np.ndarray,
        bag_after: int,
        rng: np.random.Generator,
        *,
        prev_posterior: RackPosterior | None = None,
        prev_unseen: np.ndarray | None = None,
    ) -> RackPosterior | None:
        """Compute posterior weights over `N` candidate opponent kept leaves (or None if uninformative)."""
        if bag_after <= 0 or public_move.bag_before <= 0:
            return None
        mtype = public_move.move_type
        if mtype == 0 and (public_move.tiles_played <= 0 or public_move.tiles_played >= 7):
            # 7-tile bingo leaves 0 kept tiles -> uniform prior is exact!
            return None
        if mtype == 1 and (public_move.tiles_played <= 0 or public_move.tiles_played > 7):
            return None

        unseen = np.asarray(unseen_after, dtype=np.uint8).reshape(ALPHABET_SIZE)
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), unseen.astype(np.int64))
        n_pool = int(pool.size)
        N = self.num_particles

        k_keep = 7 - public_move.tiles_played if mtype in (0, 1) else 7
        need_draw = k_keep + (public_move.tiles_played if mtype == 1 else 0)
        if need_draw <= 0 or need_draw > n_pool:
            return None

        opp_leaves = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
        opp_exch = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8) if mtype == 1 else None
        target_racks = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
        log_prior_corr = np.zeros((N,), dtype=np.float64)

        # Optional multi-turn sequential SMC propagation when opponent kept a leave last turn
        used_smc = False
        if (
            self.sequential
            and mtype in (0, 2)
            and prev_posterior is not None
            and prev_unseen is not None
            and prev_posterior.opp_exchanged is None
            and prev_posterior.weights.size > 0
            and np.all(np.isfinite(prev_posterior.weights))
        ):
            p_arr_u8 = (
                public_move.placed_counts
                if (mtype == 0 and public_move.placed_counts is not None)
                else np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
            )
            u_prev_i = np.asarray(prev_unseen, dtype=np.int64).reshape(ALPHABET_SIZE)
            u_bef_i = unseen.astype(np.int64) + p_arr_u8.astype(np.int64)
            our_draw = u_prev_i - u_bef_i
            if np.all(our_draw >= 0):
                L_prev_all = prev_posterior.opp_leaves.astype(np.int64)
                n_prev = int(L_prev_all.shape[0])
                k_prev_arr = L_prev_all.sum(axis=1)
                R_min_all = np.maximum(L_prev_all, p_arr_u8.astype(np.int64)[None, :])
                r_min_sz = R_min_all.sum(axis=1)
                compat = (
                    (k_prev_arr > 0)
                    & (k_prev_arr <= 7)
                    & (r_min_sz <= 7)
                    & np.all(L_prev_all <= u_bef_i[None, :], axis=1)
                    & np.all(R_min_all <= u_bef_i[None, :], axis=1)
                )
                compat_idx = np.flatnonzero(compat)
                if compat_idx.size >= max(4, N // 8):
                    # Weight compatible prev leaves by w_prev * P(our_draw | L_prev)
                    u_bef_tot = int(u_bef_i.sum())
                    draw_nz = np.flatnonzero(our_draw > 0)
                    log_w_compat = np.full((compat_idx.size,), -1e9, dtype=np.float64)
                    for ci, pj in enumerate(compat_idx):
                        wpj = float(prev_posterior.weights[pj])
                        if wpj <= 0.0:
                            continue
                        lp = math.log(wpj)
                        lp_v = L_prev_all[pj]
                        for tid in draw_nz:
                            lp += _log_comb(int(u_prev_i[tid] - lp_v[tid]), int(our_draw[tid]))
                        log_w_compat[ci] = lp
                    mx_c = float(np.max(log_w_compat))
                    if np.isfinite(mx_c) and mx_c > -1e8:
                        wc = np.exp(log_w_compat - mx_c)
                        ws = float(wc.sum())
                        if ws > 0.0 and np.isfinite(ws):
                            wc /= ws
                            ess_c = float(1.0 / np.sum(wc * wc))
                            if ess_c >= 4.0:
                                chosen_ci = rng.choice(compat_idx.size, size=N, replace=True, p=wc)
                                chosen_pj = compat_idx[chosen_ci]
                                for i in range(N):
                                    pj = int(chosen_pj[i])
                                    lp_v = L_prev_all[pj]
                                    rmin = R_min_all[pj]
                                    k_prev_i = int(k_prev_arr[pj])
                                    rmin_i = int(r_min_sz[pj])
                                    rem_need = 7 - rmin_i
                                    rem_pool_cnt = u_bef_i - rmin
                                    if rem_need > 0:
                                        rpool = np.repeat(
                                            np.arange(ALPHABET_SIZE, dtype=np.uint8), rem_pool_cnt
                                        )
                                        d_idx = rng.choice(rpool.size, size=rem_need, replace=False)
                                        extra = np.zeros((ALPHABET_SIZE,), dtype=np.int64)
                                        np.add.at(extra, rpool[d_idx], 1)
                                        rt_i = rmin + extra
                                    else:
                                        rt_i = rmin.copy()
                                    lv_i = rt_i - p_arr_u8.astype(np.int64)
                                    target_racks[i] = rt_i.astype(np.uint8)
                                    opp_leaves[i] = lv_i.astype(np.uint8)
                                    # Exact log [P(R_t | L_prev, U_bef) / q(R_t | L_prev, U_bef, P)]
                                    lc = (
                                        _log_comb(u_bef_tot - rmin_i, 7 - rmin_i)
                                        - _log_comb(u_bef_tot - k_prev_i, 7 - k_prev_i)
                                    )
                                    nz_c = np.flatnonzero((rt_i > 0) | (rmin > 0))
                                    for tid in nz_c:
                                        a_c = int(u_bef_i[tid] - lp_v[tid])
                                        b_c = int(u_bef_i[tid] - rmin[tid])
                                        d_c = int(rt_i[tid] - lp_v[tid])
                                        e_c = int(rt_i[tid] - rmin[tid])
                                        lc += (
                                            _LOG_FACT[a_c]
                                            - _LOG_FACT[b_c]
                                            + _LOG_FACT[e_c]
                                            - _LOG_FACT[d_c]
                                        )
                                    log_prior_corr[i] = lc
                                used_smc = True

        if not used_smc:
            for i in range(N):
                idx = rng.choice(n_pool, size=need_draw, replace=False)
                drawn = pool[idx]
                if k_keep > 0:
                    np.add.at(opp_leaves[i], drawn[:k_keep], 1)
                if mtype == 0:
                    assert public_move.placed_counts is not None
                    target_racks[i] = opp_leaves[i] + public_move.placed_counts
                elif mtype == 1:
                    assert opp_exch is not None
                    np.add.at(opp_exch[i], drawn[k_keep:], 1)
                    target_racks[i] = opp_leaves[i] + opp_exch[i]
                else:
                    target_racks[i] = opp_leaves[i]

            # Exact hypergeometric importance correction: P_true(R = L + P) / q(L) ~ prod_i 1 / C(l_i + p_i, p_i)
            if mtype == 0:
                assert public_move.placed_counts is not None
                p_arr = public_move.placed_counts.astype(np.int64)
                p_nz = np.flatnonzero(p_arr > 0)
                for i in range(N):
                    lv_i = opp_leaves[i]
                    lc = 0.0
                    for tid in p_nz:
                        pi = int(p_arr[tid])
                        li = int(lv_i[tid])
                        lc -= _LOG_COMB[li + pi, pi]
                    log_prior_corr[i] = lc
            elif mtype == 1:
                assert opp_exch is not None
                for i in range(N):
                    lv_i = opp_leaves[i]
                    ex_i = opp_exch[i]
                    lc = 0.0
                    for tid in np.flatnonzero(ex_i > 0):
                        ei = int(ex_i[tid])
                        li = int(lv_i[tid])
                        lc -= _LOG_COMB[li + ei, ei]
                    log_prior_corr[i] = lc

        src_idx = np.zeros((N,), dtype=np.int32)
        obs_inf, csr_inf = self._infer_vec.fork_set_mover_rack_csr(
            prev_vec,
            src_idx,
            target_racks,
            sort_by_equity=False,
            sort_moves=False,
        )
        live_envs = np.arange(N, dtype=np.int32)
        with torch.inference_mode():
            _, q_wp_t, _, _, ei_compact, valid_mask = (
                self.q_policy._score_csr_tensors_with_probs(obs_inf, csr_inf, live_envs)
            )
        if valid_mask is not None:
            return None
        q_wp = q_wp_t.cpu().numpy()

        offsets = csr_inf.move_offsets
        mtypes_csr = csr_inf.move_type
        regrets = np.full((N,), -1e9, dtype=np.float64)
        log_lik = np.full((N,), -1e9, dtype=np.float64)
        unmatched_count = 0
        matched_locs = np.full((N,), -1, dtype=np.int32)

        for i in range(N):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                unmatched_count += 1
                continue
            matched = -1

            if mtype == 0:
                assert public_move.tiles is not None and public_move.tile_is_blank is not None
                tlen = public_move.tiles_length
                cand = np.flatnonzero(
                    (mtypes_csr[lo:hi] == 0)
                    & (csr_inf.row[lo:hi] == public_move.row)
                    & (csr_inf.col[lo:hi] == public_move.col)
                    & (csr_inf.dir[lo:hi] == public_move.direction)
                    & (csr_inf.tiles_length[lo:hi] == tlen)
                )
                for loc in cand:
                    g = lo + int(loc)
                    if (
                        np.array_equal(csr_inf.tiles[g, :tlen], public_move.tiles[:tlen])
                        and np.array_equal(
                            csr_inf.tile_is_blank[g, :tlen], public_move.tile_is_blank[:tlen]
                        )
                    ):
                        matched = int(loc)
                        break
            elif mtype == 1:
                cand = np.flatnonzero(
                    (mtypes_csr[lo:hi] == 1) & (csr_inf.tiles_played[lo:hi] == public_move.tiles_played)
                )
                for loc in cand:
                    g = lo + int(loc)
                    if np.array_equal(csr_inf.leave_counts[g], opp_leaves[i]):
                        matched = int(loc)
                        break
            else:
                cand = np.flatnonzero(mtypes_csr[lo:hi] == 2)
                if cand.size > 0:
                    matched = int(cand[0])

            if matched < 0:
                unmatched_count += 1
                continue
            matched_locs[i] = matched

        # Optional ZeroBerry-AS likelihood over Q top-K + matched move (much sharper than small Q!)
        if self.as_policy is not None and self.as_top_k > 0 and self.beta != 0.0:
            K_as = int(self.as_top_k)
            cand_flat_list: list[np.ndarray] = []
            cand_parent_list: list[np.ndarray] = []
            matched_pos_in_seg = np.full((N,), -1, dtype=np.int32)
            seg_len = np.zeros((N,), dtype=np.int32)
            for i in range(N):
                m_loc = int(matched_locs[i])
                if m_loc < 0:
                    continue
                lo, hi = int(offsets[i]), int(offsets[i + 1])
                n = hi - lo
                seg_q = q_wp[lo:hi]
                if n <= K_as:
                    top_loc = np.arange(n, dtype=np.int32)
                else:
                    top_loc = np.argpartition(seg_q, n - K_as)[n - K_as :].astype(np.int32)
                m_pos_arr = np.flatnonzero(top_loc == m_loc)
                if m_pos_arr.size > 0:
                    matched_pos_in_seg[i] = int(m_pos_arr[0])
                else:
                    matched_pos_in_seg[i] = int(top_loc.size)
                    top_loc = np.append(top_loc, np.int32(m_loc))
                seg_len[i] = int(top_loc.size)
                cand_flat_list.append(lo + top_loc)
                cand_parent_list.append(np.full((top_loc.size,), i, dtype=np.int32))

            if cand_flat_list:
                flat_idx = np.concatenate(cand_flat_list)
                parent_ci = np.concatenate(cand_parent_list)
                n_items = int(flat_idx.size)
                as_p = self.as_policy
                pre_bt = obs_inf.board_tiles.reshape(N, BOARD_DIM * BOARD_DIM)
                pre_bb = obs_inf.board_is_blank.reshape(N, BOARD_DIM * BOARD_DIM)
                as_view = as_p._pool.compute(
                    pre_board_tiles=pre_bt,
                    pre_board_is_blank=pre_bb,
                    parent_idx=parent_ci,
                    move_type=csr_inf.move_type[flat_idx],
                    row=csr_inf.row[flat_idx],
                    col=csr_inf.col[flat_idx],
                    direction=csr_inf.dir[flat_idx],
                    tiles_length=csr_inf.tiles_length[flat_idx],
                    tiles=csr_inf.tiles[flat_idx],
                    tile_is_blank=csr_inf.tile_is_blank[flat_idx],
                    copy_output=False,
                )
                pre_unseen_inf = obs_inf.unseen_counts
                pre_rack_inf = obs_inf.my_rack
                pre_sc_inf = obs_inf.scalars[:, :6]
                mt_arr = csr_inf.move_type[flat_idx]
                ms_arr = csr_inf.score[flat_idx]
                tp_arr = csr_inf.tiles_played[flat_idx]
                bg_arr = csr_inf.is_bingo[flat_idx]
                lv_arr = csr_inf.leave_counts[flat_idx]
                unseen_after_arr = pre_unseen_inf[parent_ci].copy()
                exch_m = mt_arr == 1
                if np.any(exch_m):
                    returned = (
                        pre_rack_inf[parent_ci[exch_m]].astype(np.int16)
                        - lv_arr[exch_m].astype(np.int16)
                    )
                    unseen_after_arr[exch_m] = np.clip(
                        unseen_after_arr[exch_m].astype(np.int16) + returned, 0, 255
                    ).astype(np.uint8)

                as_wp_all = np.empty((n_items,), dtype=np.float64)

                def _t(a: np.ndarray) -> torch.Tensor:
                    if not a.flags["C_CONTIGUOUS"]:
                        a = np.ascontiguousarray(a)
                    return torch.from_numpy(a).to(as_p.device, non_blocking=True)

                with torch.inference_mode():
                    for s in range(0, n_items, as_p.as_batch_size):
                        e = min(s + as_p.as_batch_size, n_items)
                        p_sub = parent_ci[s:e]
                        probs, _ = as_p._eval_as_batch(
                            _t(as_view.board_tiles[s:e]),
                            _t(as_view.board_is_blank[s:e]),
                            _t(as_view.cross_sets[s:e].astype(np.int32, copy=False)),
                            _t(as_view.cross_scores[s:e]),
                            _t(as_view.anchors[s:e]),
                            _t(as_view.newly_placed[s:e]),
                            _t(lv_arr[s:e]),
                            _t(unseen_after_arr[s:e]),
                            _t(pre_sc_inf[p_sub]),
                            _t(mt_arr[s:e]),
                            _t(ms_arr[s:e]),
                            _t(tp_arr[s:e]),
                            _t(bg_arr[s:e]),
                        )
                        wp_b = probs[:, 2] + 0.5 * probs[:, 1]
                        as_wp_all[s:e] = wp_b.cpu().numpy()

                pos = 0
                for i in range(N):
                    cnt = int(seg_len[i])
                    if cnt <= 0:
                        continue
                    seg_wp = as_wp_all[pos : pos + cnt]
                    pos += cnt
                    best_wp = float(np.max(seg_wp))
                    act_wp = float(seg_wp[int(matched_pos_in_seg[i])])
                    regrets[i] = min(0.0, act_wp - best_wp)
                    if self.use_logsumexp:
                        scaled = self.beta * (seg_wp - best_wp)
                        lse = float(np.log(np.sum(np.exp(scaled))))
                        log_lik[i] = self.beta * (act_wp - best_wp) - lse
                    else:
                        log_lik[i] = self.beta * regrets[i]
        else:
            for i in range(N):
                m_loc = int(matched_locs[i])
                if m_loc < 0:
                    continue
                lo, hi = int(offsets[i]), int(offsets[i + 1])
                seg_wp = q_wp[lo:hi].astype(np.float64)
                best_wp = float(np.max(seg_wp))
                act_wp = float(seg_wp[m_loc])
                regrets[i] = min(0.0, act_wp - best_wp)
                if self.beta == 0.0:
                    log_lik[i] = 0.0
                elif self.use_logsumexp:
                    scaled = self.beta * (seg_wp - best_wp)
                    lse = float(np.log(np.sum(np.exp(scaled))))
                    log_lik[i] = self.beta * (act_wp - best_wp) - lse
                else:
                    log_lik[i] = self.beta * regrets[i]

        # Exact corrected hypergeometric (or SMC) prior weights
        lp_shift = log_prior_corr - float(np.max(log_prior_corr))
        w_prior = np.exp(lp_shift)
        w_prior = w_prior / float(w_prior.sum())

        # Posterior weights = corrected prior * likelihood
        log_post = log_prior_corr + log_lik
        max_lp = float(np.max(log_post))
        if not np.isfinite(max_lp) or max_lp <= -1e8:
            w_post = w_prior.copy()
        else:
            w_post = np.exp(log_post - max_lp)
            wp_sum = float(w_post.sum())
            if wp_sum <= 0.0 or not np.isfinite(wp_sum):
                w_post = w_prior.copy()
            else:
                w_post = w_post / wp_sum

        alpha = float(np.clip(self.uniform_mix, 0.0, 1.0))
        weights = (1.0 - alpha) * w_post + alpha * w_prior
        weights = weights / float(weights.sum())
        ess = float(1.0 / np.sum(weights * weights))
        return RackPosterior(
            opp_leaves=opp_leaves,
            opp_exchanged=opp_exch,
            weights=weights,
            prior_weights=w_prior,
            regrets=regrets,
            ess=ess,
            unmatched_count=unmatched_count,
        )
