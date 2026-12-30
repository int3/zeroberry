"""Strictly zero-prior Bayesian opponent-rack inference using `Zeroberry-Q`.

Given ONLY public game information:
  - Saved pre-opponent-move state `prev_vec` (whose hidden opponent rack is immediately
    erased into the bag by `fork_set_mover_rack_csr`)
  - The opponent's publicly observed move `PublicOppMove` (placed tiles + coords, OR
    exchange count `k` ONLY — never private exchanged tiles, OR pass)
  - Public unseen pool `unseen_after[27]` after the opponent's move (excluding our own rack)

Samples `N` candidate kept leaves `L_j` (and for exchanges, disjoint `(L_j, E_j)`) from
`unseen_after`, constructs hypothetical pre-move opponent racks `R_j`, scores all legal
moves for each `R_j` in ONE batched forward pass of `Zeroberry-Q`, computes each rack's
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
    """Strictly zero-prior Bayesian rack inferrer backed by `Zeroberry-Q` (and optional `Zeroberry-AS`)."""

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

        # Optional Zeroberry-AS likelihood over Q top-K + matched move (much sharper than small Q!)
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


# ==============================================================================
# Stateless Zero-Truncation Logit-Q BMA Inferrer (`q_pure_def`, Rung 14)
# ==============================================================================

DEFAULT_LOGIT_Q_BETA_GRID: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
# Calibrated strictly on zero-prior self-play dev (AS-10L, Greedy, vocab_gap_lapse)
# via continuous 1D minimax optimization (`runs/r14-qfull-bma-ablations/report.json`).
DEFAULT_LOGIT_Q_DEFENSIVE_EPS: float = 0.2585

# Rung 16 Gate C (`C1_proper`): strictly zero-prior conditional predictive stacking on
# `Zeroberry-Q`'s own spread head (`q_sp`, points), fit via Fable's strictly proper
# `(N+1)`-way likelihood ratio (`r_proper = (N+1)*r / (N + r)`, eliminating MC denominator
# Jensen bias) + Rockafellar-Uryasev convex CVaR5-safe minimax regret across 8
# valuation-diverse zero-prior families (768 games, seed>=8.5M/9.0M; ZERO human, Macondo,
# or KLV2 data). Source: `runs/r16-gate-c-valuation-diversity/report.json` cache refit
# verified at `N=2048` + split-half jackknife in `runs/r16-spread-bma-n2048/report.json`:
#   w(b) = (1 - x) * w0 + x * w1,  x = clip(bag_before / 86.0, 0.0, 1.0)
#   components = [w_unif, beta_sp = 1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1.0] (/ pt).
DEFAULT_SPREAD_Q_BETA_GRID: tuple[float, ...] = (
    1.0 / 128.0,
    1.0 / 64.0,
    1.0 / 32.0,
    1.0 / 16.0,
    1.0 / 8.0,
    0.25,
    0.5,
    1.0,
)
DEFAULT_STACK_SPREAD_W0: tuple[float, ...] = (
    0.174766, 0.164274, 0.0, 0.0, 0.073588, 0.042977, 0.014017, 0.443084, 0.087293
)
DEFAULT_STACK_SPREAD_W1: tuple[float, ...] = (
    0.252258, 0.040678, 0.0, 0.0, 0.108435, 0.0, 0.098882, 0.228049, 0.271699
)
_STACK_BAG_SCALE: float = 86.0


def count_distinct_multiset_leaves(unseen: np.ndarray, k: int, cap: int = 1024) -> int:
    """Count distinct multisets of size `k` drawable from `unseen[27]` (capped at `cap + 1`)."""
    if k <= 0:
        return 1
    u = np.asarray(unseen, dtype=np.int64).reshape(ALPHABET_SIZE)
    dp = [0] * (k + 1)
    dp[0] = 1
    for c in u:
        ci = int(c)
        if ci <= 0:
            continue
        ndp = [0] * (k + 1)
        for s in range(k + 1):
            v = dp[s]
            if v == 0:
                continue
            lim = min(ci, k - s)
            for take in range(lim + 1):
                ns = s + take
                nv = ndp[ns] + v
                ndp[ns] = cap + 1 if nv > cap else nv
        dp = ndp
    return int(dp[k])


def enumerate_multiset_leaves(unseen: np.ndarray, k: int) -> np.ndarray:
    """Exhaustively enumerate all distinct multisets `[U, 27]` uint8 of size `k` from `unseen`."""
    u = np.asarray(unseen, dtype=np.int64).reshape(ALPHABET_SIZE)
    nz = np.flatnonzero(u > 0)
    out: list[np.ndarray] = []
    cur = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)

    # Suffix sums of remaining available tiles for tight pruning
    rem_after = np.zeros((nz.size + 1,), dtype=np.int64)
    for idx in range(nz.size - 1, -1, -1):
        rem_after[idx] = rem_after[idx + 1] + int(u[nz[idx]])

    def _rec(pos: int, left: int) -> None:
        if left == 0:
            out.append(cur.copy())
            return
        if pos >= nz.size or rem_after[pos] < left:
            return
        tid = int(nz[pos])
        max_take = min(int(u[tid]), left)
        min_take = max(0, left - int(rem_after[pos + 1]))
        for take in range(min_take, max_take + 1):
            cur[tid] = take
            _rec(pos + 1, left - take)
        cur[tid] = 0

    _rec(0, int(k))
    if not out:
        return np.zeros((0, ALPHABET_SIZE), dtype=np.uint8)
    return np.stack(out, axis=0)


def log_hypergeom_leaves(leaves: np.ndarray, unseen: np.ndarray, k: int) -> np.ndarray:
    """Exact log uniform hypergeometric probability `log P_0(L | unseen, k)` for each row `L`."""
    u = np.asarray(unseen, dtype=np.int64).reshape(ALPHABET_SIZE)
    u_tot = int(u.sum())
    lvs = np.asarray(leaves, dtype=np.int64)
    log_denom = _log_comb(u_tot, int(k))
    # Sum_c log C(u[c], L[c])
    log_num = (
        _LOG_FACT[u[None, :]]
        - _LOG_FACT[lvs]
        - _LOG_FACT[np.maximum(u[None, :] - lvs, 0)]
    ).sum(axis=1)
    return log_num - log_denom


def _lse_1d(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(np.clip(x - m, -700.0, 0.0)))))


class ZeroPriorLogitBMAInferrer:
    """Stateless, zero-truncation Bayesian inverse-planning rack inferrer (`q_pure_def`).

    Scores 100% of ALL legal moves for every candidate opponent rack in ONE batched pass of
    `Zeroberry-Q` (zero top-K truncation!), computes exact all-action log-likelihoods across an
    8-tier dyadic `logit(Q_wp)` rationality ladder `{0.5, 1, 2, 4, 8, 16, 32, 64}` with exact
    rack-vs-leave hypergeometric Jacobian `-sum_c log C(L_c + p_c, p_c)`, and mixes the resulting
    BMA posterior with the exact leave-space uniform hypergeometric baseline `P_0(L | unseen_after)`:
      `P_final(L) = (1 - defensive_eps) * P_BMA(L) + defensive_eps * P_0(L)`
    giving a guaranteed pointwise log-score floor of `log2(defensive_eps)` bits relative to `P_0`.

    Automatically performs exact exhaustive leaf enumeration whenever the number of distinct
    multiset leaves is `<= exact_enum_max` (defaulting to `num_particles`, covering 100% of
    `bag 1–2` states with zero MC error at zero extra batch capacity!).
    """

    def __init__(
        self,
        ctx: GameContext,
        q_policy: NeuralQPolicy,
        *,
        num_particles: int = 256,
        exact_enum_max: int | None = None,
        beta_grid: tuple[float, ...] | None = None,
        defensive_eps: float | None = None,
        utility_mode: str = "logit_wp",
        aggregation_mode: str = "auto",
        use_stack: bool | None = None,
        stack_w0: tuple[float, ...] | None = None,
        stack_w1: tuple[float, ...] | None = None,
        max_bag: int = 86,
        min_bag: int = 1,
        num_threads: int = 2,
    ) -> None:
        self.ctx = ctx
        self.q_policy = q_policy
        self.num_particles = int(num_particles)
        self.exact_enum_max = int(self.num_particles if exact_enum_max is None else exact_enum_max)
        self.utility_mode = str(utility_mode).lower()
        if self.utility_mode not in ("logit_wp", "spread"):
            raise ValueError(f"utility_mode must be 'logit_wp' or 'spread', got {utility_mode!r}")
        if beta_grid is None:
            beta_grid = (
                DEFAULT_SPREAD_Q_BETA_GRID
                if self.utility_mode == "spread"
                else DEFAULT_LOGIT_Q_BETA_GRID
            )
        self.beta_grid = np.asarray(beta_grid, dtype=np.float64)
        if self.beta_grid.ndim != 1 or self.beta_grid.size == 0 or np.any(self.beta_grid <= 0.0):
            raise ValueError(f"beta_grid must be non-empty positive 1D floats, got {beta_grid}")

        agg_req = str(aggregation_mode).lower()
        if agg_req not in ("auto", "bma", "conditional_stack", "nml2", "nml3"):
            raise ValueError(
                f"aggregation_mode must be 'auto', 'bma', 'conditional_stack', 'nml2', or 'nml3', "
                f"got {aggregation_mode!r}"
            )
        if agg_req == "auto":
            do_stack = (
                (stack_w0 is not None or self.utility_mode == "spread")
                if use_stack is None
                else bool(use_stack)
            )
            self.aggregation_mode = "conditional_stack" if do_stack else "bma"
        elif agg_req == "conditional_stack":
            if use_stack is False:
                raise ValueError("aggregation_mode='conditional_stack' conflicts with use_stack=False")
            do_stack = True
            self.aggregation_mode = "conditional_stack"
        else:
            if use_stack is True:
                raise ValueError(f"aggregation_mode={agg_req!r} conflicts with use_stack=True")
            do_stack = False
            self.aggregation_mode = agg_req

        if self.aggregation_mode in ("nml2", "nml3"):
            if defensive_eps is not None and float(defensive_eps) != 0.0:
                raise ValueError(
                    f"defensive_eps must be 0 or None when aggregation_mode={self.aggregation_mode!r}, "
                    f"got {defensive_eps}"
                )
            self.defensive_eps = 0.0
        else:
            eps_val = DEFAULT_LOGIT_Q_DEFENSIVE_EPS if defensive_eps is None else float(defensive_eps)
            self.defensive_eps = float(np.clip(eps_val, 0.0, 1.0))

        if do_stack:
            if stack_w0 is None:
                if stack_w1 is not None:
                    raise ValueError("stack_w1 cannot be set without stack_w0")
                if (
                    self.utility_mode == "spread"
                    and self.beta_grid.shape == (len(DEFAULT_SPREAD_Q_BETA_GRID),)
                    and np.allclose(self.beta_grid, DEFAULT_SPREAD_Q_BETA_GRID, rtol=1e-9, atol=1e-12)
                ):
                    stack_w0 = DEFAULT_STACK_SPREAD_W0
                    stack_w1 = DEFAULT_STACK_SPREAD_W1
                else:
                    raise ValueError(
                        "use_stack=True requires explicit stack_w0 (and optional stack_w1) "
                        "unless utility_mode='spread' with exact DEFAULT_SPREAD_Q_BETA_GRID"
                    )
            w0 = np.asarray(stack_w0, dtype=np.float64)
            w1 = w0.copy() if stack_w1 is None else np.asarray(stack_w1, dtype=np.float64)
            exp_len = int(self.beta_grid.size) + 1
            if w0.shape != (exp_len,) or w1.shape != (exp_len,):
                raise ValueError(
                    f"stack_w0/stack_w1 must have length len(beta_grid)+1={exp_len}, "
                    f"got {w0.shape} and {w1.shape}"
                )
            if np.any(w0 < 0.0) or np.any(w1 < 0.0) or w0.sum() <= 0.0 or w1.sum() <= 0.0:
                raise ValueError("stack_w0/stack_w1 must be non-negative with positive sum")
            self.stack_w0: np.ndarray | None = w0 / float(w0.sum())
            self.stack_w1: np.ndarray | None = w1 / float(w1.sum())
        else:
            if stack_w0 is not None or stack_w1 is not None:
                raise ValueError("stack_w0/stack_w1 cannot be set when use_stack=False or non-stack mode")
            self.stack_w0 = None
            self.stack_w1 = None
        self.max_bag = int(max_bag)
        self.min_bag = int(min_bag)
        self._batch_cap = max(self.num_particles, self.exact_enum_max)
        self._infer_vec = VecGameEnv(
            ctx,
            batch_size=self._batch_cap,
            num_threads=max(1, int(num_threads)),
            include_diagnostics=False,
        )

    @staticmethod
    def _compute_bma_posterior(
        log_prior_u: np.ndarray,
        lp: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute `(w_bma, w_m, w_tiers, w_prior)` from unnormalized log-prior and tier log-likelihoods."""
        K_b, U = lp.shape
        log_z_prior = _lse_1d(log_prior_u)
        w_prior = np.exp(np.clip(log_prior_u - log_z_prior, -700.0, 0.0))
        w_prior /= float(w_prior.sum())

        log_ev = np.empty((K_b,), dtype=np.float64)
        w_tiers = np.empty((K_b, U), dtype=np.float64)
        for bi in range(K_b):
            lj = log_prior_u + lp[bi]
            lz = _lse_1d(lj)
            log_ev[bi] = lz - log_z_prior
            wt = np.exp(np.clip(lj - lz, -700.0, 0.0))
            ws = float(wt.sum())
            w_tiers[bi] = (wt / ws) if (ws > 0.0 and np.isfinite(ws)) else w_prior

        log_w_m = log_ev - _lse_1d(log_ev)
        w_m = np.exp(np.clip(log_w_m, -700.0, 0.0))
        w_m /= float(w_m.sum())
        w_bma = (w_m[:, None] * w_tiers).sum(axis=0)
        wb_sum = float(w_bma.sum())
        w_bma = (w_bma / wb_sum) if (wb_sum > 0.0 and np.isfinite(wb_sum)) else w_prior
        return w_bma, w_m, w_tiers, w_prior

    def _stack_weights_for_bag(self, bag_before: int) -> np.ndarray:
        """Return normalized `(1 + K_b,)` conditional stacking weights at `bag_before`."""
        assert self.stack_w0 is not None and self.stack_w1 is not None
        x_bag = float(np.clip(float(bag_before) / _STACK_BAG_SCALE, 0.0, 1.0))
        w_bag = (1.0 - x_bag) * self.stack_w0 + x_bag * self.stack_w1
        w_bag = np.maximum(0.0, w_bag)
        return w_bag / float(w_bag.sum())

    def close(self) -> None:
        if getattr(self, "_infer_vec", None) is not None:
            self._infer_vec.close()
            self._infer_vec = None

    def __enter__(self) -> ZeroPriorLogitBMAInferrer:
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
        src_slot: int = 0,
        extra_log_prior_fn: Any = None,
        out_diagnostics: dict | None = None,
    ) -> RackPosterior | None:
        """Compute exact zero-truncation BMA `RackPosterior` (or None if uninformative)."""
        if bag_after < self.min_bag or bag_after > self.max_bag or public_move.bag_before <= 0:
            return None
        mtype = int(public_move.move_type)
        if mtype == 0 and (public_move.tiles_played <= 0 or public_move.tiles_played >= 7):
            # 7-tile bingo leaves 0 kept tiles -> uniform prior is exact
            return None
        if mtype == 1 and (public_move.tiles_played <= 0 or public_move.tiles_played > 7):
            return None

        unseen = np.asarray(unseen_after, dtype=np.uint8).reshape(ALPHABET_SIZE)
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), unseen.astype(np.int64))
        n_pool = int(pool.size)
        k_keep = 7 - int(public_move.tiles_played) if mtype in (0, 1) else 7
        need_draw = k_keep + (int(public_move.tiles_played) if mtype == 1 else 0)
        if need_draw <= 0 or need_draw > n_pool:
            return None

        used_exact_enum = False
        opp_exch: np.ndarray | None = None

        if mtype == 0:
            assert public_move.placed_counts is not None
            placed = np.asarray(public_move.placed_counts, dtype=np.uint8).reshape(ALPHABET_SIZE)
            n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=self.exact_enum_max)
            if 0 < n_dist <= self.exact_enum_max:
                opp_leaves = enumerate_multiset_leaves(unseen, k_keep)
                log_q_w = log_hypergeom_leaves(opp_leaves, unseen, k_keep)
                used_exact_enum = True
            else:
                N = self.num_particles
                raw_lvs = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
                for i in range(N):
                    pick = pool[rng.choice(n_pool, size=k_keep, replace=False)]
                    raw_lvs[i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
                opp_leaves, counts = np.unique(raw_lvs, axis=0, return_counts=True)
                log_q_w = np.log(counts.astype(np.float64)) - math.log(float(N))
            target_racks = opp_leaves + placed[None, :]
            # Exact rack-vs-leave Jacobian: -sum_c log C(L_c + p_c, p_c)
            p_i = placed.astype(np.int64)
            p_nz = np.flatnonzero(p_i > 0)
            log_jac = np.zeros((opp_leaves.shape[0],), dtype=np.float64)
            for tid in p_nz:
                pi = int(p_i[tid])
                log_jac -= _LOG_COMB[opp_leaves[:, tid].astype(np.int64) + pi, pi]
        elif mtype == 1:
            N = self.num_particles
            raw_pair = np.zeros((N, 2 * ALPHABET_SIZE), dtype=np.uint8)
            for i in range(N):
                idx = rng.choice(n_pool, size=need_draw, replace=False)
                drawn = pool[idx]
                if k_keep > 0:
                    raw_pair[i, :ALPHABET_SIZE] = np.bincount(drawn[:k_keep], minlength=ALPHABET_SIZE).astype(np.uint8)
                raw_pair[i, ALPHABET_SIZE:] = np.bincount(drawn[k_keep:], minlength=ALPHABET_SIZE).astype(np.uint8)
            uniq_pair, counts = np.unique(raw_pair, axis=0, return_counts=True)
            opp_leaves = uniq_pair[:, :ALPHABET_SIZE]
            opp_exch = uniq_pair[:, ALPHABET_SIZE:]
            target_racks = opp_leaves + opp_exch
            log_q_w = np.log(counts.astype(np.float64)) - math.log(float(N))
            # Exact Jacobian for disjoint (L, E) proposal: -sum_c log C(L_c + E_c, E_c)
            l_i = opp_leaves.astype(np.int64)
            e_i = opp_exch.astype(np.int64)
            log_jac = -_LOG_COMB[l_i + e_i, e_i].sum(axis=1)
        else:
            # Pass (mtype == 2): L == R, k_keep == 7, Jacobian == 0
            n_dist = count_distinct_multiset_leaves(unseen, k_keep, cap=self.exact_enum_max)
            if 0 < n_dist <= self.exact_enum_max:
                opp_leaves = enumerate_multiset_leaves(unseen, k_keep)
                log_q_w = log_hypergeom_leaves(opp_leaves, unseen, k_keep)
                used_exact_enum = True
            else:
                N = self.num_particles
                raw_lvs = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
                for i in range(N):
                    pick = pool[rng.choice(n_pool, size=k_keep, replace=False)]
                    raw_lvs[i] = np.bincount(pick, minlength=ALPHABET_SIZE).astype(np.uint8)
                opp_leaves, counts = np.unique(raw_lvs, axis=0, return_counts=True)
                log_q_w = np.log(counts.astype(np.float64)) - math.log(float(N))
            target_racks = opp_leaves.copy()
            log_jac = np.zeros((opp_leaves.shape[0],), dtype=np.float64)

        U = int(opp_leaves.shape[0])
        if U == 0:
            return None

        src_idx = np.full((self._batch_cap,), -1, dtype=np.int32)
        src_idx[:U] = int(src_slot)
        racks_pad = np.zeros((self._batch_cap, ALPHABET_SIZE), dtype=np.uint8)
        racks_pad[:U] = target_racks

        obs_inf, csr_inf = self._infer_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks_pad, sort_by_equity=False, sort_moves=False
        )
        # Score fixed full batch `_batch_cap` on CUDA so unused slots avoid cuDNN/Inductor shape
        # recompilation (~380ms/turn!). On MPS/CPU, score only the U active slots (0.000 math change).
        # Keep `use_coarse_filter=False` explicitly so pruned moves are NEVER masked to -1e9 in spread mode.
        live_envs = (
            np.arange(self._batch_cap, dtype=np.int32)
            if self.q_policy.device.type == "cuda"
            else np.arange(U, dtype=np.int32)
        )
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, _ = self.q_policy._score_csr_tensors_with_probs(
                obs_inf, csr_inf, live_envs, use_coarse_filter=False
            )
        if self.utility_mode == "spread":
            q_util = q_sp_t.cpu().numpy().astype(np.float64)
        else:
            q_wp = np.clip(q_wp_t.cpu().numpy().astype(np.float64), 1e-4, 1.0 - 1e-4)
            q_util = np.log(q_wp / (1.0 - q_wp))

        offsets = csr_inf.move_offsets
        mtypes_csr = csr_inf.move_type
        K_b = int(self.beta_grid.size)
        lp = np.full((K_b, U), -1e9, dtype=np.float64)
        regrets = np.full((U,), -1e9, dtype=np.float64)
        unmatched_count = 0

        for i in range(U):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                unmatched_count += 1
                continue
            matched = -1
            if mtype == 0:
                assert public_move.tiles is not None and public_move.tile_is_blank is not None
                tlen = int(public_move.tiles_length)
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

            seg_u = q_util[lo:hi]
            best_u = float(np.max(seg_u))
            act_u = float(seg_u[matched])
            regrets[i] = min(0.0, act_u - best_u)
            diff_u = seg_u - best_u
            act_du = act_u - best_u
            scaled = np.clip(self.beta_grid[:, None] * diff_u[None, :], -700.0, 0.0)
            lse_b = np.log(np.sum(np.exp(scaled), axis=1))
            lp[:, i] = self.beta_grid * act_du - lse_b

        if unmatched_count >= U:
            return None

        # Optional lagged neural prior log-ratios on candidate pre-move racks `target_racks`
        has_lag = False
        if extra_log_prior_fn is not None:
            log_lag = np.asarray(extra_log_prior_fn(target_racks), dtype=np.float64).reshape(U)
            if not np.all(np.isfinite(log_lag)):
                log_lag = np.zeros((U,), dtype=np.float64)
            else:
                has_lag = bool(np.any(log_lag != 0.0))
        else:
            log_lag = np.zeros((U,), dtype=np.float64)

        # Exact feasible-rack prior weights `P_unif(R = L + p | R >= p)` (optionally tilted by
        # lagged neural prior) for Bayes' rule, and exact leave-space uniform hypergeometric
        # `P_0(L | unseen_after)` for defensive mixing / Shtarkov NML floor.
        log_z_unif = _lse_1d(log_q_w)
        w_unif_l = np.exp(np.clip(log_q_w - log_z_unif, -700.0, 0.0))
        w_unif_l /= float(w_unif_l.sum())

        log_prior_hg = log_q_w + log_jac
        log_prior_u = log_prior_hg + log_lag
        w_bma, w_m, w_tiers, w_prior = self._compute_bma_posterior(log_prior_u, lp)

        # Posterior aggregation:
        #   - `conditional_stack`: Conditional Predictive Stacking (Rung 16 Gate C)
        #   - `bma`: Single-turn action-evidence BMA + optional static defensive_eps
        #   - `nml2`: 0-new-param Shtarkov NML over {leave-space HG, BMA(prior_u)} (floor >= -1.000b)
        #   - `nml3`: 0-new-param Shtarkov NML over {leave-space HG, BMA(rack-feasible HG), BMA(lag)}
        #             (floor >= -1.585b; auto-collapses to `nml2` with nml_k=2 when no lagged prior is active)
        nml_z: float | None = None
        nml_k: int | None = None
        agg_mode = self.aggregation_mode
        if agg_mode == "conditional_stack":
            w_bag = self._stack_weights_for_bag(int(public_move.bag_before))
            eps = float(w_bag[0])
            w_m = w_bag[1:]
            weights = eps * w_unif_l + (w_m[:, None] * w_tiers).sum(axis=0)
            w_tot = float(weights.sum())
            weights = (weights / w_tot) if (w_tot > 0.0 and np.isfinite(w_tot)) else w_unif_l
            tier_sum = float(w_m.sum())
            eff_beta = float(np.dot(w_m, self.beta_grid) / tier_sum) if tier_sum > 1e-12 else 0.0
        elif agg_mode == "nml2":
            w_raw = np.maximum(w_unif_l, w_bma)
            nml_z = float(w_raw.sum())
            nml_k = 2
            weights = (w_raw / nml_z) if (nml_z > 0.0 and np.isfinite(nml_z)) else w_unif_l
            eps = 0.0
            eff_beta = float(np.dot(w_m, self.beta_grid))
        elif agg_mode == "nml3":
            if has_lag:
                w_bma_hg, _, _, _ = self._compute_bma_posterior(log_prior_hg, lp)
                w_raw = np.maximum(w_unif_l, np.maximum(w_bma_hg, w_bma))
                nml_k = 3
            else:
                w_raw = np.maximum(w_unif_l, w_bma)
                nml_k = 2
            nml_z = float(w_raw.sum())
            weights = (w_raw / nml_z) if (nml_z > 0.0 and np.isfinite(nml_z)) else w_unif_l
            eps = 0.0
            eff_beta = float(np.dot(w_m, self.beta_grid))
        else:
            eps = self.defensive_eps
            weights = (1.0 - eps) * w_bma + eps * w_unif_l
            weights /= float(weights.sum())
            eff_beta = float(np.dot(w_m, self.beta_grid))

        ess = float(1.0 / np.sum(weights * weights))

        if out_diagnostics is not None:
            out_diagnostics.clear()
            out_diagnostics.update(
                {
                    "exact_enum": used_exact_enum,
                    "n_unique_leaves": U,
                    "unmatched_count": unmatched_count,
                    "ess": ess,
                    "utility_mode": self.utility_mode,
                    "utility_unit": "spread_pts" if self.utility_mode == "spread" else "logit_wp",
                    "aggregation_mode": agg_mode,
                    "defensive_eps": eps,
                    "has_lag": has_lag,
                    "nml_k": nml_k,
                    "nml_z": nml_z,
                    "min_ratio_floor": (1.0 / nml_z) if (nml_z is not None and nml_z > 0.0) else eps,
                    "beta_grid": self.beta_grid.tolist(),
                    "tier_weights": w_m.tolist(),
                    "effective_beta": eff_beta,
                }
            )

        return RackPosterior(
            opp_leaves=opp_leaves,
            opp_exchanged=opp_exch,
            weights=weights,
            prior_weights=w_prior,
            regrets=regrets,
            ess=ess,
            unmatched_count=unmatched_count,
        )


def _parse_optional_bool(val: Any, name: str) -> bool | None:
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
    raise ValueError(f"{name} must be a bool or 'true'/'false', got {val!r}")


def build_bma_inferrer_from_cfg(
    ctx: GameContext,
    q_policy: NeuralQPolicy,
    cfg: dict[str, Any],
    *,
    default_particles: int = 128,
    num_threads: int = 2,
) -> ZeroPriorLogitBMAInferrer:
    """Construct `ZeroPriorLogitBMAInferrer` from a manifest/spec/CLI config dict.

    Backward-compatible with v1.3 configs (defaulting to `utility_mode='logit_wp'` +
    static `defensive_eps`), and supports Gate C spread conditional stacking via
    `belief_bma_utility='spread'` (plus optional `belief_stack_w0`, `belief_stack_w1`,
    `belief_bma_beta_grid`).
    """
    bma_max_bag = cfg.get("belief_bma_max_bag")
    if bma_max_bag is None:
        bma_max_bag = cfg.get("belief_max_bag", 86)
    utility_mode = str(cfg.get("belief_bma_utility", "logit_wp")).lower()
    agg_mode = str(cfg.get("belief_bma_agg_mode", "auto")).lower()
    raw_betas = cfg.get("belief_bma_beta_grid")
    beta_grid = tuple(float(x) for x in raw_betas) if raw_betas is not None else None
    raw_w0 = cfg.get("belief_stack_w0")
    raw_w1 = cfg.get("belief_stack_w1")
    stack_w0 = tuple(float(x) for x in raw_w0) if raw_w0 is not None else None
    stack_w1 = tuple(float(x) for x in raw_w1) if raw_w1 is not None else None
    use_stack = _parse_optional_bool(cfg.get("belief_bma_use_stack"), "belief_bma_use_stack")
    raw_eps = cfg.get("belief_bma_eps")
    if agg_mode in ("nml2", "nml3"):
        # Shtarkov NML has zero defensive_eps parameter; ignore inherited manifest belief_bma_eps.
        defensive_eps: float | None = 0.0
        # Also ignore inherited stack weights unless explicitly requested via use_stack=True (which raises)
        if use_stack is not True:
            stack_w0 = None
            stack_w1 = None
    else:
        defensive_eps = DEFAULT_LOGIT_Q_DEFENSIVE_EPS if raw_eps is None else float(raw_eps)
    return ZeroPriorLogitBMAInferrer(
        ctx=ctx,
        q_policy=q_policy,
        num_particles=int(cfg.get("belief_bma_particles", default_particles)),
        beta_grid=beta_grid,
        defensive_eps=defensive_eps,
        utility_mode=utility_mode,
        aggregation_mode=agg_mode,
        use_stack=use_stack,
        stack_w0=stack_w0,
        stack_w1=stack_w1,
        max_bag=int(bma_max_bag),
        min_bag=int(cfg.get("belief_min_bag", 1)),
        num_threads=int(num_threads),
    )


def compute_lagged_neural_log_prior_ratios(
    prev_state: dict | None,
    u_before_t: np.ndarray,
    racks_t: np.ndarray,
    log_comb_cpu: torch.Tensor,
) -> np.ndarray:
    """Exact closed-form `log [P_lagged(R_t | H_{t-1}, D_us) / P_0(R_t | U_before_t)]` via DP.

    Uses the exact factorial cancellation identity:
      sum_{|L|=k, L<=R} prod_c C(R[c], L[c]) exp(f_m(L)) = Z_m(R, k)
    with exact Bayes update of `defensive_eps` on our own draw `D_us = u_prev - u_before_t`.
    """
    from zeroberry.models.belief import MAX_RACK_K, dp_multiset_prefix_tables
    import torch.nn.functional as F

    n_r = int(racks_t.shape[0])
    zeros = np.zeros((n_r,), dtype=np.float64)
    if prev_state is None or n_r == 0:
        return zeros
    k_prev = int(prev_state["k_keep"])
    u_prev = np.asarray(prev_state["u_after"], dtype=np.int64).reshape(ALPHABET_SIZE)
    u_bef = np.asarray(u_before_t, dtype=np.int64).reshape(ALPHABET_SIZE)
    r_tot = int(racks_t[0].sum())
    if k_prev <= 0 or k_prev > r_tot or int(u_bef.sum()) < r_tot or np.any(u_bef > u_prev):
        return zeros
    eps = float(np.clip(prev_state.get("eps", 0.0), 0.0, 1.0))
    if eps >= 1.0 - 1e-12:
        return zeros

    pi_logits = prev_state["pi_logits"]  # [1, M] float32 CPU
    f_logits = prev_state["f_logits"]    # [1, M, 27, 8] float32 CPU
    M = int(f_logits.shape[1])

    all_avail = np.concatenate([u_prev[None, :], u_bef[None, :], racks_t.astype(np.int64)], axis=0)
    B = int(all_avail.shape[0])
    f_rep = f_logits.expand(B, M, ALPHABET_SIZE, MAX_RACK_K + 1).contiguous()
    dp_t, _ = dp_multiset_prefix_tables(f_rep, torch.from_numpy(all_avail), log_comb_cpu)
    log_z = dp_t[:, :, ALPHABET_SIZE, k_prev].double().numpy()  # [B, M]

    log_pi = F.log_softmax(pi_logits[0].double(), dim=-1).numpy()  # [M]
    log_z_uprev = log_z[0]
    log_z_ubef = log_z[1]
    log_z_r = log_z[2:]

    u_prev_tot = int(u_prev.sum())
    u_bef_tot = int(u_bef.sum())
    lc_uprev = _log_comb(u_prev_tot, k_prev)
    lc_ubef = _log_comb(u_bef_tot, k_prev)
    lc_r = _log_comb(r_tot, k_prev)

    # Numerator / denominator logsumexp over mixture components M
    num_in = log_pi[None, :] + (log_z_r - log_z_uprev[None, :])
    m_num = np.max(num_in, axis=-1, keepdims=True)
    log_num_pure = np.squeeze(
        m_num + np.log(np.sum(np.exp(np.clip(num_in - m_num, -700.0, 0.0)), axis=-1, keepdims=True)),
        axis=-1,
    )
    den_in = log_pi + (log_z_ubef - log_z_uprev)
    log_den_pure = _lse_1d(den_in)
    log_ratio_pure = (log_num_pure - log_den_pure) + (lc_ubef - lc_r)

    if eps <= 1e-12:
        return log_ratio_pure

    log_p_dus_unif = lc_ubef - lc_uprev
    lw_pure = math.log(1.0 - eps) + log_den_pure
    lw_unif = math.log(eps) + log_p_dus_unif
    lw_tot = float(np.logaddexp(lw_pure, lw_unif))
    return np.logaddexp((lw_pure - lw_tot) + log_ratio_pure, (lw_unif - lw_tot))


class ZeroPriorLaggedBMAPolicy:
    """Combined multi-turn `lagged_v5_x_qfull` rack belief (`Belief v5` DP lagged prior × `ZeroPriorLogitBMAInferrer`).

    Sealed-test winner (`runs/r14-belief-final-sealed-test/report.json`):
      - Macondo fresh 256g: `+1.212` bits (`+0.490` over `v2_prod`, `CVaR5 = -1.26`)
      - Sealed Human 49g:   `+0.844` bits (`+0.537` over `v2_prod`, `2.75x`, `CVaR5 = -1.44`)

    Exposes the same `infer(...)` signature as `NeuralRackBeliefPolicy` plus `reset()` at game start.
    """

    def __init__(
        self,
        belief_pol: Any,
        bma_inferrer: ZeroPriorLogitBMAInferrer,
    ) -> None:
        self.belief_pol = belief_pol
        self.bma_inferrer = bma_inferrer
        self.model = belief_pol.model
        self.min_bag = int(belief_pol.min_bag)
        self.max_bag = int(belief_pol.max_bag)
        self.defensive_eps = float(bma_inferrer.defensive_eps)
        self.logit_scale = float(belief_pol.logit_scale)
        self._log_comb_cpu = belief_pol.model.log_comb_table.detach().cpu().float()
        self._prev_state: dict | None = None

    def reset(self) -> None:
        """Clear lagged opponent belief state at the start of a new game."""
        self._prev_state = None

    def close(self) -> None:
        if getattr(self, "bma_inferrer", None) is not None:
            self.bma_inferrer.close()
        if getattr(self, "belief_pol", None) is not None:
            self.belief_pol.close()

    def infer(
        self,
        obs_after: Any,
        prev_vec: VecGameEnv,
        prev_board_tiles: np.ndarray,
        public_move: PublicOppMove,
        last_opp_score: int,
        hist_array: np.ndarray,
        rng: np.random.Generator,
        *,
        src_slot: int = 0,
        out_params: dict | None = None,
        out_diagnostics: dict | None = None,
    ) -> RackPosterior | None:
        bag_after = int(obs_after.bag_size[0])
        if bag_after < self.min_bag or bag_after > self.max_bag or public_move.bag_before <= 0:
            self._prev_state = None
            return None

        # 1. Run amortized Belief v5 (~3.5 ms) for turn-t DP parameters (for turn t+1 lag),
        # skipping the expensive ~190 ms 1024-sample DP draw unless BMA falls back to None.
        v5_params: dict = {}
        self.belief_pol.infer(
            obs_after,
            prev_vec,
            prev_board_tiles,
            public_move,
            last_opp_score,
            hist_array,
            rng,
            out_params=v5_params,
            skip_sampling=True,
        )
        if out_params is not None:
            out_params.update(v5_params)

        prev_st = self._prev_state
        # Prepare next lagged state (only propagate across tile placements with kept tiles > 0)
        if (
            int(public_move.move_type) == 0
            and v5_params
            and "pi_logits" in v5_params
            and int(v5_params.get("k_keep", 0)) > 0
        ):
            eff_sc = float(v5_params.get("eff_scale", 1.0))
            self._prev_state = {
                "pi_logits": v5_params["pi_logits"].detach().cpu().float().unsqueeze(0),
                "f_logits": (v5_params["f_keep"].detach().cpu().float() * eff_sc).unsqueeze(0),
                "k_keep": int(v5_params["k_keep"]),
                "eps": float(v5_params.get("eps", self.belief_pol.defensive_eps)),
                "u_after": obs_after.unseen_counts[0].copy(),
            }
        else:
            self._prev_state = None

        # 2. Run zero-truncation BMA over ALL legal moves with exact closed-form DP lagged prior
        unseen_after = obs_after.unseen_counts[0]
        if prev_st is not None and int(public_move.move_type) == 0 and public_move.placed_counts is not None:
            u_bef = unseen_after.astype(np.int64) + public_move.placed_counts.astype(np.int64)
            extra_fn = lambda racks: compute_lagged_neural_log_prior_ratios(
                prev_st, u_bef, racks, self._log_comb_cpu
            )
        else:
            extra_fn = None

        post_bma = self.bma_inferrer.infer(
            prev_vec,
            public_move,
            unseen_after,
            bag_after,
            rng,
            src_slot=src_slot,
            extra_log_prior_fn=extra_fn,
            out_diagnostics=out_diagnostics,
        )
        if out_diagnostics is not None:
            out_diagnostics["used_lagged_prior"] = bool(extra_fn is not None)
        if post_bma is not None:
            return post_bma
        # Rare fallback: materialize v5 posterior only when BMA returns None
        return self.belief_pol.infer(
            obs_after,
            prev_vec,
            prev_board_tiles,
            public_move,
            last_opp_score,
            hist_array,
            rng,
            out_params=None,
            skip_sampling=False,
        )


def expected_opp_rack_delta(
    opp_posterior: RackPosterior | None,
    unseen_counts: np.ndarray,
    opp_rack_size: int,
) -> np.ndarray:
    """Compute strictly zero-prior expected opponent-rack count deviation `Delta[27]` float32:
      Delta[t] = E[R_opp[t] | H] - (|R_opp| / |U|) * U[t]

    Properties (Astra 6.3 + Fable R15):
      - Exact uniform neutrality: `Delta == 0` when `opp_posterior is None`, `u_tot <= 0`, or uniform weights.
      - Exact conservation: `sum_t Delta[t] == 0.0`.
      - Exact handling of both placements (`opp_exchanged is None`) and exchanges (`opp_exchanged` excluded from draw).
    """
    out = np.zeros((ALPHABET_SIZE,), dtype=np.float32)
    if (
        opp_posterior is None
        or opp_rack_size <= 0
        or opp_posterior.weights.size == 0
        or not np.all(np.isfinite(opp_posterior.weights))
    ):
        return out
    u = np.asarray(unseen_counts, dtype=np.float64).reshape(ALPHABET_SIZE)
    u_tot = float(u.sum())
    if u_tot <= float(opp_rack_size):
        # bag == 0 -> opponent rack is deterministic == unseen -> zero deviation from uniform!
        return out

    w = opp_posterior.weights.astype(np.float64)
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        return out
    w = w / w_sum

    lvs = opp_posterior.opp_leaves.astype(np.float64)  # [N, 27]
    k_keep = lvs.sum(axis=1, keepdims=True)            # [N, 1]
    n_draw = np.maximum(0.0, float(opp_rack_size) - k_keep)
    if opp_posterior.opp_exchanged is not None:
        rem = np.maximum(0.0, u[None, :] - lvs - opp_posterior.opp_exchanged.astype(np.float64))
    else:
        rem = np.maximum(0.0, u[None, :] - lvs)
    rem_tot = rem.sum(axis=1, keepdims=True)
    # Expected opponent rack per particle: L_i + n_draw * (rem_i / rem_tot)
    exp_per_p = lvs + np.where(rem_tot > 0.0, n_draw * (rem / np.maximum(rem_tot, 1.0)), 0.0)
    exp_r = (w[:, None] * exp_per_p).sum(axis=0)
    unif_r = (float(opp_rack_size) / u_tot) * u
    delta = exp_r - unif_r
    return delta.astype(np.float32)
