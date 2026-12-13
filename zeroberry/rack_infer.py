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
from zeroberry.models.policy import NeuralQPolicy

# Precomputed log C(n, k) table for n, k in 0..7 (exact hypergeometric prior correction!)
_LOG_COMB = np.zeros((8, 8), dtype=np.float64)
for _n in range(8):
    for _k in range(_n + 1):
        _LOG_COMB[_n, _k] = math.lgamma(_n + 1) - math.lgamma(_k + 1) - math.lgamma(_n - _k + 1)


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
    """Strictly zero-prior Bayesian rack inferrer backed by a single batched `ZeroBerry-Q` call."""

    def __init__(
        self,
        ctx: GameContext,
        q_policy: NeuralQPolicy,
        *,
        num_particles: int = 64,
        beta: float = 25.0,
        uniform_mix: float = 0.15,
        use_logsumexp: bool = True,
        num_threads: int = 2,
    ) -> None:
        self.ctx = ctx
        self.q_policy = q_policy
        self.num_particles = int(num_particles)
        self.beta = float(beta)
        self.uniform_mix = float(uniform_mix)
        self.use_logsumexp = bool(use_logsumexp)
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

        # Exact hypergeometric importance correction: P_true(R = L + P) / q(L) ~ prod_i 1 / C(l_i + p_i, p_i)
        log_prior_corr = np.zeros((N,), dtype=np.float64)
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

        for i in range(N):
            lo, hi = int(offsets[i]), int(offsets[i + 1])
            if hi <= lo:
                unmatched_count += 1
                continue
            seg_wp = q_wp[lo:hi].astype(np.float64)
            best_wp = float(np.max(seg_wp))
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

            act_wp = float(seg_wp[matched])
            regrets[i] = min(0.0, act_wp - best_wp)
            if self.beta == 0.0:
                log_lik[i] = 0.0
            elif self.use_logsumexp:
                scaled = self.beta * (seg_wp - best_wp)
                lse = float(np.log(np.sum(np.exp(scaled))))
                log_lik[i] = self.beta * (act_wp - best_wp) - lse
            else:
                log_lik[i] = self.beta * regrets[i]

        # Exact corrected hypergeometric prior weights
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
