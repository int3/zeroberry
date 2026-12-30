"""Strictly zero-prior history-conditioned opponent-rack belief network (`Zeroberry-Belief`).

Predicts an exact, exchangeable, combinatorially constrained multiset posterior over the
opponent's kept leave `L` (and exchanged tiles `E` when the opponent exchanges) using
ONLY strictly public game information:
  - Current public board (`board_tiles`, `board_is_blank`, bonus multipliers, newly placed mask)
  - Public unseen tile counts `U[27]` and our own rack `my_rack[27]`
  - Public scalar game state (`bag_size`, `opp_rack_size`, `k_keep`, `k_exch`, scores, turn, scoreless)
  - Last `H = 6` public opponent moves (move type, tiles played, score, bag/spread, placed counts)
  - Optional 27-tile public counterfactual movegen features on the pre-move board (`placed + e_c`)

Decoder: Mixture of `M` exact DP-normalized constrained count models (Astra 6.3 + Fable design):
    P_theta(L | H, U, k) = sum_{m=1..M} pi_m(H) * (1 / Z_m(k)) * prod_{t=0..26} C(U_t, L_t) * exp(f_{m,t}(L_t, H))
    subject to sum_t L_t = k, 0 <= L_t <= U_t.

Properties:
  - 100% exchangeable multiset distribution by construction (no tile ordering ambiguity)
  - Exact partition function Z_m(k) via a 27-step log-space DP over j = 0..7 (<0.2 ms)
  - Exact uniform hypergeometric prior when final layer f == 0
  - Exact i.i.d. backward-DP sampling with world-level defensive uniform mixture (epsilon)
  - Zero hidden-rack leakage, zero KLV2, zero Macondo supervision.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES
from zeroberry.env import CSRMovesView, GameContext, ObsView, VecGameEnv
from zeroberry.models.policy import NeuralQPolicy, encode_bonus_types
from zeroberry.models.qnet import resolve_amp_dtype
from zeroberry.rack_infer import PublicOppMove, RackPosterior

MAX_RACK_K = 7
MAX_TILE_MULT = 12  # English Scrabble max multiplicity is 12 ('E')
HIST_LEN = 6
HIST_FEAT_DIM = 36  # 3 mtype + 6 scalars + 27 placed_counts
CF_FEAT_DIM = 4     # max_score_delta, extra_tiles, log_higher_cnt, missed_bingo
SCALAR_DIM = 12

# Exact log C(u, c) table for u in 0..12, c in 0..7 (-inf when c > u)
_LOG_COMB_NP = np.full((MAX_TILE_MULT + 1, MAX_RACK_K + 1), -1e9, dtype=np.float32)
for _u in range(MAX_TILE_MULT + 1):
    for _c in range(min(_u, MAX_RACK_K) + 1):
        _LOG_COMB_NP[_u, _c] = float(
            math.lgamma(_u + 1) - math.lgamma(_c + 1) - math.lgamma(_u - _c + 1)
        )

_LOG_FACT_NP = np.array([math.lgamma(n + 1) for n in range(128)], dtype=np.float64)


def _safe_logsumexp(x: torch.Tensor, dim: int) -> torch.Tensor:
    """NaN-safe logsumexp when entire slice may be -inf / <= -1e8."""
    mx = x.max(dim=dim, keepdim=True).values
    finite = mx > -1e8
    safe_mx = torch.where(finite, mx, torch.zeros_like(mx))
    ex = torch.where(x > -1e8, torch.exp((x - safe_mx).clamp(max=0.0)), torch.zeros_like(x))
    sm = ex.sum(dim=dim, keepdim=True)
    out = safe_mx + torch.log(sm.clamp(min=1e-30))
    return torch.where(finite & (sm > 0.0), out, torch.full_like(out, -1e9)).squeeze(dim)


def dp_multiset_prefix_tables(
    f_logits: torch.Tensor,
    unseen: torch.Tensor,
    log_comb_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 27-step log-space DP over tile types t=0..26 and total count j=0..7.

    Args:
        f_logits: `[B, M, 27, 8]` context-conditioned log-potentials `f_{m,t}(c, H)` (float32).
        unseen: `[B, 27]` integer unseen tile counts `U_t in 0..12`.
        log_comb_table: `[13, 8]` float32 precomputed `log C(u, c)` (`-1e9` if `c > u`).

    Returns:
        dp_tables: `[B, M, 28, 8]` prefix log-partition tables `dp[..., t+1, j] = log Z_{0..t}(j)`.
        w_pot: `[B, M, 27, 8]` combined potentials `log C(U_t, c) + f_{m,t}(c)` (`-1e9` if `c > U_t`).
    """
    B, M, T, K1 = f_logits.shape
    assert T == ALPHABET_SIZE and K1 == MAX_RACK_K + 1
    device = f_logits.device
    u_clamped = unseen.long().clamp(0, MAX_TILE_MULT)  # [B, 27]
    lc = log_comb_table[u_clamped]  # [B, 27, 8]
    c_grid = torch.arange(K1, device=device).view(1, 1, K1)
    valid_c = c_grid <= u_clamped.unsqueeze(-1)  # [B, 27, 8]

    w_pot = torch.where(
        valid_c.unsqueeze(1),
        lc.unsqueeze(1) + f_logits.float(),
        torch.full_like(f_logits, -1e9, dtype=torch.float32),
    )  # [B, M, 27, 8]

    # Precompute Toeplitz index: for each (j, c), prev_j = j - c (valid if c <= j)
    j_idx = torch.arange(K1, device=device).view(K1, 1)
    c_idx = torch.arange(K1, device=device).view(1, K1)
    prev_idx = (j_idx - c_idx).clamp(min=0)  # [8, 8]
    tri_valid = c_idx <= j_idx  # [8, 8]

    dp_list: list[torch.Tensor] = []
    dp = torch.full((B, M, K1), -1e9, dtype=torch.float32, device=device)
    dp[:, :, 0] = 0.0
    dp_list.append(dp)

    for t in range(T):
        # prev_vals: [B, M, 8, 8] where [..., j, c] = dp[..., j - c]
        prev_vals = dp[:, :, prev_idx]
        # cur_w: [B, M, 1, 8] where [..., 0, c] = w_pot[:, :, t, c]
        cur_w = w_pot[:, :, t, :].unsqueeze(2)
        terms = torch.where(
            tri_valid.view(1, 1, K1, K1),
            prev_vals + cur_w,
            torch.full_like(prev_vals, -1e9),
        )
        dp = _safe_logsumexp(terms, dim=-1)  # [B, M, 8]
        dp_list.append(dp)

    dp_tables = torch.stack(dp_list, dim=2)  # [B, M, 28, 8]
    return dp_tables, w_pot


def dp_multiset_log_prob(
    pi_logits: torch.Tensor,
    f_logits: torch.Tensor,
    unseen: torch.Tensor,
    target_counts: torch.Tensor,
    k_target: torch.Tensor,
    log_comb_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact mixture log P_theta(L | H, U, k) and exact uniform log P_0(L | U, k).

    Returns:
        log_p_model: `[B]` float32
        log_p_unif: `[B]` float32
    """
    B, M, _, _ = f_logits.shape
    device = f_logits.device
    dp_tables, w_pot = dp_multiset_prefix_tables(f_logits, unseen, log_comb_table)

    k_idx = k_target.long().clamp(0, MAX_RACK_K)  # [B]
    b_idx = torch.arange(B, device=device)
    # log Z_m(k_b): [B, M]
    log_z = dp_tables[b_idx, :, ALPHABET_SIZE, k_idx]

    # Sum_t w_pot[b, m, t, target_counts[b, t]]: [B, M]
    tgt_idx = target_counts.long().clamp(0, MAX_RACK_K)  # [B, 27]
    tgt_exp = tgt_idx.unsqueeze(1).unsqueeze(-1).expand(B, M, ALPHABET_SIZE, 1)
    score_m = torch.gather(w_pot, dim=-1, index=tgt_exp).squeeze(-1).sum(dim=-1)  # [B, M]

    log_pi = F.log_softmax(pi_logits.float(), dim=-1)  # [B, M]
    log_p_m = log_pi + (score_m - log_z)  # [B, M]
    log_p_model = _safe_logsumexp(log_p_m, dim=-1)  # [B]

    # Exact uniform log P_0(L | U, k) = sum_t log C(U_t, L_t) - log C(sum U, k)
    u_clamped = unseen.long().clamp(0, MAX_TILE_MULT)
    lc_tgt = log_comb_table[u_clamped, tgt_idx].sum(dim=-1)  # [B]
    u_tot = unseen.long().sum(dim=-1).clamp(min=0)
    k_f = k_idx.float()
    u_f = u_tot.float()
    log_denom = torch.lgamma(u_f + 1.0) - torch.lgamma(k_f + 1.0) - torch.lgamma((u_f - k_f).clamp(min=0.0) + 1.0)
    log_p_unif = lc_tgt - log_denom
    return log_p_model, log_p_unif


def sample_multiset_dp_numpy(
    pi_probs: np.ndarray,      # [M] float64
    f_logits: np.ndarray,      # [M, 27, 8] float64
    unseen: np.ndarray,        # [27] int/uint8
    k_target: int,
    n_samples: int,
    defensive_eps: float,
    rng: np.random.Generator,
    logit_scale: float = 1.0,
    shuffle: bool = True,
) -> np.ndarray:
    """Draw `n_samples` exact multisets `[n_samples, 27]` uint8 via backward DP.

    Uses a stratified world-level defensive uniform mixture:
      `n_unif = round(defensive_eps * n_samples)` worlds drawn from exact uniform hypergeometric;
      `n_samples - n_unif` worlds drawn from exact `M`-component DP mixture.
    """
    out = np.zeros((n_samples, ALPHABET_SIZE), dtype=np.uint8)
    if k_target <= 0 or n_samples <= 0:
        return out
    u = np.asarray(unseen, dtype=np.int64).reshape(ALPHABET_SIZE)
    u_tot = int(u.sum())
    if k_target > u_tot:
        return out

    eps = float(np.clip(defensive_eps, 0.0, 1.0))
    n_unif = int(round(eps * n_samples))
    n_model = n_samples - n_unif

    # 1. Stratified exact uniform hypergeometric worlds
    if n_unif > 0:
        pool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), u)
        for i in range(n_unif):
            idx = rng.choice(u_tot, size=k_target, replace=False)
            np.add.at(out[i], pool[idx], 1)

    # 2. Exact backward-DP model worlds
    if n_model > 0:
        M = int(f_logits.shape[0])
        u_cl = np.clip(u, 0, MAX_TILE_MULT)
        # w_pot: [M, 27, k_target+1]
        K1 = k_target + 1
        lc = _LOG_COMB_NP[u_cl, :K1].astype(np.float64)  # [27, K1]
        w_pot = lc[None, :, :] + float(logit_scale) * f_logits[:, :, :K1]
        c_grid = np.arange(K1)[None, :]
        valid_c = c_grid <= u_cl[:, None]
        w_pot = np.where(valid_c[None, :, :], w_pot, -1e18)

        # Forward DP tables: [M, 28, K1]
        dp = np.full((M, ALPHABET_SIZE + 1, K1), -1e18, dtype=np.float64)
        dp[:, 0, 0] = 0.0
        for t in range(ALPHABET_SIZE):
            for j in range(K1):
                # terms[m, c] = dp[m, t, j - c] + w_pot[m, t, c] for c = 0..j
                c_end = min(j, int(u_cl[t])) + 1
                if c_end <= 0:
                    continue
                terms = dp[:, t, j : j - c_end : -1] if j >= c_end else dp[:, t, j::-1]
                terms = terms + w_pot[:, t, :c_end]
                mx = np.max(terms, axis=1)
                valid_m = mx > -1e15
                s = np.where(valid_m, mx + np.log(np.maximum(np.sum(np.exp(terms - mx[:, None]), axis=1), 1e-300)), -1e18)
                dp[:, t + 1, j] = s

        pi = np.asarray(pi_probs, dtype=np.float64)
        pi = np.maximum(pi, 0.0)
        pi_s = float(pi.sum())
        pi = (pi / pi_s) if pi_s > 0.0 else (np.ones(M, dtype=np.float64) / M)
        comp_ids = rng.choice(M, size=n_model, replace=True, p=pi)

        for i_m in range(n_model):
            m = int(comp_ids[i_m])
            rem = k_target
            row = out[n_unif + i_m]
            for t in range(ALPHABET_SIZE - 1, -1, -1):
                if rem == 0:
                    break
                c_max = min(rem, int(u_cl[t]))
                if c_max == 0:
                    continue
                # log P(L_t = c | rem) propto dp[m, t, rem - c] + w_pot[m, t, c]
                cs = np.arange(c_max + 1)
                lp = dp[m, t, rem - cs] + w_pot[m, t, cs]
                mx = float(np.max(lp))
                if mx <= -1e15:
                    # Fallback safety (should never happen for valid unseen >= k_target)
                    c_pick = min(rem, int(u_cl[t]))
                else:
                    probs = np.exp(lp - mx)
                    ps = float(probs.sum())
                    probs = probs / ps
                    u_r = float(rng.random())
                    c_pick = int(np.searchsorted(np.cumsum(probs), u_r))
                    c_pick = min(c_pick, c_max)
                if c_pick > 0:
                    row[t] = c_pick
                    rem -= c_pick

    if shuffle and n_unif > 0 and n_model > 0:
        rng.shuffle(out, axis=0)
    return out


def _match_placement_in_csr(
    csr: CSRMovesView,
    lo: int,
    hi: int,
    public_move: PublicOppMove,
) -> int:
    """Return local move index matching `public_move` in `csr[lo:hi]` (or -1 if absent)."""
    if public_move.move_type != 0 or public_move.tiles is None or public_move.tile_is_blank is None:
        return -1
    tlen = int(public_move.tiles_length)
    cand = np.flatnonzero(
        (csr.move_type[lo:hi] == 0)
        & (csr.row[lo:hi] == public_move.row)
        & (csr.col[lo:hi] == public_move.col)
        & (csr.dir[lo:hi] == public_move.direction)
        & (csr.tiles_length[lo:hi] == tlen)
    )
    for loc in cand:
        g = lo + int(loc)
        if (
            np.array_equal(csr.tiles[g, :tlen], public_move.tiles[:tlen])
            and np.array_equal(csr.tile_is_blank[g, :tlen], public_move.tile_is_blank[:tlen])
        ):
            return int(loc)
    return -1


def compute_counterfactual_27(
    cf_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    public_move: PublicOppMove,
    actual_score: int,
    unseen_after: np.ndarray,
    *,
    q_policy: NeuralQPolicy | None = None,
    cf_dim: int = CF_FEAT_DIM,
) -> np.ndarray:
    """Strictly public 27-tile counterfactual movegen features on pre-move board (`[27, cf_dim]` float32).

    For each tile type `c` with `unseen_after[c] > 0` when opponent made a 1..6 tile placement,
    runs exact C movegen on hypothetical rack `placed_counts + e_c` (after erasing real hidden
    opponent rack via `fork_set_mover_rack_csr`) and records:
      0: `max_score_delta` = clip((max_score(placed + c) - actual_score) / 50.0, -1.0, 3.0)
      1: `extra_tiles`     = clip((max_tiles_played(placed + c) - p) / 7.0, 0.0, 1.0)
      2: `log_higher_cnt`  = log1p(count(score > actual_score)) / 5.0
      3: `missed_bingo`    = 1.0 if (p == 6 and max_tiles_played(placed + c) == 7) else 0.0
    When `cf_dim >= 6` and `q_policy` is provided, also runs ONE batched zero-prior Q pass:
      4: `q_wp_regret`     = clip(max_a Q_wp(placed+c, a) - Q_wp(placed+c, actual), 0.0, 1.0)
      5: `q_sp_regret`     = clip((max_a Q_sp(placed+c, a) - Q_sp(placed+c, actual)) / 50.0, 0.0, 3.0)

    100% strictly zero-prior & public (never touches hidden opponent rack).
    """
    feats = np.zeros((ALPHABET_SIZE, int(cf_dim)), dtype=np.float32)
    if (
        public_move.move_type != 0
        or public_move.placed_counts is None
        or public_move.tiles_played <= 0
        or public_move.tiles_played >= 7
    ):
        return feats

    p = int(public_move.tiles_played)
    placed = public_move.placed_counts.astype(np.uint8)
    unseen = np.asarray(unseen_after, dtype=np.uint8).reshape(ALPHABET_SIZE)
    active_c = np.flatnonzero(unseen > 0)
    if active_c.size == 0:
        return feats

    n_slots = cf_vec.batch_size
    assert n_slots >= ALPHABET_SIZE, f"cf_vec.batch_size ({n_slots}) must be >= {ALPHABET_SIZE}"
    src_idx = np.full((n_slots,), -1, dtype=np.int32)
    racks = np.zeros((n_slots, ALPHABET_SIZE), dtype=np.uint8)
    for c in active_c:
        ci = int(c)
        src_idx[ci] = 0
        racks[ci] = placed
        racks[ci, ci] += 1

    obs_cf, csr_cf = cf_vec.fork_set_mover_rack_csr(
        prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False
    )
    offsets = csr_cf.move_offsets
    scores = csr_cf.score
    tplays = csr_cf.tiles_played
    mtypes = csr_cf.move_type

    for c in active_c:
        ci = int(c)
        lo = int(offsets[ci])
        hi = int(offsets[ci + 1])
        if hi <= lo:
            continue
        pm = mtypes[lo:hi] == 0
        if not np.any(pm):
            continue
        sc = scores[lo:hi][pm]
        tp = tplays[lo:hi][pm]
        max_sc = int(sc.max())
        max_tp = int(tp.max())
        n_higher = int(np.sum(sc > actual_score))
        feats[ci, 0] = float(np.clip((max_sc - actual_score) / 50.0, -1.0, 3.0))
        feats[ci, 1] = float(np.clip((max_tp - p) / 7.0, 0.0, 1.0))
        feats[ci, 2] = float(math.log1p(n_higher) / 5.0)
        feats[ci, 3] = 1.0 if (p == 6 and max_tp == 7) else 0.0

    if int(cf_dim) >= 6 and q_policy is not None:
        # Score fixed full batch on CUDA so unused slots avoid cuDNN shape autotune penalties;
        # on MPS/CPU, score only active_c boards to skip wasted Transformer encoding.
        if q_policy.device.type == "cuda":
            live_envs = np.arange(int(obs_cf.board_tiles.shape[0]), dtype=np.int32)
        else:
            live_envs = active_c.astype(np.int32)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, valid_mask = q_policy._score_csr_tensors_with_probs(
                obs_cf, csr_cf, live_envs
            )
        if valid_mask is None:
            q_wp = q_wp_t.cpu().numpy()
            q_sp = q_sp_t.cpu().numpy()
            for c in active_c:
                ci = int(c)
                lo = int(offsets[ci])
                hi = int(offsets[ci + 1])
                if hi <= lo:
                    continue
                m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
                if m_loc < 0:
                    continue
                seg_wp = q_wp[lo:hi]
                seg_sp = q_sp[lo:hi]
                feats[ci, 4] = float(np.clip(float(seg_wp.max()) - float(seg_wp[m_loc]), 0.0, 1.0))
                feats[ci, 5] = float(np.clip((float(seg_sp.max()) - float(seg_sp[m_loc])) / 50.0, 0.0, 3.0))
    return feats


class PublicHistoryTracker:
    """Maintains a fixed-length `[hist_len, HIST_FEAT_DIM]` buffer of strictly public opp moves."""

    def __init__(self, hist_len: int = HIST_LEN) -> None:
        self.hist_len = int(hist_len)
        self.hist = np.zeros((self.hist_len, HIST_FEAT_DIM), dtype=np.float32)

    def reset(self) -> None:
        self.hist.fill(0.0)

    def push(
        self,
        public_move: PublicOppMove,
        score: int,
        opp_spread_before: int,
        k_keep: int,
    ) -> None:
        # Shift older turns down (index 0 = most recent opponent move)
        self.hist[1:] = self.hist[:-1]
        row = np.zeros((HIST_FEAT_DIM,), dtype=np.float32)
        mt = int(public_move.move_type)
        if 0 <= mt <= 2:
            row[mt] = 1.0
        row[3] = float(public_move.tiles_played) / 7.0
        row[4] = float(k_keep) / 7.0
        row[5] = float(np.clip(score / 50.0, -1.0, 4.0))
        row[6] = float(public_move.bag_before) / 86.0
        row[7] = float(np.clip(opp_spread_before / 100.0, -3.0, 3.0))
        row[8] = 1.0  # valid entry flag
        if mt == 0 and public_move.placed_counts is not None:
            row[9:] = public_move.placed_counts.astype(np.float32) / 7.0
        self.hist[0] = row

    def copy_array(self) -> np.ndarray:
        return self.hist.copy()


def build_belief_scalars(
    bag_size: int,
    opp_rack_size: int,
    k_keep: int,
    k_exch: int,
    opp_spread: int,
    turn_number: int,
    scoreless_turns: int,
    last_mtype: int,
    last_score: int,
) -> np.ndarray:
    s = np.zeros((SCALAR_DIM,), dtype=np.float32)
    s[0] = float(bag_size) / 86.0
    s[1] = float(opp_rack_size) / 7.0
    s[2] = float(k_keep) / 7.0
    s[3] = float(k_exch) / 7.0
    s[4] = float(np.clip(opp_spread / 100.0, -3.0, 3.0))
    s[5] = float(min(turn_number, 40)) / 40.0
    s[6] = float(scoreless_turns) / 6.0
    if 0 <= last_mtype <= 2:
        s[7 + last_mtype] = 1.0
    s[10] = float(np.clip(last_score / 50.0, -1.0, 4.0))
    s[11] = 1.0 if bag_size <= 7 else (0.5 if bag_size <= 20 else 0.0)
    return s


@dataclass
class BeliefModelConfig:
    d_board: int = 128
    n_board_blocks: int = 6
    d_tile: int = 192
    n_tile_layers: int = 3
    n_tile_heads: int = 6
    n_mix: int = 4
    use_cf: bool = True
    cf_dim: int = CF_FEAT_DIM
    hist_len: int = HIST_LEN
    use_unif_component: bool = False
    dropout: float = 0.05
    head_init_std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BeliefModelConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class _BoardResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class ZeroberryBeliefNet(nn.Module):
    """Compact ~2.5M-param strictly zero-prior board + history + counterfactual multiset belief net."""

    def __init__(
        self,
        config: BeliefModelConfig,
        bonus_types: np.ndarray,
    ) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "bonus_types",
            torch.as_tensor(bonus_types, dtype=torch.long).view(BOARD_DIM, BOARD_DIM),
            persistent=True,
        )
        self.register_buffer(
            "log_comb_table",
            torch.from_numpy(_LOG_COMB_NP.copy()),
            persistent=False,
        )

        # Board stem: tile_emb(24) + bonus_emb(8) + is_blank(1) + newly_placed(1) = 34 -> d_board
        self.tile_board_emb = nn.Embedding(ALPHABET_SIZE + 1, 24)
        self.bonus_emb = nn.Embedding(5, 8)
        self.board_stem = nn.Sequential(
            nn.Conv2d(34, config.d_board, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, config.d_board),
            nn.SiLU(),
        )
        self.board_blocks = nn.ModuleList(
            [_BoardResBlock(config.d_board) for _ in range(config.n_board_blocks)]
        )

        # History encoder: [B, H, 36] -> pooled global history representation
        self.hist_proj = nn.Sequential(
            nn.Linear(HIST_FEAT_DIM, config.d_tile),
            nn.SiLU(),
            nn.Linear(config.d_tile, config.d_tile),
        )
        self.hist_pos = nn.Parameter(torch.randn(1, config.hist_len, config.d_tile) * 0.02)
        hist_layer = nn.TransformerEncoderLayer(
            d_model=config.d_tile,
            nhead=config.n_tile_heads,
            dim_feedforward=config.d_tile * 2,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hist_enc = nn.TransformerEncoder(hist_layer, num_layers=2, enable_nested_tensor=False)

        # Global context fusion: board_mean(d_board) + board_max(d_board) + hist_0(d_tile) + hist_mean(d_tile) + scalars(12)
        glob_in = 2 * config.d_board + 2 * config.d_tile + SCALAR_DIM
        self.glob_proj = nn.Sequential(
            nn.Linear(glob_in, config.d_tile),
            nn.LayerNorm(config.d_tile),
            nn.SiLU(),
            nn.Linear(config.d_tile, config.d_tile),
        )

        # 27 tile tokens: tile_id_emb(32) + unseen_cnt/frac(2) + my_rack(1) + last_placed(1) + hist_placed_sum(1) + cf(cf_dim) + glob(d_tile)
        self.tile_id_emb = nn.Embedding(ALPHABET_SIZE, 32)
        tile_in = 32 + 5 + config.cf_dim + config.d_tile
        self.tile_stem = nn.Sequential(
            nn.Linear(tile_in, config.d_tile),
            nn.LayerNorm(config.d_tile),
            nn.SiLU(),
        )
        tile_layer = nn.TransformerEncoderLayer(
            d_model=config.d_tile,
            nhead=config.n_tile_heads,
            dim_feedforward=config.d_tile * 3,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tile_enc = nn.TransformerEncoder(
            tile_layer, num_layers=config.n_tile_layers, enable_nested_tensor=False
        )
        self.tile_norm = nn.LayerNorm(config.d_tile)

        # Output heads (zero-initialized final layers -> exact uniform hypergeometric at step 0!)
        # When use_unif_component=True, component 0 is a fixed exact-uniform hypergeometric prior (f_0 == 0)
        # with a learned state-dependent gate pi_0(H) trained end-to-end purely from self-play NLL!
        M = config.n_mix
        M_pi = M + (1 if config.use_unif_component else 0)
        self.pi_head = nn.Linear(config.d_tile, M_pi)
        self.keep_head = nn.Linear(config.d_tile, M * (MAX_RACK_K + 1))
        self.exch_head = nn.Linear(config.d_tile, M * (MAX_RACK_K + 1))
        self.aux_pres_head = nn.Linear(config.d_tile, 1)  # auxiliary P(L_t >= 1)

        nn.init.zeros_(self.pi_head.weight)
        nn.init.zeros_(self.pi_head.bias)
        if config.head_init_std > 0.0:
            # Small random init breaks symmetry across M learned mixture components (Astra A01)
            nn.init.normal_(self.keep_head.weight, mean=0.0, std=float(config.head_init_std))
            nn.init.normal_(self.exch_head.weight, mean=0.0, std=float(config.head_init_std))
        else:
            nn.init.zeros_(self.keep_head.weight)
            nn.init.zeros_(self.exch_head.weight)
        nn.init.zeros_(self.keep_head.bias)
        nn.init.zeros_(self.exch_head.bias)

    def forward(
        self,
        board_tiles: torch.Tensor,    # [B, 225] uint8/long
        board_is_blank: torch.Tensor, # [B, 225] uint8/float
        last_placed_mask: torch.Tensor,  # [B, 225] uint8/float
        unseen: torch.Tensor,         # [B, 27] uint8/long
        my_rack: torch.Tensor,        # [B, 27] uint8/long
        scalars: torch.Tensor,        # [B, SCALAR_DIM] float32
        hist: torch.Tensor,           # [B, HIST_LEN, HIST_FEAT_DIM] float32
        cf_feats: torch.Tensor,       # [B, 27, CF_FEAT_DIM] float32
    ) -> dict[str, torch.Tensor]:
        B = board_tiles.shape[0]
        bt = board_tiles.long().view(B, BOARD_DIM, BOARD_DIM)
        tb_e = self.tile_board_emb(bt).permute(0, 3, 1, 2)  # [B, 24, 15, 15]
        bn_e = self.bonus_emb(self.bonus_types).permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
        blk = board_is_blank.float().view(B, 1, BOARD_DIM, BOARD_DIM)
        lpm = last_placed_mask.float().view(B, 1, BOARD_DIM, BOARD_DIM)

        x = torch.cat([tb_e, bn_e, blk, lpm], dim=1)  # [B, 34, 15, 15]
        x = self.board_stem(x)
        for block in self.board_blocks:
            x = block(x)
        b_mean = x.mean(dim=(2, 3))
        b_max = x.amax(dim=(2, 3))

        h = self.hist_proj(hist.float()) + self.hist_pos
        h = self.hist_enc(h)
        h0 = h[:, 0, :]
        h_mean = h.mean(dim=1)

        glob = self.glob_proj(torch.cat([b_mean, b_max, h0, h_mean, scalars.float()], dim=-1))  # [B, d_tile]

        u_f = unseen.float()  # [B, 27]
        u_tot = u_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        u_frac = u_f / u_tot
        mr_f = my_rack.float() / 7.0
        last_p = hist[:, 0, 9:].float()  # [B, 27]
        hist_p = hist[:, :, 9:].float().sum(dim=1).clamp(max=1.0)  # [B, 27]
        cf = cf_feats.float() if self.config.use_cf else torch.zeros_like(cf_feats, dtype=torch.float32)

        t_ids = torch.arange(ALPHABET_SIZE, device=board_tiles.device)
        t_emb = self.tile_id_emb(t_ids).unsqueeze(0).expand(B, -1, -1)  # [B, 27, 32]
        t_scalar = torch.stack([u_f / 12.0, u_frac, mr_f, last_p, hist_p], dim=-1)  # [B, 27, 5]
        glob_exp = glob.unsqueeze(1).expand(B, ALPHABET_SIZE, -1)

        tok = self.tile_stem(torch.cat([t_emb, t_scalar, cf, glob_exp], dim=-1))
        tok = self.tile_norm(self.tile_enc(tok))  # [B, 27, d_tile]

        M = self.config.n_mix
        pi_logits = self.pi_head(tok.mean(dim=1) + glob)  # [B, M or M+1]
        f_keep = self.keep_head(tok).view(B, ALPHABET_SIZE, M, MAX_RACK_K + 1).permute(0, 2, 1, 3)  # [B, M, 27, 8]
        f_exch = self.exch_head(tok).view(B, ALPHABET_SIZE, M, MAX_RACK_K + 1).permute(0, 2, 1, 3)
        # Anchor f[..., 0] == 0 so potentials are uniquely identifiable relative to count 0
        f_keep = f_keep - f_keep[..., :1]
        f_exch = f_exch - f_exch[..., :1]
        if self.config.use_unif_component:
            zeros_comp = torch.zeros(
                (B, 1, ALPHABET_SIZE, MAX_RACK_K + 1), dtype=f_keep.dtype, device=f_keep.device
            )
            f_keep = torch.cat([zeros_comp, f_keep], dim=1)
            f_exch = torch.cat([zeros_comp, f_exch], dim=1)
        aux_pres_logits = self.aux_pres_head(tok).squeeze(-1)  # [B, 27]
        return {
            "pi_logits": pi_logits,
            "f_keep": f_keep,
            "f_exch": f_exch,
            "aux_pres_logits": aux_pres_logits,
        }


class NeuralRackBeliefPolicy:
    """Fast runtime wrapper producing exact `RackPosterior` from `ZeroberryBeliefNet`."""

    def __init__(
        self,
        model: ZeroberryBeliefNet,
        ctx: GameContext,
        *,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
        amp_dtype: torch.dtype | None = None,
        num_samples: int = 256,
        defensive_eps: float = 0.25,
        logit_scale: float = 1.0,
        max_bag: int = 86,
        min_bag: int = 1,
        num_threads: int = 2,
        q_policy: NeuralQPolicy | None = None,
        rerank_model: nn.Module | None = None,
        rerank_scale: float = 1.0,
        rerank_batch_size: int = 128,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        # Belief runs batch=1; on MPS, FP32 is both faster and avoids FP16 logit drift (~7e-3 vs 7e-6).
        eff_amp = torch.float32 if (amp_dtype is None and self.device.type == "mps") else amp_dtype
        self.use_amp, self.amp_dtype = resolve_amp_dtype(self.device, use_bf16=use_bf16, amp_dtype=eff_amp)
        self.use_bf16 = self.use_amp and self.amp_dtype == torch.bfloat16
        self.num_samples = int(num_samples)
        self.defensive_eps = float(defensive_eps)
        self.logit_scale = float(logit_scale)
        self.max_bag = int(max_bag)
        self.min_bag = int(min_bag)
        self.q_policy = q_policy
        self.rerank_model = rerank_model.to(self.device).eval() if rerank_model is not None else None
        self.rerank_scale = float(rerank_scale)
        if self.rerank_model is not None and abs(self.logit_scale - 1.0) > 1e-6:
            raise ValueError(
                f"Belief v3 reranker requires belief logit_scale==1.0 (got {self.logit_scale})"
            )
        self._cf_vec: VecGameEnv | None = (
            VecGameEnv(ctx, batch_size=ALPHABET_SIZE, num_threads=max(1, int(num_threads)), include_diagnostics=False)
            if self.model.config.use_cf
            else None
        )
        self._rerank_vec: VecGameEnv | None = (
            VecGameEnv(ctx, batch_size=max(1, int(rerank_batch_size)), num_threads=max(1, int(num_threads)), include_diagnostics=False)
            if self.rerank_model is not None
            else None
        )

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        ctx: GameContext,
        *,
        device: str | torch.device = "cuda",
        rerank_ckpt: str | Path | None = None,
        observer_q_ckpt: str | Path | None = None,
        compile_observer: bool = False,
        **kwargs: Any,
    ) -> NeuralRackBeliefPolicy:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = BeliefModelConfig.from_dict(payload["model_config"])
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        model = ZeroberryBeliefNet(cfg, bonus_types=bonus_types)
        sd = payload.get("ema_state_dict") or payload["model_state_dict"]
        model.load_state_dict(sd, strict=True)
        rerank_model = None
        auto_obs_q: str | Path | None = observer_q_ckpt
        if rerank_ckpt is not None:
            from zeroberry.models.belief_rerank import load_belief_rerank_model

            rr_payload = torch.load(str(rerank_ckpt), map_location="cpu", weights_only=False)
            if auto_obs_q is None and rr_payload.get("observer_q_ckpt"):
                auto_obs_q = rr_payload["observer_q_ckpt"]
            rerank_model = load_belief_rerank_model(rerank_ckpt, device=device)
        if auto_obs_q is None and payload.get("observer_q_ckpt"):
            auto_obs_q = payload["observer_q_ckpt"]
        if auto_obs_q is not None:
            from zeroberry.models.policy import NeuralQPolicy

            obs_q_path = Path(auto_obs_q)
            if not obs_q_path.exists():
                raise FileNotFoundError(f"Belief observer_q_ckpt not found: {obs_q_path}")
            kwargs["q_policy"] = NeuralQPolicy.from_checkpoint(
                obs_q_path,
                ctx=ctx,
                device=device,
                use_bf16=bool(kwargs.get("use_bf16", str(device).startswith("cuda"))),
                amp_dtype=kwargs.get("amp_dtype", None),
                rank_mode="wp",
                compile_model=compile_observer,
            )
        return cls(model, ctx, device=device, rerank_model=rerank_model, **kwargs)

    def close(self) -> None:
        if getattr(self, "_cf_vec", None) is not None:
            self._cf_vec.close()
            self._cf_vec = None
        if getattr(self, "_rerank_vec", None) is not None:
            self._rerank_vec.close()
            self._rerank_vec = None

    def __enter__(self) -> NeuralRackBeliefPolicy:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def infer(
        self,
        obs_after: ObsView,
        prev_vec: VecGameEnv | None,
        prev_board_tiles: np.ndarray,
        public_move: PublicOppMove,
        last_score: int,
        hist_array: np.ndarray,
        rng: np.random.Generator,
        out_params: dict[str, Any] | None = None,
        skip_sampling: bool = False,
    ) -> RackPosterior | None:
        """Return exact sampled `RackPosterior` (or None if bag out of range / k_keep == 0)."""
        bag_sz = int(obs_after.bag_size[0])
        if bag_sz < self.min_bag or bag_sz > self.max_bag:
            return None
        mtype = int(public_move.move_type)
        opp_rs = int(obs_after.opp_rack_size[0])
        if mtype == 0:
            # Placement: tiles drawn = min(bag_before, tiles_played)
            drawn = min(int(public_move.bag_before), int(public_move.tiles_played))
            k_keep = max(0, opp_rs - drawn)
            k_exch = 0
        elif mtype == 1:
            k_exch = int(public_move.tiles_played)
            k_keep = max(0, 7 - k_exch)
        else:
            k_keep = opp_rs
            k_exch = 0

        if k_keep <= 0 and k_exch <= 0:
            return None
        unseen = obs_after.unseen_counts[0].astype(np.uint8)
        if int(unseen.sum()) < (k_keep + k_exch):
            return None

        bt = obs_after.board_tiles[0].reshape(-1)
        bb = obs_after.board_is_blank[0].reshape(-1)
        lpm = ((bt != 0) & (prev_board_tiles.reshape(-1) == 0)).astype(np.uint8)
        opp_sp = int(obs_after.opp_score[0]) - int(obs_after.my_score[0])
        sc = build_belief_scalars(
            bag_size=bag_sz,
            opp_rack_size=opp_rs,
            k_keep=k_keep,
            k_exch=k_exch,
            opp_spread=opp_sp,
            turn_number=int(obs_after.turn_number[0]),
            scoreless_turns=int(obs_after.consecutive_scoreless[0]),
            last_mtype=mtype,
            last_score=last_score,
        )
        cf_dim = int(self.model.config.cf_dim)
        if self._cf_vec is not None and prev_vec is not None and mtype == 0:
            cf = compute_counterfactual_27(
                self._cf_vec, prev_vec, public_move, last_score, unseen,
                q_policy=self.q_policy, cf_dim=cf_dim,
            )
        else:
            cf = np.zeros((ALPHABET_SIZE, cf_dim), dtype=np.float32)

        with torch.inference_mode():
            t_bt = torch.from_numpy(bt[None, :]).to(self.device)
            t_bb = torch.from_numpy(bb[None, :]).to(self.device)
            t_lpm = torch.from_numpy(lpm[None, :]).to(self.device)
            t_u = torch.from_numpy(unseen[None, :]).to(self.device)
            t_mr = torch.from_numpy(obs_after.my_rack[0][None, :]).to(self.device)
            t_sc = torch.from_numpy(sc[None, :]).to(self.device)
            t_h = torch.from_numpy(hist_array[None, :, :]).to(self.device)
            t_cf = torch.from_numpy(cf[None, :, :]).to(self.device)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                out = self.model(t_bt, t_bb, t_lpm, t_u, t_mr, t_sc, t_h, t_cf)
            pi_logits_t = out["pi_logits"][0].float()
            f_keep_t = out["f_keep"][0].float()
            pi_probs = F.softmax(pi_logits_t, dim=-1).cpu().numpy().astype(np.float64)
            f_keep = f_keep_t.cpu().numpy().astype(np.float64)
            f_exch = out["f_exch"][0].float().cpu().numpy().astype(np.float64) if k_exch > 0 else None

        N = self.num_samples
        # Pure uniform-across-phases policy (NO hand-tuned per-phase Macondo scalars;
        # phase-dependent hedging is learned end-to-end via component 0 when use_unif_component=True!)
        eps = float(np.clip(self.defensive_eps, 0.0, 1.0))
        eff_scale = float(self.logit_scale)
        if out_params is not None:
            out_params["pi_logits"] = pi_logits_t.detach().cpu()
            out_params["f_keep"] = f_keep_t.detach().cpu()
            out_params["k_keep"] = int(k_keep)
            out_params["k_exch"] = int(k_exch)
            out_params["eps"] = float(eps)
            out_params["eff_scale"] = float(eff_scale)
        if skip_sampling:
            return None
        n_unif = int(round(eps * N))
        ess_val = float(N)

        use_rerank = (
            self.rerank_model is not None
            and self._rerank_vec is not None
            and self.q_policy is not None
            and prev_vec is not None
            and mtype == 0
            and k_keep > 0
            and (N - n_unif) >= 2
        )

        if k_keep > 0 and use_rerank:
            from zeroberry.models.belief_rerank import (
                compute_full_rack_features,
                systematic_resample_indices,
            )

            n_prop = N - n_unif
            # Stratified uniform defensive worlds [0 .. n_unif-1]
            unif_leaves = (
                sample_multiset_dp_numpy(
                    pi_probs, f_keep, unseen, k_keep, n_unif, 1.0, rng,
                    logit_scale=eff_scale, shuffle=False,
                )
                if n_unif > 0
                else np.zeros((0, ALPHABET_SIZE), dtype=np.uint8)
            )
            # Proposal worlds from Belief v2
            prop_leaves = sample_multiset_dp_numpy(
                pi_probs, f_keep, unseen, k_keep, n_prop, 0.0, rng,
                logit_scale=eff_scale, shuffle=False,
            )
            uniq_leaves, inv_idx, counts = np.unique(prop_leaves, axis=0, return_inverse=True, return_counts=True)
            U = int(uniq_leaves.shape[0])
            if U >= 2:
                with torch.inference_mode():
                    u_rep = t_u.expand(U, ALPHABET_SIZE)
                    lk_t = torch.from_numpy(uniq_leaves).to(self.device)
                    k_t = torch.full((U,), int(k_keep), dtype=torch.long, device=self.device)
                    lp_m, lp_u = dp_multiset_log_prob(
                        pi_logits_t.unsqueeze(0).expand(U, -1),
                        (f_keep_t * eff_scale).unsqueeze(0).expand(U, -1, -1, -1),
                        u_rep, lk_t, k_t, self.model.log_comb_table,
                    )
                    q_v2_log_ratios = (lp_m - lp_u).cpu().numpy().astype(np.float32)

                rr_feats = compute_full_rack_features(
                    self._rerank_vec, prev_vec, public_move, last_score, uniq_leaves,
                    q_policy=self.q_policy, q_v2_log_ratios=q_v2_log_ratios,
                    bag_size=bag_sz, k_keep=k_keep, opp_spread=opp_sp,
                )
                with torch.inference_mode():
                    t_rr = torch.from_numpy(rr_feats[None, :, :]).to(self.device)
                    t_sw = torch.from_numpy(counts.astype(np.float32)[None, :]).to(self.device)
                    g_u = (self.rerank_model(t_rr, set_weights=t_sw)[0].float() * self.rerank_scale).cpu().numpy().astype(np.float64)
                log_w_u = np.log(counts.astype(np.float64)) + g_u
                log_w_u -= float(np.max(log_w_u))
                p_u = np.exp(log_w_u)
                p_u /= float(p_u.sum())
                # Effective sample size over the n_prop importance-weighted draws
                g_draw = g_u[inv_idx]
                g_draw -= float(np.max(g_draw))
                w_draw = np.exp(g_draw)
                w_draw /= float(w_draw.sum())
                ess_val = float(1.0 / max(float(np.sum(w_draw * w_draw)), 1e-12))
                res_idx = systematic_resample_indices(p_u, n_prop, rng)
                model_leaves = uniq_leaves[res_idx]
            else:
                model_leaves = prop_leaves

            leaves = np.concatenate([unif_leaves, model_leaves], axis=0)
            leaves = leaves[rng.permutation(N)]
        elif k_keep > 0:
            leaves = sample_multiset_dp_numpy(
                pi_probs, f_keep, unseen, k_keep, N, eps, rng,
                logit_scale=eff_scale, shuffle=(k_exch == 0),
            )
        else:
            leaves = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)

        exch: np.ndarray | None = None
        if k_exch > 0 and f_exch is not None:
            exch = np.zeros((N, ALPHABET_SIZE), dtype=np.uint8)
            u_i64 = unseen.astype(np.int64)
            # Stratified uniform worlds [0 .. n_unif-1]: exact uniform exchange draw from U - L
            for i in range(n_unif):
                rem_u = u_i64 - leaves[i].astype(np.int64)
                rem_tot = int(rem_u.sum())
                if rem_tot >= k_exch:
                    rpool = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), rem_u)
                    pick = rng.choice(rem_tot, size=k_exch, replace=False)
                    np.add.at(exch[i], rpool[pick], 1)
            # Model worlds [n_unif .. N-1]: group identical leaves so each unique U - L runs DP once
            groups: dict[bytes, list[int]] = {}
            for i in range(n_unif, N):
                key = leaves[i].tobytes()
                groups.setdefault(key, []).append(i)
            for idxs in groups.values():
                rem_u = u_i64 - leaves[idxs[0]].astype(np.int64)
                drawn = sample_multiset_dp_numpy(
                    pi_probs, f_exch, rem_u, k_exch, len(idxs), 0.0, rng,
                    logit_scale=eff_scale, shuffle=False,
                )
                for j_g, orig_i in enumerate(idxs):
                    exch[orig_i] = drawn[j_g]
            if n_unif > 0 and n_unif < N:
                perm = rng.permutation(N)
                leaves = leaves[perm]
                exch = exch[perm]

        w = np.full((N,), 1.0 / float(N), dtype=np.float64)
        return RackPosterior(
            opp_leaves=leaves,
            opp_exchanged=exch,
            weights=w,
            prior_weights=w.copy(),
            regrets=np.zeros((N,), dtype=np.float64),
            ess=ess_val,
        )

    def score_leave_exact(
        self,
        out_params: dict[str, Any],
        unseen_counts: np.ndarray,
        true_leave_counts: np.ndarray,
    ) -> dict[str, float]:
        """Pure audit-only helper: exact DP multiset log-probs of a leave under public posterior params."""
        k_keep = int(out_params["k_keep"])
        eps = float(out_params["eps"])
        eff_scale = float(out_params["eff_scale"])
        with torch.inference_mode():
            pi_t = out_params["pi_logits"].unsqueeze(0).float()
            fk_t = (out_params["f_keep"] * eff_scale).unsqueeze(0).float()
            u_t = torch.from_numpy(np.asarray(unseen_counts, dtype=np.int64)[None, :])
            lv_t = torch.from_numpy(np.asarray(true_leave_counts, dtype=np.int64)[None, :])
            k_t = torch.tensor([k_keep], dtype=torch.long)
            lct = self.model.log_comb_table.detach().cpu()
            lp_m_t, lp_u_t = dp_multiset_log_prob(pi_t, fk_t, u_t, lv_t, k_t, lct)
            lp_m = float(lp_m_t[0].item())
            lp_u = float(lp_u_t[0].item())
        if eps <= 0.0:
            lp_def = lp_m
        elif eps >= 1.0:
            lp_def = lp_u
        else:
            a = math.log(1.0 - eps) + lp_m
            b = math.log(eps) + lp_u
            m_ab = max(a, b)
            lp_def = m_ab + math.log(math.exp(a - m_ab) + math.exp(b - m_ab))
        return {
            "k_keep": k_keep,
            "k_exch": int(out_params.get("k_exch", 0)),
            "lp_model_pure": lp_m,
            "lp_model_def": lp_def,
            "lp_unif": lp_u,
            "ll_gain_pure": lp_m - lp_u,
            "ll_gain_def": lp_def - lp_u,
        }
