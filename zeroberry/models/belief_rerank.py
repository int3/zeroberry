"""ZeroBerry-Belief v3: Set-level full-rack counterfactual residual energy reranker.

Given candidate kept leaves `L_1..L_N` drawn from `ZeroBerry-Belief v2`'s exact
constrained multiset proposal `q_v2(L | s)` after an opponent placement `M`:
  1. Constructs the FULL hypothetical pre-move rack `R_j = L_j + placed(M)` for each
     unique candidate leave (erasing the real hidden rack via `fork_set_mover_rack_csr`).
  2. Runs ONE batched C movegen + ONE batched zero-prior `ZeroBerry-Q` pass per chunk
     to compute exact full-rack counterfactual features (WP/SP/score regrets, rank of `M`,
     top-2 margin, missed bingo gap, proposal log-ratio, public game scalars).
  3. Scores each candidate leave with a zero-init set-aware residual energy MLP `g_phi(L_j)`
     trained via exact conditional InfoNCE / ranking-NCE on pure self-play:
         g_phi*(L) = log(p_true(L | s) / q_v2(L | s)) + C(s)
     so `P_v3(L_i) proportional to q_v2(L_i) * exp(g_phi(L_i))` with ZERO double-counting
     of single-tile evidence already captured by `Belief v2`.

100% strictly zero-prior, bitter-lesson-pure, and invariant to the hidden opponent rack.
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

from zeroberry._lib import ALPHABET_SIZE
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.models.belief import _match_placement_in_csr
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.rack_infer import PublicOppMove

RERANK_FEAT_DIM = 19


@dataclass
class BeliefRerankConfig:
    in_dim: int = RERANK_FEAT_DIM
    d_hidden: int = 128
    n_layers: int = 3
    dropout: float = 0.05
    logit_clip: float = 12.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BeliefRerankConfig:
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


def compute_full_rack_features(
    work_vec: VecGameEnv,
    prev_vec: VecGameEnv,
    public_move: PublicOppMove,
    actual_score: int,
    unique_leaves: np.ndarray,
    *,
    q_policy: NeuralQPolicy,
    q_v2_log_ratios: np.ndarray,
    bag_size: int,
    k_keep: int,
    opp_spread: int,
) -> np.ndarray:
    """Compute exact full-rack counterfactual features `[U, 19]` float32 for `unique_leaves`.

    100% strictly public & zero-prior: overwrites `prev_vec`'s hidden mover rack via
    `fork_set_mover_rack_csr` with `placed_counts + L_j`.
    """
    U = int(unique_leaves.shape[0])
    feats = np.zeros((U, RERANK_FEAT_DIM), dtype=np.float32)
    if (
        U == 0
        or public_move.move_type != 0
        or public_move.placed_counts is None
        or public_move.tiles_played <= 0
        or public_move.tiles_played >= 7
    ):
        return feats

    placed = public_move.placed_counts.astype(np.uint8)
    m_is_bingo = 1.0 if int(public_move.tiles_played) == 7 else 0.0
    bag_norm = float(bag_size) / 86.0
    k_norm = float(k_keep) / 7.0
    sp_norm = float(np.clip(float(opp_spread) / 100.0, -2.0, 2.0))
    sc_norm = float(np.clip(float(actual_score) / 50.0, 0.0, 3.0))

    chunk = int(work_vec.batch_size)
    for start in range(0, U, chunk):
        end = min(U, start + chunk)
        m = end - start
        src_idx = np.full((chunk,), -1, dtype=np.int32)
        src_idx[:m] = 0
        racks = np.zeros((chunk, ALPHABET_SIZE), dtype=np.uint8)
        racks[:m] = placed[None, :] + unique_leaves[start:end].astype(np.uint8)

        obs_cf, csr_cf = work_vec.fork_set_mover_rack_csr(
            prev_vec, src_idx, racks, sort_by_equity=False, sort_moves=False
        )
        live_envs = np.arange(m, dtype=np.int32)
        with torch.inference_mode():
            _, q_wp_t, q_sp_t, _, _, valid_mask = q_policy._score_csr_tensors_with_probs(
                obs_cf, csr_cf, live_envs
            )
        if valid_mask is not None:
            raise RuntimeError("compute_full_rack_features: unexpected partial valid_mask from Q scorer")

        q_wp = q_wp_t.cpu().numpy()
        q_sp = q_sp_t.cpu().numpy()
        offsets = csr_cf.move_offsets
        scores = csr_cf.score
        is_bingo = csr_cf.is_bingo

        for j_loc in range(m):
            j = start + j_loc
            lo = int(offsets[j_loc])
            hi = int(offsets[j_loc + 1])
            n_mv = hi - lo
            feats[j, 13] = float(np.clip(float(q_v2_log_ratios[j]) / 5.0, -4.0, 4.0))
            feats[j, 14] = bag_norm
            feats[j, 15] = k_norm
            feats[j, 16] = sp_norm
            feats[j, 17] = sc_norm
            feats[j, 18] = m_is_bingo
            if n_mv <= 0:
                continue
            feats[j, 12] = float(math.log1p(n_mv) / 6.0)
            m_loc = _match_placement_in_csr(csr_cf, lo, hi, public_move)
            if m_loc < 0:
                continue

            feats[j, 0] = 1.0
            wps = q_wp[lo:hi]
            sps = q_sp[lo:hi]
            scs = scores[lo:hi]
            bgs = is_bingo[lo:hi]

            wp_m = float(wps[m_loc])
            sp_m = float(sps[m_loc])
            max_wp = float(wps.max())
            max_sp = float(sps.max())
            max_sc = int(scs.max())

            feats[j, 1] = float(np.clip(max_wp - wp_m, 0.0, 1.0))
            feats[j, 2] = float(np.clip((max_sp - sp_m) / 50.0, 0.0, 4.0))
            feats[j, 3] = float(np.clip((max_sc - actual_score) / 50.0, -1.0, 4.0))

            if n_mv > 1:
                # Best alternative strictly != observed move M (negative when M dominates #2!)
                alt_wp = np.delete(wps, m_loc)
                alt_sp = np.delete(sps, m_loc)
                feats[j, 4] = float(np.clip(float(alt_wp.max()) - wp_m, -1.0, 1.0))
                feats[j, 5] = float(np.clip((float(alt_sp.max()) - sp_m) / 50.0, -4.0, 4.0))
            n_better = int(np.sum(wps > wp_m + 1e-6))
            feats[j, 6] = 1.0 if n_better == 0 else 0.0
            feats[j, 7] = float(math.log1p(n_better) / 5.0)
            feats[j, 8] = float(n_better) / float(n_mv)

            if m_is_bingo < 0.5 and np.any(bgs != 0):
                b_mask = bgs != 0
                feats[j, 9] = 1.0
                feats[j, 10] = float(np.clip(float(wps[b_mask].max()) - wp_m, -1.0, 1.0))
                feats[j, 11] = float(np.clip((float(sps[b_mask].max()) - sp_m) / 50.0, -4.0, 4.0))

    return feats


class BeliefRerankNet(nn.Module):
    """Set-aware residual energy MLP predicting exact log density ratio `log(p_true / q_v2)`."""

    def __init__(self, config: BeliefRerankConfig) -> None:
        super().__init__()
        self.config = config
        d_in = int(config.in_dim)
        d_h = int(config.d_hidden)

        # Input uses [x_i, x_i - mean_set(x), std_set(x)] -> 3 * in_dim
        self.in_norm = nn.LayerNorm(d_in)
        self.stem = nn.Sequential(
            nn.Linear(3 * d_in, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
        )
        blocks: list[nn.Module] = []
        for _ in range(max(1, int(config.n_layers) - 1)):
            blocks.append(
                nn.Sequential(
                    nn.Linear(d_h, d_h),
                    nn.LayerNorm(d_h),
                    nn.SiLU(),
                    nn.Dropout(float(config.dropout)),
                    nn.Linear(d_h, d_h),
                    nn.LayerNorm(d_h),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.out_head = nn.Linear(d_h, 1)
        # Zero-init output head so step 0 == exact Belief v2 (g_phi === 0)!
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        feats: torch.Tensor,
        set_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score candidate sets `feats: [B, K, D]` -> residual energies `[B, K]`.

        `set_weights` (`[B, K]`, non-negative, optional): proposal multiplicity weights so
        set-context mean/std is invariant to deduplicating identical leaves!
        """
        x = self.in_norm(feats.float())  # [B, K, D]
        if set_weights is not None:
            w = set_weights.float().clamp(min=0.0)
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
            w3 = w.unsqueeze(-1)
            mu = (w3 * x).sum(dim=1, keepdim=True)
            var = (w3 * (x - mu).pow(2)).sum(dim=1, keepdim=True)
        else:
            mu = x.mean(dim=1, keepdim=True)
            var = x.var(dim=1, unbiased=False, keepdim=True)
        sd = (var + 1e-4).sqrt().expand_as(x)
        h = self.stem(torch.cat([x, x - mu, sd], dim=-1))
        for blk in self.blocks:
            h = F.silu(h + blk(h))
        g = self.out_head(h).squeeze(-1)
        clip_v = float(self.config.logit_clip)
        if clip_v > 0.0:
            g = clip_v * torch.tanh(g / clip_v)
        return g


def systematic_resample_indices(
    probs: np.ndarray,
    n_out: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Low-variance systematic resampling returning `n_out` indices in `0..len(probs)-1`."""
    p = np.asarray(probs, dtype=np.float64)
    p = np.maximum(p, 0.0)
    s = float(p.sum())
    if s <= 0.0 or not math.isfinite(s):
        return rng.integers(0, len(p), size=n_out, dtype=np.int64)
    p = p / s
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    u0 = float(rng.random()) / float(n_out)
    positions = u0 + np.arange(n_out, dtype=np.float64) / float(n_out)
    idx = np.searchsorted(cdf, positions, side="left")
    return np.clip(idx, 0, len(p) - 1).astype(np.int64)


def load_belief_rerank_model(
    ckpt_path: str | Path,
    *,
    device: str | torch.device = "cuda",
) -> BeliefRerankNet:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = BeliefRerankConfig.from_dict(payload["model_config"])
    model = BeliefRerankNet(cfg).to(device).eval()
    sd = payload.get("ema_state_dict") or payload["model_state_dict"]
    model.load_state_dict(sd, strict=True)
    return model
