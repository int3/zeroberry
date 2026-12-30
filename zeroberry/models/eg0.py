"""Strictly zero-prior Open-Hands `bag == 0` Endgame Evaluator (`ZeroberryEG0Net`).

Factors BOTH world marginalization and the score-lead threshold out of neural prediction:
  - Evaluates a single exact open-hands `bag == 0` position `(board, mover_rack, opp_rack, consec)`
    from the side-to-move's (`mover_rack`'s) perspective.
  - In `mode="delta"` (recommended), the model is **strictly invariant** to `(my_score, opp_score)`
    and predicts a 361-bin categorical probability distribution over the exact minimax future spread
    swing `Δ ∈ [-180, +180]` (`final_mover_spread - cur_mover_spread`).
  - Exact win probability at ANY current score lead `d = my_score - opp_score` is computed externally:
      `WP_mover(d) = P(d + Δ > 0) + 0.5 * P(d + Δ == 0)`
    and for a bag-emptying candidate `a` at `bag ∈ {1, 2}` (after which it is opponent's turn with
    our post-move lead `after_lead_us`), our exact WP in world `D` is:
      `WP_us(D) = P(Δ_opp < after_lead_us) + 0.5 * P(Δ_opp == after_lead_us)`.
  - In `mode="wdl"` (Gate 0 ablation), the model also receives `(my_score, opp_score, cur_lead)`
    and predicts 3-class `[loss, draw, win]` logits directly from mover-to-move's perspective.
  - Warm-starts cleanly from any `ZeroberryASNet` checkpoint (`use_playable_cs=True`), aligning
    `mover_rack` with `unseen_counts` (the next player to move in `ZeroberryASNet`) and `opp_rack`
    with `leave_counts` (the waiting player), while adding symmetric full 52-bit playable
    cross-sets for `opp_rack` via zero-initialized projections.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES
from zeroberry.models.qnet import (
    DEFAULT_TILE_COUNTS,
    DEFAULT_TILE_SCORES,
    _PreLNTransformerBlock,
    default_bonus_types,
    get_transpose_sq_perm,
)

DELTA_MIN = -180
DELTA_MAX = 180
NUM_DELTA_BINS = DELTA_MAX - DELTA_MIN + 1  # 361 exact 1-point integer bins


@dataclass(frozen=True)
class EG0ModelConfig:
    d_model: int = 160
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 480
    d_head_hidden: int = 256
    dropout: float = 0.0
    mode: str = "delta"  # "delta" (lead-invariant 361-bin Δ) or "wdl" (lead-conditioned 3-class WDL)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EG0ModelConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def delta_to_bin(exact_delta: torch.Tensor) -> torch.Tensor:
    """Map integer `exact_delta` to `[0, NUM_DELTA_BINS - 1]` class index."""
    return exact_delta.long().clamp(DELTA_MIN, DELTA_MAX) - DELTA_MIN


def delta_logits_to_mover_wp(delta_logits: torch.Tensor, cur_lead_mover: torch.Tensor) -> torch.Tensor:
    """Compute exact mover-to-move WP = P(cur_lead_mover + Δ > 0) + 0.5 * P(cur_lead_mover + Δ == 0)."""
    probs = F.softmax(delta_logits.float(), dim=-1)  # [..., 361]
    bins = torch.arange(DELTA_MIN, DELTA_MAX + 1, device=delta_logits.device, dtype=torch.float32)
    fin = cur_lead_mover.float().unsqueeze(-1) + bins
    return (probs * (fin > 0.0).float()).sum(dim=-1) + 0.5 * (probs * (fin == 0.0).float()).sum(dim=-1)


def delta_logits_to_expected_delta(delta_logits: torch.Tensor) -> torch.Tensor:
    """Compute exact expected future spread swing `E[Δ]` from mover-to-move's perspective."""
    probs = F.softmax(delta_logits.float(), dim=-1)
    bins = torch.arange(DELTA_MIN, DELTA_MAX + 1, device=delta_logits.device, dtype=torch.float32)
    return (probs * bins).sum(dim=-1)


def wdl_logits_to_mover_wp(wdl_logits: torch.Tensor) -> torch.Tensor:
    """Convert `[loss, draw, win]` logits to mover-to-move WP = P(win) + 0.5 * P(draw)."""
    probs = F.softmax(wdl_logits.float(), dim=-1)
    return probs[..., 2] + 0.5 * probs[..., 1]


def transpose_eg0_board_tensors(
    board_tiles: torch.Tensor,
    board_is_blank: torch.Tensor,
    cross_sets: torch.Tensor,
    cross_scores: torch.Tensor,
    anchors: torch.Tensor,
    sq_perm: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply exact Scrabble board transpose symmetry (permutes squares & swaps H/V channels)."""
    perm = get_transpose_sq_perm(board_tiles.device) if sq_perm is None else sq_perm
    return (
        board_tiles.index_select(1, perm),
        board_is_blank.index_select(1, perm),
        cross_sets.index_select(1, perm).flip(-1),
        cross_scores.index_select(1, perm).flip(-1),
        anchors.index_select(1, perm).flip(-1),
    )


class ZeroberryEG0Net(nn.Module):
    """Pre-LN Transformer evaluating exact open-hands `bag == 0` positions (strictly zero-prior)."""

    NUM_TOKENS = 1 + BOARD_SQUARES + ALPHABET_SIZE  # 253

    def __init__(
        self,
        config: EG0ModelConfig | None = None,
        bonus_types: np.ndarray | None = None,
        tile_counts: np.ndarray | None = None,
        tile_scores: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EG0ModelConfig()
        c = self.config
        if c.mode not in ("delta", "wdl"):
            raise ValueError(f"Unsupported EG0 mode: {c.mode!r}")
        d = c.d_model

        bt = (
            default_bonus_types()
            if bonus_types is None
            else np.asarray(bonus_types, dtype=np.int64).reshape(BOARD_SQUARES)
        )
        tc = (
            DEFAULT_TILE_COUNTS
            if tile_counts is None
            else np.asarray(tile_counts, dtype=np.uint8).reshape(ALPHABET_SIZE)
        )
        ts = (
            DEFAULT_TILE_SCORES
            if tile_scores is None
            else np.asarray(tile_scores, dtype=np.int32).reshape(ALPHABET_SIZE)
        )

        self.register_buffer("bonus_types", torch.from_numpy(bt.copy()), persistent=True)
        self.register_buffer("tile_init_counts", torch.from_numpy(tc.astype(np.float32)), persistent=True)
        self.register_buffer("tile_scores_raw", torch.from_numpy(ts.astype(np.float32)), persistent=True)
        self.register_buffer("tile_scores_norm", torch.from_numpy(ts.astype(np.float32) / 10.0), persistent=True)
        rows = torch.arange(BOARD_DIM, dtype=torch.long).repeat_interleave(BOARD_DIM)
        cols = torch.arange(BOARD_DIM, dtype=torch.long).repeat(BOARD_DIM)
        self.register_buffer("sq_rows", rows, persistent=False)
        self.register_buffer("sq_cols", cols, persistent=False)
        self.register_buffer("bit_shifts", torch.arange(ALPHABET_SIZE, dtype=torch.int32), persistent=False)

        # 1) CLS / global scalar token (strictly score-free in mode="delta"!)
        self.cls_base = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        n_scalars = 10 if c.mode == "delta" else 13
        self.eg0_scalar_proj = nn.Linear(n_scalars, d)

        # 2) Board square tokens (225) — exact naming match with ZeroberryASNet for clean warm-start!
        self.board_tile_emb = nn.Embedding(ALPHABET_SIZE, d)
        self.bonus_emb = nn.Embedding(5, d)
        self.row_emb = nn.Embedding(BOARD_DIM, d)
        self.col_emb = nn.Embedding(BOARD_DIM, d)
        self.sq_pos_emb = nn.Parameter(torch.randn(1, BOARD_SQUARES, d) * 0.02)
        self.sq_feat_proj = nn.Linear(63, d)

        # Warm-startable from ZeroberryASNet.playable_cs_proj:
        #   channels 0..59 = mover_rack (next to move == ZeroberryASNet unseen_counts at bag==0)
        #   channels 60..65 = opp_rack (waiting player == ZeroberryASNet leave_counts at bag==0)
        self.playable_cs_proj = nn.Linear(66, d, bias=False)
        # Symmetric full 52-bit playable cross-sets for opp_rack (waiting player), zero-init for warm-start
        self.wait_pcs_proj = nn.Linear(58, d, bias=False)

        # 3) Tile-type tokens (27) — warm-startable from ZeroberryASNet.tile_token_emb & tile_stat_proj
        self.tile_token_emb = nn.Parameter(torch.randn(1, ALPHABET_SIZE, d) * 0.02)
        self.tile_stat_proj = nn.Linear(7, d)
        # Symmetric extra stats for mover_rack (mover/7, mover>0, mover>=2, opp/init, opp/12), zero-init
        self.eg0_tile_extra_proj = nn.Linear(5, d, bias=False)

        # 4) Transformer trunk (exact match with ZeroberryASNet)
        self.blocks = nn.ModuleList(
            [_PreLNTransformerBlock(d, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
        )
        self.trunk_ln = nn.LayerNorm(d)

        # 5) Symmetric readout MLP pooling [cls_out, opp_pool, mover_pool]
        self.head_fc1 = nn.Linear(3 * d, c.d_head_hidden)
        self.head_ln1 = nn.LayerNorm(c.d_head_hidden)
        self.head_fc2 = nn.Linear(c.d_head_hidden, c.d_head_hidden)
        self.head_ln2 = nn.LayerNorm(c.d_head_hidden)

        self.delta_head: nn.Linear | None = (
            nn.Linear(c.d_head_hidden, NUM_DELTA_BINS) if c.mode == "delta" else None
        )
        self.wdl_head: nn.Linear | None = (
            nn.Linear(c.d_head_hidden, 3) if c.mode == "wdl" else None
        )

        self._eval_pos_cache: torch.Tensor | None = None
        self._eval_sq_pcs_w_cache: torch.Tensor | None = None
        self._init_weights()

    def invalidate_eval_caches(self) -> None:
        self._eval_pos_cache = None
        self._eval_sq_pcs_w_cache = None

    def _apply(self, fn):  # type: ignore[override]
        self.invalidate_eval_caches()
        return super()._apply(fn)

    def train(self, mode: bool = True):  # type: ignore[override]
        self.invalidate_eval_caches()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs) -> None:  # type: ignore[override]
        self.invalidate_eval_caches()
        super()._load_from_state_dict(*args, **kwargs)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.playable_cs_proj.weight)
        nn.init.zeros_(self.wait_pcs_proj.weight)
        nn.init.zeros_(self.eg0_tile_extra_proj.weight)
        if self.delta_head is not None:
            nn.init.zeros_(self.delta_head.bias)
        if self.wdl_head is not None:
            nn.init.zeros_(self.wdl_head.bias)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def load_warmstart_from_as(self, as_ckpt_path: str | Path) -> list[str]:
        """Transfer compatible board/tile/trunk weights from a `ZeroberryASNet` checkpoint."""
        ck = torch.load(as_ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("model_state_dict", ck)
        own = self.state_dict()
        transfer_prefixes = (
            "cls_base",
            "board_tile_emb.",
            "bonus_emb.",
            "row_emb.",
            "col_emb.",
            "sq_pos_emb",
            "sq_feat_proj.",
            "playable_cs_proj.",
            "tile_token_emb",
            "tile_stat_proj.",
            "blocks.",
            "trunk_ln.",
        )
        loaded: list[str] = []
        for k, v in sd.items():
            if k.startswith(transfer_prefixes) and k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded.append(k)
        return loaded

    def embed_tokens(
        self,
        board_tiles: torch.Tensor,      # [N, 225] uint8/long
        board_is_blank: torch.Tensor,   # [N, 225] uint8/float
        cross_sets: torch.Tensor,       # [N, 225, 2] uint32/int32
        cross_scores: torch.Tensor,     # [N, 225, 2] int16/float
        anchors: torch.Tensor,          # [N, 225, 2] uint8/float
        mover_rack: torch.Tensor,       # [N, 27] uint8/float (side-to-move)
        opp_rack: torch.Tensor,         # [N, 27] uint8/float (waiting player)
        consec: torch.Tensor,           # [N] int16/float
        turn: torch.Tensor,             # [N] int16/float
        my_score: torch.Tensor | None = None,
        opp_score: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build `[N, 253, d]` input tokens plus `(mover_f, opp_f)` in model trunk dtype."""
        n = board_tiles.shape[0]
        dtype = self.cls_base.dtype

        bt = board_tiles.reshape(n, BOARD_SQUARES).long()
        mover_f = mover_rack.reshape(n, ALPHABET_SIZE).to(dtype)
        opp_f = opp_rack.reshape(n, ALPHABET_SIZE).to(dtype)

        # 1) Global CLS scalars
        m_f32 = mover_f.float()
        o_f32 = opp_f.float()
        m_sz = m_f32.sum(dim=-1)
        o_sz = o_f32.sum(dim=-1)
        t_raw = self.tile_scores_raw.float().unsqueeze(0)
        m_pts = (m_f32 * t_raw).sum(dim=-1)
        o_pts = (o_f32 * t_raw).sum(dim=-1)
        m_bl = (m_f32[:, 0] > 0.5).float()
        o_bl = (o_f32[:, 0] > 0.5).float()
        c_f = consec.reshape(n).float()
        t_f = turn.reshape(n).float()

        scalar_list = [
            m_sz / 7.0,
            o_sz / 7.0,
            (m_sz - o_sz) / 7.0,
            m_pts / 50.0,
            o_pts / 50.0,
            (m_pts - o_pts) / 50.0,
            m_bl,
            o_bl,
            c_f / 6.0,
            t_f / 30.0,
        ]
        if self.config.mode == "wdl":
            if my_score is None or opp_score is None:
                raise ValueError("my_score and opp_score are required in mode='wdl'")
            ms = my_score.reshape(n).float()
            os_ = opp_score.reshape(n).float()
            scalar_list.extend([ms / 400.0, os_ / 400.0, (ms - os_) / 100.0])

        global_feats = torch.stack(scalar_list, dim=-1).to(dtype)
        cls_tok = self.cls_base.expand(n, -1, -1) + self.eg0_scalar_proj(global_feats).unsqueeze(1)

        # 2) Board square tokens [N, 225, d]
        if not self.training and not torch.is_grad_enabled():
            static_pos = self._eval_pos_cache
            if static_pos is None or static_pos.dtype != dtype or static_pos.device != bt.device:
                static_pos = (
                    self.bonus_emb(self.bonus_types).unsqueeze(0)
                    + self.row_emb(self.sq_rows).unsqueeze(0)
                    + self.col_emb(self.sq_cols).unsqueeze(0)
                    + self.sq_pos_emb
                ).detach()
                self._eval_pos_cache = static_pos
        else:
            static_pos = (
                self.bonus_emb(self.bonus_types).unsqueeze(0)
                + self.row_emb(self.sq_rows).unsqueeze(0)
                + self.col_emb(self.sq_cols).unsqueeze(0)
                + self.sq_pos_emb
            )

        used_metal_sq = False
        if (
            bt.device.type == "mps"
            and dtype == torch.float16
            and not self.training
            and not torch.is_grad_enabled()
            and board_tiles.dtype == torch.uint8
            and board_is_blank.dtype == torch.uint8
            and cross_sets.dtype == torch.int32
            and anchors.dtype == torch.uint8
            and mover_rack.dtype == torch.uint8
            and opp_rack.dtype == torch.uint8
        ):
            from zeroberry.models.metal_kernels import get_metal_kernels

            mk = get_metal_kernels()
            if mk is not None:
                csc_i16 = cross_scores if cross_scores.dtype == torch.int16 else cross_scores.to(torch.int16)
                out_f = torch.empty((n, BOARD_SQUARES, 187), device=bt.device, dtype=torch.float16)
                p_t = torch.tensor([n], device=bt.device, dtype=torch.int32)
                ts_f32 = self.tile_scores_norm.float().contiguous()
                mk.eg0_sq_pcs_feats(
                    board_tiles.reshape(n, BOARD_SQUARES).contiguous(),
                    board_is_blank.reshape(n, BOARD_SQUARES).contiguous(),
                    cross_sets.reshape(n, BOARD_SQUARES, 2).contiguous(),
                    csc_i16.reshape(n, BOARD_SQUARES, 2).contiguous(),
                    anchors.reshape(n, BOARD_SQUARES, 2).contiguous(),
                    mover_rack.reshape(n, ALPHABET_SIZE).contiguous(),
                    opp_rack.reshape(n, ALPHABET_SIZE).contiguous(),
                    ts_f32,
                    out_f,
                    p_t,
                    threads=n * BOARD_SQUARES,
                )
                sq_pcs_w = self._eval_sq_pcs_w_cache
                if sq_pcs_w is None or sq_pcs_w.dtype != dtype or sq_pcs_w.device != bt.device:
                    sq_pcs_w = torch.cat(
                        [
                            self.sq_feat_proj.weight.detach(),
                            self.playable_cs_proj.weight.detach(),
                            self.wait_pcs_proj.weight.detach(),
                        ],
                        dim=1,
                    ).contiguous()
                    self._eval_sq_pcs_w_cache = sq_pcs_w
                board_tok = self.board_tile_emb(bt) + static_pos + F.linear(out_f, sq_pcs_w, self.sq_feat_proj.bias)
                used_metal_sq = True

        if not used_metal_sq:
            bb = board_is_blank.reshape(n, BOARD_SQUARES).to(dtype)
            cs = cross_sets.reshape(n, BOARD_SQUARES, 2).to(torch.int32)
            csc = cross_scores.reshape(n, BOARD_SQUARES, 2).to(dtype) / 30.0
            anc = anchors.reshape(n, BOARD_SQUARES, 2).to(dtype)

            cs_bits = ((cs.unsqueeze(-1) >> self.bit_shifts) & 1).to(dtype)  # [N, 225, 2, 27]
            cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0
            cs_bits_flat = cs_bits.reshape(n, BOARD_SQUARES, 54)
            occupied = (bt > 0).to(dtype)
            zeros_np = torch.zeros((n, BOARD_SQUARES, 1), device=bt.device, dtype=dtype)
            sq_feats = torch.cat(
                [
                    bb.unsqueeze(-1),
                    occupied.unsqueeze(-1),
                    zeros_np,
                    anc,
                    csc,
                    cs_bits_flat,
                    cs_pop,
                ],
                dim=-1,
            )  # [N, 225, 63]
            board_tok = self.board_tile_emb(bt) + static_pos + self.sq_feat_proj(sq_feats)

            # Symmetric full 52-bit playable cross-sets for BOTH mover_rack AND opp_rack
            empty_sq = (bt == 0).to(dtype).view(n, BOARD_SQUARES, 1, 1)
            cs_letters = cs_bits[:, :, :, 1:] * empty_sq  # [N, 225, 2, 26]
            cs_any = (cs_letters.sum(dim=-1) > 0.5).to(dtype)
            tile_sc_26 = self.tile_scores_norm[1:].to(dtype).view(1, 1, 1, 26)

            # Mover rack (aligned with ZeroberryASNet unseen_counts slot!)
            mv_has_bl = (mover_f[:, 0:1] > 0.5).to(dtype)
            mv_let_av = (mover_f[:, 1:] > 0.5).to(dtype)
            mv_av_26 = torch.maximum(mv_let_av, mv_has_bl).view(n, 1, 1, 26)
            mv_play_cs = (cs_letters * mv_av_26).reshape(n, BOARD_SQUARES, 52)
            mv_fit_cnt = (
                (cs_letters * mover_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * mover_f[:, 0].view(n, 1, 1)
            )
            mv_fit_frac = mv_fit_cnt / mover_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
            mv_fit_norm = mv_fit_cnt / 20.0
            mv_hook_dead = ((cs_any > 0.5) & (mv_fit_cnt <= 0.5)).to(dtype)
            mv_max_sc = (cs_letters * mv_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)

            # Waiting opp rack (aligned with ZeroberryASNet leave_counts slot + full 52-bit wait_pcs_proj!)
            op_has_bl = (opp_f[:, 0:1] > 0.5).to(dtype)
            op_let_av = (opp_f[:, 1:] > 0.5).to(dtype)
            op_av_26 = torch.maximum(op_let_av, op_has_bl).view(n, 1, 1, 26)
            op_play_cs = (cs_letters * op_av_26).reshape(n, BOARD_SQUARES, 52)
            op_fit_cnt = (
                (cs_letters * opp_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * opp_f[:, 0].view(n, 1, 1)
            )
            op_fit_frac = op_fit_cnt / opp_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
            op_has_fit = (op_fit_cnt > 0.5).to(dtype)
            op_max_sc = (cs_letters * op_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)

            pcs_feats = torch.cat(
                [
                    mv_play_cs,
                    mv_fit_frac,
                    mv_fit_norm,
                    mv_hook_dead,
                    mv_max_sc,
                    op_fit_frac,
                    op_has_fit,
                    op_max_sc,
                ],
                dim=-1,
            )  # [N, 225, 66]
            wait_pcs_feats = torch.cat([op_play_cs, op_fit_frac, op_has_fit, op_max_sc], dim=-1)  # [N, 225, 58]
            board_tok = board_tok + self.playable_cs_proj(pcs_feats) + self.wait_pcs_proj(wait_pcs_feats)

        # 3) Tile-type tokens [N, 27, d]
        init_c = self.tile_init_counts.to(dtype).unsqueeze(0).expand(n, -1)
        t_score = self.tile_scores_norm.to(dtype).unsqueeze(0).expand(n, -1)
        tile_stats = torch.stack(
            [
                opp_f / 7.0,
                (opp_f > 0).to(dtype),
                (opp_f >= 2).to(dtype),
                mover_f / init_c.clamp(min=1.0),
                mover_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )  # [N, 27, 7]
        tile_extra = torch.stack(
            [
                mover_f / 7.0,
                (mover_f > 0).to(dtype),
                (mover_f >= 2).to(dtype),
                opp_f / init_c.clamp(min=1.0),
                opp_f / 12.0,
            ],
            dim=-1,
        )  # [N, 27, 5]
        tile_tok = (
            self.tile_token_emb.expand(n, -1, -1)
            + self.tile_stat_proj(tile_stats)
            + self.eg0_tile_extra_proj(tile_extra)
        )

        x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)  # [N, 253, d]
        return x, mover_f, opp_f

    def forward(
        self,
        board_tiles: torch.Tensor,      # [N, 225] uint8/long
        board_is_blank: torch.Tensor,   # [N, 225] uint8/float
        cross_sets: torch.Tensor,       # [N, 225, 2] uint32/int32
        cross_scores: torch.Tensor,     # [N, 225, 2] int16/float
        anchors: torch.Tensor,          # [N, 225, 2] uint8/float
        mover_rack: torch.Tensor,       # [N, 27] uint8/float (side-to-move)
        opp_rack: torch.Tensor,         # [N, 27] uint8/float (waiting player)
        consec: torch.Tensor,           # [N] int16/float
        turn: torch.Tensor,             # [N] int16/float
        my_score: torch.Tensor | None = None,
        opp_score: torch.Tensor | None = None,
        sparse_last_block: bool | None = None,
    ) -> torch.Tensor:
        """Return `delta_logits [N, 361]` (mode="delta") or `wdl_logits [N, 3]` (mode="wdl")."""
        x, mover_f, opp_f = self.embed_tokens(
            board_tiles=board_tiles,
            board_is_blank=board_is_blank,
            cross_sets=cross_sets,
            cross_scores=cross_scores,
            anchors=anchors,
            mover_rack=mover_rack,
            opp_rack=opp_rack,
            consec=consec,
            turn=turn,
            my_score=my_score,
            opp_score=opp_score,
        )

        # 4) Transformer trunk (exact Q=28 sparse readout on final block in eval: CLS + 27 tiles only!)
        use_sparse_last = (
            ((not self.training) if sparse_last_block is None else bool(sparse_last_block))
            and (len(self.blocks) > 0)
        )
        if use_sparse_last:
            for blk in self.blocks[:-1]:
                x = blk(x)
            blk = self.blocks[-1]
            n, s_len, d = x.shape
            h_kv = blk.ln1(x)
            x_q = torch.cat([x[:, :1, :], x[:, 1 + BOARD_SQUARES :, :]], dim=1)      # [N, 28, d]
            h_q = torch.cat([h_kv[:, :1, :], h_kv[:, 1 + BOARD_SQUARES :, :]], dim=1)
            q_len = 1 + ALPHABET_SIZE  # 28
            w_q = blk.qkv.weight[:d]
            w_kv = blk.qkv.weight[d:]
            b_q = blk.qkv.bias[:d] if blk.qkv.bias is not None else None
            b_kv = blk.qkv.bias[d:] if blk.qkv.bias is not None else None
            q = F.linear(h_q, w_q, b_q).view(n, q_len, blk.n_heads, blk.head_dim).transpose(1, 2)
            kv = F.linear(h_kv, w_kv, b_kv).view(n, s_len, 2, blk.n_heads, blk.head_dim)
            k, v = kv.unbind(dim=2)
            attn = F.scaled_dot_product_attention(
                q, k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0
            )
            attn = attn.transpose(1, 2).contiguous().view(n, q_len, d)
            x_q = x_q + blk.proj(attn)
            x_q = x_q + blk.fc2(F.gelu(blk.fc1(blk.ln2(x_q))))
            x_q = self.trunk_ln(x_q)
            cls_out = x_q[:, 0, :]
            tile_out = x_q[:, 1:, :]
        else:
            for blk in self.blocks:
                x = blk(x)
            x = self.trunk_ln(x)
            cls_out = x[:, 0, :]
            tile_out = x[:, 1 + BOARD_SQUARES :, :]

        opp_pool = torch.bmm(opp_f.unsqueeze(1), tile_out).squeeze(1) / opp_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mover_pool = torch.bmm(mover_f.unsqueeze(1), tile_out).squeeze(1) / mover_f.sum(dim=-1, keepdim=True).clamp(min=1.0)

        h = torch.cat([cls_out, opp_pool, mover_pool], dim=-1)
        h = F.gelu(self.head_ln1(self.head_fc1(h)))
        h = F.gelu(self.head_ln2(self.head_fc2(h)))
        h32 = h.float()

        if self.config.mode == "delta":
            assert self.delta_head is not None
            return F.linear(h32, self.delta_head.weight.float(), self.delta_head.bias.float())
        assert self.wdl_head is not None
        return F.linear(h32, self.wdl_head.weight.float(), self.wdl_head.bias.float())
