"""Strictly zero-prior post-move After-State evaluator (ZeroBerry-AS) & 2-stage reranker policy.

Evaluates deterministic post-move after-states `(s, a)` BEFORE any random tile draw or hidden
opponent rack revelation:
  - Exact post-move 15x15 board tiles, blanks, cross-sets, cross-scores, anchors, newly-placed mask
  - Mover's retained leave counts (27) and public unseen pool counts (27)
  - Updated post-move public scalars (lead_after, bag_after, tiles_drawn, going-out/6-zeros flags)
Predicts `(wdl_logits [3], spread_pred, opp_reply_score_pred)` with residual post-move spread:
  `spread_pred = lead_after / 100.0 + V_res(afterstate(s, a))`.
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
from zeroberry.env import AfterstatePool, CSRMovesView, GameContext, ObsView
from zeroberry.models.policy import NeuralQPolicy, _wrap_cuda_batch_bucket
from zeroberry.models.qnet import (
    DEFAULT_TILE_COUNTS,
    DEFAULT_TILE_SCORES,
    _PreLNTransformerBlock,
    compute_rank_score_from_wp,
    default_bonus_types,
    encode_bonus_types,
    get_transpose_sq_perm,
    resolve_amp_dtype,
)


@dataclass(frozen=True)
class AfterstateModelConfig:
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    d_ff: int = 576
    d_head_hidden: int = 256
    dropout: float = 0.0
    residual_spread: bool = True
    use_opp_reply_aux: bool = True
    use_playable_cs: bool = False
    use_opp_rack: bool = False
    use_opp_belief: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AfterstateModelConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class ZeroBerryASNet(nn.Module):
    """Pre-LN Transformer evaluating deterministic post-move after-states (strictly zero-prior)."""

    NUM_TOKENS = 1 + BOARD_SQUARES + ALPHABET_SIZE  # 253

    def __init__(
        self,
        config: AfterstateModelConfig | None = None,
        bonus_types: np.ndarray | None = None,
        tile_counts: np.ndarray | None = None,
        tile_scores: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config or AfterstateModelConfig()
        c = self.config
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
        self.register_buffer(
            "tile_init_counts", torch.from_numpy(tc.astype(np.float32)), persistent=True
        )
        self.register_buffer(
            "tile_scores_raw", torch.from_numpy(ts.astype(np.float32)), persistent=True
        )
        self.register_buffer(
            "tile_scores_norm", torch.from_numpy(ts.astype(np.float32) / 10.0), persistent=True
        )
        rows = torch.arange(BOARD_DIM, dtype=torch.long).repeat_interleave(BOARD_DIM)
        cols = torch.arange(BOARD_DIM, dtype=torch.long).repeat(BOARD_DIM)
        self.register_buffer("sq_rows", rows, persistent=False)
        self.register_buffer("sq_cols", cols, persistent=False)
        self.register_buffer("bit_shifts", torch.arange(ALPHABET_SIZE, dtype=torch.int32), persistent=False)

        # 1) CLS / global post-move scalar token (19 public post-move features)
        self.cls_base = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.scalar_proj = nn.Linear(19, d)

        # 2) Post-move board square tokens (225)
        self.board_tile_emb = nn.Embedding(ALPHABET_SIZE, d)
        self.bonus_emb = nn.Embedding(5, d)
        self.row_emb = nn.Embedding(BOARD_DIM, d)
        self.col_emb = nn.Embedding(BOARD_DIM, d)
        self.sq_pos_emb = nn.Parameter(torch.randn(1, BOARD_SQUARES, d) * 0.02)
        # Per-square features: is_blank(1) + occupied(1) + newly_placed(1) + anchors(2) +
        # cross_scores(2) + cross_sets H(27) + cross_sets V(27) + cross_sets popcounts(2) = 63
        self.sq_feat_proj = nn.Linear(63, d)
        # Optional zero-prior playable cross-set features (opp unseen & my leave fit per square):
        # opp_playable_cs(52) + opp_fit_frac(2) + opp_fit_norm(2) + opp_hook_dead(2) + opp_max_sc(2) +
        # my_fit_frac(2) + my_has_fit(2) + my_max_sc(2) = 66. Zero-init for bit-identical warm-start.
        self.playable_cs_proj: nn.Linear | None = (
            nn.Linear(66, d, bias=False) if c.use_playable_cs else None
        )
        # Optional world-conditioned simulated-leaf opponent-rack branch (used ONLY at simulated
        # search leaves where opp_rack is drawn from public belief/bag, NEVER on real games at root!).
        # All projections zero-init for bit-identical warm-start from blind ZeroBerry-AS.
        self.opp_rack_pcs_proj: nn.Linear | None = (
            nn.Linear(58, d, bias=False) if c.use_opp_rack else None
        )
        self.opp_rack_tile_proj: nn.Linear | None = (
            nn.Linear(5, d, bias=False) if c.use_opp_rack else None
        )
        self.opp_pool_proj: nn.Linear | None = (
            nn.Linear(d, c.d_head_hidden, bias=False) if c.use_opp_rack else None
        )

        # 3) Retained leave + unseen tile-type tokens (27)
        self.tile_token_emb = nn.Parameter(torch.randn(1, ALPHABET_SIZE, d) * 0.02)
        # Per-tile features: leave/7, leave>0, leave>=2, unseen/init, unseen/12, score/10, init/12 = 7
        self.tile_stat_proj = nn.Linear(7, d)
        # Optional strictly zero-prior opponent belief delta per tile token (Astra + Fable R15):
        # delta[t] = E[R_opp[t] | H] - (|R_opp| / |U|) * U[t] (scaled by /12.0 like unseen_f/12.0).
        # Zero-init for bit-identical warm-start parity from blind ZeroBerry-AS checkpoints.
        self.opp_belief_proj: nn.Linear | None = (
            nn.Linear(1, d, bias=False) if c.use_opp_belief else None
        )

        # Transformer trunk
        self.blocks = nn.ModuleList(
            [_PreLNTransformerBlock(d, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
        )
        self.trunk_ln = nn.LayerNorm(d)

        # Readout MLP combining [cls, leave-weighted tile tokens, newly-placed square mean]
        self.head_fc1 = nn.Linear(3 * d, c.d_head_hidden)
        self.head_ln1 = nn.LayerNorm(c.d_head_hidden)
        self.head_fc2 = nn.Linear(c.d_head_hidden, c.d_head_hidden)
        self.head_ln2 = nn.LayerNorm(c.d_head_hidden)

        self.wdl_head = nn.Linear(c.d_head_hidden, 3)
        self.spread_head = nn.Linear(c.d_head_hidden, 1)
        self.opp_reply_score_head: nn.Linear | None = (
            nn.Linear(c.d_head_hidden, 1) if c.use_opp_reply_aux else None
        )

        self._eval_pos_cache: torch.Tensor | None = None
        self._eval_sq_pcs_w_cache: torch.Tensor | None = None
        self._eval_t_scores_f32: torch.Tensor | None = None
        self.static_kv_cutoff: int | None = None
        self.static_kv_mode: str = "streamed"
        self.register_buffer("_folded_kv_w", None, persistent=False)
        self.register_buffer("_folded_kv_b", None, persistent=False)
        self._folded_kv_cutoff: int | None = None
        self._init_weights()

    def invalidate_eval_caches(self) -> None:
        self._eval_pos_cache = None
        self._eval_sq_pcs_w_cache = None
        self._eval_t_scores_f32 = None
        if getattr(self, "_folded_kv_cutoff", None) is not None:
            self._folded_kv_w = None
            self._folded_kv_b = None
            self._folded_kv_cutoff = None

    def _build_folded_kv_buffers(self, cutoff: int) -> None:
        """Fold each tail block's LayerNorm1 (gamma, beta) into W_kv in FP32 before casting."""
        d = self.config.d_model
        tail_blocks = self.blocks[cutoff:]
        ref = tail_blocks[0].qkv.weight
        ws: list[torch.Tensor] = []
        bs: list[torch.Tensor] = []
        for blk in tail_blocks:
            gamma = blk.ln1.weight.detach().float()
            beta = blk.ln1.bias.detach().float()
            w_kv = blk.qkv.weight.detach().float()[d:]
            b_kv = (
                blk.qkv.bias.detach().float()[d:]
                if blk.qkv.bias is not None
                else torch.zeros(2 * d, device=w_kv.device, dtype=torch.float32)
            )
            w_fold = w_kv * gamma.unsqueeze(0)
            b_fold = b_kv + (w_kv @ beta)
            # Constant key bias cancels identically in softmax; zeroing preserves bf16/fp16 logit resolution.
            b_fold = b_fold.clone()
            b_fold[:d] = 0.0
            ws.append(w_fold)
            bs.append(b_fold)
        self._folded_kv_w = torch.cat(ws, dim=0).contiguous().to(device=ref.device, dtype=ref.dtype)
        self._folded_kv_b = torch.cat(bs, dim=0).contiguous().to(device=ref.device, dtype=ref.dtype)
        self._folded_kv_cutoff = int(cutoff)

    def set_static_kv(self, cutoff: int | None, mode: str = "streamed") -> None:
        """Enable/disable opt-in Static-All-KV readout for eval (`cutoff=None` restores exact sparse_last_block)."""
        if mode not in ("streamed", "fused", "live_active"):
            raise ValueError(f"Unsupported static_kv_mode {mode!r}; expected 'streamed', 'fused', or 'live_active'")
        if cutoff is not None:
            c = int(cutoff)
            if c < 1 or c >= len(self.blocks):
                raise ValueError(f"static_kv_cutoff must be in [1, {len(self.blocks) - 1}], got {c}")
            self.static_kv_cutoff = c
        else:
            self.static_kv_cutoff = None
        self.static_kv_mode = mode
        self._folded_kv_w = None
        self._folded_kv_b = None
        self._folded_kv_cutoff = None
        if self.static_kv_cutoff is not None and mode == "fused":
            self._build_folded_kv_buffers(self.static_kv_cutoff)

    def train(self, mode: bool = True) -> ZeroBerryASNet:
        self.invalidate_eval_caches()
        return super().train(mode)

    def _apply(self, fn: Any, recurse: bool = True) -> ZeroBerryASNet:
        self.invalidate_eval_caches()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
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
        nn.init.zeros_(self.wdl_head.bias)
        nn.init.zeros_(self.spread_head.bias)
        if self.opp_reply_score_head is not None:
            nn.init.constant_(self.opp_reply_score_head.bias, 0.64)
        if self.playable_cs_proj is not None:
            nn.init.zeros_(self.playable_cs_proj.weight)
        if self.opp_rack_pcs_proj is not None:
            nn.init.zeros_(self.opp_rack_pcs_proj.weight)
        if self.opp_rack_tile_proj is not None:
            nn.init.zeros_(self.opp_rack_tile_proj.weight)
        if self.opp_pool_proj is not None:
            nn.init.zeros_(self.opp_pool_proj.weight)
        if self.opp_belief_proj is not None:
            nn.init.zeros_(self.opp_belief_proj.weight)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_tokens(
        self,
        board_tiles: torch.Tensor,      # [N, 225] uint8/long (post-move)
        board_is_blank: torch.Tensor,   # [N, 225] uint8/float (post-move)
        cross_sets: torch.Tensor,       # [N, 225, 2] uint32/int32 (post-move)
        cross_scores: torch.Tensor,     # [N, 225, 2] int16/float (post-move)
        anchors: torch.Tensor,          # [N, 225, 2] uint8/float (post-move)
        newly_placed: torch.Tensor,     # [N, 225] uint8/float
        leave_counts: torch.Tensor,     # [N, 27] uint8/float
        unseen_counts: torch.Tensor,    # [N, 27] uint8/float
        pre_scalars: torch.Tensor,      # [N, >=6] int16/int32/float
        move_type: torch.Tensor,        # [N] uint8/long (0=place, 1=exch, 2=pass)
        move_score: torch.Tensor,       # [N] int16/int32/float
        tiles_played: torch.Tensor,     # [N] uint8/float
        is_bingo: torch.Tensor,         # [N] uint8/float
        opp_rack: torch.Tensor | None = None,
        opp_belief_delta: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Compute `[N, 253, d]` pre-trunk tokens + `(leave_f, np_mask, lead_after, opp_f)`."""
        n = board_tiles.shape[0]
        dtype = self.cls_base.dtype

        bt = board_tiles.reshape(n, BOARD_SQUARES).long()
        bb = board_is_blank.reshape(n, BOARD_SQUARES).to(dtype)
        np_mask = newly_placed.reshape(n, BOARD_SQUARES).to(dtype)
        cs = cross_sets.reshape(n, BOARD_SQUARES, 2).to(torch.int32)
        csc = cross_scores.reshape(n, BOARD_SQUARES, 2).to(dtype) / 30.0
        anc = anchors.reshape(n, BOARD_SQUARES, 2).to(dtype)
        leave_f = leave_counts.reshape(n, ALPHABET_SIZE).to(dtype)
        unseen_f = unseen_counts.reshape(n, ALPHABET_SIZE).to(dtype)

        sc = pre_scalars[:, :6].to(torch.float32)
        my_sc_pre = sc[:, 0]
        opp_sc_pre = sc[:, 1]
        bag_pre = sc[:, 2]
        opp_rack_sz = sc[:, 3]
        consec_pre = sc[:, 4]
        turn_pre = sc[:, 5]

        mt_l = move_type.reshape(n).long()
        is_place = mt_l == 0
        is_exch = mt_l == 1
        is_pass = mt_l == 2
        m_score = move_score.reshape(n).to(torch.float32)
        t_played = tiles_played.reshape(n).to(torch.float32)
        bingo_f = is_bingo.reshape(n).to(torch.float32)

        my_sc_after = my_sc_pre + m_score
        lead_after = my_sc_after - opp_sc_pre
        tiles_drawn = torch.where(
            is_place,
            torch.minimum(bag_pre, t_played),
            torch.where(is_exch, t_played, torch.zeros_like(t_played)),
        )
        bag_after = torch.where(is_place, (bag_pre - tiles_drawn).clamp(min=0.0), bag_pre)
        leave_total = leave_f.to(torch.float32).sum(dim=-1)
        is_going_out = (is_place & (bag_pre <= 0.5) & (leave_total <= 0.5)).to(torch.float32)
        consec_after = torch.where(is_place, torch.zeros_like(consec_pre), consec_pre + 1.0)
        is_6_zeros = (consec_after >= 6.0).to(torch.float32)
        unseen_pts_bag0 = torch.where(
            bag_pre <= 0.5,
            (unseen_f.to(torch.float32) * self.tile_scores_raw.unsqueeze(0)).sum(dim=-1) / 50.0,
            torch.zeros_like(bag_pre),
        )

        global_feats = torch.stack(
            [
                my_sc_after / 400.0,
                opp_sc_pre / 400.0,
                lead_after / 100.0,
                m_score / 50.0,
                bag_pre / 86.0,
                bag_after / 86.0,
                (bag_after <= 0.5).to(torch.float32),
                (bag_after >= 7.0).to(torch.float32),
                tiles_drawn / 7.0,
                opp_rack_sz / 7.0,
                leave_total / 7.0,
                consec_after / 6.0,
                is_going_out,
                is_6_zeros,
                is_exch.to(torch.float32),
                is_pass.to(torch.float32),
                bingo_f,
                unseen_pts_bag0,
                (turn_pre + 1.0) / 30.0,
            ],
            dim=-1,
        ).to(dtype)  # [N, 19]
        cls_tok = self.cls_base.expand(n, -1, -1) + self.scalar_proj(global_feats).unsqueeze(1)

        # 2) Post-move board tokens [N, 225, d]
        can_eval_mps_cache = (
            (not self.training)
            and (not torch.is_grad_enabled())
            and (not torch.compiler.is_compiling())
            and bt.device.type == "mps"
        )
        pos_cached = self._eval_pos_cache if can_eval_mps_cache else None
        if pos_cached is not None and pos_cached.dtype == dtype and pos_cached.device == bt.device:
            static_pos = pos_cached
        else:
            static_pos = (
                self.bonus_emb(self.bonus_types).unsqueeze(0)
                + self.row_emb(self.sq_rows).unsqueeze(0)
                + self.col_emb(self.sq_cols).unsqueeze(0)
                + self.sq_pos_emb
            )
            if can_eval_mps_cache:
                self._eval_pos_cache = static_pos.detach()

        used_metal_sq = False
        if (
            can_eval_mps_cache
            and dtype == torch.float16
            and (self.opp_rack_pcs_proj is None or opp_rack is None)
            and (self.playable_cs_proj is None or self.playable_cs_proj.bias is None)
            and board_tiles.dtype == torch.uint8
            and board_is_blank.dtype == torch.uint8
            and newly_placed.dtype == torch.uint8
            and cross_sets.dtype == torch.int32
            and cross_scores.dtype in (torch.int16, torch.int32)
            and anchors.dtype == torch.uint8
            and leave_counts.dtype == torch.uint8
            and unseen_counts.dtype == torch.uint8
        ):
            from zeroberry.models.metal_kernels import get_metal_kernels

            mlib = get_metal_kernels()
            if mlib is not None:
                has_pcs = 1 if self.playable_cs_proj is not None else 0
                stride = 129 if has_pcs else 63
                ts_f32 = self._eval_t_scores_f32
                if ts_f32 is None or ts_f32.device != bt.device:
                    ts_f32 = self.tile_scores_norm.detach().float().contiguous()
                    self._eval_t_scores_f32 = ts_f32
                out_f = torch.empty((n, BOARD_SQUARES, stride), device=bt.device, dtype=torch.float16)
                p_t = torch.tensor([n, has_pcs], device=bt.device, dtype=torch.int32)
                csc_i16 = (
                    cross_scores
                    if cross_scores.dtype == torch.int16
                    else cross_scores.to(torch.int16)
                )
                mlib.as_sq_pcs_feats(
                    board_tiles.reshape(n, BOARD_SQUARES).contiguous(),
                    board_is_blank.reshape(n, BOARD_SQUARES).contiguous(),
                    newly_placed.reshape(n, BOARD_SQUARES).contiguous(),
                    cross_sets.reshape(n, BOARD_SQUARES, 2).contiguous(),
                    csc_i16.reshape(n, BOARD_SQUARES, 2).contiguous(),
                    anchors.reshape(n, BOARD_SQUARES, 2).contiguous(),
                    leave_counts.reshape(n, ALPHABET_SIZE).contiguous(),
                    unseen_counts.reshape(n, ALPHABET_SIZE).contiguous(),
                    ts_f32,
                    out_f,
                    p_t,
                    threads=n * BOARD_SQUARES,
                )
                if has_pcs:
                    assert self.playable_cs_proj is not None
                    sq_pcs_w = self._eval_sq_pcs_w_cache
                    if sq_pcs_w is None or sq_pcs_w.dtype != dtype or sq_pcs_w.device != bt.device:
                        sq_pcs_w = torch.cat(
                            [self.sq_feat_proj.weight.detach(), self.playable_cs_proj.weight.detach()],
                            dim=1,
                        ).contiguous()
                        self._eval_sq_pcs_w_cache = sq_pcs_w
                    proj_out = F.linear(out_f, sq_pcs_w, self.sq_feat_proj.bias)
                else:
                    proj_out = self.sq_feat_proj(out_f)
                board_tok = self.board_tile_emb(bt) + static_pos + proj_out
                used_metal_sq = True

        if not used_metal_sq:
            cs_bits = ((cs.unsqueeze(-1) >> self.bit_shifts) & 1).to(dtype)  # [N, 225, 2, 27]
            cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0  # [N, 225, 2]
            cs_bits_flat = cs_bits.reshape(n, BOARD_SQUARES, 54)
            occupied = (bt > 0).to(dtype)
            sq_feats = torch.cat(
                [
                    bb.unsqueeze(-1),
                    occupied.unsqueeze(-1),
                    np_mask.unsqueeze(-1),
                    anc,
                    csc,
                    cs_bits_flat,
                    cs_pop,
                ],
                dim=-1,
            )  # [N, 225, 63]
            board_tok = self.board_tile_emb(bt) + static_pos + self.sq_feat_proj(sq_feats)
            if self.playable_cs_proj is not None:
                empty_sq = (bt == 0).to(dtype).view(n, BOARD_SQUARES, 1, 1)
                cs_letters = cs_bits[:, :, :, 1:] * empty_sq  # [N, 225, 2, 26], zero on occupied sqs
                cs_any = ((cs_pop > 0.0) & (bt == 0).unsqueeze(-1)).to(dtype)  # [N, 225, 2]
                tile_sc_26 = self.tile_scores_norm[1:].to(dtype).view(1, 1, 1, 26)

                opp_has_bl = (unseen_f[:, 0:1] > 0.5).to(dtype)
                opp_let_av = (unseen_f[:, 1:] > 0.5).to(dtype)
                opp_av_26 = torch.maximum(opp_let_av, opp_has_bl).view(n, 1, 1, 26)
                opp_play_cs = (cs_letters * opp_av_26).reshape(n, BOARD_SQUARES, 52)

                fit_weights = torch.stack([unseen_f[:, 1:], leave_f[:, 1:]], dim=-1)  # [N, 26, 2]
                fit_both = torch.bmm(cs_letters.reshape(n, BOARD_SQUARES * 2, 26), fit_weights).view(
                    n, BOARD_SQUARES, 2, 2
                )
                opp_fit_cnt = fit_both[..., 0] + cs_any * unseen_f[:, 0].view(n, 1, 1)
                opp_fit_frac = opp_fit_cnt / unseen_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
                opp_fit_norm = opp_fit_cnt / 20.0
                opp_hook_dead = ((cs_any > 0.5) & (opp_fit_cnt <= 0.5)).to(dtype)
                opp_max_sc = (cs_letters * (opp_let_av.view(n, 1, 1, 26) * tile_sc_26)).amax(dim=-1)

                my_let_av = (leave_f[:, 1:] > 0.5).to(dtype)
                my_fit_cnt = fit_both[..., 1] + cs_any * leave_f[:, 0].view(n, 1, 1)
                my_fit_frac = my_fit_cnt / leave_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
                my_has_fit = (my_fit_cnt > 0.5).to(dtype)
                my_max_sc = (cs_letters * (my_let_av.view(n, 1, 1, 26) * tile_sc_26)).amax(dim=-1)

                pcs_feats = torch.cat(
                    [
                        opp_play_cs,
                        opp_fit_frac,
                        opp_fit_norm,
                        opp_hook_dead,
                        opp_max_sc,
                        my_fit_frac,
                        my_has_fit,
                        my_max_sc,
                    ],
                    dim=-1,
                )  # [N, 225, 66]
                board_tok = board_tok + self.playable_cs_proj(pcs_feats)

        opp_f: torch.Tensor | None = None
        if self.opp_rack_pcs_proj is not None and opp_rack is not None:
            opp_f = opp_rack.reshape(n, ALPHABET_SIZE).to(dtype)
            empty_sq = (bt == 0).to(dtype).view(n, BOARD_SQUARES, 1, 1)
            cs_letters = cs_bits[:, :, :, 1:] * empty_sq
            cs_any = (cs_letters.sum(dim=-1) > 0.5).to(dtype)
            tile_sc_26 = self.tile_scores_norm[1:].to(dtype).view(1, 1, 1, 26)

            or_has_bl = (opp_f[:, 0:1] > 0.5).to(dtype)
            or_let_av = (opp_f[:, 1:] > 0.5).to(dtype)
            or_av_26 = torch.maximum(or_let_av, or_has_bl).view(n, 1, 1, 26)
            or_play_cs = (cs_letters * or_av_26).reshape(n, BOARD_SQUARES, 52)
            or_fit_cnt = (
                (cs_letters * opp_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * opp_f[:, 0].view(n, 1, 1)
            )
            or_fit_frac = or_fit_cnt / opp_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
            or_has_fit = (or_fit_cnt > 0.5).to(dtype)
            or_max_sc = (cs_letters * or_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)
            or_pcs = torch.cat([or_play_cs, or_fit_frac, or_has_fit, or_max_sc], dim=-1)  # [N, 225, 58]
            board_tok = board_tok + self.opp_rack_pcs_proj(or_pcs)

        # 3) Leave + unseen tile-type tokens [N, 27, d]
        init_c = self.tile_init_counts.to(dtype).unsqueeze(0).expand(n, -1)
        t_score = self.tile_scores_norm.to(dtype).unsqueeze(0).expand(n, -1)
        tile_stats = torch.stack(
            [
                leave_f / 7.0,
                (leave_f > 0).to(dtype),
                (leave_f >= 2).to(dtype),
                unseen_f / init_c.clamp(min=1.0),
                unseen_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )  # [N, 27, 7]
        tile_tok = self.tile_token_emb.expand(n, -1, -1) + self.tile_stat_proj(tile_stats)
        if self.opp_belief_proj is not None and opp_belief_delta is not None:
            ob_f = opp_belief_delta.reshape(n, ALPHABET_SIZE, 1).to(dtype) / 12.0
            tile_tok = tile_tok + self.opp_belief_proj(ob_f)
        if self.opp_rack_tile_proj is not None and opp_f is not None:
            bag_rem = (unseen_f - opp_f).clamp(min=0.0)
            has_or = (opp_f.sum(dim=-1, keepdim=True) > 0.5).to(dtype).expand(n, ALPHABET_SIZE)
            or_tile_stats = torch.stack(
                [
                    opp_f / 7.0,
                    (opp_f > 0).to(dtype),
                    (opp_f >= 2).to(dtype),
                    bag_rem / init_c.clamp(min=1.0),
                    has_or,
                ],
                dim=-1,
            )  # [N, 27, 5]
            tile_tok = tile_tok + self.opp_rack_tile_proj(or_tile_stats)

        x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)  # [N, 253, d]
        return x, leave_f, np_mask, lead_after, opp_f

    def forward(
        self,
        board_tiles: torch.Tensor,      # [N, 225] uint8/long (post-move)
        board_is_blank: torch.Tensor,   # [N, 225] uint8/float (post-move)
        cross_sets: torch.Tensor,       # [N, 225, 2] uint32/int32 (post-move)
        cross_scores: torch.Tensor,     # [N, 225, 2] int16/float (post-move)
        anchors: torch.Tensor,          # [N, 225, 2] uint8/float (post-move)
        newly_placed: torch.Tensor,     # [N, 225] uint8/float
        leave_counts: torch.Tensor,     # [N, 27] uint8/float
        unseen_counts: torch.Tensor,    # [N, 27] uint8/float
        pre_scalars: torch.Tensor,      # [N, >=6] int16/int32/float (pre-move my_sc, opp_sc, bag, opp_rack, consec, turn)
        move_type: torch.Tensor,        # [N] uint8/long (0=place, 1=exch, 2=pass)
        move_score: torch.Tensor,       # [N] int16/int32/float
        tiles_played: torch.Tensor,     # [N] uint8/float
        is_bingo: torch.Tensor,         # [N] uint8/float
        opp_rack: torch.Tensor | None = None,  # [N, 27] uint8/float (ONLY when use_opp_rack=True)
        opp_belief_delta: torch.Tensor | None = None,  # [N, 27] float32 (ONLY when use_opp_belief=True)
        sparse_last_block: bool | None = None,
        static_kv_cutoff: int | None = None,
        static_kv_mode: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return `(wdl_logits [N, 3], spread_pred [N] (norm /100), opp_reply_pred [N] (norm /50) or None)`."""
        x, leave_f, np_mask, lead_after, opp_f = self.embed_tokens(
            board_tiles=board_tiles,
            board_is_blank=board_is_blank,
            cross_sets=cross_sets,
            cross_scores=cross_scores,
            anchors=anchors,
            newly_placed=newly_placed,
            leave_counts=leave_counts,
            unseen_counts=unseen_counts,
            pre_scalars=pre_scalars,
            move_type=move_type,
            move_score=move_score,
            tiles_played=tiles_played,
            is_bingo=is_bingo,
            opp_rack=opp_rack,
            opp_belief_delta=opp_belief_delta,
        )
        eff_static_cut = self.static_kv_cutoff if static_kv_cutoff is None else (None if int(static_kv_cutoff) <= 0 else int(static_kv_cutoff))
        eff_static_mode = self.static_kv_mode if static_kv_mode is None else str(static_kv_mode)
        use_static_kv = (
            (eff_static_cut is not None)
            and (not self.training)
            and (sparse_last_block is not False)
            and (1 <= int(eff_static_cut) < len(self.blocks))
        )
        if use_static_kv and eff_static_mode not in ("streamed", "fused", "live_active"):
            raise ValueError(
                f"Unsupported static_kv_mode {eff_static_mode!r}; expected 'streamed', 'fused', or 'live_active'"
            )
        if (
            use_static_kv
            and (not torch.compiler.is_compiling())
            and (x.device.type == "cpu")
            and int((np_mask > 0).sum(dim=-1).max().item()) > 7
        ):
            use_static_kv = False

        if use_static_kv:
            assert eff_static_cut is not None
            cut = int(eff_static_cut)
            for blk in self.blocks[:cut]:
                x = blk(x)
            x_cut = x  # [N, 253, d] immutable K/V memory across tail blocks
            n, s_len, d = x_cut.shape
            np_w, np_loc = np_mask.topk(7, dim=-1)  # [N, 7]
            np_idx = (1 + np_loc).unsqueeze(-1).expand(n, 7, d)
            q_len = 1 + ALPHABET_SIZE + 7  # 35
            x_q = torch.cat([x_cut[:, :1, :], x_cut[:, 1 + BOARD_SQUARES :, :], x_cut.gather(1, np_idx)], dim=1)

            tail_blocks = self.blocks[cut:]
            n_tail = len(tail_blocks)
            if eff_static_mode == "fused":
                if (
                    self._folded_kv_w is None
                    or self._folded_kv_b is None
                    or self._folded_kv_cutoff != cut
                    or self._folded_kv_w.device != x_cut.device
                    or self._folded_kv_w.dtype != x_cut.dtype
                ):
                    self._build_folded_kv_buffers(cut)
                assert self._folded_kv_w is not None and self._folded_kv_b is not None
                tail_eps = float(tail_blocks[0].ln1.eps)
                x_norm = F.layer_norm(x_cut, (d,), weight=None, bias=None, eps=tail_eps)
                nh = tail_blocks[0].n_heads
                hd = tail_blocks[0].head_dim
                kv_all = F.linear(x_norm, self._folded_kv_w, self._folded_kv_b).view(n, s_len, n_tail, 2, nh, hd)
                for ti, blk in enumerate(tail_blocks):
                    h_q = blk.ln1(x_q)
                    w_q = blk.qkv.weight[:d]
                    b_q = blk.qkv.bias[:d] if blk.qkv.bias is not None else None
                    q = F.linear(h_q, w_q, b_q).view(n, q_len, blk.n_heads, blk.head_dim).transpose(1, 2)
                    k = kv_all[:, :, ti, 0].transpose(1, 2)
                    v = kv_all[:, :, ti, 1].transpose(1, 2)
                    attn = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
                    attn = attn.transpose(1, 2).contiguous().view(n, q_len, d)
                    x_q = x_q + blk.proj(attn)
                    x_q = x_q + blk.fc2(F.gelu(blk.fc1(blk.ln2(x_q))))
            elif eff_static_mode == "live_active":
                # Diagnostic mode: refresh K/V for the 35 active tokens at each tail layer while freezing untouched 218 squares.
                np_active_m = (np_w > 0).unsqueeze(-1)  # [N, 7, 1]
                for blk in tail_blocks:
                    x_ctx = x_cut.clone()
                    x_ctx[:, :1, :] = x_q[:, :1, :]
                    x_ctx[:, 1 + BOARD_SQUARES :, :] = x_q[:, 1 : 1 + ALPHABET_SIZE, :]
                    old_np = x_ctx.gather(1, np_idx)
                    upd_np = torch.where(np_active_m, x_q[:, 1 + ALPHABET_SIZE :, :], old_np)
                    x_ctx.scatter_(1, np_idx, upd_np)
                    h_kv = blk.ln1(x_ctx)
                    h_q = blk.ln1(x_q)
                    w_q = blk.qkv.weight[:d]
                    w_kv = blk.qkv.weight[d:]
                    b_q = blk.qkv.bias[:d] if blk.qkv.bias is not None else None
                    b_kv = blk.qkv.bias[d:] if blk.qkv.bias is not None else None
                    q = F.linear(h_q, w_q, b_q).view(n, q_len, blk.n_heads, blk.head_dim).transpose(1, 2)
                    kv = F.linear(h_kv, w_kv, b_kv).view(n, s_len, 2, blk.n_heads, blk.head_dim)
                    k, v = kv.unbind(dim=2)
                    attn = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0)
                    attn = attn.transpose(1, 2).contiguous().view(n, q_len, d)
                    x_q = x_q + blk.proj(attn)
                    x_q = x_q + blk.fc2(F.gelu(blk.fc1(blk.ln2(x_q))))
            else:
                # Streamed per-layer static K/V (zero stacked KV buffer; identical to sparse_last_block at cut == n_layers - 1)
                for blk in tail_blocks:
                    h_kv = blk.ln1(x_cut)
                    h_q = blk.ln1(x_q)
                    w_q = blk.qkv.weight[:d]
                    w_kv = blk.qkv.weight[d:]
                    b_q = blk.qkv.bias[:d] if blk.qkv.bias is not None else None
                    b_kv = blk.qkv.bias[d:] if blk.qkv.bias is not None else None
                    q = F.linear(h_q, w_q, b_q).view(n, q_len, blk.n_heads, blk.head_dim).transpose(1, 2)
                    kv = F.linear(h_kv, w_kv, b_kv).view(n, s_len, 2, blk.n_heads, blk.head_dim)
                    k, v = kv.unbind(dim=2)
                    attn = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), dropout_p=0.0)
                    attn = attn.transpose(1, 2).contiguous().view(n, q_len, d)
                    x_q = x_q + blk.proj(attn)
                    x_q = x_q + blk.fc2(F.gelu(blk.fc1(blk.ln2(x_q))))

            x_q = self.trunk_ln(x_q)
            cls_out = x_q[:, 0, :]
            tile_out = x_q[:, 1 : 1 + ALPHABET_SIZE, :]
            np_out = x_q[:, 1 + ALPHABET_SIZE :, :]
            leave_denom = leave_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            leave_pool = torch.bmm(leave_f.unsqueeze(1), tile_out).squeeze(1) / leave_denom
            np_denom = np_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            np_pool = (np_w.unsqueeze(-1) * np_out).sum(dim=1) / np_denom
        else:
            for blk in self.blocks[:-1]:
                x = blk(x)

            use_sparse_last = (
                ((not self.training) if sparse_last_block is None else bool(sparse_last_block))
                and (len(self.blocks) > 0)
            )
            # In Scrabble (csrc/magpie_rl.c), newly_placed has <= 7 non-zero squares per move.
            # On CPU (no GPU sync cost), fall back to dense if a synthetic test passes > 7.
            if (
                use_sparse_last
                and (not torch.compiler.is_compiling())
                and (x.device.type == "cpu")
                and int((np_mask > 0).sum(dim=-1).max().item()) > 7
            ):
                use_sparse_last = False

            if use_sparse_last:
                # Exact sparse-readout final block (FP32 exact up to rounding): forward() only reads
                # CLS (1) + tile tokens (27) + newly placed squares (<=7 in Scrabble) = 35 of 253 tokens.
                # Keys/Values still span all 253 tokens; Q, O, and FFN run only on those 35 tokens.
                blk = self.blocks[-1]
                n, s_len, d = x.shape
                np_w, np_loc = np_mask.topk(7, dim=-1)  # [N, 7]
                np_idx = (1 + np_loc).unsqueeze(-1).expand(n, 7, d)

                h_kv = blk.ln1(x)
                x_q = torch.cat([x[:, :1, :], x[:, 1 + BOARD_SQUARES :, :], x.gather(1, np_idx)], dim=1)       # [N, 35, d]
                h_q = torch.cat([h_kv[:, :1, :], h_kv[:, 1 + BOARD_SQUARES :, :], h_kv.gather(1, np_idx)], dim=1)
                q_len = 1 + ALPHABET_SIZE + 7  # 35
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
                tile_out = x_q[:, 1 : 1 + ALPHABET_SIZE, :]
                np_out = x_q[:, 1 + ALPHABET_SIZE :, :]

                leave_denom = leave_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                leave_pool = torch.bmm(leave_f.unsqueeze(1), tile_out).squeeze(1) / leave_denom
                np_denom = np_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                np_pool = (np_w.unsqueeze(-1) * np_out).sum(dim=1) / np_denom
            else:
                if len(self.blocks) > 0:
                    x = self.blocks[-1](x)
                x = self.trunk_ln(x)

                cls_out = x[:, 0, :]                                # [N, d]
                sq_out = x[:, 1 : 1 + BOARD_SQUARES, :]             # [N, 225, d]
                tile_out = x[:, 1 + BOARD_SQUARES :, :]             # [N, 27, d]

                # Leave-weighted contextual tile pooling
                leave_denom = leave_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
                leave_pool = torch.bmm(leave_f.unsqueeze(1), tile_out).squeeze(1) / leave_denom  # [N, d]

                # Newly-placed squares mean pooling (0 for exchange/pass)
                np_denom = np_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
                np_pool = torch.bmm(np_mask.unsqueeze(1), sq_out).squeeze(1) / np_denom  # [N, d]

        h = torch.cat([cls_out, leave_pool, np_pool], dim=-1)
        h_fc1 = self.head_fc1(h)
        if self.opp_pool_proj is not None and opp_f is not None:
            opp_denom = opp_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            opp_pool = torch.bmm(opp_f.unsqueeze(1), tile_out).squeeze(1) / opp_denom
            h_fc1 = h_fc1 + self.opp_pool_proj(opp_pool)
        h = F.gelu(self.head_ln1(h_fc1))
        h = F.gelu(self.head_ln2(self.head_fc2(h)))
        h32 = h.float()

        wdl_logits = F.linear(h32, self.wdl_head.weight.float(), self.wdl_head.bias.float())
        spread_raw = F.linear(
            h32, self.spread_head.weight.float(), self.spread_head.bias.float()
        ).squeeze(-1)
        if self.config.residual_spread:
            spread_pred = (lead_after / 100.0) + spread_raw
        else:
            spread_pred = spread_raw

        opp_pred = None
        if self.opp_reply_score_head is not None:
            opp_pred = F.linear(
                h32,
                self.opp_reply_score_head.weight.float(),
                self.opp_reply_score_head.bias.float(),
            ).squeeze(-1)
        return wdl_logits, spread_pred, opp_pred

    def forward_with_tokens(
        self,
        board_tiles: torch.Tensor,
        board_is_blank: torch.Tensor,
        cross_sets: torch.Tensor,
        cross_scores: torch.Tensor,
        anchors: torch.Tensor,
        newly_placed: torch.Tensor,
        leave_counts: torch.Tensor,
        unseen_counts: torch.Tensor,
        pre_scalars: torch.Tensor,
        move_type: torch.Tensor,
        move_score: torch.Tensor,
        tiles_played: torch.Tensor,
        is_bingo: torch.Tensor,
        opp_belief_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run blind after-state trunk once and return cached tokens + base predictions for late-fusion V_leaf."""
        n = board_tiles.shape[0]
        dtype = self.cls_base.dtype

        bt = board_tiles.reshape(n, BOARD_SQUARES).long()
        bb = board_is_blank.reshape(n, BOARD_SQUARES).to(dtype)
        np_mask = newly_placed.reshape(n, BOARD_SQUARES).to(dtype)
        cs = cross_sets.reshape(n, BOARD_SQUARES, 2).to(torch.int32)
        csc = cross_scores.reshape(n, BOARD_SQUARES, 2).to(dtype) / 30.0
        anc = anchors.reshape(n, BOARD_SQUARES, 2).to(dtype)
        leave_f = leave_counts.reshape(n, ALPHABET_SIZE).to(dtype)
        unseen_f = unseen_counts.reshape(n, ALPHABET_SIZE).to(dtype)

        sc = pre_scalars[:, :6].to(torch.float32)
        my_sc_pre, opp_sc_pre, bag_pre, opp_rack_sz, consec_pre, turn_pre = (
            sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3], sc[:, 4], sc[:, 5]
        )
        mt_l = move_type.reshape(n).long()
        is_place = mt_l == 0
        is_exch = mt_l == 1
        is_pass = mt_l == 2
        m_score = move_score.reshape(n).to(torch.float32)
        t_played = tiles_played.reshape(n).to(torch.float32)
        bingo_f = is_bingo.reshape(n).to(torch.float32)

        my_sc_after = my_sc_pre + m_score
        lead_after = my_sc_after - opp_sc_pre
        tiles_drawn = torch.where(
            is_place,
            torch.minimum(bag_pre, t_played),
            torch.where(is_exch, t_played, torch.zeros_like(t_played)),
        )
        bag_after = torch.where(is_place, (bag_pre - tiles_drawn).clamp(min=0.0), bag_pre)
        leave_total = leave_f.to(torch.float32).sum(dim=-1)
        is_going_out = (is_place & (bag_pre <= 0.5) & (leave_total <= 0.5)).to(torch.float32)
        consec_after = torch.where(is_place, torch.zeros_like(consec_pre), consec_pre + 1.0)
        is_6_zeros = (consec_after >= 6.0).to(torch.float32)
        unseen_pts_bag0 = torch.where(
            bag_pre <= 0.5,
            (unseen_f.to(torch.float32) * self.tile_scores_raw.unsqueeze(0)).sum(dim=-1) / 50.0,
            torch.zeros_like(bag_pre),
        )

        global_feats = torch.stack(
            [
                my_sc_after / 400.0,
                opp_sc_pre / 400.0,
                lead_after / 100.0,
                m_score / 50.0,
                bag_pre / 86.0,
                bag_after / 86.0,
                (bag_after <= 0.5).to(torch.float32),
                (bag_after >= 7.0).to(torch.float32),
                tiles_drawn / 7.0,
                opp_rack_sz / 7.0,
                leave_total / 7.0,
                consec_after / 6.0,
                is_going_out,
                is_6_zeros,
                is_exch.to(torch.float32),
                is_pass.to(torch.float32),
                bingo_f,
                unseen_pts_bag0,
                (turn_pre + 1.0) / 30.0,
            ],
            dim=-1,
        ).to(dtype)
        cls_tok = self.cls_base.expand(n, -1, -1) + self.scalar_proj(global_feats).unsqueeze(1)

        cs_bits = ((cs.unsqueeze(-1) >> self.bit_shifts) & 1).to(dtype)  # [N, 225, 2, 27]
        cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0
        cs_bits_flat = cs_bits.reshape(n, BOARD_SQUARES, 54)
        occupied = (bt > 0).to(dtype)
        sq_feats = torch.cat(
            [bb.unsqueeze(-1), occupied.unsqueeze(-1), np_mask.unsqueeze(-1), anc, csc, cs_bits_flat, cs_pop],
            dim=-1,
        )
        board_tok = (
            self.board_tile_emb(bt)
            + self.bonus_emb(self.bonus_types).unsqueeze(0)
            + self.row_emb(self.sq_rows).unsqueeze(0)
            + self.col_emb(self.sq_cols).unsqueeze(0)
            + self.sq_pos_emb
            + self.sq_feat_proj(sq_feats)
        )
        empty_sq = (bt == 0).to(dtype).view(n, BOARD_SQUARES, 1, 1)
        cs_letters = cs_bits[:, :, :, 1:] * empty_sq  # [N, 225, 2, 26]
        if self.playable_cs_proj is not None:
            cs_any = (cs_letters.sum(dim=-1) > 0.5).to(dtype)
            tile_sc_26 = self.tile_scores_norm[1:].to(dtype).view(1, 1, 1, 26)
            opp_has_bl = (unseen_f[:, 0:1] > 0.5).to(dtype)
            opp_let_av = (unseen_f[:, 1:] > 0.5).to(dtype)
            opp_av_26 = torch.maximum(opp_let_av, opp_has_bl).view(n, 1, 1, 26)
            opp_play_cs = (cs_letters * opp_av_26).reshape(n, BOARD_SQUARES, 52)
            opp_fit_cnt = (
                (cs_letters * unseen_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * unseen_f[:, 0].view(n, 1, 1)
            )
            opp_fit_frac = opp_fit_cnt / unseen_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
            opp_fit_norm = opp_fit_cnt / 20.0
            opp_hook_dead = ((cs_any > 0.5) & (opp_fit_cnt <= 0.5)).to(dtype)
            opp_max_sc = (cs_letters * opp_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)

            my_let_av = (leave_f[:, 1:] > 0.5).to(dtype)
            my_fit_cnt = (
                (cs_letters * leave_f[:, 1:].view(n, 1, 1, 26)).sum(dim=-1)
                + cs_any * leave_f[:, 0].view(n, 1, 1)
            )
            my_fit_frac = my_fit_cnt / leave_f.sum(dim=-1).clamp(min=1.0).view(n, 1, 1)
            my_has_fit = (my_fit_cnt > 0.5).to(dtype)
            my_max_sc = (cs_letters * my_let_av.view(n, 1, 1, 26) * tile_sc_26).amax(dim=-1)
            pcs_feats = torch.cat(
                [opp_play_cs, opp_fit_frac, opp_fit_norm, opp_hook_dead, opp_max_sc, my_fit_frac, my_has_fit, my_max_sc],
                dim=-1,
            )
            board_tok = board_tok + self.playable_cs_proj(pcs_feats)

        init_c = self.tile_init_counts.to(dtype).unsqueeze(0).expand(n, -1)
        t_score = self.tile_scores_norm.to(dtype).unsqueeze(0).expand(n, -1)
        tile_stats = torch.stack(
            [
                leave_f / 7.0,
                (leave_f > 0).to(dtype),
                (leave_f >= 2).to(dtype),
                unseen_f / init_c.clamp(min=1.0),
                unseen_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )
        tile_tok = self.tile_token_emb.expand(n, -1, -1) + self.tile_stat_proj(tile_stats)
        if self.opp_belief_proj is not None and opp_belief_delta is not None:
            ob_f = opp_belief_delta.reshape(n, ALPHABET_SIZE, 1).to(dtype) / 12.0
            tile_tok = tile_tok + self.opp_belief_proj(ob_f)

        x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.trunk_ln(x)

        cls_out = x[:, 0, :]
        sq_out = x[:, 1 : 1 + BOARD_SQUARES, :]
        tile_out = x[:, 1 + BOARD_SQUARES :, :]
        leave_denom = leave_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        leave_pool = torch.bmm(leave_f.unsqueeze(1), tile_out).squeeze(1) / leave_denom
        np_denom = np_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        np_pool = torch.bmm(np_mask.unsqueeze(1), sq_out).squeeze(1) / np_denom
        h = F.gelu(self.head_ln1(self.head_fc1(torch.cat([cls_out, leave_pool, np_pool], dim=-1))))
        h = F.gelu(self.head_ln2(self.head_fc2(h)))
        h32 = h.float()
        wdl_logits = F.linear(h32, self.wdl_head.weight.float(), self.wdl_head.bias.float())
        spread_raw = F.linear(h32, self.spread_head.weight.float(), self.spread_head.bias.float()).squeeze(-1)
        spread_pred = ((lead_after / 100.0) + spread_raw) if self.config.residual_spread else spread_raw
        # Per-square tile-fit mask [N, 225, 27] (blank=any valid cross-set; letters 1..26 = H or V cross-set)
        cs_any_hv = (cs_letters.sum(dim=-1) > 0.5).amax(dim=-1, keepdim=True).to(dtype)  # [N, 225, 1]
        cs_let_hv = cs_letters.amax(dim=-2)  # [N, 225, 26]
        sq_tile_fit = torch.cat([cs_any_hv, cs_let_hv], dim=-1)  # [N, 225, 27]
        return {
            "tokens": x,
            "cls_out": cls_out,
            "sq_out": sq_out,
            "tile_out": tile_out,
            "sq_tile_fit": sq_tile_fit,
            "base_wdl_logits": wdl_logits,
            "base_spread_pred": spread_pred,
            "bag_after": bag_after,
            "unseen_after": unseen_f,
            "leave_counts": leave_f,
        }


class AfterStateRerankerPolicy:
    """Strictly zero-prior 2-stage policy: `ZeroBerryQNet` proposal -> top-K -> `ZeroBerryASNet`."""

    def __init__(
        self,
        ctx: GameContext,
        proposal_policy: NeuralQPolicy,
        as_model: ZeroBerryASNet,
        top_k: int = 8,
        num_threads: int = 20,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
        amp_dtype: torch.dtype | None = None,
        rank_mode: str = "hybrid",
        hybrid_bag_threshold: int = 21,
        tta_transpose: bool = False,
        tie_tol: float = 1e-6,
        seed: int = 0,
        as_batch_size: int | None = None,
        compile_as: bool = False,
        extra_as_models: list[ZeroBerryASNet] | None = None,
        use_ane: bool = True,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if rank_mode not in ("wp", "spread", "hybrid"):
            raise ValueError(f"Unknown rank_mode {rank_mode!r}")
        self.ctx = ctx
        self.proposal_policy = proposal_policy
        self.device = torch.device(device)
        self.as_model = as_model.to(self.device).eval()
        self.extra_as_models = [m.to(self.device).eval() for m in (extra_as_models or [])]
        self.top_k = int(top_k)
        self.use_amp, self.amp_dtype = resolve_amp_dtype(self.device, use_bf16=use_bf16, amp_dtype=amp_dtype)
        # On MPS FP16, pre-casting the trunk to float16 (keeping FP32 output heads) avoids per-step
        # autocast overhead (~1.15x faster, <3e-4 parity vs CPU FP32), and enables hybrid GPU+ANE execution.
        self._ane_runners: list[Any] = []
        self._ane_pool: Any | None = None
        mps_fp16_active = self.device.type == "mps" and self.use_amp and self.amp_dtype == torch.float16
        if mps_fp16_active:
            if use_ane:
                from concurrent.futures import ThreadPoolExecutor
                from zeroberry.models.ane import ANEAfterStateRunner, is_ane_available

                if is_ane_available():
                    for m in (self.as_model, *self.extra_as_models):
                        runner = ANEAfterStateRunner(m)
                        self._ane_runners.append(runner if runner.ready else None)
                    if any(r is not None for r in self._ane_runners):
                        self._ane_pool = ThreadPoolExecutor(max_workers=1)
            for m in (self.as_model, *self.extra_as_models):
                if m.cls_base.dtype != torch.float16:
                    m.half()
                    for head_name in ("wdl_head", "spread_head", "opp_reply_score_head"):
                        sub = getattr(m, head_name, None)
                        if sub is not None:
                            sub.float()
            self.use_amp = False
        self._has_ane = any(r is not None for r in self._ane_runners)
        self.use_bf16 = self.use_amp and self.amp_dtype == torch.bfloat16
        self.rank_mode = str(rank_mode)
        self.hybrid_bag_threshold = int(hybrid_bag_threshold)
        self.tta_transpose = bool(tta_transpose)
        self.tie_tol = float(tie_tol)
        if as_batch_size is None:
            # On MPS, keep GPU sub-batches <= 128 to avoid the >128 cache-spill cliff (+26% at bs>=192);
            # with hybrid ANE+GPU active, 256 splits cleanly into 144 ANE + 112 GPU (~2.1x faster).
            if self.device.type == "mps":
                self.as_batch_size = 256 if self._has_ane else 128
            else:
                self.as_batch_size = 1024
        else:
            self.as_batch_size = int(as_batch_size)
        self._rng = np.random.default_rng(seed)
        self._sq_perm = get_transpose_sq_perm(self.device)
        self._pool = AfterstatePool(ctx, num_threads=num_threads, initial_capacity=max(4096, top_k * 256))
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            # Avoid cuDNN 9.x per-batch-size FMHA JIT stalls (~350ms per unseen B on H100) while using faster FlashAttention2
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
        self._compile_as = bool(compile_as)
        self._static_kv_fwds: dict[tuple[int, int, str], Any] = {}
        if compile_as and self.device.type == "cuda":
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            self._as_forward = _wrap_cuda_batch_bucket(torch.compile(self.as_model, dynamic=True))
            self._extra_as_forwards = [
                _wrap_cuda_batch_bucket(torch.compile(m, dynamic=True)) for m in self.extra_as_models
            ]
        else:
            self._as_forward = self.as_model
            self._extra_as_forwards = list(self.extra_as_models)

    def _get_static_kv_fwd(self, idx_m: int, cutoff: int, mode: str) -> Any:
        key = (int(idx_m), int(cutoff), str(mode))
        fwd = self._static_kv_fwds.get(key)
        if fwd is not None:
            return fwd
        base_m = self.as_model if idx_m == 0 else self.extra_as_models[idx_m - 1]
        if mode == "fused":
            base_m._build_folded_kv_buffers(int(cutoff))

        class _StaticKVView(nn.Module):
            def __init__(self, m: ZeroBerryASNet, c: int, md: str) -> None:
                super().__init__()
                self.m = m
                self.c = c
                self.md = md

            def forward(self, *args: Any, **kwargs: Any) -> Any:
                return self.m(*args, static_kv_cutoff=self.c, static_kv_mode=self.md, **kwargs)

        # Do NOT call view.eval() here: it invokes base_m.train(False) -> invalidate_eval_caches(),
        # which would immediately wipe the folded K/V buffers pre-built above!
        view = _StaticKVView(base_m, int(cutoff), str(mode))
        view.training = False
        if self._compile_as and self.device.type == "cuda":
            fwd = _wrap_cuda_batch_bucket(torch.compile(view, dynamic=True))
        else:
            fwd = view
        self._static_kv_fwds[key] = fwd
        return fwd

    def _eval_as_batch(
        self,
        bt_t: torch.Tensor,
        bb_t: torch.Tensor,
        cs_t: torch.Tensor,
        csc_t: torch.Tensor,
        anc_t: torch.Tensor,
        np_t: torch.Tensor,
        lv_t: torch.Tensor,
        un_t: torch.Tensor,
        sc_t: torch.Tensor,
        mt_t: torch.Tensor,
        ms_t: torch.Tensor,
        tp_t: torch.Tensor,
        bg_t: torch.Tensor,
        *,
        fast_single: bool = False,
        model_idx: int | None = None,
        exclude_model_idx: int | None = None,
        opp_rack_t: torch.Tensor | None = None,
        opp_belief_delta_t: torch.Tensor | None = None,
        static_kv_cutoff: int | None = None,
        static_kv_mode: str = "streamed",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run primary + optional ensemble AS models (and optional TTA transpose), returning `(probs, sp_norm)`.

        When `fast_single=True`, evaluates ONLY the primary AS model (or `model_idx` if provided) without TTA.
        When `exclude_model_idx` is set (and ensemble has >1 model), excludes that model for clean double-estimation.
        """
        all_fwds = [self._as_forward, *self._extra_as_forwards]
        all_models = [self.as_model, *self.extra_as_models]
        if model_idx is not None and 0 <= int(model_idx) < len(all_fwds):
            idxs = [int(model_idx)]
            use_tta = (not fast_single) and self.tta_transpose
        elif fast_single:
            idxs = [0]
            use_tta = False
        elif (
            exclude_model_idx is not None
            and len(all_fwds) > 1
            and 0 <= int(exclude_model_idx) < len(all_fwds)
        ):
            idxs = [i for i in range(len(all_fwds)) if i != int(exclude_model_idx)]
            use_tta = self.tta_transpose
        else:
            idxs = list(range(len(all_fwds)))
            use_tta = self.tta_transpose
        def _run_one_view(
            idx_m: int,
            v_bt: torch.Tensor,
            v_bb: torch.Tensor,
            v_cs: torch.Tensor,
            v_csc: torch.Tensor,
            v_anc: torch.Tensor,
            v_np: torch.Tensor,
            v_lv: torch.Tensor = lv_t,
            v_un: torch.Tensor = un_t,
            v_sc: torch.Tensor = sc_t,
            v_mt: torch.Tensor = mt_t,
            v_ms: torch.Tensor = ms_t,
            v_tp: torch.Tensor = tp_t,
            v_bg: torch.Tensor = bg_t,
            v_ob: torch.Tensor | None = opp_belief_delta_t,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            mod = all_models[idx_m]
            if (
                static_kv_cutoff is not None
                and 1 <= int(static_kv_cutoff) < len(mod.blocks)
            ):
                fwd = self._get_static_kv_fwd(idx_m, int(static_kv_cutoff), str(static_kv_mode))
            else:
                fwd = all_fwds[idx_m]
            needs_or = bool(mod.config.use_opp_rack)
            needs_ob = bool(mod.config.use_opp_belief)
            runner = None if static_kv_cutoff is not None else (self._ane_runners[idx_m] if idx_m < len(self._ane_runners) else None)
            n_cur = int(v_bt.shape[0])

            if runner is not None and (not needs_or) and n_cur >= 16:
                bs_ane = runner.bs
                ane_frac = 0.56 if int(mod.config.d_model) <= 160 else 0.57
                max_ane = ((n_cur - 1) // bs_ane) * bs_ane
                n_ane = int(round(n_cur * ane_frac / bs_ane)) * bs_ane
                n_ane = max(bs_ane, min(max_ane, n_ane))
                if n_ane >= bs_ane and (n_cur - n_ane) >= 1:
                    def _prep_ane_slice(s_lo: int, s_hi: int) -> tuple[Any, np.ndarray | None]:
                        n_sl = s_hi - s_lo
                        ob_sl = v_ob[s_lo:s_hi] if (needs_ob and v_ob is not None) else None
                        x_tok, lv_f, np_m, lead_a, _ = mod.embed_tokens(
                            v_bt[s_lo:s_hi], v_bb[s_lo:s_hi], v_cs[s_lo:s_hi], v_csc[s_lo:s_hi],
                            v_anc[s_lo:s_hi], v_np[s_lo:s_hi], v_lv[s_lo:s_hi], v_un[s_lo:s_hi],
                            v_sc[s_lo:s_hi], v_mt[s_lo:s_hi], v_ms[s_lo:s_hi], v_tp[s_lo:s_hi], v_bg[s_lo:s_hi],
                            opp_belief_delta=ob_sl,
                        )
                        lw_t = (lv_f / lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
                        tok_np = x_tok.detach().transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy()
                        lw_np = lw_t.detach().contiguous().to(torch.float16).cpu().numpy()
                        lead_sl = lead_a.detach().float().cpu().numpy() if runner.residual_spread else None
                        if getattr(runner, "sparse_q35", False):
                            np_w, np_loc = np_m.topk(7, dim=-1)
                            np_denom = np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
                            np_w7_t = (np_w / np_denom).unsqueeze(-1)
                            # Always select a valid board token in every slot (1.0) so FP16 LayerNorm
                            # never sees an all-zero vector; unused slots have 0.0 weight in np_w7_t.
                            np_sel_t = torch.zeros((n_sl, BOARD_SQUARES, 7), dtype=torch.float16, device=np_m.device)
                            np_sel_t.scatter_(1, np_loc.unsqueeze(1), 1.0)
                            np_sel_np = np_sel_t.detach().contiguous().cpu().numpy()
                            np_w7_np = np_w7_t.detach().contiguous().to(torch.float16).cpu().numpy()
                            return (
                                lambda t=tok_np, l=lw_np, s=np_sel_np, w=np_w7_np: runner.predict_sparse_batches(t, l, s, w),
                                lead_sl,
                            )
                        nw_t = (np_m / np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
                        nw_np = nw_t.detach().contiguous().to(torch.float16).cpu().numpy()
                        return (
                            lambda t=tok_np, l=lw_np, w=nw_np: runner.predict_batches(t, l, w),
                            lead_sl,
                        )

                    # 1. Pipeline ANE embed+launch: kick off first 32 items immediately so ANE runs
                    #    while MPS embeds the remainder of the ANE slice (saves ~4-6 ms bubble!).
                    ane_futs: list[Any] = []
                    lead_parts: list[np.ndarray] = []
                    ane_box: list[Any] = []
                    ane_err: list[BaseException] = []
                    th = None
                    ane_ok = False
                    try:
                        if self._ane_pool is not None and n_ane > 4 * bs_ane:
                            n_ane1 = 4 * bs_ane
                            call1, lead1 = _prep_ane_slice(0, n_ane1)
                            ane_futs.append(self._ane_pool.submit(call1))
                            if lead1 is not None:
                                lead_parts.append(lead1)
                            call2, lead2 = _prep_ane_slice(n_ane1, n_ane)
                            ane_futs.append(self._ane_pool.submit(call2))
                            if lead2 is not None:
                                lead_parts.append(lead2)
                        else:
                            call_all, lead_all = _prep_ane_slice(0, n_ane)
                            if lead_all is not None:
                                lead_parts.append(lead_all)
                            if self._ane_pool is not None:
                                ane_futs.append(self._ane_pool.submit(call_all))
                            else:
                                ane_futs.append(call_all)

                        if self._ane_pool is None:
                            import threading

                            def _ane_fn() -> None:
                                try:
                                    ane_box.append(ane_futs[0]())
                                except BaseException as exc:
                                    ane_err.append(exc)

                            th = threading.Thread(target=_ane_fn)
                            th.start()
                        # 2. Run MPS GPU slice concurrently (chunked at <=128 to avoid MPS >128 cliff)
                        mps_w_parts: list[torch.Tensor] = []
                        mps_s_parts: list[torch.Tensor] = []
                        for ms_s in range(n_ane, n_cur, 128):
                            ms_e = min(ms_s + 128, n_cur)
                            if needs_ob and v_ob is not None:
                                w_m, s_m, _ = fwd(
                                    v_bt[ms_s:ms_e], v_bb[ms_s:ms_e], v_cs[ms_s:ms_e],
                                    v_csc[ms_s:ms_e], v_anc[ms_s:ms_e], v_np[ms_s:ms_e],
                                    v_lv[ms_s:ms_e], v_un[ms_s:ms_e], v_sc[ms_s:ms_e],
                                    v_mt[ms_s:ms_e], v_ms[ms_s:ms_e], v_tp[ms_s:ms_e], v_bg[ms_s:ms_e],
                                    opp_belief_delta=v_ob[ms_s:ms_e],
                                )
                            else:
                                w_m, s_m, _ = fwd(
                                    v_bt[ms_s:ms_e], v_bb[ms_s:ms_e], v_cs[ms_s:ms_e],
                                    v_csc[ms_s:ms_e], v_anc[ms_s:ms_e], v_np[ms_s:ms_e],
                                    v_lv[ms_s:ms_e], v_un[ms_s:ms_e], v_sc[ms_s:ms_e],
                                    v_mt[ms_s:ms_e], v_ms[ms_s:ms_e], v_tp[ms_s:ms_e], v_bg[ms_s:ms_e],
                                )
                            mps_w_parts.append(w_m)
                            mps_s_parts.append(s_m)
                        w_mps = mps_w_parts[0] if len(mps_w_parts) == 1 else torch.cat(mps_w_parts, dim=0)
                        s_mps = mps_s_parts[0] if len(mps_s_parts) == 1 else torch.cat(mps_s_parts, dim=0)
                        p_mps = torch.softmax(w_mps.float(), dim=-1)
                        sp_mps = s_mps.float()
                        if hasattr(torch.mps, "commit"):
                            torch.mps.commit()
                        ane_ok = True
                    finally:
                        if th is not None:
                            th.join()
                        if (not ane_ok) and self._ane_pool is not None:
                            for fut in ane_futs:
                                fut.cancel()
                            for fut in ane_futs:
                                if not fut.cancelled():
                                    try:
                                        fut.result()
                                    except Exception:
                                        pass
                    if self._ane_pool is not None:
                        if len(ane_futs) == 1:
                            w_ane_np, sp_ane_np = ane_futs[0].result()
                        else:
                            res_list = [f.result() for f in ane_futs]
                            w_ane_np = np.concatenate([r[0] for r in res_list], axis=0)
                            sp_ane_np = np.concatenate([r[1] for r in res_list], axis=0)
                    else:
                        if ane_err:
                            raise ane_err[0]
                        w_ane_np, sp_ane_np = ane_box[0]
                    if lead_parts:
                        lead_np = lead_parts[0] if len(lead_parts) == 1 else np.concatenate(lead_parts, axis=0)
                        sp_ane_np = (lead_np / 100.0) + sp_ane_np
                    p_ane = torch.softmax(torch.from_numpy(w_ane_np).to(self.device).float(), dim=-1)
                    sp_ane = torch.from_numpy(sp_ane_np).to(self.device).float()
                    return torch.cat([p_ane, p_mps], dim=0), torch.cat([sp_ane, sp_mps], dim=0)

            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                if needs_ob and v_ob is not None:
                    w_log, sp_norm, _ = fwd(
                        v_bt, v_bb, v_cs, v_csc, v_anc, v_np, v_lv, v_un, v_sc, v_mt, v_ms, v_tp, v_bg,
                        opp_rack=(opp_rack_t if needs_or else None),
                        opp_belief_delta=v_ob,
                    )
                elif needs_or and opp_rack_t is not None:
                    w_log, sp_norm, _ = fwd(
                        v_bt, v_bb, v_cs, v_csc, v_anc, v_np, v_lv, v_un, v_sc, v_mt, v_ms, v_tp, v_bg,
                        opp_rack_t,
                    )
                else:
                    w_log, sp_norm, _ = fwd(
                        v_bt, v_bb, v_cs, v_csc, v_anc, v_np, v_lv, v_un, v_sc, v_mt, v_ms, v_tp, v_bg
                    )
            return torch.softmax(w_log.float(), dim=-1), sp_norm.float()

        def _run_ensemble_view(
            v_bt: torch.Tensor,
            v_bb: torch.Tensor,
            v_cs: torch.Tensor,
            v_csc: torch.Tensor,
            v_anc: torch.Tensor,
            v_np: torch.Tensor,
            v_lv: torch.Tensor = lv_t,
            v_un: torch.Tensor = un_t,
            v_sc: torch.Tensor = sc_t,
            v_mt: torch.Tensor = mt_t,
            v_ms: torch.Tensor = ms_t,
            v_tp: torch.Tensor = tp_t,
            v_bg: torch.Tensor = bg_t,
            v_ob: torch.Tensor | None = opp_belief_delta_t,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            """Pipeline ANE and MPS across all models in `idxs` with a single barrier at the end."""
            if len(idxs) <= 1 or self._ane_pool is None or static_kv_cutoff is not None:
                return None
            n_cur = int(v_bt.shape[0])
            runners_e = []
            for idx_m in idxs:
                mod = all_models[idx_m]
                r = self._ane_runners[idx_m] if idx_m < len(self._ane_runners) else None
                if r is None or bool(mod.config.use_opp_rack):
                    return None
                runners_e.append(r)
            bs_ane = runners_e[0].bs
            if any(r.bs != bs_ane for r in runners_e) or n_cur < bs_ane:
                return None

            n_models = len(idxs)
            ane_frac = 0.59 if int(all_models[idxs[0]].config.d_model) <= 160 else 0.57
            n_tot = n_models * n_cur
            target_ane_tot = int(round(n_tot * ane_frac / bs_ane)) * bs_ane
            max_per = (n_cur // bs_ane) * bs_ane
            if max_per == 0:
                return None
            target_ane_tot = max(bs_ane, min(n_models * max_per, target_ane_tot))
            # Leave at least 1 item on MPS across the ensemble when possible
            if target_ane_tot >= n_tot and target_ane_tot >= bs_ane:
                target_ane_tot -= bs_ane

            # Distribute target_ane_tot evenly in multiples of bs_ane across models
            tot_b = target_ane_tot // bs_ane
            base_b, rem_b = divmod(tot_b, n_models)
            n_ane_list = [min(max_per, (base_b + (1 if k < rem_b else 0)) * bs_ane) for k in range(n_models)]

            def _prep_slice(idx_m: int, runner: Any, s_lo: int, s_hi: int) -> tuple[Any, np.ndarray | None]:
                mod = all_models[idx_m]
                n_sl = s_hi - s_lo
                ob_sl = v_ob[s_lo:s_hi] if (bool(mod.config.use_opp_belief) and v_ob is not None) else None
                x_tok, lv_f, np_m, lead_a, _ = mod.embed_tokens(
                    v_bt[s_lo:s_hi], v_bb[s_lo:s_hi], v_cs[s_lo:s_hi], v_csc[s_lo:s_hi],
                    v_anc[s_lo:s_hi], v_np[s_lo:s_hi], v_lv[s_lo:s_hi], v_un[s_lo:s_hi],
                    v_sc[s_lo:s_hi], v_mt[s_lo:s_hi], v_ms[s_lo:s_hi], v_tp[s_lo:s_hi], v_bg[s_lo:s_hi],
                    opp_belief_delta=ob_sl,
                )
                lw_t = (lv_f / lv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
                tok_np = x_tok.detach().transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy()
                lw_np = lw_t.detach().contiguous().to(torch.float16).cpu().numpy()
                lead_sl = lead_a.detach().float().cpu().numpy() if runner.residual_spread else None
                if getattr(runner, "sparse_q35", False):
                    np_w, np_loc = np_m.topk(7, dim=-1)
                    np_denom = np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
                    np_w7_t = (np_w / np_denom).unsqueeze(-1)
                    np_sel_t = torch.zeros((n_sl, BOARD_SQUARES, 7), dtype=torch.float16, device=np_m.device)
                    np_sel_t.scatter_(1, np_loc.unsqueeze(1), 1.0)
                    np_sel_np = np_sel_t.detach().contiguous().cpu().numpy()
                    np_w7_np = np_w7_t.detach().contiguous().to(torch.float16).cpu().numpy()
                    return (
                        lambda r=runner, t=tok_np, l=lw_np, s=np_sel_np, w=np_w7_np: r.predict_sparse_batches(t, l, s, w),
                        lead_sl,
                    )
                nw_t = (np_m / np_m.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
                nw_np = nw_t.detach().contiguous().to(torch.float16).cpu().numpy()
                return (
                    lambda r=runner, t=tok_np, l=lw_np, w=nw_np: r.predict_batches(t, l, w),
                    lead_sl,
                )

            # 1. Embed & submit all ANE slices (first 32 items of model 0 launch immediately!)
            per_model_jobs: list[tuple[list[Any], list[np.ndarray]]] = []
            per_model_mps: list[tuple[torch.Tensor, torch.Tensor] | None] = []
            ens_ok = False
            try:
                for k, (idx_m, runner, n_ane_i) in enumerate(zip(idxs, runners_e, n_ane_list)):
                    futs_i: list[Any] = []
                    leads_i: list[np.ndarray] = []
                    per_model_jobs.append((futs_i, leads_i))
                    if n_ane_i > 0:
                        if k == 0 and n_ane_i > 4 * bs_ane:
                            n1 = 4 * bs_ane
                            c1, l1 = _prep_slice(idx_m, runner, 0, n1)
                            futs_i.append(self._ane_pool.submit(c1))
                            if l1 is not None:
                                leads_i.append(l1)
                            c2, l2 = _prep_slice(idx_m, runner, n1, n_ane_i)
                            futs_i.append(self._ane_pool.submit(c2))
                            if l2 is not None:
                                leads_i.append(l2)
                        else:
                            ca, la = _prep_slice(idx_m, runner, 0, n_ane_i)
                            futs_i.append(self._ane_pool.submit(ca))
                            if la is not None:
                                leads_i.append(la)

                # 2. Run MPS GPU slices for ALL ensemble models back-to-back while ANE drains its queue
                for idx_m, n_ane_i in zip(idxs, n_ane_list):
                    if n_ane_i >= n_cur:
                        per_model_mps.append(None)
                        continue
                    fwd = all_fwds[idx_m]
                    needs_ob = bool(all_models[idx_m].config.use_opp_belief)
                    w_parts: list[torch.Tensor] = []
                    s_parts: list[torch.Tensor] = []
                    for ms_s in range(n_ane_i, n_cur, 128):
                        ms_e = min(ms_s + 128, n_cur)
                        if needs_ob and v_ob is not None:
                            w_m, s_m, _ = fwd(
                                v_bt[ms_s:ms_e], v_bb[ms_s:ms_e], v_cs[ms_s:ms_e],
                                v_csc[ms_s:ms_e], v_anc[ms_s:ms_e], v_np[ms_s:ms_e],
                                v_lv[ms_s:ms_e], v_un[ms_s:ms_e], v_sc[ms_s:ms_e],
                                v_mt[ms_s:ms_e], v_ms[ms_s:ms_e], v_tp[ms_s:ms_e], v_bg[ms_s:ms_e],
                                opp_belief_delta=v_ob[ms_s:ms_e],
                            )
                        else:
                            w_m, s_m, _ = fwd(
                                v_bt[ms_s:ms_e], v_bb[ms_s:ms_e], v_cs[ms_s:ms_e],
                                v_csc[ms_s:ms_e], v_anc[ms_s:ms_e], v_np[ms_s:ms_e],
                                v_lv[ms_s:ms_e], v_un[ms_s:ms_e], v_sc[ms_s:ms_e],
                                v_mt[ms_s:ms_e], v_ms[ms_s:ms_e], v_tp[ms_s:ms_e], v_bg[ms_s:ms_e],
                            )
                        w_parts.append(w_m)
                        s_parts.append(s_m)
                    w_mps = w_parts[0] if len(w_parts) == 1 else torch.cat(w_parts, dim=0)
                    s_mps = s_parts[0] if len(s_parts) == 1 else torch.cat(s_parts, dim=0)
                    per_model_mps.append((torch.softmax(w_mps.float(), dim=-1), s_mps.float()))
                    if hasattr(torch.mps, "commit"):
                        torch.mps.commit()
                ens_ok = True
            finally:
                if not ens_ok:
                    for futs_i, _ in per_model_jobs:
                        for fut in futs_i:
                            fut.cancel()
                    for futs_i, _ in per_model_jobs:
                        for fut in futs_i:
                            if not fut.cancelled():
                                try:
                                    fut.result()
                                except Exception:
                                    pass

            # 3. Collect all ANE results ONCE and accumulate across ensemble
            p_sum: torch.Tensor | None = None
            s_sum: torch.Tensor | None = None
            for (futs_i, leads_i), mps_pair in zip(per_model_jobs, per_model_mps):
                if futs_i:
                    if len(futs_i) == 1:
                        w_np, sp_np = futs_i[0].result()
                    else:
                        rs = [f.result() for f in futs_i]
                        w_np = np.concatenate([r[0] for r in rs], axis=0)
                        sp_np = np.concatenate([r[1] for r in rs], axis=0)
                    if leads_i:
                        ld_np = leads_i[0] if len(leads_i) == 1 else np.concatenate(leads_i, axis=0)
                        sp_np = (ld_np / 100.0) + sp_np
                    p_ane = torch.softmax(torch.from_numpy(w_np).to(self.device).float(), dim=-1)
                    sp_ane = torch.from_numpy(sp_np).to(self.device).float()
                    if mps_pair is not None:
                        pm = torch.cat([p_ane, mps_pair[0]], dim=0)
                        sm = torch.cat([sp_ane, mps_pair[1]], dim=0)
                    else:
                        pm, sm = p_ane, sp_ane
                else:
                    assert mps_pair is not None
                    pm, sm = mps_pair
                p_sum = pm if p_sum is None else (p_sum + pm)
                s_sum = sm if s_sum is None else (s_sum + sm)
            assert p_sum is not None and s_sum is not None
            return p_sum, s_sum

        probs_acc: torch.Tensor | None = None
        sp_acc: torch.Tensor | None = None
        n_views = 0
        n_in = int(bt_t.shape[0])
        perm = self._sq_perm
        can_fuse_tta = (
            use_tta
            and self._has_ane
            and n_in <= 128
            and (opp_rack_t is None)
        )
        if can_fuse_tta:
            bt_2 = torch.cat([bt_t, bt_t[:, perm]], dim=0)
            bb_2 = torch.cat([bb_t, bb_t[:, perm]], dim=0)
            cs_2 = torch.cat([cs_t, cs_t[:, perm].flip(-1)], dim=0)
            csc_2 = torch.cat([csc_t, csc_t[:, perm].flip(-1)], dim=0)
            anc_2 = torch.cat([anc_t, anc_t[:, perm].flip(-1)], dim=0)
            np_2 = torch.cat([np_t, np_t[:, perm]], dim=0)
            lv_2 = torch.cat([lv_t, lv_t], dim=0)
            un_2 = torch.cat([un_t, un_t], dim=0)
            sc_2 = torch.cat([sc_t, sc_t], dim=0)
            mt_2 = torch.cat([mt_t, mt_t], dim=0)
            ms_2 = torch.cat([ms_t, ms_t], dim=0)
            tp_2 = torch.cat([tp_t, tp_t], dim=0)
            bg_2 = torch.cat([bg_t, bg_t], dim=0)
            ob_2 = torch.cat([opp_belief_delta_t, opp_belief_delta_t], dim=0) if opp_belief_delta_t is not None else None
            ens_res = _run_ensemble_view(
                bt_2, bb_2, cs_2, csc_2, anc_2, np_2,
                lv_2, un_2, sc_2, mt_2, ms_2, tp_2, bg_2, ob_2,
            )
            if ens_res is not None:
                p2, s2 = ens_res
                probs_acc = p2[:n_in] + p2[n_in:]
                sp_acc = s2[:n_in] + s2[n_in:]
                n_views += 2 * len(idxs)
            else:
                for idx_m in idxs:
                    p2, s2 = _run_one_view(
                        idx_m, bt_2, bb_2, cs_2, csc_2, anc_2, np_2,
                        lv_2, un_2, sc_2, mt_2, ms_2, tp_2, bg_2, ob_2,
                    )
                    pm = p2[:n_in] + p2[n_in:]
                    sm = s2[:n_in] + s2[n_in:]
                    probs_acc = pm if probs_acc is None else (probs_acc + pm)
                    sp_acc = sm if sp_acc is None else (sp_acc + sm)
                    n_views += 2
        else:
            ens_res = _run_ensemble_view(bt_t, bb_t, cs_t, csc_t, anc_t, np_t)
            if ens_res is not None:
                probs_acc, sp_acc = ens_res
                n_views += len(idxs)
                if use_tta:
                    ens_t = _run_ensemble_view(
                        bt_t[:, perm],
                        bb_t[:, perm],
                        cs_t[:, perm].flip(-1),
                        csc_t[:, perm].flip(-1),
                        anc_t[:, perm].flip(-1),
                        np_t[:, perm],
                    )
                    assert ens_t is not None
                    probs_acc = probs_acc + ens_t[0]
                    sp_acc = sp_acc + ens_t[1]
                    n_views += len(idxs)
            else:
                for idx_m in idxs:
                    p, s = _run_one_view(idx_m, bt_t, bb_t, cs_t, csc_t, anc_t, np_t)
                    probs_acc = p if probs_acc is None else (probs_acc + p)
                    sp_acc = s if sp_acc is None else (sp_acc + s)
                    n_views += 1
                    if use_tta:
                        p_t, s_t = _run_one_view(
                            idx_m,
                            bt_t[:, perm],
                            bb_t[:, perm],
                            cs_t[:, perm].flip(-1),
                            csc_t[:, perm].flip(-1),
                            anc_t[:, perm].flip(-1),
                            np_t[:, perm],
                        )
                        probs_acc = probs_acc + p_t
                        sp_acc = sp_acc + s_t
                        n_views += 1
        assert probs_acc is not None and sp_acc is not None
        inv = 1.0 / float(n_views)
        return probs_acc * inv, sp_acc * inv

    def close(self) -> None:
        if getattr(self, "_ane_pool", None) is not None:
            self._ane_pool.shutdown(wait=True)
            self._ane_pool = None
        for r in getattr(self, "_ane_runners", ()):
            if r is not None:
                r.close()
        self._ane_runners = []
        if getattr(self, "_pool", None) is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> AfterStateRerankerPolicy:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @classmethod
    def from_checkpoints(
        cls,
        proposal_ckpt: str | Path,
        as_ckpt: str | Path,
        ctx: GameContext,
        top_k: int = 8,
        num_threads: int = 20,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
        amp_dtype: torch.dtype | None = None,
        rank_mode: str = "hybrid",
        hybrid_bag_threshold: int = 21,
        tta_transpose: bool = False,
        seed: int = 0,
        compile_models: bool = False,
        extra_as_ckpts: list[str | Path] | None = None,
        proposal_policy: NeuralQPolicy | None = None,
        coarse_head_ckpt: str | Path | None = None,
        coarse_filter_k: int = 0,
        use_ane: bool = True,
    ) -> AfterStateRerankerPolicy:
        prop = (
            proposal_policy
            if proposal_policy is not None
            else NeuralQPolicy.from_checkpoint(
                proposal_ckpt,
                ctx=ctx,
                device=device,
                use_bf16=use_bf16,
                amp_dtype=amp_dtype,
                rank_mode=rank_mode,
                hybrid_bag_threshold=hybrid_bag_threshold,
                seed=seed + 13,
                compile_model=compile_models,
                coarse_head_ckpt=coarse_head_ckpt,
                coarse_filter_k=coarse_filter_k,
            )
        )
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)

        def _load_as_one(ckpt_p: str | Path) -> ZeroBerryASNet:
            pl = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            c = AfterstateModelConfig.from_dict(pl["model_config"])
            m = ZeroBerryASNet(
                config=c,
                bonus_types=bonus_types,
                tile_counts=ctx.tile_counts,
                tile_scores=ctx.tile_scores,
            )
            m.load_state_dict(pl["model_state_dict"])
            return m

        as_model = _load_as_one(as_ckpt)
        extra_models = [_load_as_one(p) for p in (extra_as_ckpts or [])]
        return cls(
            ctx=ctx,
            proposal_policy=prop,
            as_model=as_model,
            top_k=top_k,
            num_threads=num_threads,
            device=device,
            use_bf16=use_bf16,
            amp_dtype=amp_dtype,
            rank_mode=rank_mode,
            hybrid_bag_threshold=hybrid_bag_threshold,
            tta_transpose=tta_transpose,
            seed=seed,
            compile_as=compile_models,
            extra_as_models=extra_models,
            use_ane=use_ane,
        )

    @torch.inference_mode()
    def score_top_k(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_mask: np.ndarray,
        top_k: int | None = None,
        *,
        q_early_exit_wp_gap: float = 0.0,
        q_decided_wp_thresh: float = 0.99,
        force_include_local: np.ndarray | None = None,
        include_per_tp_k: int = 0,
        fast_single: bool = False,
        model_idx: int | None = None,
        proposal_policy: Any | None = None,
        chunk_cb: Any | None = None,
        use_coarse_filter: bool = False,
        opp_belief_delta: np.ndarray | None = None,
        static_kv_cutoff: int | None = None,
        static_kv_mode: str = "streamed",
        precomputed_q: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score up to `top_k` Q-proposed candidates per live env with `ZeroBerryASNet`.

        Returns `(live_envs [L], cand_local [L, K_out], cand_wp [L, K_out], cand_sp [L, K_out], num_cands [L])`,
        with each row sorted descending by `rank_score` (or `sp` in spread/hybrid-early mode).
        If `L == 1` and `q_early_exit_wp_gap > 0`, returns Q's top-1 move immediately without
        running AS whenever Q is already decided or leads #2 by `>= q_early_exit_wp_gap`.
        """
        K = int(self.top_k if top_k is None else top_k)
        extra_k = int(force_include_local.size) if force_include_local is not None else 0
        tp_extra = (14 * int(include_per_tp_k) + 1) if include_per_tp_k > 0 else 0
        K_out = K + extra_k + tp_extra
        live_envs = np.flatnonzero(live_mask).astype(np.int32)
        L = int(live_envs.size)
        cand_local = np.full((L, K_out), -1, dtype=np.int32)
        cand_wp = np.zeros((L, K_out), dtype=np.float32)
        cand_sp = np.zeros((L, K_out), dtype=np.float32)
        num_cands = np.zeros((L,), dtype=np.int32)
        if L == 0:
            return live_envs, cand_local, cand_wp, cand_sp, num_cands

        offsets = csr.move_offsets
        env_counts = offsets[live_envs + 1] - offsets[live_envs]
        max_n_leg = int(env_counts.max()) if L > 0 else 0
        if max_n_leg == 0:
            return live_envs, cand_local, cand_wp, cand_sp, num_cands

        # Fast path: when every live env already has <= K legal moves and no Q early-exit /
        # per-tp quota is requested, ALL legal moves are selected so Q proposal scoring is a no-op!
        skip_q = (
            precomputed_q is None
            and max_n_leg <= K
            and q_early_exit_wp_gap <= 0.0
            and include_per_tp_k == 0
        )

        if skip_q:
            cand_flat_list: list[np.ndarray] = []
            cand_local_list: list[np.ndarray] = []
            cand_parent_ci: list[np.ndarray] = []
            cand_counts = np.zeros((L,), dtype=np.int32)
            for ci, env_i in enumerate(live_envs):
                lo = int(offsets[env_i])
                hi = int(offsets[env_i + 1])
                n = hi - lo
                if n <= 0:
                    continue
                loc_arr = np.arange(n, dtype=np.int32)
                cand_local_list.append(loc_arr)
                cand_flat_list.append(loc_arr + lo)
                cand_parent_ci.append(np.full((n,), ci, dtype=np.int32))
                cand_counts[ci] = n
        else:
            prop_pol = self.proposal_policy if proposal_policy is None else proposal_policy
            if precomputed_q is not None:
                rank_t, wp_t, sp_pts_t, ei_compact, valid_mask = precomputed_q
            else:
                can_coarse = (
                    bool(use_coarse_filter)
                    and (include_per_tp_k == 0)
                    and (force_include_local is None)
                    and (q_early_exit_wp_gap <= 0.0)
                )
                rank_t, wp_t, sp_pts_t, _, ei_compact, valid_mask = (
                    prop_pol._score_csr_tensors_with_probs(
                        obs, csr, live_envs,
                        use_coarse_filter=can_coarse,
                        min_coarse_k=K,
                    )
                )
            n_sel = int(ei_compact.shape[0])
            if n_sel == 0:
                return live_envs, cand_local, cand_wp, cand_sp, num_cands

            # Fast Q-only confident exit for single-env low-latency search (skips AS + CRN completely!)
            if L == 1 and q_early_exit_wp_gap > 0.0:
                q_wp_np = wp_t.cpu().numpy()
                n0 = int(q_wp_np.size)
                if n0 > 0:
                    if n0 == 1:
                        best_i = 0
                        confident = True
                    else:
                        q_rk_np = rank_t.cpu().numpy()
                        top2 = np.argpartition(q_rk_np, n0 - 2)[n0 - 2 :]
                        if q_rk_np[top2[1]] >= q_rk_np[top2[0]]:
                            best_i, sec_i = int(top2[1]), int(top2[0])
                        else:
                            best_i, sec_i = int(top2[0]), int(top2[1])
                        w1 = float(q_wp_np[best_i])
                        w2 = float(q_wp_np[sec_i])
                        confident = (
                            w1 >= q_decided_wp_thresh
                            or w1 <= (1.0 - q_decided_wp_thresh)
                            or (w1 - w2) >= q_early_exit_wp_gap
                        )
                    if confident:
                        cand_local[0, 0] = best_i
                        cand_wp[0, 0] = float(q_wp_np[best_i])
                        cand_sp[0, 0] = float(sp_pts_t[best_i].item())
                        num_cands[0] = 1
                        return live_envs, cand_local, cand_wp, cand_sp, num_cands

            if prop_pol.rank_mode == "spread":
                base_t = sp_pts_t
            elif prop_pol.rank_mode == "hybrid":
                bag_gt = torch.from_numpy(
                    obs.bag_size[live_envs] > prop_pol.hybrid_bag_threshold
                ).to(self.device)
                base_t = torch.where(bag_gt[ei_compact], sp_pts_t, rank_t)
            else:
                base_t = rank_t

            jitter = (
                torch.rand((n_sel,), generator=prop_pol._torch_gen, device=self.device, dtype=torch.float32)
                * self.tie_tol
            )
            scores_sel = (base_t + jitter).cpu().numpy()

            if valid_mask is None:
                seg_starts = offsets[live_envs]
            else:
                counts_c = np.bincount(ei_compact.cpu().numpy(), minlength=L)
                c_offs = np.zeros((L + 1,), dtype=np.int64)
                np.cumsum(counts_c, out=c_offs[1:])
                seg_starts = c_offs[:-1]

            cand_flat_list = []
            cand_local_list = []
            cand_parent_ci = []
            cand_counts = np.zeros((L,), dtype=np.int32)

            for ci, env_i in enumerate(live_envs):
                lo = int(offsets[env_i])
                hi = int(offsets[env_i + 1])
                n = hi - lo
                if n <= 0:
                    continue
                seg = scores_sel[int(seg_starts[ci]) : int(seg_starts[ci]) + n]
                if n <= K:
                    top_local = np.arange(n, dtype=np.int32)
                else:
                    top_local = np.argpartition(seg, n - K)[n - K :].astype(np.int32)
                use_force = L == 1 and force_include_local is not None and force_include_local.size > 0
                if use_force or include_per_tp_k > 0:
                    extras_parts: list[np.ndarray] = [top_local]
                    if use_force:
                        assert force_include_local is not None
                        valid_extra = force_include_local[(force_include_local >= 0) & (force_include_local < n)]
                        if valid_extra.size > 0:
                            extras_parts.append(valid_extra.astype(np.int32))
                    if include_per_tp_k > 0:
                        mtypes_loc = csr.move_type[lo:hi]
                        tplays_loc = csr.tiles_played[lo:hi]
                        scores_loc = csr.score[lo:hi]
                        pass_i = np.flatnonzero(mtypes_loc == 2)
                        if pass_i.size > 0:
                            extras_parts.append(np.array([int(pass_i[0])], dtype=np.int32))
                        k_tp = int(include_per_tp_k)
                        for tp in range(1, 8):
                            idxs = np.flatnonzero((mtypes_loc == 0) & (tplays_loc == tp))
                            if idxs.size == 0:
                                continue
                            if idxs.size <= k_tp:
                                extras_parts.append(idxs.astype(np.int32))
                            else:
                                # Top-k by Q rank/WP AND top-k by raw move score for every tile count 1..7
                                top_q_sub = idxs[np.argpartition(seg[idxs], idxs.size - k_tp)[idxs.size - k_tp :]]
                                top_s_sub = idxs[np.argpartition(scores_loc[idxs], idxs.size - k_tp)[idxs.size - k_tp :]]
                                extras_parts.append(top_q_sub.astype(np.int32))
                                extras_parts.append(top_s_sub.astype(np.int32))
                    top_local = np.unique(np.concatenate(extras_parts))
                cand_counts[ci] = top_local.size
                cand_local_list.append(top_local)
                cand_flat_list.append(lo + top_local)
                cand_parent_ci.append(np.full((top_local.size,), ci, dtype=np.int32))

        if not cand_flat_list:
            return live_envs, cand_local, cand_wp, cand_sp, num_cands

        flat_idx = np.concatenate(cand_flat_list)
        local_idx = np.concatenate(cand_local_list)
        parent_ci = np.concatenate(cand_parent_ci)
        n_items = int(flat_idx.size)

        pre_bt = obs.board_tiles[live_envs].reshape(L, BOARD_SQUARES)
        pre_bb = obs.board_is_blank[live_envs].reshape(L, BOARD_SQUARES)
        as_view = self._pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=parent_ci,
            move_type=csr.move_type[flat_idx],
            row=csr.row[flat_idx],
            col=csr.col[flat_idx],
            direction=csr.dir[flat_idx],
            tiles_length=csr.tiles_length[flat_idx],
            tiles=csr.tiles[flat_idx],
            tile_is_blank=csr.tile_is_blank[flat_idx],
            copy_output=False,
        )

        pre_unseen = obs.unseen_counts[live_envs]
        pre_rack = obs.my_rack[live_envs]
        pre_sc = obs.scalars[live_envs, :6]
        ob_live: np.ndarray | None = None
        if opp_belief_delta is not None:
            ob_arr = np.asarray(opp_belief_delta, dtype=np.float32)
            if ob_arr.ndim == 1:
                ob_live = np.repeat(ob_arr[None, :], L, axis=0)
            elif ob_arr.shape[0] == int(obs.board_tiles.shape[0]):
                ob_live = ob_arr[live_envs]
            else:
                ob_live = ob_arr
        mt_arr = csr.move_type[flat_idx]
        ms_arr = csr.score[flat_idx]
        tp_arr = csr.tiles_played[flat_idx]
        bg_arr = csr.is_bingo[flat_idx]
        lv_arr = csr.leave_counts[flat_idx]
        exch_mask = mt_arr == 1
        unseen_after_arr = pre_unseen[parent_ci].copy()
        if np.any(exch_mask):
            returned = (
                pre_rack[parent_ci[exch_mask]].astype(np.int16)
                - lv_arr[exch_mask].astype(np.int16)
            )
            unseen_after_arr[exch_mask] = np.clip(
                unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255
            ).astype(np.uint8)

        wdl_probs_all = np.empty((n_items, 3), dtype=np.float32)
        sp_pts_all = np.empty((n_items,), dtype=np.float32)

        def _t(a: np.ndarray) -> torch.Tensor:
            if not a.flags["C_CONTIGUOUS"]:
                a = np.ascontiguousarray(a)
            return torch.from_numpy(a).to(self.device, non_blocking=True)

        for s in range(0, n_items, self.as_batch_size):
            if chunk_cb is not None:
                chunk_cb(s, n_items)
            e = min(s + self.as_batch_size, n_items)
            p_sub = parent_ci[s:e]
            bt_t = _t(as_view.board_tiles[s:e])
            bb_t = _t(as_view.board_is_blank[s:e])
            cs_t = _t(as_view.cross_sets[s:e].astype(np.int32, copy=False))
            csc_t = _t(as_view.cross_scores[s:e])
            anc_t = _t(as_view.anchors[s:e])
            np_t = _t(as_view.newly_placed[s:e])
            lv_t = _t(lv_arr[s:e])
            un_t = _t(unseen_after_arr[s:e])
            sc_t = _t(pre_sc[p_sub])
            mt_t = _t(mt_arr[s:e])
            ms_t = _t(ms_arr[s:e])
            tp_t = _t(tp_arr[s:e])
            bg_t = _t(bg_arr[s:e])
            ob_t = _t(ob_live[p_sub]) if ob_live is not None else None

            probs, sp_f = self._eval_as_batch(
                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t,
                fast_single=fast_single,
                model_idx=model_idx,
                opp_belief_delta_t=ob_t,
                static_kv_cutoff=static_kv_cutoff,
                static_kv_mode=static_kv_mode,
            )
            wdl_probs_all[s:e] = probs.cpu().numpy()
            sp_pts_all[s:e] = (sp_f * 100.0).cpu().numpy()
            if chunk_cb is not None:
                chunk_cb(e, n_items)

        wp_all = wdl_probs_all[:, 2] + 0.5 * wdl_probs_all[:, 1]
        rank_all = compute_rank_score_from_wp(
            torch.from_numpy(wp_all), torch.from_numpy(sp_pts_all / 100.0)
        ).numpy()

        pos = 0
        for ci, env_i in enumerate(live_envs):
            cnt = int(cand_counts[ci])
            if cnt <= 0:
                continue
            sl = slice(pos, pos + cnt)
            if self.rank_mode == "spread" or (
                self.rank_mode == "hybrid" and int(obs.bag_size[env_i]) > self.hybrid_bag_threshold
            ):
                key_c = sp_pts_all[sl] + self._rng.uniform(0.0, self.tie_tol, size=cnt)
            else:
                key_c = rank_all[sl] + self._rng.uniform(0.0, self.tie_tol, size=cnt)
            ord_c = np.argsort(-key_c)
            cand_local[ci, :cnt] = local_idx[sl][ord_c]
            cand_wp[ci, :cnt] = wp_all[sl][ord_c]
            cand_sp[ci, :cnt] = sp_pts_all[sl][ord_c]
            num_cands[ci] = cnt
            pos += cnt

        return live_envs, cand_local, cand_wp, cand_sp, num_cands

    @torch.inference_mode()
    def score_selected_moves(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_mask: np.ndarray,
        local_move_idx: np.ndarray,
        *,
        fast_single: bool = False,
        model_idx: int | None = None,
        exclude_model_idx: int | None = None,
        opp_racks: np.ndarray | None = None,
        opp_belief_delta: np.ndarray | None = None,
        static_kv_cutoff: int | None = None,
        static_kv_mode: str = "streamed",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Score one already-selected local move per live env with `ZeroBerryASNet`.

        Returns `(live_envs [L], wdl_probs [L, 3], sp_pts [L])`. Used for fast,
        zero-maximization-bias double-estimator leaf evaluation (`Q` picks the
        continuation move, `AS` scores the single resulting after-state).
        """
        live_envs = np.flatnonzero(live_mask).astype(np.int32)
        L = int(live_envs.size)
        if L == 0:
            return (
                live_envs,
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        chosen_loc = np.asarray(local_move_idx, dtype=np.int32)[live_envs]
        offsets = csr.move_offsets[live_envs]
        flat_idx = offsets + chosen_loc
        if np.any(chosen_loc < 0) or np.any(flat_idx >= csr.move_offsets[live_envs + 1]):
            raise ValueError("score_selected_moves received out-of-range local_move_idx")

        parent_ci = np.arange(L, dtype=np.int32)
        pre_bt = obs.board_tiles[live_envs].reshape(L, BOARD_SQUARES)
        pre_bb = obs.board_is_blank[live_envs].reshape(L, BOARD_SQUARES)
        as_view = self._pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=parent_ci,
            move_type=csr.move_type[flat_idx],
            row=csr.row[flat_idx],
            col=csr.col[flat_idx],
            direction=csr.dir[flat_idx],
            tiles_length=csr.tiles_length[flat_idx],
            tiles=csr.tiles[flat_idx],
            tile_is_blank=csr.tile_is_blank[flat_idx],
            copy_output=False,
        )

        pre_unseen = obs.unseen_counts[live_envs]
        pre_rack = obs.my_rack[live_envs]
        pre_sc = obs.scalars[live_envs, :6]
        ob_live: np.ndarray | None = None
        if opp_belief_delta is not None:
            ob_arr = np.asarray(opp_belief_delta, dtype=np.float32)
            if ob_arr.ndim == 1:
                ob_live = np.repeat(ob_arr[None, :], L, axis=0)
            elif ob_arr.shape[0] == int(obs.board_tiles.shape[0]):
                ob_live = ob_arr[live_envs]
            else:
                ob_live = ob_arr
        mt_arr = csr.move_type[flat_idx]
        ms_arr = csr.score[flat_idx]
        tp_arr = csr.tiles_played[flat_idx]
        bg_arr = csr.is_bingo[flat_idx]
        lv_arr = csr.leave_counts[flat_idx]
        exch_mask = mt_arr == 1
        unseen_after_arr = pre_unseen.copy()
        if np.any(exch_mask):
            returned = (
                pre_rack[exch_mask].astype(np.int16)
                - lv_arr[exch_mask].astype(np.int16)
            )
            unseen_after_arr[exch_mask] = np.clip(
                unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255
            ).astype(np.uint8)

        wdl_probs_all = np.empty((L, 3), dtype=np.float32)
        sp_pts_all = np.empty((L,), dtype=np.float32)

        def _t(a: np.ndarray) -> torch.Tensor:
            if not a.flags["C_CONTIGUOUS"]:
                a = np.ascontiguousarray(a)
            return torch.from_numpy(a).to(self.device, non_blocking=True)

        for s in range(0, L, self.as_batch_size):
            e = min(s + self.as_batch_size, L)
            bt_t = _t(as_view.board_tiles[s:e])
            bb_t = _t(as_view.board_is_blank[s:e])
            cs_t = _t(as_view.cross_sets[s:e].astype(np.int32, copy=False))
            csc_t = _t(as_view.cross_scores[s:e])
            anc_t = _t(as_view.anchors[s:e])
            np_t = _t(as_view.newly_placed[s:e])
            lv_t = _t(lv_arr[s:e])
            un_t = _t(unseen_after_arr[s:e])
            sc_t = _t(pre_sc[s:e])
            mt_t = _t(mt_arr[s:e])
            ms_t = _t(ms_arr[s:e])
            tp_t = _t(tp_arr[s:e])
            bg_t = _t(bg_arr[s:e])
            or_t = _t(opp_racks[live_envs[s:e]]) if opp_racks is not None else None
            ob_t = _t(ob_live[s:e]) if ob_live is not None else None

            probs, sp_f = self._eval_as_batch(
                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t,
                fast_single=fast_single,
                model_idx=model_idx,
                exclude_model_idx=exclude_model_idx,
                opp_rack_t=or_t,
                opp_belief_delta_t=ob_t,
                static_kv_cutoff=static_kv_cutoff,
                static_kv_mode=static_kv_mode,
            )
            wdl_probs_all[s:e] = probs.cpu().numpy()
            sp_pts_all[s:e] = (sp_f * 100.0).cpu().numpy()

        return live_envs, wdl_probs_all, sp_pts_all

    @torch.inference_mode()
    def best_move_values(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_mask: np.ndarray,
        *,
        fast_single: bool = False,
        model_idx: int | None = None,
        opp_belief_delta: np.ndarray | None = None,
        static_kv_cutoff: int | None = None,
        static_kv_mode: str = "streamed",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select best move among proposal's top-K using `ZeroBerryASNet`."""
        b_all = len(live_mask)
        actions = np.full((b_all,), -1, dtype=np.int32)
        wdl_out = np.zeros((b_all, 3), dtype=np.float32)
        sp_out = np.zeros((b_all,), dtype=np.float32)

        live_envs = np.flatnonzero(live_mask)
        if live_envs.size == 0:
            return actions, wdl_out, sp_out

        # Stage 1: ZeroBerryQNet proposal scores all legal moves once
        rank_t, _, sp_pts_t, _, ei_compact, valid_mask = (
            self.proposal_policy._score_csr_tensors_with_probs(obs, csr, live_envs)
        )
        n_sel = int(ei_compact.shape[0])
        if n_sel == 0:
            return actions, wdl_out, sp_out

        if self.proposal_policy.rank_mode == "spread":
            base_t = sp_pts_t
        elif self.proposal_policy.rank_mode == "hybrid":
            bag_gt = torch.from_numpy(
                obs.bag_size[live_envs] > self.proposal_policy.hybrid_bag_threshold
            ).to(self.device)
            base_t = torch.where(bag_gt[ei_compact], sp_pts_t, rank_t)
        else:
            base_t = rank_t

        jitter = (
            torch.rand((n_sel,), generator=self.proposal_policy._torch_gen, device=self.device, dtype=torch.float32)
            * self.tie_tol
        )
        scores_sel = (base_t + jitter).cpu().numpy()

        L = int(live_envs.size)
        K = self.top_k
        offsets = csr.move_offsets
        if valid_mask is None:
            seg_starts = offsets[live_envs]
            seg_ends = offsets[live_envs + 1]
        else:
            counts_c = np.bincount(ei_compact.cpu().numpy(), minlength=L)
            c_offs = np.zeros((L + 1,), dtype=np.int64)
            np.cumsum(counts_c, out=c_offs[1:])
            seg_starts = c_offs[:-1]
            seg_ends = c_offs[1:]

        # Gather flat list of top-K candidate global CSR indices
        cand_flat_list: list[np.ndarray] = []
        cand_local_list: list[np.ndarray] = []
        cand_parent_ci: list[np.ndarray] = []
        cand_counts = np.zeros((L,), dtype=np.int32)

        for ci, env_i in enumerate(live_envs):
            lo = int(offsets[env_i])
            hi = int(offsets[env_i + 1])
            n = hi - lo
            if n <= 0:
                continue
            seg = scores_sel[int(seg_starts[ci]) : int(seg_ends[ci])]
            if n <= K:
                top_local = np.arange(n, dtype=np.int32)
            else:
                top_local = np.argpartition(seg, n - K)[n - K :].astype(np.int32)
            cand_counts[ci] = top_local.size
            cand_local_list.append(top_local)
            cand_flat_list.append(lo + top_local)
            cand_parent_ci.append(np.full((top_local.size,), ci, dtype=np.int32))

        if not cand_flat_list:
            return actions, wdl_out, sp_out

        flat_idx = np.concatenate(cand_flat_list)
        local_idx = np.concatenate(cand_local_list)
        parent_ci = np.concatenate(cand_parent_ci)
        n_items = int(flat_idx.size)

        # Stage 2: Exact deterministic C after-state computation (strictly public)
        pre_bt = obs.board_tiles[live_envs].reshape(L, BOARD_SQUARES)
        pre_bb = obs.board_is_blank[live_envs].reshape(L, BOARD_SQUARES)
        as_view = self._pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=parent_ci,
            move_type=csr.move_type[flat_idx],
            row=csr.row[flat_idx],
            col=csr.col[flat_idx],
            direction=csr.dir[flat_idx],
            tiles_length=csr.tiles_length[flat_idx],
            tiles=csr.tiles[flat_idx],
            tile_is_blank=csr.tile_is_blank[flat_idx],
            copy_output=False,
        )

        # Stage 3: Batched ZeroBerryASNet evaluation on GPU
        pre_unseen = obs.unseen_counts[live_envs]
        pre_rack = obs.my_rack[live_envs]
        pre_sc = obs.scalars[live_envs, :6]
        ob_live: np.ndarray | None = None
        if opp_belief_delta is not None:
            ob_arr = np.asarray(opp_belief_delta, dtype=np.float32)
            if ob_arr.ndim == 1:
                ob_live = np.repeat(ob_arr[None, :], L, axis=0)
            elif ob_arr.shape[0] == int(obs.board_tiles.shape[0]):
                ob_live = ob_arr[live_envs]
            else:
                ob_live = ob_arr
        mt_arr = csr.move_type[flat_idx]
        ms_arr = csr.score[flat_idx]
        tp_arr = csr.tiles_played[flat_idx]
        bg_arr = csr.is_bingo[flat_idx]
        lv_arr = csr.leave_counts[flat_idx]
        # For exchanges, returned tiles (my_rack - leave) go back into the bag -> unseen pool increases
        exch_mask = mt_arr == 1
        unseen_after_arr = pre_unseen[parent_ci].copy()
        if np.any(exch_mask):
            returned = (
                pre_rack[parent_ci[exch_mask]].astype(np.int16)
                - lv_arr[exch_mask].astype(np.int16)
            )
            unseen_after_arr[exch_mask] = np.clip(
                unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255
            ).astype(np.uint8)

        wdl_probs_all = np.empty((n_items, 3), dtype=np.float32)
        sp_pts_all = np.empty((n_items,), dtype=np.float32)

        def _t(a: np.ndarray) -> torch.Tensor:
            if not a.flags["C_CONTIGUOUS"]:
                a = np.ascontiguousarray(a)
            return torch.from_numpy(a).to(self.device, non_blocking=True)

        for s in range(0, n_items, self.as_batch_size):
            e = min(s + self.as_batch_size, n_items)
            p_sub = parent_ci[s:e]
            bt_t = _t(as_view.board_tiles[s:e])
            bb_t = _t(as_view.board_is_blank[s:e])
            cs_t = _t(as_view.cross_sets[s:e].astype(np.int32, copy=False))
            csc_t = _t(as_view.cross_scores[s:e])
            anc_t = _t(as_view.anchors[s:e])
            np_t = _t(as_view.newly_placed[s:e])
            lv_t = _t(lv_arr[s:e])
            un_t = _t(unseen_after_arr[s:e])
            sc_t = _t(pre_sc[p_sub])
            mt_t = _t(mt_arr[s:e])
            ms_t = _t(ms_arr[s:e])
            tp_t = _t(tp_arr[s:e])
            bg_t = _t(bg_arr[s:e])
            ob_t = _t(ob_live[p_sub]) if ob_live is not None else None

            probs, sp_f = self._eval_as_batch(
                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t,
                fast_single=fast_single,
                model_idx=model_idx,
                opp_belief_delta_t=ob_t,
                static_kv_cutoff=static_kv_cutoff,
                static_kv_mode=static_kv_mode,
            )
            wdl_probs_all[s:e] = probs.cpu().numpy()
            sp_pts_all[s:e] = (sp_f * 100.0).cpu().numpy()

        # Select winning candidate per env with tiny random tie-breaking
        wp_all = wdl_probs_all[:, 2] + 0.5 * wdl_probs_all[:, 1]
        rank_all = compute_rank_score_from_wp(
            torch.from_numpy(wp_all), torch.from_numpy(sp_pts_all / 100.0)
        ).numpy()

        pos = 0
        for ci, env_i in enumerate(live_envs):
            cnt = int(cand_counts[ci])
            if cnt <= 0:
                continue
            sl = slice(pos, pos + cnt)
            if self.rank_mode == "spread" or (
                self.rank_mode == "hybrid" and int(obs.bag_size[env_i]) > self.hybrid_bag_threshold
            ):
                sc_c = sp_pts_all[sl]
            else:
                sc_c = rank_all[sl]
            sc_c = sc_c + self._rng.uniform(0.0, self.tie_tol, size=cnt)
            best_j = int(np.argmax(sc_c))
            actions[env_i] = int(local_idx[pos + best_j])
            wdl_out[env_i] = wdl_probs_all[pos + best_j]
            sp_out[env_i] = sp_pts_all[pos + best_j]
            pos += cnt

        return actions, wdl_out, sp_out

    def __call__(self, obs: ObsView, csr: CSRMovesView, live_mask: np.ndarray) -> np.ndarray:
        actions, _, _ = self.best_move_values(obs, csr, live_mask)
        return actions
