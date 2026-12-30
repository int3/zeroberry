"""Encode-once Pre-LN Transformer + CSR all-moves Q(s, a) network (strictly zero-prior)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES

# Standard English crossword letter distribution & point values (fallback when ctx not passed)
DEFAULT_TILE_COUNTS = np.array(
    [2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1],
    dtype=np.uint8,
)
DEFAULT_TILE_SCORES = np.array(
    [0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10],
    dtype=np.int32,
)

def resolve_amp_dtype(
    device: torch.device,
    use_bf16: bool = True,
    amp_dtype: torch.dtype | None = None,
) -> tuple[bool, torch.dtype]:
    """Resolve `(enabled, dtype)` for `torch.amp.autocast` across CUDA, MPS, and CPU.

    Defaults to `bfloat16` on CUDA and `float16` on Apple Silicon MPS when `use_bf16=True`,
    and disables autocast on CPU or when `amp_dtype == torch.float32`.
    """
    if amp_dtype is not None:
        if amp_dtype == torch.float32 or device.type not in ("cuda", "mps"):
            return False, torch.float32
        return True, amp_dtype
    if not use_bf16:
        return False, torch.float32
    if device.type == "cuda":
        return True, torch.bfloat16
    if device.type == "mps":
        return True, torch.float16
    return False, torch.float32


# Bonus type encoding: 0=normal, 1=DL, 2=TL, 3=DW, 4=TW
def encode_bonus_types(letter_mult: np.ndarray, word_mult: np.ndarray) -> np.ndarray:
    lm = np.asarray(letter_mult, dtype=np.uint8).reshape(BOARD_SQUARES)
    wm = np.asarray(word_mult, dtype=np.uint8).reshape(BOARD_SQUARES)
    out = np.zeros((BOARD_SQUARES,), dtype=np.int64)
    out[lm == 2] = 1
    out[lm == 3] = 2
    out[wm == 2] = 3
    out[wm == 3] = 4
    return out


def default_bonus_types() -> np.ndarray:
    """Standard 15x15 crossword bonus layout (0=normal, 1=DL, 2=TL, 3=DW, 4=TW)."""
    grid = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.int64)
    tw = [(0, 0), (0, 7), (0, 14), (7, 0), (7, 14), (14, 0), (14, 7), (14, 14)]
    dw = [
        (1, 1), (2, 2), (3, 3), (4, 4), (7, 7),
        (1, 13), (2, 12), (3, 11), (4, 10),
        (13, 1), (12, 2), (11, 3), (10, 4),
        (13, 13), (12, 12), (11, 11), (10, 10),
    ]
    tl = [
        (1, 5), (1, 9), (5, 1), (5, 5), (5, 9), (5, 13),
        (9, 1), (9, 5), (9, 9), (9, 13), (13, 5), (13, 9),
    ]
    dl = [
        (0, 3), (0, 11), (2, 6), (2, 8), (3, 0), (3, 7), (3, 14),
        (6, 2), (6, 6), (6, 8), (6, 12), (7, 3), (7, 11),
        (8, 2), (8, 6), (8, 8), (8, 12), (11, 0), (11, 7), (11, 14),
        (12, 6), (12, 8), (14, 3), (14, 11),
    ]
    for r, c in dl:
        grid[r, c] = 1
    for r, c in tl:
        grid[r, c] = 2
    for r, c in dw:
        grid[r, c] = 3
    for r, c in tw:
        grid[r, c] = 4
    return grid.reshape(BOARD_SQUARES)


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 4
    d_ff: int = 576
    d_sq_proj: int = 64
    d_leave_static: int = 128
    d_leave_ctx: int = 32
    d_q_hidden: int = 256
    dropout: float = 0.0
    residual_spread: bool = False
    use_spatial_aux: bool = False
    use_opp_reply_aux: bool = False
    use_move_perimeter: bool = False
    use_sq_tile_interaction: bool = False
    d_sq_interact: int = 32

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class _PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, s, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, S, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        attn = attn.transpose(1, 2).contiguous().view(b, s, d)
        x = x + self.proj(attn)

        h2 = self.ln2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2)))
        return x


class ZeroberryQNet(nn.Module):
    """Encode-once Pre-LN Transformer trunk + permutation-invariant CSR all-moves Q(s, a) head.

    Strictly zero-prior: consumes only public pre-move board/rack/unseen/scalar observations
    and legal-move geometry/score/leave arrays. Never consumes KLV values, static equity,
    or move list indices.
    """

    NUM_TOKENS = 1 + BOARD_SQUARES + ALPHABET_SIZE  # 253

    def __init__(
        self,
        config: ModelConfig | None = None,
        bonus_types: np.ndarray | None = None,
        tile_counts: np.ndarray | None = None,
        tile_scores: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        d = c.d_model

        bt = default_bonus_types() if bonus_types is None else np.asarray(bonus_types, dtype=np.int64).reshape(BOARD_SQUARES)
        tc = DEFAULT_TILE_COUNTS if tile_counts is None else np.asarray(tile_counts, dtype=np.uint8).reshape(ALPHABET_SIZE)
        ts = DEFAULT_TILE_SCORES if tile_scores is None else np.asarray(tile_scores, dtype=np.int32).reshape(ALPHABET_SIZE)

        self.register_buffer("bonus_types", torch.from_numpy(bt.copy()), persistent=True)
        self.register_buffer(
            "tile_init_counts",
            torch.from_numpy(tc.astype(np.float32)),
            persistent=True,
        )
        self.register_buffer(
            "tile_scores_norm",
            torch.from_numpy(ts.astype(np.float32) / 10.0),
            persistent=True,
        )
        rows = torch.arange(BOARD_DIM, dtype=torch.long).repeat_interleave(BOARD_DIM)
        cols = torch.arange(BOARD_DIM, dtype=torch.long).repeat(BOARD_DIM)
        self.register_buffer("sq_rows", rows, persistent=False)
        self.register_buffer("sq_cols", cols, persistent=False)
        self.register_buffer("bit_shifts", torch.arange(ALPHABET_SIZE, dtype=torch.int32), persistent=False)
        self.register_buffer("move_k", torch.arange(15, dtype=torch.long), persistent=False)

        # --- Token embeddings ---
        # 1) CLS / global game-state token
        self.cls_base = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.scalar_proj = nn.Linear(10, d)

        # 2) Board square tokens (225)
        self.board_tile_emb = nn.Embedding(ALPHABET_SIZE, d)
        self.bonus_emb = nn.Embedding(5, d)
        self.row_emb = nn.Embedding(BOARD_DIM, d)
        self.col_emb = nn.Embedding(BOARD_DIM, d)
        self.sq_pos_emb = nn.Parameter(torch.randn(1, BOARD_SQUARES, d) * 0.02)
        # Per-square features: is_blank(1) + occupied(1) + anchors(2) + cross_scores(2) +
        # cross_sets H(27) + cross_sets V(27) + cross_sets popcounts(2) = 62
        self.sq_feat_proj = nn.Linear(62, d)

        # 3) Tile-type rack/unseen tokens (27)
        self.tile_token_emb = nn.Parameter(torch.randn(1, ALPHABET_SIZE, d) * 0.02)
        # Per-tile features: rack/7, rack>0, rack>=2, unseen/init, unseen/12, score/10, init/12 = 7
        self.tile_stat_proj = nn.Linear(7, d)

        # --- Transformer trunk ---
        self.blocks = nn.ModuleList(
            [_PreLNTransformerBlock(d, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
        )
        self.trunk_ln = nn.LayerNorm(d)

        # --- Encode-once projections for Q(s, a) head ---
        self.sq_q_proj = nn.Linear(d, c.d_sq_proj)
        self.placed_tile_emb = nn.Embedding(ALPHABET_SIZE, c.d_sq_proj)
        self.placed_blank_emb = nn.Embedding(2, c.d_sq_proj)
        if c.use_move_perimeter:
            self.sq_perim_proj: nn.Linear | None = nn.Linear(d, c.d_sq_proj)
            self.perim_tile_emb: nn.Embedding | None = nn.Embedding(ALPHABET_SIZE, c.d_sq_proj)
        else:
            self.sq_perim_proj = None
            self.perim_tile_emb = None
        self.tile_ctx_proj = nn.Linear(d, c.d_leave_ctx)
        self.leave_static_proj = nn.Linear(ALPHABET_SIZE, c.d_leave_static)

        # Factored first Q-MLP layer: cls_out is projected ONCE per board, move-specific
        # features are projected per move and summed (algebraically identical to concat->Linear).
        self.q_cls_fc1 = nn.Linear(d, c.d_q_hidden, bias=False)
        perim_dim = (2 * c.d_sq_proj) if c.use_move_perimeter else 0
        q_move_in_dim = 2 * c.d_sq_proj + perim_dim + c.d_leave_static + c.d_leave_ctx + 9
        self.q_move_fc1 = nn.Linear(q_move_in_dim, c.d_q_hidden)
        self.q_ln1 = nn.LayerNorm(c.d_q_hidden)
        self.q_fc2 = nn.Linear(c.d_q_hidden, c.d_q_hidden)
        self.q_ln2 = nn.LayerNorm(c.d_q_hidden)

        # Optional zero-initialized multiplicative square-letter interaction (binds which
        # letter was placed on which square before mean/max pooling, preserving exact step-0
        # warm-start parity and main-diagonal transpose equivariance).
        if c.use_sq_tile_interaction:
            self.sq_inter_proj: nn.Linear | None = nn.Linear(c.d_sq_proj, c.d_sq_interact, bias=False)
            self.tile_inter_proj: nn.Linear | None = nn.Linear(c.d_sq_proj, c.d_sq_interact, bias=False)
            self.sq_inter_out: nn.Linear | None = nn.Linear(c.d_sq_interact, c.d_sq_proj, bias=False)
        else:
            self.sq_inter_proj = None
            self.tile_inter_proj = None
            self.sq_inter_out = None

        self.wdl_head = nn.Linear(c.d_q_hidden, 3)  # [loss, draw, win]
        self.spread_head = nn.Linear(c.d_q_hidden, 1)  # normalized spread / 100.0
        # Move-conditioned opponent immediate reply score aux head (normalized opp_reply_score / 50.0)
        self.opp_reply_score_head: nn.Linear | None = (
            nn.Linear(c.d_q_hidden, 1) if c.use_opp_reply_aux else None
        )

        # Rung 2: 4 per-square spatial auxiliary heads attached directly to pre-move trunk's
        # 225 square tokens: [my_placed, opp_reply, my_placed|win, opp_reply|opp_win].
        self.spatial_aux_head: nn.Linear | None = (
            nn.Linear(d, 4) if c.use_spatial_aux else None
        )

        self._eval_pos_cache: torch.Tensor | None = None
        self._init_weights()

    def invalidate_eval_caches(self) -> None:
        self._eval_pos_cache = None

    def train(self, mode: bool = True) -> ZeroberryQNet:
        self.invalidate_eval_caches()
        return super().train(mode)

    def _apply(self, fn: Any, recurse: bool = True) -> ZeroberryQNet:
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
        # Mild initial output scale for stable early training
        nn.init.zeros_(self.wdl_head.bias)
        nn.init.zeros_(self.spread_head.bias)
        if self.opp_reply_score_head is not None:
            # Mean opponent reply score is ~32 pts -> 32/50 = 0.64
            nn.init.constant_(self.opp_reply_score_head.bias, 0.64)
        if self.spatial_aux_head is not None:
            # Initialize bias near logit(0.025) ≈ -3.66 for sparse 225-square placement masks
            nn.init.constant_(self.spatial_aux_head.bias, -3.5)
        if self.sq_inter_out is not None:
            # Exact zero-init so warm-starting an existing checkpoint with
            # use_sq_tile_interaction=True gives bit-for-bit identical step-0 outputs
            nn.init.zeros_(self.sq_inter_out.weight)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_tokens(
        self,
        board_tiles: torch.Tensor,      # [B, 225] uint8/long
        board_is_blank: torch.Tensor,   # [B, 225] uint8/float
        cross_sets: torch.Tensor,       # [B, 225, 2] int32/int64 (bits 0..26)
        cross_scores: torch.Tensor,     # [B, 225, 2] int16/int32/float
        anchors: torch.Tensor,          # [B, 225, 2] uint8/float
        my_rack: torch.Tensor,          # [B, 27] uint8/float
        unseen_counts: torch.Tensor,    # [B, 27] uint8/float
        scalars: torch.Tensor,          # [B, >=6] int16/int32/float
    ) -> torch.Tensor:
        """Compute `[B, 253, d_model]` pre-trunk input tokens."""
        b = board_tiles.shape[0]
        dtype = self.cls_base.dtype

        bt = board_tiles.reshape(b, BOARD_SQUARES).long()
        bb = board_is_blank.reshape(b, BOARD_SQUARES).to(dtype)
        cs = cross_sets.reshape(b, BOARD_SQUARES, 2).to(torch.int32)
        csc = cross_scores.reshape(b, BOARD_SQUARES, 2).to(dtype) / 30.0
        anc = anchors.reshape(b, BOARD_SQUARES, 2).to(dtype)
        rack_f = my_rack.reshape(b, ALPHABET_SIZE).to(dtype)
        unseen_f = unseen_counts.reshape(b, ALPHABET_SIZE).to(dtype)
        sc = scalars[:, :6].to(dtype)

        # 1) CLS / global scalar token [B, 1, d]
        my_score = sc[:, 0]
        opp_score = sc[:, 1]
        bag_size = sc[:, 2]
        opp_rack_size = sc[:, 3]
        consec_zero = sc[:, 4]
        turn_num = sc[:, 5]
        my_rack_total = rack_f.sum(dim=-1)

        global_feats = torch.stack(
            [
                my_score / 400.0,
                opp_score / 400.0,
                (my_score - opp_score) / 100.0,
                bag_size / 86.0,
                (bag_size == 0).to(dtype),
                (bag_size >= 7).to(dtype),
                opp_rack_size / 7.0,
                my_rack_total / 7.0,
                consec_zero / 6.0,
                turn_num / 30.0,
            ],
            dim=-1,
        )  # [B, 10]
        cls_tok = self.cls_base.expand(b, -1, -1) + self.scalar_proj(global_feats).unsqueeze(1)

        # 2) Board tokens [B, 225, d]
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

        sq_feats: torch.Tensor | None = None
        if (
            can_eval_mps_cache
            and dtype == torch.float16
            and board_tiles.dtype == torch.uint8
            and board_is_blank.dtype == torch.uint8
            and cross_sets.dtype == torch.int32
            and cross_scores.dtype in (torch.int32, torch.int16)
            and anchors.dtype == torch.uint8
        ):
            from zeroberry.models.metal_kernels import get_metal_kernels

            mlib = get_metal_kernels()
            if mlib is not None:
                sq_feats = torch.empty((b, BOARD_SQUARES, 62), device=bt.device, dtype=torch.float16)
                p_t = torch.tensor([b], device=bt.device, dtype=torch.int32)
                csc_i32 = (
                    cross_scores
                    if cross_scores.dtype == torch.int32
                    else cross_scores.to(torch.int32)
                )
                mlib.q_sq_feats(
                    board_tiles.reshape(b, BOARD_SQUARES).contiguous(),
                    board_is_blank.reshape(b, BOARD_SQUARES).contiguous(),
                    cross_sets.reshape(b, BOARD_SQUARES, 2).contiguous(),
                    csc_i32.reshape(b, BOARD_SQUARES, 2).contiguous(),
                    anchors.reshape(b, BOARD_SQUARES, 2).contiguous(),
                    sq_feats,
                    p_t,
                    threads=b * BOARD_SQUARES,
                )
        if sq_feats is None:
            cs_bits = ((cs.unsqueeze(-1) >> self.bit_shifts) & 1).to(dtype)  # [B, 225, 2, 27]
            cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0  # [B, 225, 2]
            cs_bits_flat = cs_bits.reshape(b, BOARD_SQUARES, 54)
            occupied = (bt > 0).to(dtype)
            sq_feats = torch.cat(
                [
                    bb.unsqueeze(-1),
                    occupied.unsqueeze(-1),
                    anc,
                    csc,
                    cs_bits_flat,
                    cs_pop,
                ],
                dim=-1,
            )  # [B, 225, 62]
        board_tok = self.board_tile_emb(bt) + static_pos + self.sq_feat_proj(sq_feats)

        # 3) Tile-type tokens [B, 27, d]
        init_c = self.tile_init_counts.to(dtype).unsqueeze(0).expand(b, -1)
        t_score = self.tile_scores_norm.to(dtype).unsqueeze(0).expand(b, -1)
        tile_stats = torch.stack(
            [
                rack_f / 7.0,
                (rack_f > 0).to(dtype),
                (rack_f >= 2).to(dtype),
                unseen_f / init_c.clamp(min=1.0),
                unseen_f / 12.0,
                t_score,
                init_c / 12.0,
            ],
            dim=-1,
        )  # [B, 27, 7]
        tile_tok = self.tile_token_emb.expand(b, -1, -1) + self.tile_stat_proj(tile_stats)

        return torch.cat([cls_tok, board_tok, tile_tok], dim=1)  # [B, 253, d]

    def encode_trunk(
        self,
        board_tiles: torch.Tensor,      # [B, 225] uint8/long
        board_is_blank: torch.Tensor,   # [B, 225] uint8/float
        cross_sets: torch.Tensor,       # [B, 225, 2] int32/int64 (bits 0..26)
        cross_scores: torch.Tensor,     # [B, 225, 2] int16/int32/float
        anchors: torch.Tensor,          # [B, 225, 2] uint8/float
        my_rack: torch.Tensor,          # [B, 27] uint8/float
        unseen_counts: torch.Tensor,    # [B, 27] uint8/float
        scalars: torch.Tensor,          # [B, >=6] int16/int32/float
    ) -> torch.Tensor:
        """Run the Pre-LN Transformer trunk once, returning `[B, 253, d_model]` token embeddings."""
        x = self.embed_tokens(
            board_tiles=board_tiles,
            board_is_blank=board_is_blank,
            cross_sets=cross_sets,
            cross_scores=cross_scores,
            anchors=anchors,
            my_rack=my_rack,
            unseen_counts=unseen_counts,
            scalars=scalars,
        )
        for blk in self.blocks:
            x = blk(x)
        return self.trunk_ln(x)

    def encode_board(
        self,
        board_tiles: torch.Tensor,      # [B, 225] uint8/long
        board_is_blank: torch.Tensor,   # [B, 225] uint8/float
        cross_sets: torch.Tensor,       # [B, 225, 2] int32/int64 (bits 0..26)
        cross_scores: torch.Tensor,     # [B, 225, 2] int16/int32/float
        anchors: torch.Tensor,          # [B, 225, 2] uint8/float
        my_rack: torch.Tensor,          # [B, 27] uint8/float
        unseen_counts: torch.Tensor,    # [B, 27] uint8/float
        scalars: torch.Tensor,          # [B, >=6] int16/int32/float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode B board observations ONCE through the Transformer trunk.

        Returns:
            cls_h:    [B, d_q_hidden]
            sq_q:     [B, 225, d_sq_proj]   (pre-projected square features for move gather)
            tile_ctx: [B, 27, d_leave_ctx]  (pre-projected contextual tile features for leave)
        """
        x = self.encode_trunk(
            board_tiles=board_tiles,
            board_is_blank=board_is_blank,
            cross_sets=cross_sets,
            cross_scores=cross_scores,
            anchors=anchors,
            my_rack=my_rack,
            unseen_counts=unseen_counts,
            scalars=scalars,
        )
        cls_h = self.q_cls_fc1(x[:, 0, :])
        sq_q = self.sq_q_proj(x[:, 1 : 1 + BOARD_SQUARES, :])
        tile_ctx = self.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])
        return cls_h, sq_q, tile_ctx

    def encode_board_with_perim(
        self,
        board_tiles: torch.Tensor,
        board_is_blank: torch.Tensor,
        cross_sets: torch.Tensor,
        cross_scores: torch.Tensor,
        anchors: torch.Tensor,
        my_rack: torch.Tensor,
        unseen_counts: torch.Tensor,
        scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Encode B boards once, also returning `(sq_perim, board_empty)` when `use_move_perimeter=True`."""
        x = self.encode_trunk(
            board_tiles=board_tiles,
            board_is_blank=board_is_blank,
            cross_sets=cross_sets,
            cross_scores=cross_scores,
            anchors=anchors,
            my_rack=my_rack,
            unseen_counts=unseen_counts,
            scalars=scalars,
        )
        sq_tok = x[:, 1 : 1 + BOARD_SQUARES, :]
        cls_h = self.q_cls_fc1(x[:, 0, :])
        sq_q = self.sq_q_proj(sq_tok)
        tile_ctx = self.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])
        if self.sq_perim_proj is not None:
            sq_perim = self.sq_perim_proj(sq_tok)
            board_empty = board_tiles.reshape(board_tiles.shape[0], BOARD_SQUARES) == 0
        else:
            sq_perim = None
            board_empty = None
        return cls_h, sq_q, tile_ctx, sq_perim, board_empty

    def spatial_aux_logits(self, trunk_x: torch.Tensor) -> torch.Tensor:
        """Compute FP32 `[B, 225, 4]` spatial auxiliary logits from pre-move trunk tokens."""
        if self.spatial_aux_head is None:
            raise RuntimeError("spatial_aux_head is disabled (use_spatial_aux=False)")
        sq_tokens = trunk_x[:, 1 : 1 + BOARD_SQUARES, :]
        with torch.amp.autocast(device_type=sq_tokens.device.type, enabled=False):
            return self.spatial_aux_head(sq_tokens.float())

    def precompute_move_tables(
        self,
        sq_q: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
        """Precompute per-board interaction projections and 27x2 tile+blank LUTs once per encode."""
        tb_base_lut = (
            self.placed_tile_emb.weight.unsqueeze(1) + self.placed_blank_emb.weight.unsqueeze(0)
        ).reshape(-1, self.placed_tile_emb.weight.shape[-1]).to(sq_q.dtype)
        if self.config.use_sq_tile_interaction:
            assert self.sq_inter_proj is not None and self.tile_inter_proj is not None
            sq_inter_flat = self.sq_inter_proj(sq_q).reshape(-1, self.sq_inter_proj.out_features)
            tb_inter_lut = self.tile_inter_proj(tb_base_lut).to(sq_inter_flat.dtype)
            return sq_inter_flat, tb_base_lut, tb_inter_lut
        return None, tb_base_lut, None

    def score_moves_csr(
        self,
        cls_out: torch.Tensor,        # [B, d_model]
        sq_q: torch.Tensor,           # [B, 225, d_sq_proj]
        tile_ctx: torch.Tensor,       # [B, 27, d_leave_ctx]
        move_env_idx: torch.Tensor,   # [T] long
        move_type: torch.Tensor,      # [T] uint8/long
        row: torch.Tensor,            # [T] uint8/long
        col: torch.Tensor,            # [T] uint8/long
        dir_: torch.Tensor,           # [T] uint8/long
        tiles_length: torch.Tensor,   # [T] uint8/long
        tiles_played: torch.Tensor,   # [T] uint8/long
        tiles: torch.Tensor,          # [T, 15] uint8/long
        tile_is_blank: torch.Tensor,  # [T, 15] uint8/long
        score: torch.Tensor,          # [T] int16/int32/float
        leave_counts: torch.Tensor,   # [T, 27] uint8/float
        is_bingo: torch.Tensor,       # [T] uint8/float
        cur_lead: torch.Tensor | None = None,  # [B] float (my_score - opp_score)
        chunk_size: int = 16384,
        sq_perim: torch.Tensor | None = None,
        board_empty: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score T moves in CSR layout, returning `(wdl_logits [T, 3], spread_pred [T])`.

        Purely per-move (zero cross-move interaction) -> exact permutation invariance over
        move ordering. Chunks large CSR batches during inference to bound peak memory.
        """
        total = int(move_env_idx.shape[0])
        if total == 0:
            empty_w = cls_out.new_empty((0, 3))
            empty_s = cls_out.new_empty((0,))
            return empty_w, empty_s

        sq_inter_flat, tb_base_lut, tb_inter_lut = self.precompute_move_tables(sq_q)
        if total <= chunk_size or self.training:
            return self._score_moves_chunk(
                cls_out,
                sq_q,
                tile_ctx,
                move_env_idx,
                move_type,
                row,
                col,
                dir_,
                tiles_length,
                tiles_played,
                tiles,
                tile_is_blank,
                score,
                leave_counts,
                is_bingo,
                cur_lead=cur_lead,
                sq_perim=sq_perim,
                board_empty=board_empty,
                sq_inter_flat=sq_inter_flat,
                tb_base_lut=tb_base_lut,
                tb_inter_lut=tb_inter_lut,
            )

        wdl_chunks: list[torch.Tensor] = []
        sp_chunks: list[torch.Tensor] = []
        for s in range(0, total, chunk_size):
            e = min(s + chunk_size, total)
            w, sp = self._score_moves_chunk(
                cls_out,
                sq_q,
                tile_ctx,
                move_env_idx[s:e],
                move_type[s:e],
                row[s:e],
                col[s:e],
                dir_[s:e],
                tiles_length[s:e],
                tiles_played[s:e],
                tiles[s:e],
                tile_is_blank[s:e],
                score[s:e],
                leave_counts[s:e],
                is_bingo[s:e],
                cur_lead=cur_lead,
                sq_perim=sq_perim,
                board_empty=board_empty,
                sq_inter_flat=sq_inter_flat,
                tb_base_lut=tb_base_lut,
                tb_inter_lut=tb_inter_lut,
            )
            wdl_chunks.append(w)
            sp_chunks.append(sp)
        return torch.cat(wdl_chunks, dim=0), torch.cat(sp_chunks, dim=0)

    def _score_moves_chunk(
        self,
        cls_out: torch.Tensor,
        sq_q: torch.Tensor,
        tile_ctx: torch.Tensor,
        move_env_idx: torch.Tensor,
        move_type: torch.Tensor,
        row: torch.Tensor,
        col: torch.Tensor,
        dir_: torch.Tensor,
        tiles_length: torch.Tensor,
        tiles_played: torch.Tensor,
        tiles: torch.Tensor,
        tile_is_blank: torch.Tensor,
        score: torch.Tensor,
        leave_counts: torch.Tensor,
        is_bingo: torch.Tensor,
        cur_lead: torch.Tensor | None = None,
        sq_perim: torch.Tensor | None = None,
        board_empty: torch.Tensor | None = None,
        sq_inter_flat: torch.Tensor | None = None,
        tb_base_lut: torch.Tensor | None = None,
        tb_inter_lut: torch.Tensor | None = None,
        max_move_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wdl_logits, spread_pred, _ = self._score_moves_chunk_with_h32(
            cls_out=cls_out,
            sq_q=sq_q,
            tile_ctx=tile_ctx,
            move_env_idx=move_env_idx,
            move_type=move_type,
            row=row,
            col=col,
            dir_=dir_,
            tiles_length=tiles_length,
            tiles_played=tiles_played,
            tiles=tiles,
            tile_is_blank=tile_is_blank,
            score=score,
            leave_counts=leave_counts,
            is_bingo=is_bingo,
            cur_lead=cur_lead,
            sq_perim=sq_perim,
            board_empty=board_empty,
            sq_inter_flat=sq_inter_flat,
            tb_base_lut=tb_base_lut,
            tb_inter_lut=tb_inter_lut,
            max_move_len=max_move_len,
        )
        return wdl_logits, spread_pred

    def _score_moves_chunk_with_h32(
        self,
        cls_out: torch.Tensor,
        sq_q: torch.Tensor,
        tile_ctx: torch.Tensor,
        move_env_idx: torch.Tensor,
        move_type: torch.Tensor,
        row: torch.Tensor,
        col: torch.Tensor,
        dir_: torch.Tensor,
        tiles_length: torch.Tensor,
        tiles_played: torch.Tensor,
        tiles: torch.Tensor,
        tile_is_blank: torch.Tensor,
        score: torch.Tensor,
        leave_counts: torch.Tensor,
        is_bingo: torch.Tensor,
        cur_lead: torch.Tensor | None = None,
        sq_perim: torch.Tensor | None = None,
        board_empty: torch.Tensor | None = None,
        sq_inter_flat: torch.Tensor | None = None,
        tb_base_lut: torch.Tensor | None = None,
        tb_inter_lut: torch.Tensor | None = None,
        max_move_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same as `_score_moves_chunk`, also returning the FP32 `h32` Q-head hidden vector."""
        dtype = cls_out.dtype
        # Keep t_n symbolic (no int()) so torch.compile(dynamic=True) does not specialize per chunk size.
        t_n = move_env_idx.shape[0]
        env_idx = move_env_idx.long()
        mtype = move_type.long()
        r0 = row.long()
        c0 = col.long()
        d0 = dir_.long()

        # Trim trailing zero-padded word positions when caller supplies an exact chunk max_move_len.
        use_slice = (
            max_move_len is not None
            and (not self.config.use_move_perimeter)
            and 1 <= int(max_move_len) < 15
        )
        win_len = int(max_move_len) if use_slice else 15
        t_long = tiles[:, :win_len].long() if use_slice else tiles.long()
        tb_long = tile_is_blank[:, :win_len].long() if use_slice else tile_is_blank.long()

        is_place = mtype == 0
        is_exch = mtype == 1
        is_pass = mtype == 2

        k = (self.move_k[:win_len] if use_slice else self.move_k).unsqueeze(0)
        rr = (r0.unsqueeze(1) + k * d0.unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        cc = (c0.unsqueeze(1) + k * (1 - d0).unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        sq_idx = rr * BOARD_DIM + cc

        valid = is_place.unsqueeze(1) & (t_long > 0)

        if tb_base_lut is None or (self.config.use_sq_tile_interaction and (sq_inter_flat is None or tb_inter_lut is None)):
            sq_inter_flat, tb_base_lut, tb_inter_lut = self.precompute_move_tables(sq_q)

        # 1D index_select avoids PyTorch MPS's slow 2D fancy-indexing gather path (~10x faster on Apple Silicon).
        d_sq = sq_q.shape[-1]
        flat_idx = (env_idx.unsqueeze(1) * BOARD_SQUARES + sq_idx).reshape(-1)
        comb_idx = (t_long * 2 + tb_long).reshape(-1)
        sq_flat = sq_q.reshape(-1, d_sq)
        if (
            cls_out.device.type in ("mps", "cuda")
            and (not self.training)
            and (not torch.compiler.is_compiling())
        ):
            # Only ~27% of [T, win_len] slots are valid placed tiles; running gather + sq_inter_out
            # solely on valid positions avoids ~73% wasted compute/memory traffic on Apple Silicon.
            pos = torch.nonzero(valid.reshape(-1), as_tuple=False).squeeze(-1)
            if pos.numel() == 0:
                sq_mean = cls_out.new_zeros((t_n, d_sq))
                sq_max = cls_out.new_zeros((t_n, d_sq))
            else:
                fi_v = flat_idx.index_select(0, pos)
                ci_v = comb_idx.index_select(0, pos)
                g_v = sq_flat.index_select(0, fi_v)
                t_v = tb_base_lut.index_select(0, ci_v)
                if self.config.use_sq_tile_interaction:
                    assert (
                        sq_inter_flat is not None
                        and tb_inter_lut is not None
                        and self.sq_inter_out is not None
                    )
                    sq_iv = sq_inter_flat.index_select(0, fi_v)
                    tb_iv = tb_inter_lut.index_select(0, ci_v)
                    sc_v = g_v + t_v + self.sq_inter_out(sq_iv * tb_iv)
                else:
                    sc_v = g_v + t_v
                move_id = torch.div(pos, win_len, rounding_mode="floor")
                # 100% bit-deterministic collision-free segment sum (zero CUDA FP atomic race, zero cumsum cancellation):
                # each move places at most 7 tiles, so grouping by per-move valid-tile slot `0..max_k-1` guarantees
                # unique `move_id` per slot!
                valid_cnt = valid.sum(dim=1)
                start_off = valid_cnt.cumsum(dim=0) - valid_cnt
                local_k = torch.arange(pos.shape[0], device=pos.device, dtype=torch.long) - start_off.index_select(0, move_id)
                if cls_out.device.type == "mps":
                    # Zero-sync, 100% bit-deterministic scatter into [t_n, 7, d_sq] (RACK_SIZE == 7 max placed tiles):
                    # avoids 7 boolean-mask CPU-MPS syncs and scatter_reduce_(amax) overhead (~3.8x faster on M4).
                    buf = sc_v.new_zeros((t_n * 7, d_sq), dtype=sc_v.dtype)
                    buf.index_copy_(0, move_id * 7 + local_k, sc_v)
                    buf3 = buf.view(t_n, 7, d_sq)
                    denom = valid_cnt.unsqueeze(1).to(torch.float32).clamp(min=1.0)
                    sq_mean = (buf3.float().sum(dim=1) / denom).to(dtype)
                    slot_m = self.move_k[:7].unsqueeze(0) < valid_cnt.unsqueeze(1)
                    has_any = (valid_cnt > 0).unsqueeze(1).to(dtype)
                    sq_max = (
                        torch.where(slot_m.unsqueeze(-1), buf3, sc_v.new_tensor(-1e4)).amax(dim=1).to(dtype)
                        * has_any
                    )
                else:
                    max_k = int(valid_cnt.max().item())
                    sm = sq_q.new_zeros((t_n, d_sq), dtype=torch.float32)
                    sc_f32 = sc_v.float()
                    for slot_i in range(max_k):
                        m_s = local_k == slot_i
                        sm[move_id[m_s]] += sc_f32[m_s]
                    denom = valid_cnt.unsqueeze(1).to(torch.float32).clamp(min=1.0)
                    sq_mean = (sm / denom).to(dtype)
                    sx = sq_q.new_full((t_n, d_sq), -1e4, dtype=sc_v.dtype)
                    sx.scatter_reduce_(
                        0, move_id.unsqueeze(1).expand(-1, d_sq), sc_v, reduce="amax", include_self=True
                    )
                    has_any = valid.any(dim=1, keepdim=True).to(dtype)
                    sq_max = sx.to(dtype) * has_any
        else:
            gathered = sq_flat.index_select(0, flat_idx).view(t_n, win_len, d_sq)
            tb_h = tb_base_lut.index_select(0, comb_idx).view(t_n, win_len, d_sq)
            if self.config.use_sq_tile_interaction:
                assert (
                    sq_inter_flat is not None
                    and tb_inter_lut is not None
                    and self.sq_inter_out is not None
                )
                d_inter = sq_inter_flat.shape[-1]
                sq_i = sq_inter_flat.index_select(0, flat_idx).view(t_n, win_len, d_inter)
                tb_i = tb_inter_lut.index_select(0, comb_idx).view(t_n, win_len, d_inter)
                sq_comb = gathered + tb_h + self.sq_inter_out(sq_i * tb_i)
            else:
                sq_comb = gathered + tb_h

            valid_f = valid.to(sq_comb.dtype)
            denom = valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            sq_mean = (torch.bmm(valid_f.unsqueeze(1), sq_comb).squeeze(1) / denom).to(dtype)

            has_any = valid.any(dim=1, keepdim=True).to(dtype)
            neg_fill = sq_comb.new_tensor(-1e4)
            # torch.where + amax avoids MPS's slow masked_fill + argmax reduction (~10x faster on Apple Silicon).
            sq_max = torch.where(valid.unsqueeze(-1), sq_comb, neg_fill).amax(dim=1).to(dtype) * has_any

        perim_feats: list[torch.Tensor] = []
        if self.config.use_move_perimeter:
            if sq_perim is None or board_empty is None or self.perim_tile_emb is None:
                raise ValueError("sq_perim and board_empty are required when use_move_perimeter=True")
            # Perpendicular side-neighbors of every newly placed tile (15 + 15) + front/back word end-caps (2) = 32
            # Exact main-diagonal transpose equivariance: (r, c, d) <-> (c, r, 1-d) preserves all 4 sets!
            rr_raw = r0.unsqueeze(1) + k * d0.unsqueeze(1)             # [T, 15]
            cc_raw = c0.unsqueeze(1) + k * (1 - d0).unsqueeze(1)       # [T, 15]
            perp_r = (1 - d0).unsqueeze(1)                             # 1 for H, 0 for V
            perp_c = d0.unsqueeze(1)                                   # 0 for H, 1 for V

            # Side A: (rr - perp_r, cc - perp_c), Side B: (rr + perp_r, cc + perp_c)
            r_a, c_a = rr_raw - perp_r, cc_raw - perp_c
            r_b, c_b = rr_raw + perp_r, cc_raw + perp_c
            in_a = valid & (r_a >= 0) & (r_a < BOARD_DIM) & (c_a >= 0) & (c_a < BOARD_DIM)
            in_b = valid & (r_b >= 0) & (r_b < BOARD_DIM) & (c_b >= 0) & (c_b < BOARD_DIM)
            idx_a = r_a.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_a.clamp(0, BOARD_DIM - 1)
            idx_b = r_b.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_b.clamp(0, BOARD_DIM - 1)

            # Front cap: (r0 - d0, c0 - (1 - d0)), Back cap: (r0 + tlen*d0, c0 + tlen*(1 - d0))
            tlen_l = tiles_length.long()
            r_fc = r0 - d0
            c_fc = c0 - (1 - d0)
            r_bc = r0 + tlen_l * d0
            c_bc = c0 + tlen_l * (1 - d0)
            in_fc = is_place & (r_fc >= 0) & (r_fc < BOARD_DIM) & (c_fc >= 0) & (c_fc < BOARD_DIM)
            in_bc = is_place & (r_bc >= 0) & (r_bc < BOARD_DIM) & (c_bc >= 0) & (c_bc < BOARD_DIM)
            idx_fc = r_fc.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_fc.clamp(0, BOARD_DIM - 1)
            idx_bc = r_bc.clamp(0, BOARD_DIM - 1) * BOARD_DIM + c_bc.clamp(0, BOARD_DIM - 1)

            # Combine all 32 perimeter candidate squares: [T, 32]
            p_idx = torch.cat([idx_a, idx_b, idx_fc.unsqueeze(1), idx_bc.unsqueeze(1)], dim=1)
            p_in = torch.cat([in_a, in_b, in_fc.unsqueeze(1), in_bc.unsqueeze(1)], dim=1)
            p_flat_idx = (env_idx.unsqueeze(1) * BOARD_SQUARES + p_idx).reshape(-1)
            p_empty = board_empty.reshape(-1).index_select(0, p_flat_idx).view(t_n, 32)
            p_valid = p_in & p_empty  # [T, 32]

            # Pair side neighbors with the newly placed letter adjacent to them (0 for end-caps)
            zeros_cap = env_idx.new_zeros((t_n, 2), dtype=torch.long)
            p_tiles = torch.cat([t_long, t_long, zeros_cap], dim=1)  # [T, 32]
            d_perim = sq_perim.shape[-1]
            p_sq = sq_perim.reshape(-1, d_perim).index_select(0, p_flat_idx).view(t_n, 32, d_perim)
            p_comb = p_sq + self.perim_tile_emb(p_tiles)

            p_valid_f = p_valid.to(p_comb.dtype)
            p_mean = (
                torch.bmm(p_valid_f.unsqueeze(1), p_comb).squeeze(1)
                / p_valid_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            ).to(dtype)
            p_has_any = p_valid.any(dim=1, keepdim=True).to(dtype)
            p_neg_fill = p_comb.new_tensor(-1e4)
            p_max = torch.where(p_valid.unsqueeze(-1), p_comb, p_neg_fill).amax(dim=1).to(dtype) * p_has_any
            perim_feats = [p_mean, p_max]

        leave_f = leave_counts.to(dtype) / 7.0
        leave_static = self.leave_static_proj(leave_f)
        if tile_ctx.shape[0] == 1 and (not torch.compiler.is_compiling()):
            leave_ctx = torch.matmul(leave_f.to(tile_ctx.dtype), tile_ctx[0]).to(dtype)
        else:
            leave_ctx = torch.bmm(
                leave_f.to(tile_ctx.dtype).unsqueeze(1),
                tile_ctx.index_select(0, env_idx),
            ).squeeze(1).to(dtype)

        blanks_used = (
            (tb_long > 0)
            & (valid | (is_exch.unsqueeze(1) & (k < tiles_length.long().unsqueeze(1))))
        ).sum(dim=1).to(dtype) / 2.0
        move_scalars = torch.stack(
            [
                score.to(dtype) / 50.0,
                tiles_played.to(dtype) / 7.0,
                tiles_length.to(dtype) / 15.0,
                is_place.to(dtype),
                is_exch.to(dtype),
                is_pass.to(dtype),
                is_bingo.to(dtype),
                blanks_used,
                (is_place & (d0 == 1)).to(dtype),
            ],
            dim=-1,
        )

        move_feat = torch.cat(
            [sq_mean, sq_max, *perim_feats, leave_static, leave_ctx, move_scalars],
            dim=-1,
        )
        h = F.gelu(self.q_ln1(cls_out.index_select(0, env_idx) + self.q_move_fc1(move_feat)))

        if (
            h.dtype == torch.float16
            and self.q_fc2.weight.dtype == torch.float16
            and self.q_ln2.weight.dtype == torch.float16
            and not torch.is_autocast_enabled(h.device.type)
        ):
            h = F.gelu(self.q_ln2(self.q_fc2(h)))
            h32 = h.float()
        else:
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                h32 = F.gelu(self.q_ln2(self.q_fc2(h.float())))

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            wdl_logits = self.wdl_head(h32)
            spread_pred = self.spread_head(h32).squeeze(-1)
            if self.config.residual_spread:
                if cur_lead is None:
                    raise ValueError("cur_lead is required when residual_spread=True")
                spread_pred = spread_pred + (cur_lead.index_select(0, env_idx).float() + score.float()) / 100.0
        return wdl_logits, spread_pred, h32

    def forward_played(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Training forward pass for B (obs, played_move) pairs."""
        cls_out, sq_q, tile_ctx, sq_perim, board_empty = self.encode_board_with_perim(
            board_tiles=batch["board_tiles"],
            board_is_blank=batch["board_is_blank"],
            cross_sets=batch["cross_sets"],
            cross_scores=batch["cross_scores"],
            anchors=batch["anchors"],
            my_rack=batch["my_rack"],
            unseen_counts=batch["unseen_counts"],
            scalars=batch["scalars"],
        )
        b = cls_out.shape[0]
        env_idx = torch.arange(b, device=cls_out.device, dtype=torch.long)
        cur_lead = batch["scalars"][:, 0].float() - batch["scalars"][:, 1].float()
        return self.score_moves_csr(
            cls_out=cls_out,
            sq_q=sq_q,
            tile_ctx=tile_ctx,
            move_env_idx=env_idx,
            move_type=batch["move_type"],
            row=batch["row"],
            col=batch["col"],
            dir_=batch["dir"],
            tiles_length=batch["tiles_length"],
            tiles_played=batch["tiles_played"],
            tiles=batch["tiles"],
            tile_is_blank=batch["tile_is_blank"],
            score=batch["score"],
            leave_counts=batch["leave_counts"],
            is_bingo=batch["is_bingo"],
            cur_lead=cur_lead,
            sq_perim=sq_perim,
            board_empty=board_empty,
        )


    def forward_played_with_aux(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rung 2 training forward pass returning `(wdl_logits, spread_pred, spatial_logits [B, 225, 4])`."""
        x = self.encode_trunk(
            board_tiles=batch["board_tiles"],
            board_is_blank=batch["board_is_blank"],
            cross_sets=batch["cross_sets"],
            cross_scores=batch["cross_scores"],
            anchors=batch["anchors"],
            my_rack=batch["my_rack"],
            unseen_counts=batch["unseen_counts"],
            scalars=batch["scalars"],
        )
        sq_tok = x[:, 1 : 1 + BOARD_SQUARES, :]
        cls_h = self.q_cls_fc1(x[:, 0, :])
        sq_q = self.sq_q_proj(sq_tok)
        tile_ctx = self.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])
        sq_perim = self.sq_perim_proj(sq_tok) if self.sq_perim_proj is not None else None
        board_empty = (
            (batch["board_tiles"].reshape(cls_h.shape[0], BOARD_SQUARES) == 0)
            if self.sq_perim_proj is not None
            else None
        )

        b = cls_h.shape[0]
        env_idx = torch.arange(b, device=cls_h.device, dtype=torch.long)
        cur_lead = batch["scalars"][:, 0].float() - batch["scalars"][:, 1].float()
        wdl_logits, spread_pred = self.score_moves_csr(
            cls_out=cls_h,
            sq_q=sq_q,
            tile_ctx=tile_ctx,
            move_env_idx=env_idx,
            move_type=batch["move_type"],
            row=batch["row"],
            col=batch["col"],
            dir_=batch["dir"],
            tiles_length=batch["tiles_length"],
            tiles_played=batch["tiles_played"],
            tiles=batch["tiles"],
            tile_is_blank=batch["tile_is_blank"],
            score=batch["score"],
            leave_counts=batch["leave_counts"],
            is_bingo=batch["is_bingo"],
            cur_lead=cur_lead,
            sq_perim=sq_perim,
            board_empty=board_empty,
        )
        spatial_logits = self.spatial_aux_logits(x)
        return wdl_logits, spread_pred, spatial_logits

    def forward_played_full_aux(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Training forward pass returning `(wdl_logits, spread_pred, spatial_logits, opp_reply_pred)`."""
        x = self.encode_trunk(
            board_tiles=batch["board_tiles"],
            board_is_blank=batch["board_is_blank"],
            cross_sets=batch["cross_sets"],
            cross_scores=batch["cross_scores"],
            anchors=batch["anchors"],
            my_rack=batch["my_rack"],
            unseen_counts=batch["unseen_counts"],
            scalars=batch["scalars"],
        )
        sq_tok = x[:, 1 : 1 + BOARD_SQUARES, :]
        cls_h = self.q_cls_fc1(x[:, 0, :])
        sq_q = self.sq_q_proj(sq_tok)
        tile_ctx = self.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])
        sq_perim = self.sq_perim_proj(sq_tok) if self.sq_perim_proj is not None else None
        board_empty = (
            (batch["board_tiles"].reshape(cls_h.shape[0], BOARD_SQUARES) == 0)
            if self.sq_perim_proj is not None
            else None
        )

        b = cls_h.shape[0]
        env_idx = torch.arange(b, device=cls_h.device, dtype=torch.long)
        cur_lead = batch["scalars"][:, 0].float() - batch["scalars"][:, 1].float()
        wdl_logits, spread_pred, h32 = self._score_moves_chunk_with_h32(
            cls_out=cls_h,
            sq_q=sq_q,
            tile_ctx=tile_ctx,
            move_env_idx=env_idx,
            move_type=batch["move_type"],
            row=batch["row"],
            col=batch["col"],
            dir_=batch["dir"],
            tiles_length=batch["tiles_length"],
            tiles_played=batch["tiles_played"],
            tiles=batch["tiles"],
            tile_is_blank=batch["tile_is_blank"],
            score=batch["score"],
            leave_counts=batch["leave_counts"],
            is_bingo=batch["is_bingo"],
            cur_lead=cur_lead,
            sq_perim=sq_perim,
            board_empty=board_empty,
        )
        spatial_logits = self.spatial_aux_logits(x) if self.spatial_aux_head is not None else None
        opp_reply_pred: torch.Tensor | None = None
        if self.opp_reply_score_head is not None:
            with torch.amp.autocast(device_type=h32.device.type, enabled=False):
                opp_reply_pred = self.opp_reply_score_head(h32.float()).squeeze(-1)
        return wdl_logits, spread_pred, spatial_logits, opp_reply_pred

    def forward_multi_move(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Encode B boards ONCE and score K candidate moves per board (`[B, K, ...]`).

        Returns `(wdl_logits [B, K, 3], spread_pred [B, K], opp_reply_pred [B, K] | None)`.
        """
        x = self.encode_trunk(
            board_tiles=batch["board_tiles"],
            board_is_blank=batch["board_is_blank"],
            cross_sets=batch["cross_sets"],
            cross_scores=batch["cross_scores"],
            anchors=batch["anchors"],
            my_rack=batch["my_rack"],
            unseen_counts=batch["unseen_counts"],
            scalars=batch["scalars"],
        )
        sq_tok = x[:, 1 : 1 + BOARD_SQUARES, :]
        cls_h = self.q_cls_fc1(x[:, 0, :])
        sq_q = self.sq_q_proj(sq_tok)
        tile_ctx = self.tile_ctx_proj(x[:, 1 + BOARD_SQUARES :, :])
        sq_perim = self.sq_perim_proj(sq_tok) if self.sq_perim_proj is not None else None
        board_empty = (
            (batch["board_tiles"].reshape(cls_h.shape[0], BOARD_SQUARES) == 0)
            if self.sq_perim_proj is not None
            else None
        )

        b, k = batch["move_type"].shape[:2]
        t = b * k
        env_idx = torch.arange(b, device=cls_h.device, dtype=torch.long).repeat_interleave(k)
        cur_lead = batch["scalars"][:, 0].float() - batch["scalars"][:, 1].float()

        wdl_flat, sp_flat, h32 = self._score_moves_chunk_with_h32(
            cls_out=cls_h,
            sq_q=sq_q,
            tile_ctx=tile_ctx,
            move_env_idx=env_idx,
            move_type=batch["move_type"].reshape(t),
            row=batch["row"].reshape(t),
            col=batch["col"].reshape(t),
            dir_=batch["dir"].reshape(t),
            tiles_length=batch["tiles_length"].reshape(t),
            tiles_played=batch["tiles_played"].reshape(t),
            tiles=batch["tiles"].reshape(t, 15),
            tile_is_blank=batch["tile_is_blank"].reshape(t, 15),
            score=batch["score"].reshape(t),
            leave_counts=batch["leave_counts"].reshape(t, ALPHABET_SIZE),
            is_bingo=batch["is_bingo"].reshape(t),
            cur_lead=cur_lead,
            sq_perim=sq_perim,
            board_empty=board_empty,
        )
        wdl_logits = wdl_flat.reshape(b, k, 3)
        spread_pred = sp_flat.reshape(b, k)
        opp_reply_pred: torch.Tensor | None = None
        if self.opp_reply_score_head is not None:
            with torch.amp.autocast(device_type=h32.device.type, enabled=False):
                opp_reply_pred = self.opp_reply_score_head(h32.float()).reshape(b, k)
        return wdl_logits, spread_pred, opp_reply_pred


def get_transpose_sq_perm(device: torch.device | str = "cpu") -> torch.Tensor:
    """Return involution index `[225]` mapping square `(r, c)` <-> `(c, r)`."""
    idx = torch.arange(BOARD_SQUARES, device=device, dtype=torch.long)
    r = idx // BOARD_DIM
    c = idx % BOARD_DIM
    return c * BOARD_DIM + r


def unpack_packed_mask_torch(packed: torch.Tensor) -> torch.Tensor:
    """Unpack MSB-first bit-packed `uint8[B, 29]` mask on GPU into `float32[B, 225]` in {0, 1}."""
    shifts = torch.arange(7, -1, -1, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(packed.shape[0], -1)
    return bits[:, :BOARD_SQUARES].float()


def pack_mask_torch(bits_225: torch.Tensor) -> torch.Tensor:
    """Pack `[B, 225]` binary tensor into MSB-first `uint8[B, 29]` matching `np.packbits`."""
    b = bits_225.shape[0]
    pad_len = 29 * 8 - BOARD_SQUARES  # 7
    bits_u8 = (bits_225 > 0.5).to(torch.uint8)
    padded = F.pad(bits_u8, (0, pad_len), value=0).view(b, 29, 8)
    shifts = torch.arange(7, -1, -1, device=bits_225.device, dtype=torch.uint8)
    return (padded << shifts).sum(dim=-1, dtype=torch.uint8)


def transpose_packed_mask_torch(
    packed: torch.Tensor,
    mask: torch.Tensor,
    sq_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply main-diagonal transpose `(r, c) <-> (c, r)` to selected rows of a packed `[B, 29]` mask."""
    perm = get_transpose_sq_perm(packed.device) if sq_perm is None else sq_perm
    bits = unpack_packed_mask_torch(packed)
    bits_t = torch.where(mask.unsqueeze(1), bits[:, perm], bits)
    return pack_mask_torch(bits_t)


def transpose_batch_torch(
    batch: dict[str, torch.Tensor],
    mask: torch.Tensor,
    sq_perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Apply exact main-diagonal board symmetry `(r, c) <-> (c, r)` to samples where `mask` is True.

    Under main-diagonal transposition:
      - Standard crossword bonus layout is exactly invariant.
      - Left-to-right horizontal words become top-to-bottom vertical words (reading order preserved).
      - `board_tiles`, `board_is_blank` permute squares via `sq_perm`.
      - `cross_sets`, `cross_scores`, `anchors` permute squares AND swap H(0) <-> V(1).
      - Tile placements (`move_type == 0`) swap `row <-> col` and `dir -> 1 - dir`; exchanges/passes
        are unchanged.
      - Bit-packed spatial masks (`my_placed_mask`, `opp_reply_mask`) permute squares via `sq_perm`.
    """
    out = dict(batch)
    dev = batch["board_tiles"].device
    perm = get_transpose_sq_perm(dev) if sq_perm is None else sq_perm
    m1 = mask.unsqueeze(1)        # [B, 1]
    m2 = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1]

    for key in ("board_tiles", "board_is_blank"):
        if key in out:
            x = out[key]
            out[key] = torch.where(m1, x[:, perm], x)
    for key in ("cross_sets", "cross_scores", "anchors"):
        if key in out:
            x = out[key]
            out[key] = torch.where(m2, x[:, perm].flip(-1), x)

    if "move_type" in out and "row" in out and "col" in out and "dir" in out:
        is_place = (out["move_type"] == 0) & mask
        row_orig = out["row"]
        col_orig = out["col"]
        dir_orig = out["dir"]
        out["row"] = torch.where(is_place, col_orig, row_orig)
        out["col"] = torch.where(is_place, row_orig, col_orig)
        out["dir"] = torch.where(is_place, 1 - dir_orig, dir_orig)

    for key in ("my_placed_mask", "opp_reply_mask"):
        if key in out:
            out[key] = transpose_packed_mask_torch(out[key], mask, sq_perm=perm)

    return out


def compute_opp_reply_score_loss(
    opp_reply_pred: torch.Tensor,   # [B] float32 (normalized / 50.0)
    opp_reply_score: torch.Tensor,  # [B] int16/float
    has_opp_reply: torch.Tensor,    # [B] uint8/bool
    beta: float = 0.5,
) -> torch.Tensor:
    """Masked SmoothL1 loss for move-conditioned opponent immediate reply score."""
    mask = (has_opp_reply > 0).float()
    target = opp_reply_score.float() / 50.0
    loss_vec = F.smooth_l1_loss(opp_reply_pred.float(), target, beta=beta, reduction="none")
    return (loss_vec * mask).sum() / mask.sum().clamp(min=1.0)


def compute_spatial_aux_losses(
    spatial_logits: torch.Tensor,   # [B, 225, 4] float32
    board_tiles: torch.Tensor,      # [B, 225] uint8
    my_placed_packed: torch.Tensor, # [B, 29] uint8
    opp_reply_packed: torch.Tensor, # [B, 29] uint8
    has_opp_reply: torch.Tensor,    # [B] uint8
    wdl_target: torch.Tensor,       # [B] long (0=loss, 1=draw, 2=win)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked per-empty-square BCE losses for the 4 Rung 2 spatial auxiliary heads.

    Heads:
      0: my_placed          (all samples, empty squares)
      1: opp_reply          (has_opp_reply == 1, empty squares)
      2: my_placed_win      (wdl == 2, empty squares)
      3: opp_reply_opp_win  (has_opp_reply == 1 & wdl == 0, empty squares)
    """
    empty_sq = (board_tiles.reshape(-1, BOARD_SQUARES) == 0).float()  # [B, 225]
    my_target = unpack_packed_mask_torch(my_placed_packed)
    opp_target = unpack_packed_mask_torch(opp_reply_packed)

    has_opp = (has_opp_reply > 0).float().unsqueeze(1)           # [B, 1]
    is_win = (wdl_target == 2).float().unsqueeze(1)              # [B, 1]
    is_opp_win = ((wdl_target == 0) & (has_opp_reply > 0)).float().unsqueeze(1)  # [B, 1]

    def _masked_bce(logits_sq: torch.Tensor, target_sq: torch.Tensor, mask_sq: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits_sq.float(), target_sq, reduction="none")
        denom = mask_sq.sum().clamp(min=1.0)
        return (bce * mask_sq).sum() / denom

    l_my = _masked_bce(spatial_logits[:, :, 0], my_target, empty_sq)
    l_opp = _masked_bce(spatial_logits[:, :, 1], opp_target, empty_sq * has_opp)
    l_my_win = _masked_bce(spatial_logits[:, :, 2], my_target, empty_sq * is_win)
    l_opp_win = _masked_bce(spatial_logits[:, :, 3], opp_target, empty_sq * is_opp_win)
    return l_my, l_opp, l_my_win, l_opp_win


def compute_rank_score_from_wp(
    wp: torch.Tensor,
    spread_pred: torch.Tensor,
    saturation_threshold: float = 0.94,
) -> torch.Tensor:
    """Compute move-ranking score from expected win prob `wp` and `spread_pred` (/100)."""
    wp_f = wp.float()
    sp_sig = torch.sigmoid(spread_pred.float())

    hi_thresh = 0.5 * (1.0 + saturation_threshold)  # 0.97 for 0.94
    lo_thresh = 0.5 * (1.0 - saturation_threshold)  # 0.03 for 0.94

    hi_score = hi_thresh + (1.0 - hi_thresh) * wp_f + 0.02 * sp_sig
    lo_score = lo_thresh * wp_f + 0.02 * (sp_sig - 1.0)

    rank = torch.where(wp_f > hi_thresh, hi_score, wp_f)
    rank = torch.where(wp_f < lo_thresh, lo_score, rank)
    return rank


def compute_rank_score(
    wdl_logits: torch.Tensor,
    spread_pred: torch.Tensor,
    saturation_threshold: float = 0.94,
) -> torch.Tensor:
    """Compute move-ranking score from `(wdl_logits, spread_pred)`.

    - In the normal regime (`|2*wp - 1| <= saturation_threshold`): strictly expected win prob
      `wp = P(win) + 0.5 * P(draw)`.
    - In the saturated blowout regime (`|2*wp - 1| > saturation_threshold`): uses predicted
      spread (`spread_pred`, in units of 100 pts) to break blowout saturation while preserving
      strict ordering above/below the unsaturated band.
    """
    probs = F.softmax(wdl_logits.float(), dim=-1)
    wp = probs[:, 2] + 0.5 * probs[:, 1]
    return compute_rank_score_from_wp(wp, spread_pred, saturation_threshold=saturation_threshold)


class CoarseQHead(nn.Module):
    """Lightweight frozen-trunk coarse pre-filter head for 2-stage coarse->fine CSR Q-scoring.

    Consumes `ZeroberryQNet.encode_board_with_perim` outputs `(cls_h, sq_q, tile_ctx)` without
    modifying any frozen trunk/Q-head weights. Produces one scalar score per legal move using:
      - 2-channel rank-`r_sq` bilinear `(square, tile, blank)` scalar LUT `[B, 225, 54, 2]`
      - `n_lv`-dim contextual + static leave projection `[B, 27, n_lv]`
      - 9 move scalars + board-conditioned `cls_h` bias into a tiny `[12 + n_lv -> d_h -> 1]` MLP.
    Strictly per-move (exact permutation invariance) and strictly zero-prior.
    """

    def __init__(
        self,
        d_q_hidden: int = 256,
        d_sq: int = 64,
        d_tc: int = 32,
        r_sq: int = 12,
        n_lv: int = 4,
        d_h: int = 24,
    ) -> None:
        super().__init__()
        self.d_q_hidden = int(d_q_hidden)
        self.d_sq = int(d_sq)
        self.d_tc = int(d_tc)
        self.r_sq = int(r_sq)
        self.n_lv = int(n_lv)
        self.d_h = int(d_h)

        self.sq_u0 = nn.Linear(self.d_sq, self.r_sq, bias=False)
        self.sq_u1 = nn.Linear(self.d_sq, self.r_sq, bias=False)
        self.sq_b = nn.Linear(self.d_sq, 2)
        self.tb_u0 = nn.Embedding(54, self.r_sq)
        self.tb_u1 = nn.Embedding(54, self.r_sq)
        self.tb_b = nn.Embedding(54, 2)

        self.lv_ctx = nn.Linear(self.d_tc, self.n_lv, bias=False)
        self.lv_static = nn.Parameter(torch.zeros(ALPHABET_SIZE, self.n_lv))

        in_dim = 3 + self.n_lv + 9
        self.cls_bias = nn.Linear(self.d_q_hidden, self.d_h)
        self.fc1 = nn.Linear(in_dim, self.d_h, bias=False)
        self.fc2 = nn.Linear(self.d_h, 1)
        self.register_buffer("move_k", torch.arange(15, dtype=torch.long), persistent=False)
        self._metal_w_cache: tuple[torch.device, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def invalidate_eval_caches(self) -> None:
        self._metal_w_cache = None

    def train(self, mode: bool = True) -> CoarseQHead:
        self.invalidate_eval_caches()
        return super().train(mode)

    def _apply(self, fn: Any, recurse: bool = True) -> CoarseQHead:
        self.invalidate_eval_caches()
        return super()._apply(fn, recurse)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.invalidate_eval_caches()
        super()._load_from_state_dict(*args, **kwargs)

    def config_dict(self) -> dict[str, int]:
        return {
            "d_q_hidden": self.d_q_hidden,
            "d_sq": self.d_sq,
            "d_tc": self.d_tc,
            "r_sq": self.r_sq,
            "n_lv": self.n_lv,
            "d_h": self.d_h,
        }

    def precompute_board_tables(
        self,
        cls_h: torch.Tensor,
        sq_q: torch.Tensor,
        tile_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Precompute per-board `(lut [B*225*54, 2], w_lv [B, 27, n_lv], cls_b [B, d_h])` once before chunking."""
        dtype = cls_h.dtype
        u0 = self.sq_u0(sq_q)
        u1 = self.sq_u1(sq_q)
        sb = self.sq_b(sq_q)
        lut0 = (
            torch.matmul(u0, self.tb_u0.weight.to(dtype).t())
            + sb[..., 0:1]
            + self.tb_b.weight.to(dtype)[:, 0].view(1, 1, 54)
        )
        lut1 = (
            torch.matmul(u1, self.tb_u1.weight.to(dtype).t())
            + sb[..., 1:2]
            + self.tb_b.weight.to(dtype)[:, 1].view(1, 1, 54)
        )
        lut = torch.stack([lut0, lut1], dim=-1).reshape(-1, 2)
        w_lv = (self.lv_ctx(tile_ctx.to(dtype)) + self.lv_static.to(dtype).unsqueeze(0)) / 7.0
        cls_b = self.cls_bias(cls_h)
        return lut, w_lv, cls_b

    def forward(
        self,
        cls_h: torch.Tensor,
        sq_q: torch.Tensor,
        tile_ctx: torch.Tensor,
        move_env_idx: torch.Tensor,
        move_type: torch.Tensor,
        row: torch.Tensor,
        col: torch.Tensor,
        dir_: torch.Tensor,
        tiles_length: torch.Tensor,
        tiles_played: torch.Tensor,
        tiles: torch.Tensor,
        tile_is_blank: torch.Tensor,
        score: torch.Tensor,
        leave_counts: torch.Tensor,
        is_bingo: torch.Tensor,
        *,
        max_move_len: int | None = None,
        precomputed: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return FP32 `[T]` coarse ranking logits (strictly per-move, permutation-invariant)."""
        dtype = cls_h.dtype
        t_n = move_env_idx.shape[0]
        if t_n == 0:
            return cls_h.new_empty((0,), dtype=torch.float32)

        win_len = int(max_move_len) if (max_move_len is not None and 1 <= int(max_move_len) < 15) else 15
        if (
            (not self.training)
            and (not torch.is_grad_enabled())
            and (not torch.compiler.is_compiling())
            and cls_h.device.type == "mps"
            and dtype == torch.float16
            and self.n_lv == 8
            and self.d_h == 32
            and move_env_idx.dtype == torch.int32
            and move_type.dtype == torch.uint8
            and row.dtype == torch.uint8
            and col.dtype == torch.uint8
            and dir_.dtype == torch.uint8
            and tiles_length.dtype == torch.uint8
            and tiles_played.dtype == torch.uint8
            and tiles.dtype == torch.uint8
            and tiles.shape[1] == 15
            and tile_is_blank.dtype == torch.uint8
            and tile_is_blank.shape[1] == 15
            and score.dtype in (torch.int32, torch.int16)
            and leave_counts.dtype == torch.uint8
            and leave_counts.shape[1] == ALPHABET_SIZE
            and is_bingo.dtype == torch.uint8
        ):
            from zeroberry.models.metal_kernels import get_metal_kernels

            mlib = get_metal_kernels()
            if mlib is not None:
                if precomputed is not None:
                    lut, w_lv, cls_b = precomputed
                else:
                    lut, w_lv, cls_b = self.precompute_board_tables(cls_h, sq_q, tile_ctx)
                if (
                    lut.dtype == torch.float16
                    and w_lv.dtype == torch.float16
                    and cls_b.dtype == torch.float16
                    and w_lv.shape[0] == cls_b.shape[0]
                ):
                    w_cache = self._metal_w_cache
                    if w_cache is None or w_cache[0] != cls_h.device:
                        fc1_w = self.fc1.weight.detach().float().contiguous()
                        fc1_b = (
                            self.fc1.bias.detach().float().contiguous()
                            if self.fc1.bias is not None
                            else torch.zeros(self.d_h, device=cls_h.device, dtype=torch.float32)
                        )
                        fc2_w = self.fc2.weight.detach().float().reshape(-1).contiguous()
                        fc2_b = (
                            self.fc2.bias.detach().float().reshape(-1).contiguous()
                            if self.fc2.bias is not None
                            else torch.zeros(1, device=cls_h.device, dtype=torch.float32)
                        )
                        w_cache = (cls_h.device, fc1_w, fc1_b, fc2_w, fc2_b)
                        self._metal_w_cache = w_cache
                    _, fc1_w, fc1_b, fc2_w, fc2_b = w_cache
                    out = torch.empty((t_n,), device=cls_h.device, dtype=torch.float32)
                    p_t = torch.tensor([t_n, win_len], device=cls_h.device, dtype=torch.int32)
                    sc_i32 = score if score.dtype == torch.int32 else score.to(torch.int32)
                    mlib.coarse_q_score_8_32(
                        lut.contiguous(),
                        w_lv.contiguous(),
                        cls_b.contiguous(),
                        fc1_w,
                        fc1_b,
                        fc2_w,
                        fc2_b,
                        move_env_idx.contiguous(),
                        move_type.contiguous(),
                        row.contiguous(),
                        col.contiguous(),
                        dir_.contiguous(),
                        tiles_length.contiguous(),
                        tiles_played.contiguous(),
                        tiles.contiguous(),
                        tile_is_blank.contiguous(),
                        sc_i32.contiguous(),
                        leave_counts.contiguous(),
                        is_bingo.contiguous(),
                        out,
                        p_t,
                        threads=t_n,
                    )
                    return out

        env_idx = move_env_idx.long()
        mtype = move_type.long()
        r0 = row.long()
        c0 = col.long()
        d0 = dir_.long()
        t_long = tiles[:, :win_len].long()
        tb_long = tile_is_blank[:, :win_len].long()

        is_place = mtype == 0
        is_exch = mtype == 1
        is_pass = mtype == 2
        k = self.move_k[:win_len].unsqueeze(0)
        rr = (r0.unsqueeze(1) + k * d0.unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        cc = (c0.unsqueeze(1) + k * (1 - d0).unsqueeze(1)).clamp(0, BOARD_DIM - 1)
        sq_idx = rr * BOARD_DIM + cc
        valid = is_place.unsqueeze(1) & (t_long > 0)

        if precomputed is not None:
            lut, w_lv, cls_b = precomputed
        else:
            lut, w_lv, cls_b = self.precompute_board_tables(cls_h, sq_q, tile_ctx)

        flat_lut_idx = ((env_idx.unsqueeze(1) * BOARD_SQUARES + sq_idx) * 54 + (t_long * 2 + tb_long)).reshape(-1)
        vals = lut.index_select(0, flat_lut_idx).view(t_n, win_len, 2)
        vf = valid.to(dtype)
        sq_sum = (vals[..., 0] * vf).sum(dim=1, keepdim=True)
        sq_mean = sq_sum / vf.sum(dim=1, keepdim=True).clamp(min=1.0)
        sq_max = (
            torch.where(valid, vals[..., 1], vals.new_tensor(-1e4)).amax(dim=1, keepdim=True)
            * valid.any(dim=1, keepdim=True).to(dtype)
        )

        if w_lv.shape[0] == 1:
            lv_feat = torch.matmul(leave_counts.to(dtype), w_lv[0])
        elif self.n_lv == 1:
            lv_feat = (leave_counts.to(dtype) * w_lv.squeeze(-1).index_select(0, env_idx)).sum(dim=-1, keepdim=True)
        else:
            lv_feat = torch.bmm(
                leave_counts.to(dtype).unsqueeze(1),
                w_lv.index_select(0, env_idx),
            ).squeeze(1)

        blanks_used = (
            (tb_long > 0)
            & (valid | (is_exch.unsqueeze(1) & (k < tiles_length.long().unsqueeze(1))))
        ).sum(dim=1).to(dtype) / 2.0
        move_scalars = torch.stack(
            [
                score.to(dtype) / 50.0,
                tiles_played.to(dtype) / 7.0,
                tiles_length.to(dtype) / 15.0,
                is_place.to(dtype),
                is_exch.to(dtype),
                is_pass.to(dtype),
                is_bingo.to(dtype),
                blanks_used,
                (is_place & (d0 == 1)).to(dtype),
            ],
            dim=-1,
        )
        feat = torch.cat([sq_sum / 7.0, sq_mean, sq_max, lv_feat, move_scalars], dim=-1)
        h = F.gelu(cls_b.index_select(0, env_idx) + self.fc1(feat))
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            return self.fc2(h.float()).squeeze(-1)


def q_trunk_fingerprint(model: ZeroberryQNet) -> str:
    """Stable SHA-256 fingerprint of a `ZeroberryQNet` trunk+head weights (for CoarseQHead pairing)."""
    import hashlib

    h = hashlib.sha256()
    for name in ("q_cls_fc1.weight", "sq_q_proj.weight", "tile_ctx_proj.weight", "wdl_head.weight"):
        t = dict(model.named_parameters()).get(name)
        if t is not None:
            h.update(name.encode())
            h.update(t.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def select_coarse_topk(
    coarse_scores: torch.Tensor,
    env_idx: torch.Tensor,
    b_cnt: int,
    k: int,
    *,
    env_offs_np: np.ndarray | None = None,
) -> torch.Tensor:
    """2-bucket segmented per-board top-`k` selection on CSR `coarse_scores [T]`.

    Handles skewed blank boards (e.g. 24k moves alongside 300-move boards) in `<= 2 * T`
    working memory, `n_moves < k`, zero-move boards, and `b_cnt == 1`. Assumes `env_idx` is
    non-decreasing (standard CSR layout); falls back to stable sort if non-monotonic.
    Returns 1D `int64` indices into `[0, T)`.
    """
    t_n = int(coarse_scores.shape[0])
    if t_n == 0 or k <= 0:
        return torch.empty((0,), dtype=torch.long, device=coarse_scores.device)
    if b_cnt == 1:
        if t_n <= k:
            return torch.arange(t_n, dtype=torch.long, device=coarse_scores.device)
        _, idx = torch.topk(coarse_scores, k=k, sorted=False)
        return idx

    # On MPS with precomputed CSR offsets (unified memory), CPU np.argpartition avoids
    # slow MPS bincount + nonzero + 4 CPU-GPU syncs (~1.6x faster on M4).
    if (
        coarse_scores.device.type == "mps"
        and env_offs_np is not None
        and len(env_offs_np) == b_cnt + 1
        and int(env_offs_np[0]) == 0
        and int(env_offs_np[-1]) == t_n
    ):
        ck_np = coarse_scores.detach().cpu().numpy()
        parts_np: list[np.ndarray] = []
        for bi in range(b_cnt):
            o0 = int(env_offs_np[bi])
            o1 = int(env_offs_np[bi + 1])
            c_i = o1 - o0
            if c_i <= 0:
                continue
            if c_i <= k:
                parts_np.append(np.arange(o0, o1, dtype=np.int64))
            else:
                seg = ck_np[o0:o1]
                top = np.argpartition(seg, c_i - k)[c_i - k :]
                parts_np.append(top.astype(np.int64) + o0)
        if not parts_np:
            return torch.empty((0,), dtype=torch.long, device=coarse_scores.device)
        sel_np = parts_np[0] if len(parts_np) == 1 else np.concatenate(parts_np)
        return torch.from_numpy(sel_np).to(coarse_scores.device)

    e_long = env_idx.long()
    is_mono = bool((e_long[1:] >= e_long[:-1]).all().item()) if t_n > 1 else True
    if not is_mono:
        order = torch.argsort(e_long, stable=True)
        sub_sel = select_coarse_topk(coarse_scores.index_select(0, order), e_long.index_select(0, order), b_cnt, k)
        return order.index_select(0, sub_sel)

    cnt = torch.bincount(e_long, minlength=b_cnt)
    offs = torch.zeros(b_cnt + 1, dtype=torch.long, device=coarse_scores.device)
    offs[1:] = cnt.cumsum(0)
    thr = max(k, int((2 * t_n) // max(1, b_cnt)))
    small_b = torch.nonzero((cnt > 0) & (cnt <= thr), as_tuple=False).squeeze(-1)
    large_b = torch.nonzero(cnt > thr, as_tuple=False).squeeze(-1)

    sel_parts: list[torch.Tensor] = []
    if small_b.numel() > 0:
        c_s = cnt.index_select(0, small_b)
        max_s = int(c_s.max().item())
        o_s = offs.index_select(0, small_b)
        if max_s <= k:
            for o_i, c_i in zip(o_s.cpu().tolist(), c_s.cpu().tolist()):
                sel_parts.append(torch.arange(o_i, o_i + c_i, dtype=torch.long, device=coarse_scores.device))
        else:
            bs = int(small_b.numel())
            ar = torch.arange(max_s, dtype=torch.long, device=coarse_scores.device).unsqueeze(0)
            c_s2 = c_s.unsqueeze(1)
            o_s2 = o_s.unsqueeze(1)
            v_m = ar < c_s2
            idx_mat = (o_s2 + ar).clamp(max=t_n - 1)
            sc_mat = torch.where(
                v_m,
                coarse_scores.index_select(0, idx_mat.reshape(-1)).view(bs, max_s),
                coarse_scores.new_tensor(-1e30),
            )
            _, top_loc = torch.topk(sc_mat, k=k, dim=1, sorted=False)
            top_v = top_loc < c_s2
            sel_parts.append((o_s2 + top_loc)[top_v])

    if large_b.numel() > 0:
        offs_l = offs.index_select(0, large_b).cpu().tolist()
        cnt_l = cnt.index_select(0, large_b).cpu().tolist()
        for o_i, c_i in zip(offs_l, cnt_l):
            if c_i <= k:
                sel_parts.append(torch.arange(o_i, o_i + c_i, dtype=torch.long, device=coarse_scores.device))
            else:
                _, tl_i = torch.topk(coarse_scores[o_i : o_i + c_i], k=k, sorted=False)
                sel_parts.append(tl_i + o_i)

    if not sel_parts:
        return torch.empty((0,), dtype=torch.long, device=coarse_scores.device)
    return torch.cat(sel_parts, dim=0) if len(sel_parts) > 1 else sel_parts[0]
