"""Board-cached late-fusion world-conditioned leaf evaluator (`ZeroBerryCachedVLeaf`).

Strictly zero-prior and frozen-trunk:
  1. Reuses post-move board+tile tokens computed ONCE per root candidate `a` by a frozen
     blind `ZeroBerryASNet` (`M` trunk passes total, NOT `M * R`!).
  2. Pre-aggregates tile-to-board cross-set hook summaries and K/V projections ONCE per
     candidate `a` (`encode_cache`).
  3. Evaluates `R` sampled `(my_rack_after, opp_rack)` worlds (strictly sampled from the
     public unseen pool or public `ZeroBerry-Belief` posterior) in a single ultra-fast
     2-layer cross-attention head (~2.6 MFLOPs/world -> ~3 ms for 3,072 worlds on M4!).
  4. Outputs zero-init logit and spread residuals added directly to the frozen blind
     `ZeroBerry-AS` root prediction (guaranteeing exact step-0 parity and zero trunk drift).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import AfterstatePool, CSRMovesView, GameContext, ObsView
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.qnet import (
    DEFAULT_TILE_COUNTS,
    DEFAULT_TILE_SCORES,
    encode_bonus_types,
    resolve_amp_dtype,
)


@dataclass(frozen=True)
class CachedVLeafConfig:
    d_trunk: int = 256
    d_leaf: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.0
    use_opp_reply_aux: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CachedVLeafConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class VLeafBoardCache:
    """Cached per-candidate board context reused across all R sampled worlds."""

    kv_k: list[torch.Tensor]       # list[L] of [M, H, 253, Dh]
    kv_v: list[torch.Tensor]       # list[L] of [M, H, 253, Dh]
    cls_leaf: torch.Tensor         # [M, d_leaf]
    tile_leaf: torch.Tensor        # [M, 27, d_leaf]
    hook_leaf: torch.Tensor        # [M, 27, d_leaf]
    base_wdl_logits: torch.Tensor  # [M, 3] float32
    base_spread_pred: torch.Tensor # [M] float32
    bag_after: torch.Tensor        # [M] float32
    unseen_after: torch.Tensor     # [M, 27] float32
    leave_counts: torch.Tensor     # [M, 27] float32


class _CrossAttnWorldBlock(nn.Module):
    """Pre-LN cross-attention from Q_len world rack queries to 253 cached board+tile KV tokens."""

    def __init__(self, d_leaf: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_leaf % n_heads == 0
        self.d_leaf = d_leaf
        self.n_heads = n_heads
        self.head_dim = d_leaf // n_heads
        self.dropout = float(dropout)

        # Self-attention among the 4 world query tokens
        self.ln_self = nn.LayerNorm(d_leaf)
        self.self_qkv = nn.Linear(d_leaf, 3 * d_leaf)
        self.self_proj = nn.Linear(d_leaf, d_leaf)

        # Cross-attention to cached board+tile K/V (K/V projected ONCE per candidate!)
        self.ln_q = nn.LayerNorm(d_leaf)
        self.q_proj = nn.Linear(d_leaf, d_leaf)
        self.kv_proj = nn.Linear(d_leaf, 2 * d_leaf)
        self.cross_proj = nn.Linear(d_leaf, d_leaf)

        self.ln_ff = nn.LayerNorm(d_leaf)
        self.fc1 = nn.Linear(d_leaf, d_ff)
        self.fc2 = nn.Linear(d_ff, d_leaf)

    def project_kv(self, mem_leaf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `[M, S, d_leaf]` cached memory into `(K, V)` each `[M, H, S, Dh]`."""
        m, s, _ = mem_leaf.shape
        kv = self.kv_proj(mem_leaf).view(m, s, 2, self.n_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        return k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()

    def forward_cached(
        self,
        q_tok: torch.Tensor,  # [M, R, Q, d_leaf]
        k_mem: torch.Tensor,  # [M, H, S, Dh]
        v_mem: torch.Tensor,  # [M, H, S, Dh]
    ) -> torch.Tensor:
        m, r, q_len, d = q_tok.shape
        mr = m * r
        # 1. Self-attention over the Q=4 world query tokens
        h = self.ln_self(q_tok).reshape(mr, q_len, d)
        sqkv = self.self_qkv(h).view(mr, q_len, 3, self.n_heads, self.head_dim)
        sq, sk, sv = sqkv.unbind(dim=2)
        s_out = F.scaled_dot_product_attention(
            sq.transpose(1, 2),
            sk.transpose(1, 2),
            sv.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
        )
        s_out = s_out.transpose(1, 2).contiguous().view(m, r, q_len, d)
        q_tok = q_tok + self.self_proj(s_out)

        # 2. Cross-attention: pack all R worlds' Q tokens along sequence dim [M, H, R*Q, Dh]
        # so K/V [M, H, 253, Dh] is NEVER copied R times in memory!
        qh = self.q_proj(self.ln_q(q_tok)).view(m, r * q_len, self.n_heads, self.head_dim)
        qh = qh.transpose(1, 2)  # [M, H, R*Q, Dh]
        c_out = F.scaled_dot_product_attention(
            qh,
            k_mem,
            v_mem,
            dropout_p=self.dropout if self.training else 0.0,
        )  # [M, H, R*Q, Dh]
        c_out = c_out.transpose(1, 2).contiguous().view(m, r, q_len, d)
        q_tok = q_tok + self.cross_proj(c_out)

        # 3. FFN
        q_tok = q_tok + self.fc2(F.gelu(self.fc1(self.ln_ff(q_tok))))
        return q_tok


class ZeroBerryCachedVLeaf(nn.Module):
    """Board-cached late-fusion world residual evaluator over frozen `ZeroBerryASNet` tokens."""

    def __init__(
        self,
        config: CachedVLeafConfig | None = None,
        tile_counts: np.ndarray | None = None,
        tile_scores: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.config = config or CachedVLeafConfig()
        c = self.config
        dt = c.d_trunk
        dl = c.d_leaf

        tc = DEFAULT_TILE_COUNTS if tile_counts is None else np.asarray(tile_counts, dtype=np.uint8).reshape(ALPHABET_SIZE)
        ts = DEFAULT_TILE_SCORES if tile_scores is None else np.asarray(tile_scores, dtype=np.int32).reshape(ALPHABET_SIZE)
        self.register_buffer("tile_init_counts", torch.from_numpy(tc.astype(np.float32)), persistent=True)
        self.register_buffer("tile_scores_norm", torch.from_numpy(ts.astype(np.float32) / 10.0), persistent=True)

        # Candidate-level projections (run ONCE per root candidate `a`)
        self.mem_proj = nn.Linear(dt, dl)
        self.mem_ln = nn.LayerNorm(dl)
        self.cls_proj = nn.Linear(dt, dl)
        self.tile_proj = nn.Linear(dt, dl)
        self.sq_hook_proj = nn.Linear(dt, dl)

        # World-level rack/draw encoders (strictly zero-prior: raw 27-tile counts + rule scores + learned tile embs)
        # Rack token summary = [counts/7(27), has>0(27), has>=2(27), tile_pool(dl), hook_pool(dl), pts/30(1), sz/7(1)]
        rack_in_dim = 3 * ALPHABET_SIZE + 2 * dl + 2
        self.opp_rack_enc = nn.Sequential(nn.Linear(rack_in_dim, dl), nn.GELU(), nn.Linear(dl, dl))
        self.my_rack_enc = nn.Sequential(nn.Linear(rack_in_dim, dl), nn.GELU(), nn.Linear(dl, dl))
        self.my_drawn_enc = nn.Sequential(nn.Linear(rack_in_dim, dl), nn.GELU(), nn.Linear(dl, dl))
        # Global world context: [cls_leaf(dl), bag_rem_frac(27), bag_after/86(1), opp_pts/30(1), my_pts/30(1), drawn_pts/30(1), has_opp(1), has_my_after(1)]
        ctx_in_dim = dl + ALPHABET_SIZE + 6
        self.world_ctx_enc = nn.Sequential(nn.Linear(ctx_in_dim, dl), nn.GELU(), nn.Linear(dl, dl))

        self.blocks = nn.ModuleList(
            [_CrossAttnWorldBlock(dl, c.n_heads, c.d_ff, c.dropout) for _ in range(c.n_layers)]
        )
        self.out_ln = nn.LayerNorm(dl)
        self.head_fc = nn.Linear(4 * dl, 2 * dl)
        self.head_ln = nn.LayerNorm(2 * dl)

        # Strictly zero-init residual outputs -> exact bit-identical step-0 parity with frozen ZeroBerry-AS!
        self.delta_wdl_head = nn.Linear(2 * dl, 3)
        self.delta_spread_head = nn.Linear(2 * dl, 1)
        self.opp_reply_head: nn.Linear | None = (
            nn.Linear(2 * dl, 1) if c.use_opp_reply_aux else None
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.delta_wdl_head.weight)
        nn.init.zeros_(self.delta_wdl_head.bias)
        nn.init.zeros_(self.delta_spread_head.weight)
        nn.init.zeros_(self.delta_spread_head.bias)
        if self.opp_reply_head is not None:
            nn.init.constant_(self.opp_reply_head.bias, 0.64)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_cache(self, trunk_out: dict[str, torch.Tensor]) -> VLeafBoardCache:
        """Build per-candidate `[M]` board cache ONCE (reused across all R worlds)."""
        dtype = self.mem_proj.weight.dtype
        tokens = trunk_out["tokens"].to(dtype)
        cls_out = trunk_out["cls_out"].to(dtype)
        sq_out = trunk_out["sq_out"].to(dtype)
        tile_out = trunk_out["tile_out"].to(dtype)
        sq_tile_fit = trunk_out["sq_tile_fit"].to(dtype)  # [M, 225, 27]

        mem_leaf = self.mem_ln(self.mem_proj(tokens))  # [M, 253, dl]
        kv_k: list[torch.Tensor] = []
        kv_v: list[torch.Tensor] = []
        for blk in self.blocks:
            k_m, v_m = blk.project_kv(mem_leaf)
            kv_k.append(k_m)
            kv_v.append(v_m)

        cls_leaf = self.cls_proj(cls_out)    # [M, dl]
        tile_leaf = self.tile_proj(tile_out) # [M, 27, dl]

        # Pre-aggregate board hook representations per tile type [M, 27, dl]
        sq_hook = self.sq_hook_proj(sq_out)  # [M, 225, dl]
        fit_denom = sq_tile_fit.sum(dim=1).clamp(min=1.0).unsqueeze(-1)  # [M, 27, 1]
        hook_leaf = torch.bmm(sq_tile_fit.transpose(1, 2), sq_hook) / fit_denom  # [M, 27, dl]

        return VLeafBoardCache(
            kv_k=kv_k,
            kv_v=kv_v,
            cls_leaf=cls_leaf,
            tile_leaf=tile_leaf,
            hook_leaf=hook_leaf,
            base_wdl_logits=trunk_out["base_wdl_logits"].float(),
            base_spread_pred=trunk_out["base_spread_pred"].float(),
            bag_after=trunk_out["bag_after"].float(),
            unseen_after=trunk_out["unseen_after"].float(),
            leave_counts=trunk_out["leave_counts"].float(),
        )

    def _encode_rack_feats(
        self,
        rack_cnt: torch.Tensor,  # [M, R, 27]
        tile_leaf: torch.Tensor, # [M, 27, dl]
        hook_leaf: torch.Tensor, # [M, 27, dl]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = tile_leaf.dtype
        rc = rack_cnt.to(dtype)
        sz = rc.sum(dim=-1, keepdim=True)  # [M, R, 1]
        denom = sz.clamp(min=1.0)
        t_pool = torch.matmul(rc, tile_leaf) / denom  # [M, R, dl]
        h_pool = torch.matmul(rc, hook_leaf) / denom  # [M, R, dl]
        pts = (rc * self.tile_scores_norm.to(dtype).view(1, 1, ALPHABET_SIZE)).sum(dim=-1, keepdim=True) / 3.0
        feats = torch.cat(
            [
                rc / 7.0,
                (rc > 0.5).to(dtype),
                (rc >= 1.5).to(dtype),
                t_pool,
                h_pool,
                pts,
                sz / 7.0,
            ],
            dim=-1,
        )
        return feats, pts

    def score_worlds(
        self,
        cache: VLeafBoardCache,
        opp_rack: torch.Tensor,            # [M, R, 27] uint8/float
        my_rack_after: torch.Tensor | None = None,  # [M, R, 27] optional (if None, uses leave_counts only)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Score `[M, R]` worlds using cached candidate board context.

        Returns FP32 `(wdl_logits [M, R, 3], spread_pred [M, R], opp_reply_pred [M, R] or None)`.
        """
        m, r, _ = opp_rack.shape
        dtype = cache.cls_leaf.dtype
        or_f = opp_rack.to(dtype)
        lv_exp = cache.leave_counts.to(dtype).unsqueeze(1).expand(m, r, ALPHABET_SIZE)
        if my_rack_after is not None:
            mr_f = my_rack_after.to(dtype)
            drawn_f = (mr_f - lv_exp).clamp(min=0.0)
            has_my = (mr_f.sum(dim=-1, keepdim=True) > 0.5).to(dtype)
        else:
            mr_f = lv_exp
            drawn_f = torch.zeros_like(lv_exp)
            has_my = torch.zeros((m, r, 1), dtype=dtype, device=or_f.device)
        has_opp = (or_f.sum(dim=-1, keepdim=True) > 0.5).to(dtype)

        opp_feats, opp_pts = self._encode_rack_feats(or_f, cache.tile_leaf, cache.hook_leaf)
        my_feats, my_pts = self._encode_rack_feats(mr_f, cache.tile_leaf, cache.hook_leaf)
        dr_feats, dr_pts = self._encode_rack_feats(drawn_f, cache.tile_leaf, cache.hook_leaf)

        q_opp = self.opp_rack_enc(opp_feats)
        q_my = self.my_rack_enc(my_feats)
        q_dr = self.my_drawn_enc(dr_feats)

        bag_rem = (cache.unseen_after.to(dtype).unsqueeze(1) - or_f - drawn_f).clamp(min=0.0)
        init_c = self.tile_init_counts.to(dtype).view(1, 1, ALPHABET_SIZE).clamp(min=1.0)
        bag_after_f = (cache.bag_after.to(dtype) / 86.0).view(m, 1, 1).expand(m, r, 1)
        cls_exp = cache.cls_leaf.unsqueeze(1).expand(m, r, -1)
        ctx_in = torch.cat(
            [cls_exp, bag_rem / init_c, bag_after_f, opp_pts, my_pts, dr_pts, has_opp, has_my],
            dim=-1,
        )
        q_ctx = self.world_ctx_enc(ctx_in)

        q_tok = torch.stack([q_ctx, q_opp, q_my, q_dr], dim=2)  # [M, R, 4, dl]
        for blk, k_m, v_m in zip(self.blocks, cache.kv_k, cache.kv_v):
            q_tok = blk.forward_cached(q_tok, k_m, v_m)
        q_tok = self.out_ln(q_tok)

        flat_q = q_tok.reshape(m, r, 4 * self.config.d_leaf)
        h = F.gelu(self.head_ln(self.head_fc(flat_q)))
        h32 = h.float()

        delta_wdl = F.linear(h32, self.delta_wdl_head.weight.float(), self.delta_wdl_head.bias.float())
        delta_sp = F.linear(h32, self.delta_spread_head.weight.float(), self.delta_spread_head.bias.float()).squeeze(-1)

        wdl_logits = cache.base_wdl_logits.unsqueeze(1) + delta_wdl
        spread_pred = cache.base_spread_pred.unsqueeze(1) + delta_sp
        opp_pred = None
        if self.opp_reply_head is not None:
            opp_pred = F.linear(h32, self.opp_reply_head.weight.float(), self.opp_reply_head.bias.float()).squeeze(-1)
        return wdl_logits, spread_pred, opp_pred

    def forward(
        self,
        trunk_out: dict[str, torch.Tensor],
        opp_rack: torch.Tensor,
        my_rack_after: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Standard forward (DDP-compatible) combining `encode_cache` + `score_worlds`."""
        cache = self.encode_cache(trunk_out)
        return self.score_worlds(cache, opp_rack, my_rack_after)


def sample_crn_world_racks(
    unseen_pre: np.ndarray,           # [27] uint8
    bag_size: int,
    opp_rack_size: int,
    cand_move_types: np.ndarray,      # [M] uint8
    cand_tiles_played: np.ndarray,    # [M] uint8
    cand_leaves: np.ndarray,          # [M, 27] uint8
    world_seeds: np.ndarray,          # [R] uint64
    world_opp_leaves: np.ndarray | None = None,  # [R, 27] uint8
    world_opp_exch: np.ndarray | None = None,    # [R, 27] uint8
) -> tuple[np.ndarray, np.ndarray]:
    """Sample exact CRN-coupled `(opp_rack [M, R, 27], my_rack_after [M, R, 27])` strictly from public unseen/Belief."""
    M = int(cand_move_types.size)
    R = int(world_seeds.size)
    u_pre = np.asarray(unseen_pre, dtype=np.int32).reshape(ALPHABET_SIZE)
    u_tot = int(u_pre.sum())
    opp_rs = int(opp_rack_size)
    bag_sz = int(bag_size)

    opp_racks_r = np.zeros((R, ALPHABET_SIZE), dtype=np.uint8)
    # Prefix draw counts for n_draw in 0..7 per world: drawn_prefix[r, d, 27]
    drawn_prefix = np.zeros((R, 8, ALPHABET_SIZE), dtype=np.uint8)
    max_draw = min(7, bag_sz)

    # Expand base pool tiles once
    base_tiles = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), np.maximum(u_pre, 0))

    for r in range(R):
        rng = np.random.default_rng(int(world_seeds[r]))
        used_belief = False
        if world_opp_leaves is not None:
            lv = world_opp_leaves[r].astype(np.int32)
            k_lv = int(lv.sum())
            ex = world_opp_exch[r].astype(np.int32) if world_opp_exch is not None else None
            k_ex = int(ex.sum()) if ex is not None else 0
            if ex is not None and k_ex > 0:
                rem_opp = u_pre - lv - ex
                n_opp_draw = opp_rs - k_lv
                if n_opp_draw >= 0 and np.all(rem_opp >= 0) and int(rem_opp.sum()) >= n_opp_draw:
                    t_rem = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), rem_opp)
                    rng.shuffle(t_rem)
                    opp_draw = t_rem[:n_opp_draw]
                    opp_cnt = lv.copy()
                    if n_opp_draw > 0:
                        np.add.at(opp_cnt, opp_draw, 1)
                    opp_racks_r[r] = opp_cnt.astype(np.uint8)
                    bag_pool = np.concatenate([t_rem[n_opp_draw:], np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), ex)])
                    rng.shuffle(bag_pool)
                    for d in range(1, min(max_draw, bag_pool.size) + 1):
                        drawn_prefix[r, d] = drawn_prefix[r, d - 1]
                        drawn_prefix[r, d, int(bag_pool[d - 1])] += 1
                    used_belief = True
            else:
                rem = u_pre - lv
                n_opp_draw = opp_rs - k_lv
                if n_opp_draw >= 0 and np.all(rem >= 0) and int(rem.sum()) >= n_opp_draw:
                    t_rem = np.repeat(np.arange(ALPHABET_SIZE, dtype=np.uint8), rem)
                    rng.shuffle(t_rem)
                    opp_draw = t_rem[:n_opp_draw]
                    opp_cnt = lv.copy()
                    if n_opp_draw > 0:
                        np.add.at(opp_cnt, opp_draw, 1)
                    opp_racks_r[r] = opp_cnt.astype(np.uint8)
                    bag_pool = t_rem[n_opp_draw:]
                    for d in range(1, min(max_draw, bag_pool.size) + 1):
                        drawn_prefix[r, d] = drawn_prefix[r, d - 1]
                        drawn_prefix[r, d, int(bag_pool[d - 1])] += 1
                    used_belief = True

        if not used_belief and u_tot > 0:
            perm = base_tiles.copy()
            rng.shuffle(perm)
            n_opp = min(opp_rs, perm.size)
            if n_opp > 0:
                np.add.at(opp_racks_r[r], perm[:n_opp], 1)
            bag_pool = perm[n_opp:]
            for d in range(1, min(max_draw, bag_pool.size) + 1):
                drawn_prefix[r, d] = drawn_prefix[r, d - 1]
                drawn_prefix[r, d, int(bag_pool[d - 1])] += 1

    opp_mr = np.broadcast_to(opp_racks_r[None, :, :], (M, R, ALPHABET_SIZE)).copy()
    my_mr = np.empty((M, R, ALPHABET_SIZE), dtype=np.uint8)
    for m in range(M):
        mt = int(cand_move_types[m])
        tp = int(cand_tiles_played[m])
        n_d = min(max_draw, tp) if mt in (0, 1) else 0
        my_mr[m] = cand_leaves[m][None, :] + drawn_prefix[:, n_d, :]
    return opp_mr, my_mr


class CachedVLeafEvaluator:
    """Inference wrapper pairing a frozen `ZeroBerryASNet` trunk with `ZeroBerryCachedVLeaf`."""

    def __init__(
        self,
        ctx: GameContext,
        as_model: ZeroBerryASNet,
        vleaf_model: ZeroBerryCachedVLeaf,
        *,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
        amp_dtype: torch.dtype | None = None,
        num_threads: int = 2,
    ) -> None:
        self.device = torch.device(device)
        self.as_model = as_model.to(self.device).eval()
        self.vleaf_model = vleaf_model.to(self.device).eval()
        self.use_amp, self.amp_dtype = resolve_amp_dtype(self.device, use_bf16=use_bf16, amp_dtype=amp_dtype)
        if self.device.type == "mps" and self.use_amp and self.amp_dtype == torch.float16:
            self.as_model.half()
            for hn in ("wdl_head", "spread_head", "opp_reply_score_head"):
                sub = getattr(self.as_model, hn, None)
                if sub is not None:
                    sub.float()
            self.vleaf_model.half()
            for hn in ("delta_wdl_head", "delta_spread_head", "opp_reply_head"):
                sub = getattr(self.vleaf_model, hn, None)
                if sub is not None:
                    sub.float()
            self.use_amp = False
        self._pool = AfterstatePool(ctx, num_threads=max(1, int(num_threads)), initial_capacity=64)

    def close(self) -> None:
        if getattr(self, "_pool", None) is not None:
            self._pool.close()
            self._pool = None

    @classmethod
    def from_checkpoint(
        cls,
        vleaf_ckpt: str | Path,
        ctx: GameContext,
        *,
        base_as_ckpt: str | Path | None = None,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
        amp_dtype: torch.dtype | None = None,
        num_threads: int = 2,
    ) -> CachedVLeafEvaluator:
        v_pl = torch.load(str(vleaf_ckpt), map_location="cpu", weights_only=False)
        if base_as_ckpt is not None:
            as_path = Path(base_as_ckpt)
        else:
            as_path = Path(str(v_pl["base_as_ckpt"]))
            if not as_path.is_file():
                sibling = Path(vleaf_ckpt).resolve().parent / as_path.name
                if sibling.is_file():
                    as_path = sibling
        as_pl = torch.load(str(as_path), map_location="cpu", weights_only=False)
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        as_net = ZeroBerryASNet(
            config=AfterstateModelConfig.from_dict(as_pl["model_config"]),
            bonus_types=bonus_types,
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        )
        as_net.load_state_dict(as_pl["model_state_dict"], strict=True)
        v_net = ZeroBerryCachedVLeaf(
            config=CachedVLeafConfig.from_dict(v_pl["vleaf_config"]),
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        )
        v_net.load_state_dict(v_pl["vleaf_state_dict"], strict=True)
        return cls(
            ctx=ctx,
            as_model=as_net,
            vleaf_model=v_net,
            device=device,
            use_bf16=use_bf16,
            amp_dtype=amp_dtype,
            num_threads=num_threads,
        )

    @torch.inference_mode()
    def eval_worlds_for_cands(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        cand_locals: np.ndarray,
        world_seeds: np.ndarray,
        *,
        use_spread: bool = False,
        world_opp_leaves: np.ndarray | None = None,
        world_opp_exch: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate `M` root candidates across `R` CRN worlds in a single board-cached pass (`[M, R]`)."""
        M = int(cand_locals.size)
        lo0 = int(csr.move_offsets[0])
        flat_idx = lo0 + cand_locals.astype(np.int64)
        parent_ci = np.zeros((M,), dtype=np.int32)
        pre_bt = obs.board_tiles[0:1].reshape(1, BOARD_SQUARES)
        pre_bb = obs.board_is_blank[0:1].reshape(1, BOARD_SQUARES)
        mt_arr = csr.move_type[flat_idx]
        ms_arr = csr.score[flat_idx]
        tp_arr = csr.tiles_played[flat_idx]
        bg_arr = csr.is_bingo[flat_idx]
        lv_arr = csr.leave_counts[flat_idx]

        as_v = self._pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=parent_ci,
            move_type=mt_arr,
            row=csr.row[flat_idx],
            col=csr.col[flat_idx],
            direction=csr.dir[flat_idx],
            tiles_length=csr.tiles_length[flat_idx],
            tiles=csr.tiles[flat_idx],
            tile_is_blank=csr.tile_is_blank[flat_idx],
            copy_output=False,
        )
        un_after = np.repeat(obs.unseen_counts[0:1], M, axis=0)
        exch_m = mt_arr == 1
        if np.any(exch_m):
            returned = obs.my_rack[0:1].astype(np.int16) - lv_arr[exch_m].astype(np.int16)
            un_after[exch_m] = np.clip(un_after[exch_m].astype(np.int16) + returned, 0, 255).astype(np.uint8)

        opp_mr, my_mr = sample_crn_world_racks(
            unseen_pre=obs.unseen_counts[0],
            bag_size=int(obs.bag_size[0]),
            opp_rack_size=int(obs.opp_rack_size[0]),
            cand_move_types=mt_arr,
            cand_tiles_played=tp_arr,
            cand_leaves=lv_arr,
            world_seeds=world_seeds,
            world_opp_leaves=world_opp_leaves,
            world_opp_exch=world_opp_exch,
        )

        def _t(a: np.ndarray) -> torch.Tensor:
            if not a.flags["C_CONTIGUOUS"]:
                a = np.ascontiguousarray(a)
            return torch.from_numpy(a).to(self.device, non_blocking=True)

        sc_rep = np.repeat(obs.scalars[0:1, :6], M, axis=0)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            tout = self.as_model.forward_with_tokens(
                board_tiles=_t(as_v.board_tiles),
                board_is_blank=_t(as_v.board_is_blank),
                cross_sets=_t(as_v.cross_sets.astype(np.int32, copy=False)),
                cross_scores=_t(as_v.cross_scores),
                anchors=_t(as_v.anchors),
                newly_placed=_t(as_v.newly_placed),
                leave_counts=_t(lv_arr),
                unseen_counts=_t(un_after),
                pre_scalars=_t(sc_rep),
                move_type=_t(mt_arr),
                move_score=_t(ms_arr),
                tiles_played=_t(tp_arr),
                is_bingo=_t(bg_arr),
            )
            cache = self.vleaf_model.encode_cache(tout)
            w_log, sp_p, _ = self.vleaf_model.score_worlds(cache, _t(opp_mr), _t(my_mr))

        if use_spread:
            return sp_p.float().cpu().numpy().astype(np.float64)
        probs = torch.softmax(w_log.float(), dim=-1)
        wp = probs[..., 2] + 0.5 * probs[..., 1]
        return wp.cpu().numpy().astype(np.float64)

    @torch.inference_mode()
    def eval_explicit_racks(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        cand_locals: np.ndarray,
        opp_mr: np.ndarray,
        my_mr: np.ndarray,
        *,
        use_spread: bool = False,
    ) -> np.ndarray:
        """Evaluate `M` root candidates on caller-supplied exact `[M, R, 27]` `(opp_rack, my_rack_after)` worlds."""
        M = int(cand_locals.size)
        lo0 = int(csr.move_offsets[0])
        flat_idx = lo0 + cand_locals.astype(np.int64)
        parent_ci = np.zeros((M,), dtype=np.int32)
        pre_bt = obs.board_tiles[0:1].reshape(1, BOARD_SQUARES)
        pre_bb = obs.board_is_blank[0:1].reshape(1, BOARD_SQUARES)
        mt_arr = csr.move_type[flat_idx]
        ms_arr = csr.score[flat_idx]
        tp_arr = csr.tiles_played[flat_idx]
        bg_arr = csr.is_bingo[flat_idx]
        lv_arr = csr.leave_counts[flat_idx]

        as_v = self._pool.compute(
            pre_board_tiles=pre_bt,
            pre_board_is_blank=pre_bb,
            parent_idx=parent_ci,
            move_type=mt_arr,
            row=csr.row[flat_idx],
            col=csr.col[flat_idx],
            direction=csr.dir[flat_idx],
            tiles_length=csr.tiles_length[flat_idx],
            tiles=csr.tiles[flat_idx],
            tile_is_blank=csr.tile_is_blank[flat_idx],
            copy_output=False,
        )
        un_after = np.repeat(obs.unseen_counts[0:1], M, axis=0)
        exch_m = mt_arr == 1
        if np.any(exch_m):
            returned = obs.my_rack[0:1].astype(np.int16) - lv_arr[exch_m].astype(np.int16)
            un_after[exch_m] = np.clip(un_after[exch_m].astype(np.int16) + returned, 0, 255).astype(np.uint8)

        def _t(a: np.ndarray) -> torch.Tensor:
            if not a.flags["C_CONTIGUOUS"]:
                a = np.ascontiguousarray(a)
            return torch.from_numpy(a).to(self.device, non_blocking=True)

        sc_rep = np.repeat(obs.scalars[0:1, :6], M, axis=0)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            tout = self.as_model.forward_with_tokens(
                board_tiles=_t(as_v.board_tiles),
                board_is_blank=_t(as_v.board_is_blank),
                cross_sets=_t(as_v.cross_sets.astype(np.int32, copy=False)),
                cross_scores=_t(as_v.cross_scores),
                anchors=_t(as_v.anchors),
                newly_placed=_t(as_v.newly_placed),
                leave_counts=_t(lv_arr),
                unseen_counts=_t(un_after),
                pre_scalars=_t(sc_rep),
                move_type=_t(mt_arr),
                move_score=_t(ms_arr),
                tiles_played=_t(tp_arr),
                is_bingo=_t(bg_arr),
            )
            cache = self.vleaf_model.encode_cache(tout)
            w_log, sp_p, _ = self.vleaf_model.score_worlds(cache, _t(opp_mr), _t(my_mr))

        if use_spread:
            return sp_p.float().cpu().numpy().astype(np.float64)
        probs = torch.softmax(w_log.float(), dim=-1)
        wp = probs[..., 2] + 0.5 * probs[..., 1]
        return wp.cpu().numpy().astype(np.float64)
