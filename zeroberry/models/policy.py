"""CSR batched move-selection policy wrapping ZeroberryQNet (with GPU-side argmax/Gumbel & random tie-breaking)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry.env import CSRMovesView, ObsView, GameContext
from zeroberry.models.qnet import (
    CoarseQHead,
    ModelConfig,
    ZeroberryQNet,
    compute_rank_score,
    compute_rank_score_from_wp,
    encode_bonus_types,
    get_transpose_sq_perm,
    q_trunk_fingerprint,
    resolve_amp_dtype,
    select_coarse_topk,
)


_CUDA_BATCH_BUCKETS = (1, 8, 16, 32, 64, 128, 256, 512, 1024)


def _wrap_cuda_batch_bucket(fn: Any) -> Any:
    """Pad CUDA compiled forward calls to power-of-2 batch buckets so shrinking rollout
    batches reuse a tiny fixed set of compiled kernels with bit-identical outputs."""
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        n = 0
        if args and isinstance(args[0], torch.Tensor) and args[0].ndim >= 1:
            n = int(args[0].shape[0])
        elif "board_tiles" in kwargs and isinstance(kwargs["board_tiles"], torch.Tensor):
            n = int(kwargs["board_tiles"].shape[0])
        tgt = n
        if 0 < n <= _CUDA_BATCH_BUCKETS[-1]:
            for b in _CUDA_BATCH_BUCKETS:
                if n <= b:
                    tgt = b
                    break
        if tgt == n:
            return fn(*args, **kwargs)
        pad_n = tgt - n
        pa = tuple(
            (torch.cat([a, a[:1].expand((pad_n,) + a.shape[1:])], dim=0)
             if isinstance(a, torch.Tensor) and a.ndim >= 1 and int(a.shape[0]) == n else a)
            for a in args
        )
        pkw = {
            k: (torch.cat([v, v[:1].expand((pad_n,) + v.shape[1:])], dim=0)
                if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == n else v)
            for k, v in kwargs.items()
        }
        res = fn(*pa, **pkw)
        if isinstance(res, tuple):
            return tuple(
                (r[:n] if isinstance(r, torch.Tensor) and r.ndim >= 1 and int(r.shape[0]) == tgt else r)
                for r in res
            )
        if isinstance(res, torch.Tensor) and res.ndim >= 1 and int(res.shape[0]) == tgt:
            return res[:n]
        return res
    return _wrapped


class NeuralQPolicy:
    """Batched CSR policy calling `ZeroberryQNet` once per board and scoring all legal moves.

    Strictly zero-prior: ignores move ordering, never reads KLV/equity diagnostics, and breaks
    near-ties uniformly at random so move list order cannot leak any bias.
    """

    def __init__(
        self,
        model: ZeroberryQNet,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
        amp_dtype: torch.dtype | None = None,
        temperature: float = 0.0,
        wp_margin: float = 0.0,
        top_k: int = 0,
        top_k_prob: float = 0.0,
        rank_mode: str = "wp",
        hybrid_bag_threshold: int = 7,
        tta_transpose: bool = False,
        epsilon: float = 0.0,
        exchange_boost: float = 0.0,
        random_opening_plies: int = 0,
        tie_tol: float = 1e-6,
        seed: int = 0,
        chunk_size: int | None = None,
        compile_model: bool = False,
        coarse_head: CoarseQHead | None = None,
        coarse_filter_k: int = 0,
    ) -> None:
        if rank_mode not in ("wp", "spread", "hybrid"):
            raise ValueError(f"Unknown rank_mode {rank_mode!r}; expected 'wp', 'spread', or 'hybrid'")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.coarse_head: CoarseQHead | None = (
            coarse_head.to(self.device).eval() if coarse_head is not None else None
        )
        self.coarse_filter_k = int(coarse_filter_k)
        self.use_amp, self.amp_dtype = resolve_amp_dtype(self.device, use_bf16=use_bf16, amp_dtype=amp_dtype)
        # On MPS FP16, pre-casting the trunk to float16 (with FP32 final heads) avoids per-step
        # autocast weight-casting overhead (~1.2x faster), tightens parity vs CPU FP32 (<5e-4),
        # and enables hybrid ANE+GPU board encoding (~2x faster encode on Apple Silicon).
        self._ane_runner: Any | None = None
        self._ane_pool: Any | None = None
        if self.device.type == "mps" and self.use_amp and self.amp_dtype == torch.float16:
            from concurrent.futures import ThreadPoolExecutor
            from zeroberry.models.ane import ANEQTrunkRunner, is_ane_available

            if is_ane_available():
                runner = ANEQTrunkRunner(self.model)
                if runner.ready:
                    self._ane_runner = runner
                    self._ane_pool = ThreadPoolExecutor(max_workers=1)
            self.model.half()
            for head_name in ("wdl_head", "spread_head", "opp_reply_score_head", "spatial_aux_head"):
                sub = getattr(self.model, head_name, None)
                if sub is not None:
                    sub.float()
            if self.coarse_head is not None:
                self.coarse_head.half()
                self.coarse_head.fc2.float()
            self.use_amp = False
        self.use_bf16 = self.use_amp and self.amp_dtype == torch.bfloat16
        self.temperature = float(temperature)
        self.wp_margin = float(wp_margin)
        self.top_k = int(top_k)
        self.top_k_prob = float(top_k_prob)
        self.rank_mode = str(rank_mode)
        self.hybrid_bag_threshold = int(hybrid_bag_threshold)
        self.tta_transpose = bool(tta_transpose)
        self._sq_perm = get_transpose_sq_perm(self.device)
        if self.tta_transpose and not torch.equal(
            self.model.bonus_types[self._sq_perm], self.model.bonus_types
        ):
            raise ValueError("tta_transpose=True requires a main-diagonal symmetric bonus layout")
        self.epsilon = float(epsilon)
        self.exchange_boost = float(exchange_boost)
        self.random_opening_plies = int(random_opening_plies)
        self.tie_tol = float(tie_tol)
        # Bound peak Metal working set on unified-memory MPS devices (blank turns can exceed 350k CSR moves),
        # and chunk Transformer board encoding at bs=128 to avoid the >128 MPS cache-spill cliff (+29% at bs>=160).
        if chunk_size is None:
            self.chunk_size = 16384 if self.device.type == "mps" else 262144
        else:
            self.chunk_size = int(chunk_size)
        self.encode_batch_size = 128 if self.device.type == "mps" else 0
        self.rng = np.random.default_rng(seed)
        self._torch_gen = torch.Generator(device=self.device)
        self._torch_gen.manual_seed(int(seed) + 12345)

        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            # Avoid cuDNN 9.x per-batch-size FMHA JIT stalls (~350ms per unseen B on H100) while using faster FlashAttention2
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(False)
        if compile_model and self.device.type == "cuda":
            torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            self._compiled_score = True
            self._encode_fn = _wrap_cuda_batch_bucket(
                torch.compile(self.model.encode_board_with_perim, dynamic=True)
            )
            self._score_chunk_fn = torch.compile(self.model._score_moves_chunk, dynamic=True)
        else:
            self._compiled_score = False
            self._encode_fn = self.model.encode_board_with_perim
            self._score_chunk_fn = self.model._score_moves_chunk

    def close(self) -> None:
        if getattr(self, "_ane_pool", None) is not None:
            self._ane_pool.shutdown(wait=True)
            self._ane_pool = None
        if getattr(self, "_ane_runner", None) is not None:
            self._ane_runner.close()
            self._ane_runner = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        ctx: GameContext | None = None,
        device: str | torch.device = "cuda",
        **kwargs: Any,
    ) -> NeuralQPolicy:
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_dict(payload["model_config"])
        bonus_types = (
            encode_bonus_types(ctx.letter_mult, ctx.word_mult) if ctx is not None else None
        )
        tile_counts = ctx.tile_counts if ctx is not None else None
        tile_scores = ctx.tile_scores if ctx is not None else None
        model = ZeroberryQNet(
            config=cfg,
            bonus_types=bonus_types,
            tile_counts=tile_counts,
            tile_scores=tile_scores,
        )
        model.load_state_dict(payload["model_state_dict"])
        coarse_ckpt = kwargs.pop("coarse_head_ckpt", None)
        if coarse_ckpt and kwargs.get("coarse_head") is None:
            c_pl = torch.load(str(coarse_ckpt), map_location="cpu", weights_only=False)
            exp_fp = c_pl.get("q_trunk_sha256")
            if exp_fp:
                got_fp = q_trunk_fingerprint(model)
                if got_fp != exp_fp:
                    raise ValueError(
                        f"CoarseQHead checkpoint {coarse_ckpt} paired with Q trunk {exp_fp}, "
                        f"but loaded Q model has trunk fingerprint {got_fp}!"
                    )
            c_head = CoarseQHead(**c_pl["coarse_config"])
            c_head.load_state_dict(c_pl["state_dict"])
            kwargs["coarse_head"] = c_head
        return cls(model=model, device=device, **kwargs)

    def _score_csr_tensors(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_envs: np.ndarray,
        *,
        use_coarse_filter: bool = False,
        min_coarse_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | None]:
        """Run encode-once trunk + CSR Q-head on GPU for `live_envs`.

        Returns `(rank_t, wp_t, sp_pts_t, compact_env_idx_t, valid_move_mask_np_or_None)`.
        """
        rank_t, wp_t, sp_pts_t, _, ei_compact, valid_mask = self._score_csr_tensors_with_probs(
            obs, csr, live_envs,
            use_coarse_filter=use_coarse_filter,
            min_coarse_k=min_coarse_k,
        )
        return rank_t, wp_t, sp_pts_t, ei_compact, valid_mask

    def _score_csr_tensors_with_probs(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_envs: np.ndarray,
        *,
        use_coarse_filter: bool = False,
        min_coarse_k: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | None]:
        """Like `_score_csr_tensors`, also returning FP32 `[N_sel, 3]` calibrated WDL probs."""
        b_all = int(obs.board_tiles.shape[0])
        all_live = int(live_envs.size) == b_all
        contig_move_slice: tuple[int, int] | None = None
        if all_live:
            env_idx_compact = csr.move_env_idx
            valid_move_mask = None
            all_valid = True
        else:
            is_contig_envs = (
                int(live_envs.size) > 0
                and int(live_envs[-1]) - int(live_envs[0]) + 1 == int(live_envs.size)
                and (int(live_envs.size) <= 1 or bool(np.all(live_envs[:-1] < live_envs[1:])))
            )
            if is_contig_envs:
                l0 = int(live_envs[0])
                l1 = int(live_envs[-1]) + 1
                m0 = int(csr.move_offsets[l0])
                m1 = int(csr.move_offsets[l1])
                tot_m = int(csr.move_env_idx.shape[0])
                if m0 == 0 and m1 == tot_m:
                    env_idx_compact = csr.move_env_idx if l0 == 0 else (csr.move_env_idx - np.int32(l0))
                    valid_move_mask = None
                    all_valid = True
                else:
                    contig_move_slice = (m0, m1)
                    env_idx_compact = csr.move_env_idx[m0:m1] if l0 == 0 else (csr.move_env_idx[m0:m1] - np.int32(l0))
                    valid_move_mask = np.zeros((tot_m,), dtype=bool)
                    valid_move_mask[m0:m1] = True
                    all_valid = False
            else:
                compact_map = np.full((b_all,), -1, dtype=np.int32)
                compact_map[live_envs] = np.arange(live_envs.size, dtype=np.int32)
                env_idx_compact = compact_map[csr.move_env_idx]
                valid_move_mask = env_idx_compact >= 0
                all_valid = bool(np.all(valid_move_mask))

        def _t(arr: np.ndarray) -> torch.Tensor:
            if not arr.flags["C_CONTIGUOUS"]:
                arr = np.ascontiguousarray(arr)
            return torch.from_numpy(arr).to(self.device, non_blocking=True)

        if all_live:
            cs_i32 = obs.cross_sets.astype(np.int32, copy=False)
            cur_lead_t = _t((obs.my_score - obs.opp_score).astype(np.float32))
            bt_t = _t(obs.board_tiles).reshape(b_all, 225)
            bb_t = _t(obs.board_is_blank).reshape(b_all, 225)
            cs_t = _t(cs_i32).reshape(b_all, 225, 2)
            csc_t = _t(obs.cross_scores).reshape(b_all, 225, 2)
            anc_t = _t(obs.anchors).reshape(b_all, 225, 2)
            rack_t = _t(obs.my_rack)
            unseen_t = _t(obs.unseen_counts)
            sc_t = _t(obs.scalars[:, :6])
        else:
            cs_i32 = obs.cross_sets[live_envs].astype(np.int32, copy=False)
            cur_lead_t = _t((obs.my_score[live_envs] - obs.opp_score[live_envs]).astype(np.float32))
            bt_t = _t(obs.board_tiles[live_envs]).reshape(live_envs.size, 225)
            bb_t = _t(obs.board_is_blank[live_envs]).reshape(live_envs.size, 225)
            cs_t = _t(cs_i32).reshape(live_envs.size, 225, 2)
            csc_t = _t(obs.cross_scores[live_envs]).reshape(live_envs.size, 225, 2)
            anc_t = _t(obs.anchors[live_envs]).reshape(live_envs.size, 225, 2)
            rack_t = _t(obs.my_rack[live_envs])
            unseen_t = _t(obs.unseen_counts[live_envs])
            sc_t = _t(obs.scalars[live_envs, :6])

        env_move_counts = (
            csr.move_offsets[1:] - csr.move_offsets[:-1]
            if all_live
            else (csr.move_offsets[live_envs + 1] - csr.move_offsets[live_envs])
        )
        env_move_offs = np.zeros((int(live_envs.size) + 1,), dtype=np.int64)
        np.cumsum(env_move_counts, out=env_move_offs[1:])
        n_sel = (
            int(env_idx_compact.shape[0])
            if (all_valid or contig_move_slice is not None)
            else int(np.count_nonzero(valid_move_mask))
        )
        if n_sel == 0:
            empty = torch.empty((0,), device=self.device, dtype=torch.float32)
            empty3 = torch.empty((0, 3), device=self.device, dtype=torch.float32)
            empty_i = torch.empty((0,), device=self.device, dtype=torch.long)
            return empty, empty, empty, empty3, empty_i, (None if all_valid else valid_move_mask)

        eff_coarse_k = (
            max(int(self.coarse_filter_k), int(min_coarse_k))
            if (
                use_coarse_filter
                and self.coarse_head is not None
                and self.coarse_filter_k > 0
                and (not self.tta_transpose)
                and (not self.model.config.use_move_perimeter)
            )
            else 0
        )
        use_coarse_here = (
            eff_coarse_k > 0
            and n_sel > int(live_envs.size) * eff_coarse_k
            and bool(np.all(obs.bag_size[live_envs] >= 1))
        )
        coarse_surv_mask: torch.Tensor | None = None
        can_pipeline_ane = (
            self._ane_runner is not None
            and (not self.model.config.use_move_perimeter)
            and (not self._compiled_score)
            and (int(live_envs.size) >= max(32, 2 * self._ane_runner.bs))
            and (all_live or bool(np.all(live_envs[:-1] < live_envs[1:])))
            and int(env_move_offs[-1]) == n_sel
        )
        # Gate 1M-move single-launch chunking strictly on fused Metal CoarseQ kernel eligibility.
        if self.device.type == "mps":
            use_metal_coarse = (
                self.coarse_head is not None
                and self.coarse_head.n_lv == 8
                and self.coarse_head.d_h == 32
                and self.model.cls_base.dtype == torch.float16
                and (not torch.is_grad_enabled())
            )
            if use_metal_coarse:
                from zeroberry.models.metal_kernels import get_metal_kernels

                use_metal_coarse = get_metal_kernels() is not None
            coarse_chunk_sz = max(self.chunk_size, 1 << 20) if use_metal_coarse else max(self.chunk_size, 65536)
        else:
            coarse_chunk_sz = self.chunk_size

        # Lazy H2D transfer of CSR move arrays so pipelined ANE can launch BEFORE copying
        # ~10-20 MB of move arrays to MPS (hides ~6-7 ms H2D transfer behind ANE!).
        _mv_cache: list[Any] = []

        def _get_move_tensors() -> tuple[Any, ...]:
            if not _mv_cache:
                if all_valid:
                    tl_np_l = csr.tiles_length
                    _mv_cache.append((
                        tl_np_l,
                        _t(env_idx_compact),
                        _t(csr.move_type),
                        _t(csr.row),
                        _t(csr.col),
                        _t(csr.dir),
                        _t(tl_np_l),
                        _t(csr.tiles_played),
                        _t(csr.tiles),
                        _t(csr.tile_is_blank),
                        _t(csr.score),
                        _t(csr.leave_counts),
                        _t(csr.is_bingo),
                    ))
                elif contig_move_slice is not None:
                    m0, m1 = contig_move_slice
                    tl_np_l = csr.tiles_length[m0:m1]
                    _mv_cache.append((
                        tl_np_l,
                        _t(env_idx_compact),
                        _t(csr.move_type[m0:m1]),
                        _t(csr.row[m0:m1]),
                        _t(csr.col[m0:m1]),
                        _t(csr.dir[m0:m1]),
                        _t(tl_np_l),
                        _t(csr.tiles_played[m0:m1]),
                        _t(csr.tiles[m0:m1]),
                        _t(csr.tile_is_blank[m0:m1]),
                        _t(csr.score[m0:m1]),
                        _t(csr.leave_counts[m0:m1]),
                        _t(csr.is_bingo[m0:m1]),
                    ))
                else:
                    sel_l = valid_move_mask
                    tl_np_l = csr.tiles_length[sel_l]
                    _mv_cache.append((
                        tl_np_l,
                        _t(env_idx_compact[sel_l]),
                        _t(csr.move_type[sel_l]),
                        _t(csr.row[sel_l]),
                        _t(csr.col[sel_l]),
                        _t(csr.dir[sel_l]),
                        _t(tl_np_l),
                        _t(csr.tiles_played[sel_l]),
                        _t(csr.tiles[sel_l]),
                        _t(csr.tile_is_blank[sel_l]),
                        _t(csr.score[sel_l]),
                        _t(csr.leave_counts[sel_l]),
                        _t(csr.is_bingo[sel_l]),
                    ))
            return _mv_cache[0]

        if not can_pipeline_ane:
            tl_np, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg = _get_move_tensors()
        else:
            tl_np = ei = mt = rw = cl = dr = tl = tp = ti = tb = sc = lv = bg = None  # type: ignore[assignment]

        def _eval_orientation(
            b_tiles: torch.Tensor,
            b_blank: torch.Tensor,
            b_cs: torch.Tensor,
            b_csc: torch.Tensor,
            b_anc: torch.Tensor,
            m_row: torch.Tensor | None,
            m_col: torch.Tensor | None,
            m_dir: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal coarse_surv_mask, tl_np, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                b_cnt = int(b_tiles.shape[0])
                if can_pipeline_ane:
                    # Pipelined ANE board encoding + MPS CSR move scoring (for BOTH fine-only and CoarseQ):
                    # Embed ANE boards FIRST and launch ANE before copying move arrays to MPS, hiding
                    # H2D transfer + MPS encode + CoarseQ/FineQ scoring behind ANE.
                    bs_ane = self._ane_runner.bs
                    if use_coarse_here and self.coarse_head is not None:
                        # With fused Metal CoarseQ (~0.6ms), ANE (~2.94 b/ms) vs MPS (~2.65 b/ms + ~6ms move scoring)
                        # balances cleanly at ~0.59 ANE share with all ANE chunks queued back-to-back up front.
                        n_ane_tot = int(round(b_cnt * 0.59 / bs_ane)) * bs_ane
                        n_ane_tot = max(bs_ane, min(b_cnt - bs_ane, n_ane_tot))
                        g0 = b_cnt - n_ane_tot
                        # Keep final ANE tail small (16 boards ~= 5.5ms) so it overlaps MPS scoring of group 1.
                        g2_sz = min(n_ane_tot - bs_ane, 2 * bs_ane) if n_ane_tot >= 4 * bs_ane else 0
                        g1_sz = n_ane_tot - g2_sz
                        groups: list[tuple[int, int]] = [(0, g0), (g0, g0 + g1_sz)]
                        if g2_sz > 0:
                            groups.append((g0 + g1_sz, b_cnt))
                    else:
                        raw_grp = 32 if b_cnt <= 384 else 64
                        grp_sz = max(bs_ane, (raw_grp // bs_ane) * bs_ane)
                        # Remainder mod bs_ane is absorbed cleanly into MPS group 0
                        n_ane_tot = ((b_cnt - min(grp_sz, max(16, b_cnt // 4))) // bs_ane) * bs_ane
                        g0 = b_cnt - n_ane_tot
                        groups = [(0, g0)]
                        pos_b = g0
                        while pos_b < b_cnt:
                            e_b = min(pos_b + grp_sz, b_cnt)
                            groups.append((pos_b, e_b))
                            pos_b = e_b

                    def _embed_ane_slice(s_lo: int, s_hi: int) -> np.ndarray:
                        t_sl = self.model.embed_tokens(
                            board_tiles=b_tiles[s_lo:s_hi],
                            board_is_blank=b_blank[s_lo:s_hi],
                            cross_sets=b_cs[s_lo:s_hi],
                            cross_scores=b_csc[s_lo:s_hi],
                            anchors=b_anc[s_lo:s_hi],
                            my_rack=rack_t[s_lo:s_hi],
                            unseen_counts=unseen_t[s_lo:s_hi],
                            scalars=sc_t[s_lo:s_hi],
                        )
                        return t_sl.detach().transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy()

                    # Queue ALL ANE groups into the FIFO pool up front (launching first 32 boards
                    # immediately) so ANE executes continuously with zero inter-group idle gaps.
                    ane_jobs: dict[int, Any] = {}
                    ane_np_by_g: dict[int, np.ndarray] = {}

                    def _start_ane_group_thread(g_idx: int) -> Any:
                        sl_np = ane_np_by_g[g_idx]
                        import threading

                        box: list[Any] = []
                        err: list[BaseException] = []

                        def _fn() -> None:
                            try:
                                box.append(self._ane_runner.predict_batches(sl_np))
                            except BaseException as exc:
                                err.append(exc)

                        t_h = threading.Thread(target=_fn)
                        t_h.start()
                        return (t_h, box, err)

                    def _finish_ane_group(job: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                        if self._ane_pool is not None:
                            if isinstance(job, tuple):
                                c1, s1, t1 = job[0].result()
                                c2, s2, t2 = job[1].result()
                                return (
                                    np.concatenate([c1, c2], axis=0),
                                    np.concatenate([s1, s2], axis=0),
                                    np.concatenate([t1, t2], axis=0),
                                )
                            return job.result()
                        t_h, box, err = job
                        t_h.join()
                        if err:
                            raise err[0]
                        return box[0]

                    w_all_chunks: list[torch.Tensor] = []
                    s_all_chunks: list[torch.Tensor] = []
                    surv_global_parts: list[torch.Tensor] = []
                    try:
                        if len(groups) > 1:
                            g1_lo, g1_hi = groups[1]
                            if self._ane_pool is not None:
                                if (g1_hi - g1_lo) > 4 * bs_ane:
                                    mid = g1_lo + 4 * bs_ane
                                    np_1a = _embed_ane_slice(g1_lo, mid)
                                    fut_1a = self._ane_pool.submit(self._ane_runner.predict_batches, np_1a)
                                    ane_jobs[1] = (fut_1a,)
                                    np_1b = _embed_ane_slice(mid, g1_hi)
                                    fut_1b = self._ane_pool.submit(self._ane_runner.predict_batches, np_1b)
                                    ane_jobs[1] = (fut_1a, fut_1b)
                                else:
                                    np_1 = _embed_ane_slice(g1_lo, g1_hi)
                                    ane_jobs[1] = self._ane_pool.submit(self._ane_runner.predict_batches, np_1)
                                if len(groups) > 2:
                                    rem_lo = groups[2][0]
                                    rem_np = _embed_ane_slice(rem_lo, b_cnt)
                                    for g_i in range(2, len(groups)):
                                        gl, gh = groups[g_i]
                                        sl_np = rem_np[gl - rem_lo : gh - rem_lo]
                                        ane_jobs[g_i] = self._ane_pool.submit(self._ane_runner.predict_batches, sl_np)
                            else:
                                all_np = _embed_ane_slice(g0, b_cnt)
                                for g_i in range(1, len(groups)):
                                    gl, gh = groups[g_i]
                                    ane_np_by_g[g_i] = all_np[gl - g0 : gh - g0]
                                ane_jobs[1] = _start_ane_group_thread(1)
                        if ei is None:
                            tl_np, ei, mt, rw, cl, dr, tl, tp, ti, tb, sc, lv, bg = _get_move_tensors()
                        if m_row is None:
                            m_row, m_col, m_dir = rw, cl, dr
                        step_g0 = self.encode_batch_size if self.encode_batch_size > 0 else g0
                        if g0 <= step_g0:
                            cls_cur, sq_cur, tc_cur, _, _ = self.model.encode_board_with_perim(
                                board_tiles=b_tiles[:g0],
                                board_is_blank=b_blank[:g0],
                                cross_sets=b_cs[:g0],
                                cross_scores=b_csc[:g0],
                                anchors=b_anc[:g0],
                                my_rack=rack_t[:g0],
                                unseen_counts=unseen_t[:g0],
                                scalars=sc_t[:g0],
                            )
                        else:
                            cp, sp, tp_l = [], [], []
                            for bs_s in range(0, g0, step_g0):
                                bs_e = min(bs_s + step_g0, g0)
                                ci, sqi, tci, _, _ = self.model.encode_board_with_perim(
                                    board_tiles=b_tiles[bs_s:bs_e],
                                    board_is_blank=b_blank[bs_s:bs_e],
                                    cross_sets=b_cs[bs_s:bs_e],
                                    cross_scores=b_csc[bs_s:bs_e],
                                    anchors=b_anc[bs_s:bs_e],
                                    my_rack=rack_t[bs_s:bs_e],
                                    unseen_counts=unseen_t[bs_s:bs_e],
                                    scalars=sc_t[bs_s:bs_e],
                                )
                                cp.append(ci); sp.append(sqi); tp_l.append(tci)
                            cls_cur = torch.cat(cp, dim=0)
                            sq_cur = torch.cat(sp, dim=0)
                            tc_cur = torch.cat(tp_l, dim=0)
                        for gi, (gb_lo, gb_hi) in enumerate(groups):
                            m_lo = int(env_move_offs[gb_lo])
                            m_hi = int(env_move_offs[gb_hi])
                            n_m_g = m_hi - m_lo
                            if n_m_g > 0:
                                sq_if_g, tb_b_g, tb_i_g = self.model.precompute_move_tables(sq_cur)
                                lead_g = cur_lead_t[gb_lo:gb_hi]
                                if use_coarse_here and self.coarse_head is not None:
                                    b_g = gb_hi - gb_lo
                                    ei_g = ei[m_lo:m_hi] - gb_lo
                                    mt_g = mt[m_lo:m_hi]
                                    pre_c_g = self.coarse_head.precompute_board_tables(cls_cur, sq_cur, tc_cur)
                                    max_ml_g = max(1, min(15, int(tl_np[m_lo:m_hi].max())))
                                    if n_m_g <= coarse_chunk_sz:
                                        c_sc_g = self.coarse_head(
                                            cls_cur, sq_cur, tc_cur, ei_g, mt_g,
                                            m_row[m_lo:m_hi], m_col[m_lo:m_hi], m_dir[m_lo:m_hi],
                                            tl[m_lo:m_hi], tp[m_lo:m_hi], ti[m_lo:m_hi], tb[m_lo:m_hi],
                                            sc[m_lo:m_hi], lv[m_lo:m_hi], bg[m_lo:m_hi],
                                            max_move_len=max_ml_g, precomputed=pre_c_g,
                                        )
                                    else:
                                        cg_parts: list[torch.Tensor] = []
                                        for s_c in range(m_lo, m_hi, coarse_chunk_sz):
                                            e_c = min(s_c + coarse_chunk_sz, m_hi)
                                            ml_c = max(1, min(15, int(tl_np[s_c:e_c].max())))
                                            cg_parts.append(
                                                self.coarse_head(
                                                    cls_cur, sq_cur, tc_cur,
                                                    ei[s_c:e_c] - gb_lo, mt[s_c:e_c],
                                                    m_row[s_c:e_c], m_col[s_c:e_c], m_dir[s_c:e_c],
                                                    tl[s_c:e_c], tp[s_c:e_c], ti[s_c:e_c], tb[s_c:e_c],
                                                    sc[s_c:e_c], lv[s_c:e_c], bg[s_c:e_c],
                                                    max_move_len=ml_c, precomputed=pre_c_g,
                                                )
                                            )
                                        c_sc_g = torch.cat(cg_parts, dim=0)
                                    c_key_g = torch.where(mt_g == 2, c_sc_g.new_tensor(1e9), c_sc_g)
                                    grp_offs_np = env_move_offs[gb_lo : gb_hi + 1] - m_lo
                                    sel_loc = select_coarse_topk(
                                        c_key_g, ei_g, b_g, eff_coarse_k, env_offs_np=grp_offs_np
                                    )
                                    sel_glob = sel_loc + m_lo
                                    surv_global_parts.append(sel_glob)
                                    ei_s = ei.index_select(0, sel_glob) - gb_lo
                                    mt_s = mt.index_select(0, sel_glob)
                                    rw_s = m_row.index_select(0, sel_glob)
                                    cl_s = m_col.index_select(0, sel_glob)
                                    dr_s = m_dir.index_select(0, sel_glob)
                                    tl_s = tl.index_select(0, sel_glob)
                                    tp_s = tp.index_select(0, sel_glob)
                                    ti_s = ti.index_select(0, sel_glob)
                                    tb_s = tb.index_select(0, sel_glob)
                                    sc_s = sc.index_select(0, sel_glob)
                                    lv_s = lv.index_select(0, sel_glob)
                                    bg_s = bg.index_select(0, sel_glob)
                                    n_surv_g = int(sel_glob.shape[0])
                                    if n_surv_g <= self.chunk_size:
                                        w_s, sp_s = self.model._score_moves_chunk(
                                            cls_cur, sq_cur, tc_cur, ei_s, mt_s, rw_s, cl_s, dr_s,
                                            tl_s, tp_s, ti_s, tb_s, sc_s, lv_s, bg_s,
                                            cur_lead=lead_g, sq_inter_flat=sq_if_g,
                                            tb_base_lut=tb_b_g, tb_inter_lut=tb_i_g,
                                            max_move_len=max_ml_g,
                                        )
                                    else:
                                        ws_p, sps_p = [], []
                                        for s_c in range(0, n_surv_g, self.chunk_size):
                                            e_c = min(s_c + self.chunk_size, n_surv_g)
                                            wc, scc = self.model._score_moves_chunk(
                                                cls_cur, sq_cur, tc_cur,
                                                ei_s[s_c:e_c], mt_s[s_c:e_c], rw_s[s_c:e_c], cl_s[s_c:e_c], dr_s[s_c:e_c],
                                                tl_s[s_c:e_c], tp_s[s_c:e_c], ti_s[s_c:e_c], tb_s[s_c:e_c], sc_s[s_c:e_c], lv_s[s_c:e_c], bg_s[s_c:e_c],
                                                cur_lead=lead_g, sq_inter_flat=sq_if_g,
                                                tb_base_lut=tb_b_g, tb_inter_lut=tb_i_g,
                                                max_move_len=max_ml_g,
                                            )
                                            ws_p.append(wc); sps_p.append(scc)
                                        w_s, sp_s = torch.cat(ws_p, dim=0), torch.cat(sps_p, dim=0)
                                    w_g = w_s.new_zeros((n_m_g, 3))
                                    w_g[:, 0] = 50.0
                                    w_g[sel_loc] = w_s
                                    sp_g = sp_s.new_full((n_m_g,), -1e4)
                                    sp_g[sel_loc] = sp_s
                                    w_all_chunks.append(w_g)
                                    s_all_chunks.append(sp_g)
                                else:
                                    for s in range(m_lo, m_hi, self.chunk_size):
                                        e = min(s + self.chunk_size, m_hi)
                                        max_ml = max(1, min(15, int(tl_np[s:e].max())))
                                        wc, sc_c = self.model._score_moves_chunk(
                                            cls_cur, sq_cur, tc_cur,
                                            ei[s:e] - gb_lo, mt[s:e], m_row[s:e], m_col[s:e], m_dir[s:e],
                                            tl[s:e], tp[s:e], ti[s:e], tb[s:e], sc[s:e], lv[s:e], bg[s:e],
                                            cur_lead=lead_g,
                                            sq_inter_flat=sq_if_g,
                                            tb_base_lut=tb_b_g,
                                            tb_inter_lut=tb_i_g,
                                            max_move_len=max_ml,
                                        )
                                        w_all_chunks.append(wc)
                                        s_all_chunks.append(sc_c)
                                if hasattr(torch.mps, "commit"):
                                    torch.mps.commit()
                            if (gi + 1) in ane_jobs:
                                job_cur = ane_jobs.pop(gi + 1)
                                c_np, sq_np, tc_np = _finish_ane_group(job_cur)
                                if self._ane_pool is None and (gi + 2) < len(groups):
                                    ane_jobs[gi + 2] = _start_ane_group_thread(gi + 2)
                                cls_cur = torch.from_numpy(c_np).to(self.device)
                                sq_cur = torch.from_numpy(sq_np).to(self.device)
                                tc_cur = torch.from_numpy(tc_np).to(self.device)
                    finally:
                        for rem_job in ane_jobs.values():
                            if self._ane_pool is not None:
                                futs_r = rem_job if isinstance(rem_job, tuple) else (rem_job,)
                                for f_r in futs_r:
                                    f_r.cancel()
                                for f_r in futs_r:
                                    if not f_r.cancelled():
                                        try:
                                            f_r.result()
                                        except Exception:
                                            pass
                            else:
                                try:
                                    _finish_ane_group(rem_job)
                                except Exception:
                                    pass
                    if use_coarse_here and self.coarse_head is not None:
                        coarse_surv_mask = torch.zeros((n_sel,), dtype=torch.bool, device=self.device)
                        if surv_global_parts:
                            all_surv = (
                                surv_global_parts[0]
                                if len(surv_global_parts) == 1
                                else torch.cat(surv_global_parts, dim=0)
                            )
                            coarse_surv_mask[all_surv] = True
                    if len(w_all_chunks) == 1:
                        return w_all_chunks[0], s_all_chunks[0]
                    return torch.cat(w_all_chunks, dim=0), torch.cat(s_all_chunks, dim=0)

                if (
                    self._ane_runner is not None
                    and b_cnt >= max(32, 2 * self._ane_runner.bs)
                    and (not self.model.config.use_move_perimeter)
                ):
                    import threading

                    bs_ane = self._ane_runner.bs
                    n_ane = ((b_cnt // 2) // bs_ane) * bs_ane
                    tok_ane = self.model.embed_tokens(
                        board_tiles=b_tiles[:n_ane],
                        board_is_blank=b_blank[:n_ane],
                        cross_sets=b_cs[:n_ane],
                        cross_scores=b_csc[:n_ane],
                        anchors=b_anc[:n_ane],
                        my_rack=rack_t[:n_ane],
                        unseen_counts=unseen_t[:n_ane],
                        scalars=sc_t[:n_ane],
                    )
                    tok_np = tok_ane.detach().transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy()
                    ane_box: list[Any] = []
                    ane_err: list[BaseException] = []

                    def _ane_q_fn() -> None:
                        try:
                            ane_box.append(self._ane_runner.predict_batches(tok_np))
                        except BaseException as exc:
                            ane_err.append(exc)

                    th = threading.Thread(target=_ane_q_fn)
                    th.start()
                    try:
                        # Encode remaining slice on MPS GPU concurrently (chunked at encode_batch_size<=128)
                        cls_parts_m: list[torch.Tensor] = []
                        sq_parts_m: list[torch.Tensor] = []
                        tc_parts_m: list[torch.Tensor] = []
                        step_b = self.encode_batch_size if self.encode_batch_size > 0 else (b_cnt - n_ane)
                        for bs_s in range(n_ane, b_cnt, step_b):
                            bs_e = min(bs_s + step_b, b_cnt)
                            enc_fn = self._encode_fn if (bs_e - bs_s) >= 2 else self.model.encode_board_with_perim
                            c_i, sq_i, tc_i, _, _ = enc_fn(
                                board_tiles=b_tiles[bs_s:bs_e],
                                board_is_blank=b_blank[bs_s:bs_e],
                                cross_sets=b_cs[bs_s:bs_e],
                                cross_scores=b_csc[bs_s:bs_e],
                                anchors=b_anc[bs_s:bs_e],
                                my_rack=rack_t[bs_s:bs_e],
                                unseen_counts=unseen_t[bs_s:bs_e],
                                scalars=sc_t[bs_s:bs_e],
                            )
                            cls_parts_m.append(c_i)
                            sq_parts_m.append(sq_i)
                            tc_parts_m.append(tc_i)
                        if hasattr(torch.mps, "commit"):
                            torch.mps.commit()
                    finally:
                        th.join()
                    if ane_err:
                        raise ane_err[0]
                    c_ane_np, sq_ane_np, tc_ane_np = ane_box[0]
                    cls_h = torch.cat([torch.from_numpy(c_ane_np).to(self.device), *cls_parts_m], dim=0)
                    sq_q = torch.cat([torch.from_numpy(sq_ane_np).to(self.device), *sq_parts_m], dim=0)
                    tile_ctx = torch.cat([torch.from_numpy(tc_ane_np).to(self.device), *tc_parts_m], dim=0)
                    sq_perim = None
                    board_empty = None
                elif self.encode_batch_size > 0 and b_cnt > self.encode_batch_size:
                    cls_parts: list[torch.Tensor] = []
                    sq_parts: list[torch.Tensor] = []
                    tc_parts: list[torch.Tensor] = []
                    sp_parts: list[torch.Tensor] = []
                    be_parts: list[torch.Tensor] = []
                    for bs_s in range(0, b_cnt, self.encode_batch_size):
                        bs_e = min(bs_s + self.encode_batch_size, b_cnt)
                        enc_fn = self._encode_fn if (bs_e - bs_s) >= 2 else self.model.encode_board_with_perim
                        c_i, sq_i, tc_i, sp_i, be_i = enc_fn(
                            board_tiles=b_tiles[bs_s:bs_e],
                            board_is_blank=b_blank[bs_s:bs_e],
                            cross_sets=b_cs[bs_s:bs_e],
                            cross_scores=b_csc[bs_s:bs_e],
                            anchors=b_anc[bs_s:bs_e],
                            my_rack=rack_t[bs_s:bs_e],
                            unseen_counts=unseen_t[bs_s:bs_e],
                            scalars=sc_t[bs_s:bs_e],
                        )
                        cls_parts.append(c_i)
                        sq_parts.append(sq_i)
                        tc_parts.append(tc_i)
                        if sp_i is not None:
                            sp_parts.append(sp_i)
                        if be_i is not None:
                            be_parts.append(be_i)
                    cls_h = torch.cat(cls_parts, dim=0)
                    sq_q = torch.cat(sq_parts, dim=0)
                    tile_ctx = torch.cat(tc_parts, dim=0)
                    sq_perim = torch.cat(sp_parts, dim=0) if sp_parts else None
                    board_empty = torch.cat(be_parts, dim=0) if be_parts else None
                else:
                    enc_fn = self._encode_fn if b_cnt >= 2 else self.model.encode_board_with_perim
                    cls_h, sq_q, tile_ctx, sq_perim, board_empty = enc_fn(
                        board_tiles=b_tiles,
                        board_is_blank=b_blank,
                        cross_sets=b_cs,
                        cross_scores=b_csc,
                        anchors=b_anc,
                        my_rack=rack_t,
                        unseen_counts=unseen_t,
                        scalars=sc_t,
                    )
                sq_inter_flat, tb_base_lut, tb_inter_lut = self.model.precompute_move_tables(sq_q)
                if use_coarse_here and self.coarse_head is not None:
                    max_ml_c = max(1, min(15, int(tl_np.max()))) if tl_np.size > 0 else 15
                    pre_c = self.coarse_head.precompute_board_tables(cls_h, sq_q, tile_ctx)
                    if n_sel <= coarse_chunk_sz:
                        c_sc = self.coarse_head(
                            cls_h, sq_q, tile_ctx, ei, mt, m_row, m_col, m_dir,
                            tl, tp, ti, tb, sc, lv, bg, max_move_len=max_ml_c, precomputed=pre_c,
                        )
                    else:
                        c_parts: list[torch.Tensor] = []
                        for s_c in range(0, n_sel, coarse_chunk_sz):
                            e_c = min(s_c + coarse_chunk_sz, n_sel)
                            ml_c = max(1, min(15, int(tl_np[s_c:e_c].max())))
                            c_parts.append(
                                self.coarse_head(
                                    cls_h, sq_q, tile_ctx,
                                    ei[s_c:e_c], mt[s_c:e_c], m_row[s_c:e_c], m_col[s_c:e_c], m_dir[s_c:e_c],
                                    tl[s_c:e_c], tp[s_c:e_c], ti[s_c:e_c], tb[s_c:e_c], sc[s_c:e_c], lv[s_c:e_c], bg[s_c:e_c],
                                    max_move_len=ml_c, precomputed=pre_c,
                                )
                            )
                        c_sc = torch.cat(c_parts, dim=0)
                    # Always force-retain legal pass (1 slot/board) so coarse pruning never drops pass!
                    c_key = torch.where(mt == 2, c_sc.new_tensor(1e9), c_sc)
                    offs_for_topk = (
                        env_move_offs
                        if (
                            (all_live or bool(np.all(live_envs[:-1] < live_envs[1:])))
                            and int(env_move_offs[-1]) == n_sel
                        )
                        else None
                    )
                    sel_idx = select_coarse_topk(
                        c_key, ei, b_cnt, eff_coarse_k, env_offs_np=offs_for_topk
                    )
                    coarse_surv_mask = torch.zeros((n_sel,), dtype=torch.bool, device=self.device)
                    coarse_surv_mask[sel_idx] = True
                    # Run exact frozen Q11-S head ONLY on top-K survivors!
                    ei_s = ei.index_select(0, sel_idx)
                    mt_s = mt.index_select(0, sel_idx)
                    rw_s = m_row.index_select(0, sel_idx)
                    cl_s = m_col.index_select(0, sel_idx)
                    dr_s = m_dir.index_select(0, sel_idx)
                    tl_s = tl.index_select(0, sel_idx)
                    tp_s = tp.index_select(0, sel_idx)
                    ti_s = ti.index_select(0, sel_idx)
                    tb_s = tb.index_select(0, sel_idx)
                    sc_s = sc.index_select(0, sel_idx)
                    lv_s = lv.index_select(0, sel_idx)
                    bg_s = bg.index_select(0, sel_idx)
                    n_surv = int(sel_idx.shape[0])
                    if n_surv <= self.chunk_size:
                        w_s, sp_s = self.model._score_moves_chunk(
                            cls_h, sq_q, tile_ctx, ei_s, mt_s, rw_s, cl_s, dr_s,
                            tl_s, tp_s, ti_s, tb_s, sc_s, lv_s, bg_s,
                            cur_lead=cur_lead_t, sq_inter_flat=sq_inter_flat,
                            tb_base_lut=tb_base_lut, tb_inter_lut=tb_inter_lut,
                            max_move_len=max_ml_c,
                        )
                    else:
                        ws_p, sps_p = [], []
                        for s_c in range(0, n_surv, self.chunk_size):
                            e_c = min(s_c + self.chunk_size, n_surv)
                            wc, scc = self.model._score_moves_chunk(
                                cls_h, sq_q, tile_ctx,
                                ei_s[s_c:e_c], mt_s[s_c:e_c], rw_s[s_c:e_c], cl_s[s_c:e_c], dr_s[s_c:e_c],
                                tl_s[s_c:e_c], tp_s[s_c:e_c], ti_s[s_c:e_c], tb_s[s_c:e_c], sc_s[s_c:e_c], lv_s[s_c:e_c], bg_s[s_c:e_c],
                                cur_lead=cur_lead_t, sq_inter_flat=sq_inter_flat,
                                tb_base_lut=tb_base_lut, tb_inter_lut=tb_inter_lut,
                                max_move_len=max_ml_c,
                            )
                            ws_p.append(wc); sps_p.append(scc)
                        w_s, sp_s = torch.cat(ws_p, dim=0), torch.cat(sps_p, dim=0)
                    w_full = w_s.new_zeros((n_sel, 3))
                    w_full[:, 0] = 50.0
                    w_full[sel_idx] = w_s
                    sp_full = sp_s.new_full((n_sel,), -1e4)
                    sp_full[sel_idx] = sp_s
                    return w_full, sp_full

                can_slice_len = (
                    (not self._compiled_score)
                    and (not self.model.config.use_move_perimeter)
                )
                if n_sel <= self.chunk_size:
                    sc_fn = (
                        self._score_chunk_fn
                        if (b_cnt >= 2 and n_sel >= 2)
                        else self.model._score_moves_chunk
                    )
                    max_ml = (
                        max(1, min(15, int(tl_np.max())))
                        if (can_slice_len and tl_np.size > 0)
                        else None
                    )
                    return sc_fn(
                        cls_h, sq_q, tile_ctx, ei, mt, m_row, m_col, m_dir, tl, tp, ti, tb, sc, lv, bg,
                        cur_lead=cur_lead_t,
                        sq_perim=sq_perim,
                        board_empty=board_empty,
                        sq_inter_flat=sq_inter_flat,
                        tb_base_lut=tb_base_lut,
                        tb_inter_lut=tb_inter_lut,
                        max_move_len=max_ml,
                    )
                w_chunks: list[torch.Tensor] = []
                s_chunks: list[torch.Tensor] = []
                for s in range(0, n_sel, self.chunk_size):
                    e = min(s + self.chunk_size, n_sel)
                    sc_fn = (
                        self._score_chunk_fn
                        if (b_cnt >= 2 and (e - s) >= 2)
                        else self.model._score_moves_chunk
                    )
                    max_ml = max(1, min(15, int(tl_np[s:e].max()))) if can_slice_len else None
                    wc, sc_c = sc_fn(
                        cls_h, sq_q, tile_ctx,
                        ei[s:e], mt[s:e], m_row[s:e], m_col[s:e], m_dir[s:e],
                        tl[s:e], tp[s:e], ti[s:e], tb[s:e], sc[s:e], lv[s:e], bg[s:e],
                        cur_lead=cur_lead_t,
                        sq_perim=sq_perim,
                        board_empty=board_empty,
                        sq_inter_flat=sq_inter_flat,
                        tb_base_lut=tb_base_lut,
                        tb_inter_lut=tb_inter_lut,
                        max_move_len=max_ml,
                    )
                    w_chunks.append(wc)
                    s_chunks.append(sc_c)
                return torch.cat(w_chunks, dim=0), torch.cat(s_chunks, dim=0)

        wdl_logits, spread_pred = _eval_orientation(bt_t, bb_t, cs_t, csc_t, anc_t, rw, cl, dr)
        probs = torch.softmax(wdl_logits.float(), dim=-1)
        sp_norm_t = spread_pred.float()

        if self.tta_transpose:
            perm = self._sq_perm
            is_place = mt == 0
            rw_t = torch.where(is_place, cl, rw)
            cl_t = torch.where(is_place, rw, cl)
            dr_t = torch.where(is_place, 1 - dr, dr)
            wdl_logits_t, spread_pred_t = _eval_orientation(
                bt_t[:, perm],
                bb_t[:, perm],
                cs_t[:, perm].flip(-1),
                csc_t[:, perm].flip(-1),
                anc_t[:, perm].flip(-1),
                rw_t,
                cl_t,
                dr_t,
            )
            probs = 0.5 * (probs + torch.softmax(wdl_logits_t.float(), dim=-1))
            sp_norm_t = 0.5 * (sp_norm_t + spread_pred_t.float())

        wp_t = probs[:, 2] + 0.5 * probs[:, 1]
        rank_t = compute_rank_score_from_wp(wp_t, sp_norm_t)
        sp_pts_t = sp_norm_t * 100.0
        if coarse_surv_mask is not None:
            neg_inf = rank_t.new_tensor(-1e9)
            rank_t = torch.where(coarse_surv_mask, rank_t, neg_inf)
            sp_pts_t = torch.where(coarse_surv_mask, sp_pts_t, neg_inf)
        return rank_t, wp_t, sp_pts_t, probs, ei.long(), (None if all_valid else valid_move_mask)

    @torch.inference_mode()
    def best_move_values(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_mask: np.ndarray,
        *,
        use_coarse_filter: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(best_actions [B], best_wdl_probs [B, 3], best_spread_pts [B])` for `live_mask`."""
        b_all = len(live_mask)
        actions = np.full((b_all,), -1, dtype=np.int32)
        wdl_out = np.zeros((b_all, 3), dtype=np.float32)
        sp_out = np.zeros((b_all,), dtype=np.float32)

        live_envs = np.flatnonzero(live_mask)
        if live_envs.size == 0:
            return actions, wdl_out, sp_out

        rank_t, _, sp_pts_t, probs_t, ei_compact, valid_mask = self._score_csr_tensors_with_probs(
            obs, csr, live_envs, use_coarse_filter=use_coarse_filter, min_coarse_k=1
        )
        n_sel = int(ei_compact.shape[0])
        if n_sel == 0:
            return actions, wdl_out, sp_out

        k_envs = int(live_envs.size)
        if self.rank_mode == "spread":
            base_score = sp_pts_t
        elif self.rank_mode == "hybrid":
            bag_gt = torch.from_numpy((obs.bag_size[live_envs] > self.hybrid_bag_threshold)).to(self.device)
            base_score = torch.where(bag_gt[ei_compact], sp_pts_t, rank_t)
        else:
            base_score = rank_t

        jitter = (
            torch.rand((n_sel,), generator=self._torch_gen, device=self.device, dtype=torch.float32)
            * self.tie_tol
        )
        key = base_score + jitter
        max_key = torch.full((k_envs,), -1e30, device=self.device, dtype=torch.float32)
        max_key.scatter_reduce_(0, ei_compact, key, reduce="amax", include_self=True)

        is_best = key >= max_key[ei_compact]
        flat_pos = torch.arange(n_sel, device=self.device, dtype=torch.int64)
        cand_pos = torch.where(is_best, flat_pos, torch.full_like(flat_pos, n_sel))
        best_sel_pos = torch.full((k_envs,), n_sel, device=self.device, dtype=torch.int64)
        best_sel_pos.scatter_reduce_(0, ei_compact, cand_pos, reduce="amin", include_self=True)

        # Gather best WDL probs and spread_pts on GPU before copying compact [K_envs] arrays
        safe_pos = best_sel_pos.clamp(max=n_sel - 1)
        has_move = (best_sel_pos < n_sel).cpu().numpy()
        best_wdl_np = probs_t[safe_pos].cpu().numpy()
        best_sp_np = sp_pts_t[safe_pos].cpu().numpy()
        best_sel_np = best_sel_pos.cpu().numpy()

        offsets = csr.move_offsets
        ok = has_move
        if np.any(ok):
            env_ok = live_envs[ok]
            if valid_mask is None:
                actions[env_ok] = (best_sel_np[ok] - offsets[env_ok]).astype(np.int32)
            else:
                valid_flat = np.flatnonzero(valid_mask)
                actions[env_ok] = (valid_flat[best_sel_np[ok]] - offsets[env_ok]).astype(np.int32)
            wdl_out[env_ok] = best_wdl_np[ok]
            sp_out[env_ok] = best_sp_np[ok]
        return actions, wdl_out, sp_out

    @torch.inference_mode()
    def score_all_moves(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_mask: np.ndarray,
        *,
        use_coarse_filter: bool = False,
        min_coarse_k: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate `Q(s, a)` for all packed CSR moves in live envs (CPU float32 arrays)."""
        total = int(csr.total_moves)
        if total == 0:
            empty = np.empty((0,), dtype=np.float32)
            return empty, empty, empty

        live_envs = np.flatnonzero(live_mask)
        if live_envs.size == 0:
            empty = np.zeros((total,), dtype=np.float32)
            return empty, empty, empty

        rank_t, wp_t, sp_pts_t, _, valid_mask = self._score_csr_tensors(
            obs, csr, live_envs, use_coarse_filter=use_coarse_filter, min_coarse_k=min_coarse_k
        )
        if valid_mask is None:
            return rank_t.cpu().numpy(), wp_t.cpu().numpy(), sp_pts_t.cpu().numpy()

        rank_full = np.full((total,), -1e9, dtype=np.float32)
        wp_full = np.zeros((total,), dtype=np.float32)
        sp_full = np.zeros((total,), dtype=np.float32)
        rank_full[valid_mask] = rank_t.cpu().numpy()
        wp_full[valid_mask] = wp_t.cpu().numpy()
        sp_full[valid_mask] = sp_pts_t.cpu().numpy()
        return rank_full, wp_full, sp_full

    @torch.inference_mode()
    def __call__(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        live_mask: np.ndarray,
        *,
        use_coarse_filter: bool = False,
    ) -> np.ndarray:
        """Select a local move index in `[0, num_moves[b])` for each live env `b` (GPU argmax)."""
        b_all = len(live_mask)
        actions = np.full((b_all,), -1, dtype=np.int32)
        live_envs = np.flatnonzero(live_mask)
        if live_envs.size == 0:
            return actions

        offsets = csr.move_offsets
        turns = obs.turn_number

        # Decide random exploration vs neural scoring
        rand_envs_mask = np.zeros((b_all,), dtype=bool)
        if self.random_opening_plies > 0:
            rand_envs_mask[live_envs] |= turns[live_envs] < self.random_opening_plies
        if self.epsilon > 0.0:
            rand_envs_mask[live_envs] |= self.rng.random(live_envs.size) < self.epsilon

        # Handle exploratory envs on CPU (tiny subset)
        rand_envs = np.flatnonzero(rand_envs_mask)
        for env_i in rand_envs:
            lo = int(offsets[env_i])
            hi = int(offsets[env_i + 1])
            n = hi - lo
            if n <= 0:
                continue
            if self.exchange_boost > 0.0 and self.rng.random() < self.exchange_boost:
                exch = np.flatnonzero(csr.move_type[lo:hi] == 1)
                if exch.size > 0:
                    actions[env_i] = int(self.rng.choice(exch))
                    continue
            actions[env_i] = int(self.rng.integers(0, n))

        # Neural scoring + GPU-side CSR argmax / Gumbel-max (avoids copying T floats to CPU)
        neural_envs = np.flatnonzero(live_mask.astype(bool) & (~rand_envs_mask))
        if neural_envs.size == 0:
            return actions

        rank_t, wp_t, sp_pts_t, ei_compact, valid_mask = self._score_csr_tensors(
            obs, csr, neural_envs, use_coarse_filter=use_coarse_filter, min_coarse_k=1
        )
        n_sel = int(ei_compact.shape[0])
        if n_sel == 0:
            return actions

        k_envs = int(neural_envs.size)

        # Build primary ranking score per move according to rank_mode
        if self.rank_mode == "spread":
            base_score = sp_pts_t
        elif self.rank_mode == "hybrid":
            bag_gt = torch.from_numpy((obs.bag_size[neural_envs] > self.hybrid_bag_threshold)).to(self.device)
            base_score = torch.where(bag_gt[ei_compact], sp_pts_t, rank_t)
        else:
            base_score = rank_t

        if self.temperature > 0.0:
            # Exact Boltzmann sampling over expected win prob wp via Gumbel-Max trick on GPU.
            # When wp_margin > 0, restrict softmax support to moves within wp_margin of the
            # per-env best wp so 500+ suboptimal moves cannot drown out top plays via tail entropy.
            u = torch.rand((n_sel,), generator=self._torch_gen, device=self.device, dtype=torch.float32)
            gumbel = -torch.log(-torch.log(u.clamp(1e-7, 1.0 - 1e-7)))
            key = wp_t / self.temperature + gumbel
            if self.wp_margin > 0.0:
                max_wp = torch.full((k_envs,), -1e30, device=self.device, dtype=torch.float32)
                max_wp.scatter_reduce_(0, ei_compact, wp_t, reduce="amax", include_self=True)
                eligible = wp_t >= (max_wp[ei_compact] - self.wp_margin)
                key = torch.where(eligible, key, torch.full_like(key, -1e29))
        else:
            # Random tie-breaking within tie_tol via uniform jitter on GPU
            jitter = (
                torch.rand((n_sel,), generator=self._torch_gen, device=self.device, dtype=torch.float32)
                * self.tie_tol
            )
            key = base_score + jitter

        # Compute per-env maximum key and pick its flat index on GPU
        max_key = torch.full((k_envs,), -1e30, device=self.device, dtype=torch.float32)
        max_key.scatter_reduce_(0, ei_compact, key, reduce="amax", include_self=True)

        is_best = key >= max_key[ei_compact]
        flat_pos = torch.arange(n_sel, device=self.device, dtype=torch.int64)
        cand_pos = torch.where(is_best, flat_pos, torch.full_like(flat_pos, n_sel))
        best_sel_pos = torch.full((k_envs,), n_sel, device=self.device, dtype=torch.int64)
        best_sel_pos.scatter_reduce_(0, ei_compact, cand_pos, reduce="amin", include_self=True)

        best_sel_np = best_sel_pos.cpu().numpy()
        if valid_mask is None:
            actions[neural_envs] = (best_sel_np - offsets[neural_envs]).astype(np.int32)
        else:
            valid_flat_indices = np.flatnonzero(valid_mask)
            chosen_flat = valid_flat_indices[best_sel_np]
            actions[neural_envs] = (chosen_flat - offsets[neural_envs]).astype(np.int32)

        # Optional Top-K counterfactual exploration: on top_k_prob of neural turns, sample
        # uniformly among the top-K moves by base_score so Q learns tight near-tie boundaries.
        if self.top_k > 1 and self.top_k_prob > 0.0:
            tk_draws = self.rng.random(k_envs) < self.top_k_prob
            tk_compact_ids = np.flatnonzero(tk_draws)
            if tk_compact_ids.size > 0:
                scores_cpu = base_score.cpu().numpy()
                if valid_mask is None:
                    for c_id in tk_compact_ids:
                        env_i = int(neural_envs[c_id])
                        lo = int(offsets[env_i])
                        hi = int(offsets[env_i + 1])
                        n = hi - lo
                        if n <= 1:
                            continue
                        k_eff = min(self.top_k, n)
                        seg = scores_cpu[lo:hi]
                        top_local = np.argpartition(seg, n - k_eff)[n - k_eff :]
                        actions[env_i] = int(self.rng.choice(top_local))
                else:
                    # Map compact scores back to full CSR indices for masked batches
                    valid_flat = np.flatnonzero(valid_mask)
                    # Build compact offsets via bincount
                    counts_c = np.bincount(
                        ei_compact.cpu().numpy(), minlength=k_envs
                    )
                    c_offs = np.zeros((k_envs + 1,), dtype=np.int64)
                    np.cumsum(counts_c, out=c_offs[1:])
                    for c_id in tk_compact_ids:
                        env_i = int(neural_envs[c_id])
                        c_lo = int(c_offs[c_id])
                        c_hi = int(c_offs[c_id + 1])
                        n = c_hi - c_lo
                        if n <= 1:
                            continue
                        k_eff = min(self.top_k, n)
                        seg = scores_cpu[c_lo:c_hi]
                        top_c = np.argpartition(seg, n - k_eff)[n - k_eff :]
                        pick_c = int(self.rng.choice(top_c))
                        actions[env_i] = int(valid_flat[c_lo + pick_c] - offsets[env_i])
        return actions
