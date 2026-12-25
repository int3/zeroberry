"""CSR batched move-selection policy wrapping ZeroBerryQNet (with GPU-side argmax/Gumbel & random tie-breaking)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry.env import CSRMovesView, ObsView, GameContext
from zeroberry.models.qnet import (
    CoarseQHead,
    ModelConfig,
    ZeroBerryQNet,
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
    """Batched CSR policy calling `ZeroBerryQNet` once per board and scoring all legal moves.

    Strictly zero-prior: ignores move ordering, never reads KLV/equity diagnostics, and breaks
    near-ties uniformly at random so move list order cannot leak any bias.
    """

    def __init__(
        self,
        model: ZeroBerryQNet,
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
        if self.device.type == "mps" and self.use_amp and self.amp_dtype == torch.float16:
            from zeroberry.models.ane import ANEQTrunkRunner, is_ane_available

            if is_ane_available():
                runner = ANEQTrunkRunner(self.model)
                if runner.ready:
                    self._ane_runner = runner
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
        model = ZeroBerryQNet(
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
        if all_live:
            env_idx_compact = csr.move_env_idx
            valid_move_mask = None
            all_valid = True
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

        if all_valid:
            tl_np = csr.tiles_length
            ei = _t(env_idx_compact)
            mt = _t(csr.move_type)
            rw = _t(csr.row)
            cl = _t(csr.col)
            dr = _t(csr.dir)
            tl = _t(csr.tiles_length)
            tp = _t(csr.tiles_played)
            ti = _t(csr.tiles)
            tb = _t(csr.tile_is_blank)
            sc = _t(csr.score)
            lv = _t(csr.leave_counts)
            bg = _t(csr.is_bingo)
        else:
            sel = valid_move_mask
            tl_np = csr.tiles_length[sel]
            ei = _t(env_idx_compact[sel])
            mt = _t(csr.move_type[sel])
            rw = _t(csr.row[sel])
            cl = _t(csr.col[sel])
            dr = _t(csr.dir[sel])
            tl = _t(tl_np)
            tp = _t(csr.tiles_played[sel])
            ti = _t(csr.tiles[sel])
            tb = _t(csr.tile_is_blank[sel])
            sc = _t(csr.score[sel])
            lv = _t(csr.leave_counts[sel])
            bg = _t(csr.is_bingo[sel])

        n_sel = int(ei.shape[0])
        if n_sel == 0:
            empty = torch.empty((0,), device=self.device, dtype=torch.float32)
            empty3 = torch.empty((0, 3), device=self.device, dtype=torch.float32)
            return empty, empty, empty, empty3, ei.long(), (None if all_valid else valid_move_mask)

        env_move_counts = (
            csr.move_offsets[1:] - csr.move_offsets[:-1]
            if all_live
            else (csr.move_offsets[live_envs + 1] - csr.move_offsets[live_envs])
        )
        env_move_offs = np.zeros((int(live_envs.size) + 1,), dtype=np.int64)
        np.cumsum(env_move_counts, out=env_move_offs[1:])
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
            and (not use_coarse_here)
            and (int(live_envs.size) >= max(64, 2 * self._ane_runner.bs))
            and (all_live or bool(np.all(live_envs[:-1] < live_envs[1:])))
            and int(env_move_offs[-1]) == n_sel
        )

        def _eval_orientation(
            b_tiles: torch.Tensor,
            b_blank: torch.Tensor,
            b_cs: torch.Tensor,
            b_csc: torch.Tensor,
            b_anc: torch.Tensor,
            m_row: torch.Tensor,
            m_col: torch.Tensor,
            m_dir: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                b_cnt = int(b_tiles.shape[0])
                if can_pipeline_ane:
                    # Pipelined ANE board encoding + MPS CSR move scoring:
                    # MPS encodes group 0 while ANE encodes group 1, then MPS scores moves of
                    # group k concurrently with ANE encoding group k+1 (~0 ms net encode cost!).
                    import threading

                    bs_ane = self._ane_runner.bs
                    raw_grp = 32 if b_cnt <= 384 else 64
                    grp_sz = max(bs_ane, (raw_grp // bs_ane) * bs_ane)
                    # Remainder mod bs_ane is absorbed cleanly into MPS group 0
                    n_ane_tot = ((b_cnt - min(grp_sz, max(16, b_cnt // 4))) // bs_ane) * bs_ane
                    g0 = b_cnt - n_ane_tot
                    groups: list[tuple[int, int]] = [(0, g0)]
                    pos_b = g0
                    while pos_b < b_cnt:
                        e_b = min(pos_b + grp_sz, b_cnt)
                        groups.append((pos_b, e_b))
                        pos_b = e_b

                    # Pre-embed all ANE groups on MPS once (~1 ms) so worker thread never touches MPS
                    tok_ane = self.model.embed_tokens(
                        board_tiles=b_tiles[g0:],
                        board_is_blank=b_blank[g0:],
                        cross_sets=b_cs[g0:],
                        cross_scores=b_csc[g0:],
                        anchors=b_anc[g0:],
                        my_rack=rack_t[g0:],
                        unseen_counts=unseen_t[g0:],
                        scalars=sc_t[g0:],
                    )
                    tok_ane_np = (
                        tok_ane.detach().transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy()
                    )

                    def _start_ane_group(g_idx: int) -> tuple[threading.Thread, list[Any], list[BaseException]]:
                        gb_lo, gb_hi = groups[g_idx]
                        sl_np = tok_ane_np[gb_lo - g0 : gb_hi - g0]
                        box: list[Any] = []
                        err: list[BaseException] = []

                        def _fn() -> None:
                            try:
                                box.append(self._ane_runner.predict_batches(sl_np))
                            except BaseException as exc:
                                err.append(exc)

                        t_h = threading.Thread(target=_fn)
                        t_h.start()
                        return t_h, box, err

                    # Launch ANE on group 1 while MPS encodes group 0 concurrently
                    next_job = _start_ane_group(1) if len(groups) > 1 else None
                    w_all_chunks: list[torch.Tensor] = []
                    s_all_chunks: list[torch.Tensor] = []
                    try:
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
                        for gi, (gb_lo, gb_hi) in enumerate(groups):
                            m_lo = int(env_move_offs[gb_lo])
                            m_hi = int(env_move_offs[gb_hi])
                            if m_hi > m_lo:
                                sq_if_g, tb_b_g, tb_i_g = self.model.precompute_move_tables(sq_cur)
                                lead_g = cur_lead_t[gb_lo:gb_hi]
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
                            if next_job is not None:
                                th_n, box_n, err_n = next_job
                                next_job = None
                                th_n.join()
                                if err_n:
                                    raise err_n[0]
                                c_np, sq_np, tc_np = box_n[0]
                                # Immediately launch ANE on gi+2 so ANE stays saturated with zero bubble
                                next_job = _start_ane_group(gi + 2) if (gi + 2) < len(groups) else None
                                cls_cur = torch.from_numpy(c_np).to(self.device)
                                sq_cur = torch.from_numpy(sq_np).to(self.device)
                                tc_cur = torch.from_numpy(tc_np).to(self.device)
                    finally:
                        if next_job is not None:
                            next_job[0].join()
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
                    nonlocal coarse_surv_mask
                    max_ml_c = max(1, min(15, int(tl_np.max()))) if tl_np.size > 0 else 15
                    pre_c = self.coarse_head.precompute_board_tables(cls_h, sq_q, tile_ctx)
                    if n_sel <= self.chunk_size:
                        c_sc = self.coarse_head(
                            cls_h, sq_q, tile_ctx, ei, mt, m_row, m_col, m_dir,
                            tl, tp, ti, tb, sc, lv, bg, max_move_len=max_ml_c, precomputed=pre_c,
                        )
                    else:
                        c_parts: list[torch.Tensor] = []
                        for s_c in range(0, n_sel, self.chunk_size):
                            e_c = min(s_c + self.chunk_size, n_sel)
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
                    sel_idx = select_coarse_topk(c_key, ei, b_cnt, eff_coarse_k)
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
