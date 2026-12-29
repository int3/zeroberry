"""GPU-batched Open-Hands `ZeroBerryEG0Net` + Option-2 Fast C-Solver Inner `bag ∈ {1, 2}` Evaluator.

Strictly zero-prior, strictly public-info-set (zero hidden-rack leakage):
  - Deduplicates identical public `bag ∈ {1, 2}` states across parallel rollout slots via `cache[cgp]`.
  - Proposes top-`k_short` moves from the acting player's public state (`q`, `as4`, or `as`).
  - Evaluates all bag-emptying candidates in ONE batched GPU forward of `ZeroBerryEG0Net` across
    exact hypergeometric `bag == 1` (<=8) / `bag == 2` (<=36) worlds.
  - Supports three clean refinement modes on the top-`refine_top_r` 0-ply contenders:
      * `"0ply"`          : pure batched 0-ply `ZeroBerryEG0Net`
      * `"1ply"`          : score-ordered 1-ply exact opponent-reply minimax + `ZeroBerryEG0Net` leaf
      * `"c_fast_hybrid"` : Option-2 accelerated MAGPIE C solver (`skip_word_pruning=True`,
                            `first_win_fallback_moves=-1`, `small_tt=True`) with `EG0` fallback
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES
from zeroberry.env import AfterstatePool, CSRMovesView, GameContext, ObsView, VecGameEnv
from zeroberry.models.eg0 import (
    EG0ModelConfig,
    ZeroBerryEG0Net,
    delta_logits_to_expected_delta,
    delta_logits_to_mover_wp,
)


def _compute_unordered_worlds(
    unseen: np.ndarray,
    bag: int,
    compute_b1_fn: Any,
    compute_b2_fn: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(w_t0 [W], w_t1 [W], w_probs [W])` exact unordered hypergeometric draw worlds."""
    if bag == 1:
        u_let, w_probs = compute_b1_fn(unseen, opp_posterior=None)
        wo = np.argsort(-w_probs, kind="stable")
        w_t0 = u_let[wo].astype(np.uint8)
        w_t1 = np.zeros_like(w_t0)
        return w_t0, w_t1, w_probs[wo].astype(np.float64)
    u_let, p_ord = compute_b2_fn(unseen, opp_posterior=None)
    u_n = int(u_let.size)
    t0_l: list[int] = []
    t1_l: list[int] = []
    p_l: list[float] = []
    for a in range(u_n):
        for b in range(a, u_n):
            pu = float(p_ord[a, b]) if a == b else float(p_ord[a, b] + p_ord[b, a])
            if pu > 0.0:
                t0_l.append(int(u_let[a]))
                t1_l.append(int(u_let[b]))
                p_l.append(pu)
    w_probs = np.asarray(p_l, dtype=np.float64)
    wo = np.argsort(-w_probs, kind="stable")
    w_probs = w_probs[wo]
    w_probs /= max(1e-12, float(w_probs.sum()))
    return np.asarray(t0_l, dtype=np.uint8)[wo], np.asarray(t1_l, dtype=np.uint8)[wo], w_probs


class BatchedEG0InnerEvaluator:
    """Reusable batched inner `bag ∈ {1, 2}` evaluator for `OnlineASSearchPolicy`."""

    def __init__(
        self,
        ctx: GameContext,
        ckpt_path: str | Path,
        *,
        device: str | torch.device = "cuda:0",
        mode: str = "1ply",
        k_short: int = 8,
        refine_top_r: int = 3,
        k_opp: int = 8,
        c_budget: int = 500,
        proposer: str = "q",
        num_threads: int = 8,
        blood_solver: Any | None = None,
        blood_kwg_path: str | Path | None = None,
        blood_lib_path: str | Path | None = None,
    ) -> None:
        if mode not in ("0ply", "1ply", "c_fast_hybrid", "blood_eg0"):
            raise ValueError(f"Unsupported EG0 inner mode: {mode!r}")
        if proposer not in ("q", "as4", "as", "q_as4"):
            raise ValueError(f"Unsupported EG0 inner proposer: {proposer!r}")
        self.ctx = ctx
        self.device = torch.device(device)
        self.mode = mode
        self.k_short = max(1, int(k_short))
        self.refine_top_r = max(1, int(refine_top_r))
        self.k_opp = max(1, int(k_opp))
        self.c_budget = max(1, int(c_budget))
        self.proposer = proposer

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = EG0ModelConfig.from_dict(ck["model_config"])
        if cfg.mode != "delta":
            raise ValueError(f"BatchedEG0InnerEvaluator requires mode='delta' checkpoint, got {cfg.mode!r}")
        self.model = ZeroBerryEG0Net(cfg).to(self.device)
        self.model.load_state_dict(ck["model_state_dict"], strict=True)
        self.model.eval()
        self.tile_pts = self.model.tile_scores_raw.detach().cpu().numpy().astype(np.float32)

        # On Apple Silicon MPS, run ZeroBerryEG0Net trunk in native FP16 (keeping FP32 delta_head)
        # with optional CoreML ANE hybrid runner + <=128 GPU sub-batch to avoid >128 cache spills.
        self._ane_runner: Any | None = None
        self._ane_pool: Any | None = None
        if self.device.type == "mps":
            from concurrent.futures import ThreadPoolExecutor
            from zeroberry.models.ane import ANEEG0Runner, is_ane_available

            if is_ane_available():
                runner = ANEEG0Runner(self.model)
                if runner.ready:
                    self._ane_runner = runner
                    self._ane_pool = ThreadPoolExecutor(max_workers=1)
            self.model.half()
            if self.model.delta_head is not None:
                self.model.delta_head.float()
            if self.model.wdl_head is not None:
                self.model.wdl_head.float()
            self._eval_batch_size = 256 if self._ane_runner is not None else 128
        else:
            self._eval_batch_size = 1024

        self._pool = AfterstatePool(ctx, num_threads=max(2, int(num_threads)), initial_capacity=4096)
        self._sv = VecGameEnv(ctx, batch_size=64, num_threads=max(2, int(num_threads)), include_diagnostics=False)
        self._num_threads = max(1, int(num_threads))
        self._blood_solver: Any | None = None
        if mode == "blood_eg0":
            if blood_solver is not None:
                self._blood_solver = blood_solver
            else:
                import importlib.util as _ilu

                repo_root = Path(__file__).resolve().parent.parent
                bs_path = repo_root / "solvers/blood_endgame/blood_solver.py"
                spec_bs = _ilu.spec_from_file_location("zeroberry_blood_solver", str(bs_path))
                if spec_bs is None or spec_bs.loader is None:
                    raise ImportError(f"Could not load Blood solver wrapper from {bs_path}")
                mod_bs = _ilu.module_from_spec(spec_bs)
                spec_bs.loader.exec_module(mod_bs)
                from zeroberry._lib import default_kwg_path as _default_kwg_path
                kwg_p = (
                    Path(blood_kwg_path)
                    if blood_kwg_path is not None
                    else getattr(ctx, "_kwg_path", _default_kwg_path())
                )
                self._blood_solver = mod_bs.BloodEndgameSolver(kwg_p, lib_path=blood_lib_path)

    def close(self) -> None:
        if getattr(self, "_ane_pool", None) is not None:
            self._ane_pool.shutdown(wait=True)
            self._ane_pool = None
        if getattr(self, "_ane_runner", None) is not None:
            self._ane_runner.close()
            self._ane_runner = None
        for attr in ("_sv", "_pool"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.close()
                setattr(self, attr, None)

    def _eval_eg0_logits(
        self,
        bt_t: torch.Tensor,
        bb_t: torch.Tensor,
        cs_t: torch.Tensor,
        csc_t: torch.Tensor,
        anc_t: torch.Tensor,
        mr_t: torch.Tensor,
        or_t: torch.Tensor,
        consec_t: torch.Tensor,
        turn_t: torch.Tensor,
    ) -> torch.Tensor:
        """Run `self.model` on one batch, splitting across M4 ANE + MPS when available."""
        runner = self._ane_runner
        n_cur = int(bt_t.shape[0])
        if runner is not None and n_cur >= 16:
            bs_ane = runner.bs
            max_ane = ((n_cur - 1) // bs_ane) * bs_ane
            n_ane = int(round(n_cur * 0.56 / bs_ane)) * bs_ane
            n_ane = max(bs_ane, min(max_ane, n_ane))
            if n_ane >= bs_ane and (n_cur - n_ane) >= 1:
                def _prep_ane_slice(s_lo: int, s_hi: int):
                    x_tok, mv_f, op_f = self.model.embed_tokens(
                        board_tiles=bt_t[s_lo:s_hi],
                        board_is_blank=bb_t[s_lo:s_hi],
                        cross_sets=cs_t[s_lo:s_hi],
                        cross_scores=csc_t[s_lo:s_hi],
                        anchors=anc_t[s_lo:s_hi],
                        mover_rack=mr_t[s_lo:s_hi],
                        opp_rack=or_t[s_lo:s_hi],
                        consec=consec_t[s_lo:s_hi],
                        turn=turn_t[s_lo:s_hi],
                    )
                    op_w = (op_f / op_f.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
                    mv_w = (mv_f / mv_f.sum(dim=-1, keepdim=True).clamp(min=1.0)).unsqueeze(-1)
                    tok_np = x_tok.detach().transpose(1, 2).unsqueeze(2).contiguous().to(torch.float16).cpu().numpy()
                    op_np = op_w.detach().contiguous().to(torch.float16).cpu().numpy()
                    mv_np = mv_w.detach().contiguous().to(torch.float16).cpu().numpy()
                    return lambda t=tok_np, o=op_np, m=mv_np: runner.predict_batches(t, o, m)

                ane_futs = []
                if self._ane_pool is not None and n_ane > 4 * bs_ane:
                    n_ane1 = 4 * bs_ane
                    ane_futs.append(self._ane_pool.submit(_prep_ane_slice(0, n_ane1)))
                    ane_futs.append(self._ane_pool.submit(_prep_ane_slice(n_ane1, n_ane)))
                elif self._ane_pool is not None:
                    ane_futs.append(self._ane_pool.submit(_prep_ane_slice(0, n_ane)))
                else:
                    ane_futs = None

                gpu_lg = self.model(
                    board_tiles=bt_t[n_ane:],
                    board_is_blank=bb_t[n_ane:],
                    cross_sets=cs_t[n_ane:],
                    cross_scores=csc_t[n_ane:],
                    anchors=anc_t[n_ane:],
                    mover_rack=mr_t[n_ane:],
                    opp_rack=or_t[n_ane:],
                    consec=consec_t[n_ane:],
                    turn=turn_t[n_ane:],
                ).float()
                if ane_futs is not None:
                    ane_parts = [f.result() for f in ane_futs]
                    ane_lg_np = ane_parts[0] if len(ane_parts) == 1 else np.concatenate(ane_parts, axis=0)
                else:
                    ane_lg_np = _prep_ane_slice(0, n_ane)()
                ane_lg = torch.from_numpy(ane_lg_np).to(self.device)
                return torch.cat([ane_lg, gpu_lg], dim=0)

        amp_dev = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(amp_dev, dtype=torch.bfloat16, enabled=(amp_dev == "cuda")):
            return self.model(
                board_tiles=bt_t,
                board_is_blank=bb_t,
                cross_sets=cs_t,
                cross_scores=csc_t,
                anchors=anc_t,
                mover_rack=mr_t,
                opp_rack=or_t,
                consec=consec_t,
                turn=turn_t,
            ).float()

    def __enter__(self) -> BatchedEG0InnerEvaluator:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    @torch.inference_mode()
    def pick_moves_batch(
        self,
        src_vec: VecGameEnv,
        obs_cur: ObsView,
        csr_cur: CSRMovesView,
        b12_mask: np.ndarray,
        acts_cur: np.ndarray,
        *,
        q_policy: Any,
        rollout_as_policy: Any | None,
        root_as_policy: Any | None,
        cache: dict[tuple[str, int], tuple],
        slot_to_cgp_fn: Any,
        move_sig_fn: Any,
        match_sig_fn: Any,
        compute_b1_fn: Any,
        compute_b2_fn: Any,
        eg_cache: dict | None = None,
        eg_cache_budget: int = 0,
    ) -> None:
        """Fill `acts_cur[ei]` for all `b12_mask` slots strictly from public info sets."""
        idxs = np.flatnonzero(b12_mask)
        if idxs.size == 0:
            return

        # 1. Deduplicate by public (CGP, turn_number) and resolve cache hits immediately
        key_to_slots: dict[tuple[str, int], list[int]] = {}
        uniq_slots: list[int] = []
        uniq_keys: list[tuple[str, int]] = []
        for ei_np in idxs:
            ei = int(ei_np)
            ckey = (slot_to_cgp_fn(obs_cur, ei), int(obs_cur.turn_number[ei]))
            hit = cache.get(ckey)
            if hit is not None:
                acts_cur[ei] = match_sig_fn(csr_cur, ei, hit)
                continue
            lst = key_to_slots.get(ckey)
            if lst is None:
                key_to_slots[ckey] = [ei]
                uniq_slots.append(ei)
                uniq_keys.append(ckey)
            else:
                lst.append(ei)

        if not uniq_slots:
            return

        u_arr = np.asarray(uniq_slots, dtype=np.int32)
        if u_arr.size > 1:
            assert np.all(np.diff(u_arr) > 0), "uniq_slots must remain strictly ascending for CSR offset slicing"
        n_u = len(uniq_slots)

        # 2. Propose top-`k_short` moves for all unique slots in ONE batched GPU pass
        cand_lists: list[list[tuple[int, float, bool]]] = []  # per u: [(loc, blind_wp, is_emp)]
        if self.proposer == "q":
            _, wq_all, _, _, _, _ = q_policy._score_csr_tensors_with_probs(
                obs_cur, csr_cur, u_arr, use_coarse_filter=False
            )
            wq_np = wq_all.cpu().numpy()
            # Build compact offsets for `u_arr`
            counts = csr_cur.move_offsets[u_arr + 1] - csr_cur.move_offsets[u_arr]
            offs = np.zeros((n_u + 1,), dtype=np.int64)
            np.cumsum(counts, out=offs[1:])
            for ui, ei in enumerate(uniq_slots):
                lo, hi = int(csr_cur.move_offsets[ei]), int(csr_cur.move_offsets[ei + 1])
                n_leg = hi - lo
                if n_leg <= 1:
                    cand_lists.append([(0, 0.5, False)] if n_leg == 1 else [])
                    continue
                bg = int(obs_cur.bag_size[ei])
                mt = csr_cur.move_type[lo:hi]
                tp = csr_cur.tiles_played[lo:hi]
                is_emp = (mt == 0) & (tp >= bg)
                wq_u = wq_np[int(offs[ui]) : int(offs[ui + 1])]
                ord_u = np.argsort(-wq_u, kind="stable")[: self.k_short]
                cand_lists.append([(int(x), float(wq_u[int(x)]), bool(is_emp[int(x)])) for x in ord_u])
        elif self.proposer == "q_as4":
            # Union of Q11 top-(k/2) and AS4 (over all legal moves) top-(k/2): combines Q11's general
            # bag 3..14 strength with AS4's spatial/blocking recall (e.g., 8K.(YE)TI)!
            rk_q, wq_all, sp_q, _, ei_q, vm_q = q_policy._score_csr_tensors_with_probs(
                obs_cur, csr_cur, u_arr, use_coarse_filter=False
            )
            wq_np = wq_all.cpu().numpy()
            counts = csr_cur.move_offsets[u_arr + 1] - csr_cur.move_offsets[u_arr]
            offs = np.zeros((n_u + 1,), dtype=np.int64)
            np.cumsum(counts, out=offs[1:])

            pol = rollout_as_policy if rollout_as_policy is not None else root_as_policy
            assert pol is not None
            mask_u = np.zeros((obs_cur.board_tiles.shape[0],), dtype=np.bool_)
            mask_u[u_arr] = True
            as_e, as_l, as_wp, _, as_nc = pol.score_top_k(
                obs_cur,
                csr_cur,
                mask_u,
                top_k=512,
                fast_single=True,
                use_coarse_filter=False,
                precomputed_q=(rk_q, wq_all, sp_q, ei_q, vm_q),
            )
            row_by_env = {int(e): ri for ri, e in enumerate(as_e)}
            k_half = max(1, (self.k_short + 1) // 2)
            for ui, ei in enumerate(uniq_slots):
                lo, hi = int(csr_cur.move_offsets[ei]), int(csr_cur.move_offsets[ei + 1])
                n_leg = hi - lo
                if n_leg <= 1:
                    cand_lists.append([(0, 0.5, False)] if n_leg == 1 else [])
                    continue
                bg = int(obs_cur.bag_size[ei])
                mt = csr_cur.move_type[lo:hi]
                tp = csr_cur.tiles_played[lo:hi]
                is_emp = (mt == 0) & (tp >= bg)
                wq_u = wq_np[int(offs[ui]) : int(offs[ui + 1])]
                ord_q = [int(x) for x in np.argsort(-wq_u, kind="stable")[:k_half]]
                ri = row_by_env[ei]
                nc = int(as_nc[ri])
                as_wp_map = {int(as_l[ri, j]): float(as_wp[ri, j]) for j in range(nc)}
                ord_a = [int(as_l[ri, j]) for j in range(min(nc, k_half))]
                merged: list[int] = []
                seen_m: set[int] = set()
                for x in ord_q + ord_a:
                    if x not in seen_m:
                        seen_m.add(x)
                        merged.append(x)
                        if len(merged) >= self.k_short:
                            break
                cand_lists.append(
                    [(x, as_wp_map.get(x, float(wq_u[x])), bool(is_emp[x])) for x in merged]
                )
        else:
            pol = rollout_as_policy if (self.proposer == "as4" and rollout_as_policy is not None) else root_as_policy
            assert pol is not None
            mask_u = np.zeros((obs_cur.board_tiles.shape[0],), dtype=np.bool_)
            mask_u[u_arr] = True
            # Note: use top_k=512 so AS actually sees non-Q11 moves (like 8K.(YE)TI!)
            as_e, as_l, as_wp, _, as_nc = pol.score_top_k(
                obs_cur, csr_cur, mask_u, top_k=512, fast_single=True, use_coarse_filter=False
            )
            row_by_env = {int(e): ri for ri, e in enumerate(as_e)}
            for ei in uniq_slots:
                lo, hi = int(csr_cur.move_offsets[ei]), int(csr_cur.move_offsets[ei + 1])
                n_leg = hi - lo
                if n_leg <= 1:
                    cand_lists.append([(0, 0.5, False)] if n_leg == 1 else [])
                    continue
                bg = int(obs_cur.bag_size[ei])
                mt = csr_cur.move_type[lo:hi]
                tp = csr_cur.tiles_played[lo:hi]
                is_emp = (mt == 0) & (tp >= bg)
                ri = row_by_env[ei]
                nc = min(int(as_nc[ri]), self.k_short)
                cand_lists.append(
                    [(int(as_l[ri, j]), float(as_wp[ri, j]), bool(is_emp[int(as_l[ri, j])])) for j in range(nc)]
                )

        # 3. Collect all bag-emptying candidates across ALL unique slots & build post-move boards in ONE C call
        emp_envs: list[int] = []
        emp_locs: list[int] = []
        emp_meta: list[tuple[int, int, int, int]] = []  # (ui, ei, loc, after_lead_us)
        slot_emp_slice: list[tuple[int, int]] = []
        slot_worlds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for ui, ei in enumerate(uniq_slots):
            bg = int(obs_cur.bag_size[ei])
            w_t0, w_t1, w_probs = _compute_unordered_worlds(
                obs_cur.unseen_counts[ei], bg, compute_b1_fn, compute_b2_fn
            )
            slot_worlds.append((w_t0, w_t1, w_probs))
            s0 = len(emp_envs)
            lo = int(csr_cur.move_offsets[ei])
            cur_lead_us = int(obs_cur.my_score[ei]) - int(obs_cur.opp_score[ei])
            for loc, _bwp, is_e in cand_lists[ui]:
                if is_e:
                    emp_envs.append(ei)
                    emp_locs.append(loc)
                    emp_meta.append((ui, ei, loc, cur_lead_us + int(csr_cur.score[lo + loc])))
            slot_emp_slice.append((s0, len(emp_envs)))

        # Map (ui, loc) -> marginalized WP
        emp_wp_0ply: dict[tuple[int, int], float] = {}
        emp_cell_wp_0ply: dict[tuple[int, int], np.ndarray] = {}
        emp_wp_final: dict[tuple[int, int], float] = {}
        ref_cands_by_ui: dict[int, list[int]] = {}
        # For mode=="blood_eg0", keep per-slot proven cell bounds for exact _move_eg_cache reuse!
        blood_info_by_ui: dict[int, tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        if emp_envs:
            e_arr = np.asarray(emp_envs, dtype=np.int32)
            l_arr = np.asarray(emp_locs, dtype=np.int32)
            g_arr = csr_cur.move_offsets[e_arr] + l_arr
            as_v = self._pool.compute(
                obs_cur.board_tiles,
                obs_cur.board_is_blank,
                e_arr,
                csr_cur.move_type[g_arr],
                csr_cur.row[g_arr],
                csr_cur.col[g_arr],
                csr_cur.dir[g_arr],
                csr_cur.tiles_length[g_arr],
                csr_cur.tiles[g_arr],
                csr_cur.tile_is_blank[g_arr],
                copy_output=False,
            )
            leave_all = csr_cur.leave_counts[g_arr]

            if self.mode == "blood_eg0" and self._blood_solver is not None:
                # 3a. Run ONE batched multi-threaded Blood PEG call across ALL eligible unique slots FIRST!
                b_uis: list[int] = []
                cand_offs = [0]
                world_offs = [0]
                cell_offs = [0]
                bg_list: list[int] = []
                bt_parts: list[np.ndarray] = []
                bb_parts: list[np.ndarray] = []
                lv_parts: list[np.ndarray] = []
                ld_parts: list[np.ndarray] = []
                ur_parts: list[np.ndarray] = []
                t0_parts: list[np.ndarray] = []
                t1_parts: list[np.ndarray] = []
                pr_parts: list[np.ndarray] = []

                for ui, ei in enumerate(uniq_slots):
                    s0, s1 = slot_emp_slice[ui]
                    nc_u = s1 - s0
                    if nc_u == 0:
                        continue
                    n_non_emp = sum(1 for _, _, is_e in cand_lists[ui] if not is_e)
                    if nc_u == 1 and n_non_emp == 0:
                        emp_wp_final[(ui, emp_meta[s0][2])] = 1.0
                        continue
                    w_t0, w_t1, w_probs = slot_worlds[ui]
                    nw_u = int(w_probs.size)
                    if nc_u > 64 or nw_u == 0 or nw_u > 64:
                        continue
                    b_uis.append(ui)
                    cand_offs.append(cand_offs[-1] + nc_u)
                    world_offs.append(world_offs[-1] + nw_u)
                    cell_offs.append(cell_offs[-1] + nc_u * nw_u)
                    bg_list.append(int(obs_cur.bag_size[ei]))
                    bt_parts.append(as_v.board_tiles[s0:s1].reshape(nc_u, BOARD_SQUARES))
                    bb_parts.append(as_v.board_is_blank[s0:s1].reshape(nc_u, BOARD_SQUARES))
                    lv_parts.append(leave_all[s0:s1])
                    ld_parts.append(np.array([emp_meta[ci][3] for ci in range(s0, s1)], dtype=np.int32))
                    ur_parts.append(obs_cur.unseen_counts[ei])
                    t0_parts.append(w_t0)
                    t1_parts.append(w_t1)
                    pr_parts.append(w_probs)

                if b_uis:
                    tot_c = cand_offs[-1]
                    bres = self._blood_solver.solve_peg_batch_cells(
                        np.asarray(cand_offs, dtype=np.uint64),
                        np.asarray(world_offs, dtype=np.uint64),
                        np.asarray(cell_offs, dtype=np.uint64),
                        np.asarray(bg_list, dtype=np.uint8),
                        np.concatenate(bt_parts, axis=0),
                        np.concatenate(bb_parts, axis=0),
                        np.concatenate(lv_parts, axis=0),
                        np.concatenate(ld_parts, axis=0),
                        np.zeros((tot_c,), dtype=np.uint8),
                        np.stack(ur_parts, axis=0),
                        np.concatenate(t0_parts, axis=0),
                        np.concatenate(t1_parts, axis=0),
                        np.concatenate(pr_parts, axis=0),
                        max_cell_budget=self.c_budget,
                        tt_bits=14,
                        num_threads=self._num_threads,
                    )
                    wp_lo_all = bres["wp_lo"]
                    wp_hi_all = bres["wp_hi"]
                    clo_all = bres["cell_lo"]
                    chi_all = bres["cell_hi"]
                    for fi, ui in enumerate(b_uis):
                        c0, c1 = cand_offs[fi], cand_offs[fi + 1]
                        co0, co1 = cell_offs[fi], cell_offs[fi + 1]
                        s0, s1 = slot_emp_slice[ui]
                        nc_u = s1 - s0
                        nw_u = int(slot_worlds[ui][2].size)
                        wlo = wp_lo_all[c0:c1]
                        whi = wp_hi_all[c0:c1]
                        alive = whi >= float(wlo.max()) - 1e-12
                        clo_2d = clo_all[co0:co1].reshape(nc_u, nw_u)
                        chi_2d = chi_all[co0:co1].reshape(nc_u, nw_u)
                        # Initialize cell_wp with exact proven values on proven cells (clo == chi)
                        cell_wp = clo_2d.astype(np.float64) * 0.5
                        blood_info_by_ui[ui] = (s0, s1, clo_2d, chi_2d, alive, cell_wp)

                # 3b. Run ONE batched EG0 GPU forward pass ONLY on alive unproven cells (+ rare >64 fallback slots)!
                unp_ci_list: list[np.ndarray] = []
                unp_wi_list: list[np.ndarray] = []
                unp_mr_list: list[np.ndarray] = []
                unp_or_list: list[np.ndarray] = []
                unp_tn_list: list[np.ndarray] = []
                unp_ld_list: list[np.ndarray] = []
                unp_meta: list[tuple[int, int, np.ndarray, np.ndarray, int, int]] = []  # (ui, is_blood, j_arr, w_arr, off0, off1)
                tot_u = 0

                for ui, ei in enumerate(uniq_slots):
                    s0, s1 = slot_emp_slice[ui]
                    nc_u = s1 - s0
                    if nc_u == 0:
                        continue
                    n_non_emp = sum(1 for _, _, is_e in cand_lists[ui] if not is_e)
                    if nc_u == 1 and n_non_emp == 0:
                        continue
                    bg = int(obs_cur.bag_size[ei])
                    w_t0, w_t1, w_probs = slot_worlds[ui]
                    nw_u = int(w_probs.size)
                    if nw_u == 0:
                        continue
                    if ui in blood_info_by_ui:
                        _, _, clo_2d, chi_2d, alive, _ = blood_info_by_ui[ui]
                        unp_mask = alive[:, None] & (clo_2d < chi_2d)
                        j_arr, w_arr = np.nonzero(unp_mask)
                        is_bl = 1
                    else:
                        j_arr = np.repeat(np.arange(nc_u, dtype=np.intp), nw_u)
                        w_arr = np.tile(np.arange(nw_u, dtype=np.intp), nc_u)
                        is_bl = 0
                    nu = int(j_arr.size)
                    if nu == 0:
                        continue
                    drawn_c = np.zeros((nw_u, ALPHABET_SIZE), dtype=np.int16)
                    for wi in range(nw_u):
                        drawn_c[wi, int(w_t0[wi])] += 1
                        if bg == 2:
                            drawn_c[wi, int(w_t1[wi])] += 1
                    unseen_u = obs_cur.unseen_counts[ei].astype(np.int16)
                    mover_w = (unseen_u[None, :] - drawn_c).astype(np.uint8)
                    ci_arr = s0 + j_arr
                    unp_ci_list.append(ci_arr)
                    unp_wi_list.append(w_arr)
                    unp_mr_list.append(mover_w[w_arr])
                    unp_or_list.append((leave_all[ci_arr].astype(np.int16) + drawn_c[w_arr]).astype(np.uint8))
                    unp_tn_list.append(np.full((nu,), int(obs_cur.turn_number[ei]) + 1, dtype=np.int16))
                    ld_u = np.array([emp_meta[s0 + int(j)][3] for j in range(nc_u)], dtype=np.int32)
                    unp_ld_list.append(-ld_u[j_arr])
                    unp_meta.append((ui, is_bl, j_arr, w_arr, tot_u, tot_u + nu))
                    tot_u += nu

                if tot_u > 0:
                    all_ci = np.concatenate(unp_ci_list)
                    bt_u = as_v.board_tiles[all_ci].reshape(tot_u, BOARD_SQUARES)
                    bb_u = as_v.board_is_blank[all_ci].reshape(tot_u, BOARD_SQUARES)
                    cs_u = as_v.cross_sets[all_ci].reshape(tot_u, BOARD_SQUARES, 2).astype(np.int32)
                    csc_u = as_v.cross_scores[all_ci].reshape(tot_u, BOARD_SQUARES, 2)
                    anc_u = as_v.anchors[all_ci].reshape(tot_u, BOARD_SQUARES, 2)
                    mr_u = np.concatenate(unp_mr_list, axis=0)
                    or_u = np.concatenate(unp_or_list, axis=0)
                    tn_u = np.concatenate(unp_tn_list, axis=0)
                    ld_u = np.concatenate(unp_ld_list, axis=0)

                    wp_us_u = np.empty((tot_u,), dtype=np.float32)
                    bs = self._eval_batch_size
                    consec_z = torch.zeros((min(bs, max(1, tot_u)),), device=self.device, dtype=torch.int16)
                    for off in range(0, tot_u, bs):
                        hi_o = min(tot_u, off + bs)
                        nb = hi_o - off
                        logits = self._eval_eg0_logits(
                            torch.from_numpy(bt_u[off:hi_o]).to(self.device),
                            torch.from_numpy(bb_u[off:hi_o]).to(self.device),
                            torch.from_numpy(cs_u[off:hi_o]).to(self.device),
                            torch.from_numpy(csc_u[off:hi_o]).to(self.device),
                            torch.from_numpy(anc_u[off:hi_o]).to(self.device),
                            torch.from_numpy(mr_u[off:hi_o]).to(self.device),
                            torch.from_numpy(or_u[off:hi_o]).to(self.device),
                            consec_z[:nb],
                            torch.from_numpy(tn_u[off:hi_o]).to(self.device),
                        )
                        wp_opp = delta_logits_to_mover_wp(
                            logits, torch.from_numpy(ld_u[off:hi_o]).to(self.device)
                        )
                        wp_us_u[off:hi_o] = (1.0 - wp_opp).cpu().numpy()

                    for ui, is_bl, j_arr, w_arr, off0, off1 in unp_meta:
                        vals = wp_us_u[off0:off1].astype(np.float64)
                        if is_bl:
                            _, _, clo_2d, chi_2d, _, cell_wp = blood_info_by_ui[ui]
                            cell_wp[j_arr, w_arr] = np.clip(
                                vals,
                                clo_2d[j_arr, w_arr].astype(np.float64) * 0.5,
                                chi_2d[j_arr, w_arr].astype(np.float64) * 0.5,
                            )
                        else:
                            s0, s1 = slot_emp_slice[ui]
                            w_probs = slot_worlds[ui][2]
                            nw_u = int(w_probs.size)
                            mat = vals.reshape(s1 - s0, nw_u)
                            for j, ci in enumerate(range(s0, s1)):
                                emp_wp_final[(ui, emp_meta[ci][2])] = float(mat[j] @ w_probs)

                for ui, (s0, s1, _clo, _chi, alive, cell_wp) in blood_info_by_ui.items():
                    w_probs = slot_worlds[ui][2]
                    marg = cell_wp @ w_probs
                    for j, ci in enumerate(range(s0, s1)):
                        loc = emp_meta[ci][2]
                        emp_wp_final[(ui, loc)] = float(marg[j]) if alive[j] else -1.0
            else:
                # Build flat expanded (cand, world) arrays across all unique slots (0ply / 1ply / c_fast_hybrid)
                tot_cells = 0
                for ui, (s0, s1) in enumerate(slot_emp_slice):
                    tot_cells += (s1 - s0) * int(slot_worlds[ui][2].size)

                bt_c = np.empty((tot_cells, BOARD_SQUARES), dtype=np.uint8)
                bb_c = np.empty((tot_cells, BOARD_SQUARES), dtype=np.uint8)
                cs_c = np.empty((tot_cells, BOARD_SQUARES, 2), dtype=np.int32)
                csc_c = np.empty((tot_cells, BOARD_SQUARES, 2), dtype=np.int16)
                anc_c = np.empty((tot_cells, BOARD_SQUARES, 2), dtype=np.uint8)
                mr_c = np.empty((tot_cells, ALPHABET_SIZE), dtype=np.uint8)
                or_c = np.empty((tot_cells, ALPHABET_SIZE), dtype=np.uint8)
                turn_c = np.empty((tot_cells,), dtype=np.int16)
                lead_opp_c = np.empty((tot_cells,), dtype=np.int32)

                cell_slices: list[tuple[int, int, int, int]] = []  # (ui, loc, c0, c1)
                pos = 0
                for ui, ei in enumerate(uniq_slots):
                    s0, s1 = slot_emp_slice[ui]
                    if s0 == s1:
                        continue
                    bg = int(obs_cur.bag_size[ei])
                    w_t0, w_t1, w_probs = slot_worlds[ui]
                    w_n = int(w_probs.size)
                    drawn_c = np.zeros((w_n, ALPHABET_SIZE), dtype=np.int16)
                    for wi in range(w_n):
                        drawn_c[wi, int(w_t0[wi])] += 1
                        if bg == 2:
                            drawn_c[wi, int(w_t1[wi])] += 1
                    unseen_u = obs_cur.unseen_counts[ei].astype(np.int16)
                    mover_w = (unseen_u[None, :] - drawn_c).astype(np.uint8)  # [W, 27]
                    t_next = int(obs_cur.turn_number[ei]) + 1

                    for ci in range(s0, s1):
                        _ui, _ei, loc, al_us = emp_meta[ci]
                        c0, c1 = pos, pos + w_n
                        bt_c[c0:c1] = as_v.board_tiles[ci].reshape(1, BOARD_SQUARES)
                        bb_c[c0:c1] = as_v.board_is_blank[ci].reshape(1, BOARD_SQUARES)
                        cs_c[c0:c1] = as_v.cross_sets[ci].reshape(1, BOARD_SQUARES, 2).astype(np.int32)
                        csc_c[c0:c1] = as_v.cross_scores[ci].reshape(1, BOARD_SQUARES, 2)
                        anc_c[c0:c1] = as_v.anchors[ci].reshape(1, BOARD_SQUARES, 2)
                        mr_c[c0:c1] = mover_w
                        or_c[c0:c1] = (leave_all[ci].astype(np.int16)[None, :] + drawn_c).astype(np.uint8)
                        turn_c[c0:c1] = t_next
                        lead_opp_c[c0:c1] = -al_us
                        cell_slices.append((ui, loc, c0, c1))
                        pos = c1

                # ONE batched GPU forward pass for ALL 0-ply cells across all unique slots!
                wp_us_all = np.empty((tot_cells,), dtype=np.float32)
                bs = self._eval_batch_size
                consec_z = torch.zeros((min(bs, max(1, tot_cells)),), device=self.device, dtype=torch.int16)
                for off in range(0, tot_cells, bs):
                    hi_o = min(tot_cells, off + bs)
                    nb = hi_o - off
                    logits = self._eval_eg0_logits(
                        torch.from_numpy(bt_c[off:hi_o]).to(self.device),
                        torch.from_numpy(bb_c[off:hi_o]).to(self.device),
                        torch.from_numpy(cs_c[off:hi_o]).to(self.device),
                        torch.from_numpy(csc_c[off:hi_o]).to(self.device),
                        torch.from_numpy(anc_c[off:hi_o]).to(self.device),
                        torch.from_numpy(mr_c[off:hi_o]).to(self.device),
                        torch.from_numpy(or_c[off:hi_o]).to(self.device),
                        consec_z[:nb],
                        torch.from_numpy(turn_c[off:hi_o]).to(self.device),
                    )
                    wp_opp = delta_logits_to_mover_wp(
                        logits, torch.from_numpy(lead_opp_c[off:hi_o]).to(self.device)
                    )
                    wp_us_all[off:hi_o] = (1.0 - wp_opp).cpu().numpy()

                for ui, loc, c0, c1 in cell_slices:
                    w_probs = slot_worlds[ui][2]
                    cwp = wp_us_all[c0:c1].astype(np.float64)
                    emp_cell_wp_0ply[(ui, loc)] = cwp
                    emp_wp_0ply[(ui, loc)] = float(cwp @ w_probs)

                emp_wp_final = dict(emp_wp_0ply)

        # 4. Optional refinement on bag-emptying contenders per unique slot (1ply / c_fast_hybrid)
        if self.mode in ("1ply", "c_fast_hybrid") and emp_envs:
            # Collect all refinement (ui, ei, loc, al_us, wi, w_t0, w_t1, bg, turn_next) tasks across ALL unique slots!
            ref_tasks: list[tuple[int, int, int, int, int, int, int, int, int]] = []
            for ui, ei in enumerate(uniq_slots):
                s0, s1 = slot_emp_slice[ui]
                if s0 == s1:
                    continue
                n_non_emp = sum(1 for _, _, is_e in cand_lists[ui] if not is_e)
                if (s1 - s0) == 1 and n_non_emp == 0:
                    continue
                # Rank bag-emptying candidates by 0-ply WP and take top `refine_top_r`
                scored_e = [
                    (emp_wp_0ply[(ui, emp_meta[ci][2])], emp_meta[ci][2], emp_meta[ci][3])
                    for ci in range(s0, s1)
                ]
                scored_e.sort(key=lambda x: -x[0])
                top_e = scored_e[: self.refine_top_r]
                ref_cands_by_ui[ui] = [x[1] for x in top_e]
                bg = int(obs_cur.bag_size[ei])
                w_t0, w_t1, w_probs = slot_worlds[ui]
                t_next = int(obs_cur.turn_number[ei]) + 1
                for _w0, loc, al_us in top_e:
                    for wi in range(int(w_probs.size)):
                        ref_tasks.append((ui, ei, loc, al_us, wi, int(w_t0[wi]), int(w_t1[wi]), bg, t_next))

            # Separate bag==1 and bag==2 tasks so each fork batch uses the matching C API
            ref_cell_wp: dict[tuple[int, int], np.ndarray] = {
                (ui, loc): emp_cell_wp_0ply[(ui, loc)].copy()
                for ui, locs in ref_cands_by_ui.items()
                for loc in locs
            }
            for target_bg in (1, 2):
                bg_tasks = [t for t in ref_tasks if t[7] == target_bg]
                if not bg_tasks:
                    continue
                sv = self._sv
                s_cap = sv.batch_size
                src_b = np.full((s_cap,), -1, dtype=np.int32)
                cnd_b = np.zeros((s_cap,), dtype=np.int32)
                t0_b = np.zeros((s_cap,), dtype=np.uint8)
                t1_b = np.zeros((s_cap,), dtype=np.uint8)

                for off in range(0, len(bg_tasks), s_cap):
                    ch = bg_tasks[off : off + s_cap]
                    nu = len(ch)
                    if nu < s_cap:
                        src_b[nu:] = -1
                    for ki, t in enumerate(ch):
                        src_b[ki] = t[1]
                        cnd_b[ki] = t[2]
                        t0_b[ki] = t[5]
                        t1_b[ki] = t[6]
                    if target_bg == 1:
                        obs_f, csr_f = sv.fork_bag1_exact_csr(
                            src_vec, src_b, cnd_b, t0_b, sort_by_equity=False, sort_moves=False
                        )
                    else:
                        obs_f, csr_f = sv.fork_bag2_exact_csr(
                            src_vec, src_b, cnd_b, t0_b, t1_b, sort_by_equity=False, sort_moves=False
                        )

                    if self.mode == "c_fast_hybrid":
                        lm = np.zeros((s_cap,), dtype=np.uint8)
                        lm[:nu] = 1
                        bi, sp, _, st = sv.solve_endgame(
                            env_mask=lm,
                            plies=0,
                            movegen_budget=self.c_budget,
                            first_win=True,
                            first_win_fallback_moves=-1,
                            skip_word_pruning=True,
                            small_tt=True,
                            return_stats=True,
                        )
                        is_ex = np.asarray(st["is_exact"], dtype=bool)
                        for ki, t in enumerate(ch):
                            ui, _ei, loc, _al_us, wi = t[0], t[1], t[2], t[3], t[4]
                            lead_opp_f = int(obs_f.my_score[ki]) - int(obs_f.opp_score[ki])
                            if int(obs_f.game_over[ki]) != 0:
                                ref_cell_wp[(ui, loc)][wi] = 0.0 if lead_opp_f > 0 else (0.5 if lead_opp_f == 0 else 1.0)
                            elif int(bi[ki]) >= 0 and bool(is_ex[ki]):
                                fin_opp = lead_opp_f + int(sp[ki])
                                ref_cell_wp[(ui, loc)][wi] = 0.0 if fin_opp > 0 else (0.5 if fin_opp == 0 else 1.0)
                    else:
                        # Score-ordered 1-ply exact opponent-reply minimax + ZeroBerryEG0Net leaf!
                        eval_envs: list[int] = []
                        eval_locs: list[int] = []
                        eval_meta: list[tuple[int, int, int, int]] = []  # (ki, lead_us_after_r, turn_next+1, consec_after_r)
                        slot_best: dict[int, tuple[float, float]] = {}

                        for ki, t in enumerate(ch):
                            al_us, t_next = t[3], t[8]
                            if int(obs_f.game_over[ki]) != 0:
                                fin_us = int(obs_f.opp_score[ki]) - int(obs_f.my_score[ki])
                                slot_best[ki] = (1.0 if fin_us > 0 else (0.5 if fin_us == 0 else 0.0), float(fin_us))
                                continue
                            lo, hi = int(csr_f.move_offsets[ki]), int(csr_f.move_offsets[ki + 1])
                            if hi <= lo:
                                slot_best[ki] = (1.0 if al_us > 0 else (0.5 if al_us == 0 else 0.0), float(al_us))
                                continue
                            opp_rk_sz = int(obs_f.my_rack[ki].sum())
                            us_rk_pts = int(np.dot(obs_f.unseen_counts[ki].astype(np.float32), self.tile_pts))
                            mt = csr_f.move_type[lo:hi]
                            tp = csr_f.tiles_played[lo:hi]
                            sc = csr_f.score[lo:hi]
                            go_mask = (mt == 0) & (tp == opp_rk_sz)
                            if np.any(go_mask):
                                max_go_sc = int(sc[go_mask].max())
                                fin_us = al_us - max_go_sc - 2 * us_rk_pts
                                wp_go = 1.0 if fin_us > 0 else (0.5 if fin_us == 0 else 0.0)
                                slot_best[ki] = (wp_go, float(fin_us))
                                if wp_go == 0.0:
                                    continue
                            non_go = np.flatnonzero(~go_mask)
                            if non_go.size > 0:
                                ord_sc = [int(x) for x in non_go[np.argsort(-sc[non_go], kind="stable")][: self.k_opp]]
                                # Always include PASS if legal (key endgame reply even though raw score is 0)
                                pass_idx = np.flatnonzero(mt == 2)
                                if pass_idx.size > 0 and int(pass_idx[0]) not in ord_sc:
                                    ord_sc.append(int(pass_idx[0]))
                                for rii in ord_sc:
                                    c_after = int(obs_f.consecutive_scoreless[ki]) + 1 if int(mt[rii]) == 2 else 0
                                    eval_envs.append(ki)
                                    eval_locs.append(rii)
                                    eval_meta.append((ki, al_us - int(sc[rii]), t_next + 1, c_after))

                        if eval_envs:
                            ee = np.asarray(eval_envs, dtype=np.int32)
                            el = np.asarray(eval_locs, dtype=np.int32)
                            eg = csr_f.move_offsets[ee] + el
                            as_r = self._pool.compute(
                                obs_f.board_tiles,
                                obs_f.board_is_blank,
                                ee,
                                csr_f.move_type[eg],
                                csr_f.row[eg],
                                csr_f.col[eg],
                                csr_f.dir[eg],
                                csr_f.tiles_length[eg],
                                csr_f.tiles[eg],
                                csr_f.tile_is_blank[eg],
                                copy_output=False,
                            )
                            n_ev = len(eval_envs)
                            rep_leave = csr_f.leave_counts[eg]
                            rep_unseen = obs_f.unseen_counts[ee]
                            leads_us = torch.tensor([m[1] for m in eval_meta], device=self.device, dtype=torch.int32)
                            turns_r = torch.tensor([m[2] for m in eval_meta], device=self.device, dtype=torch.int16)
                            consec_r = torch.tensor([m[3] for m in eval_meta], device=self.device, dtype=torch.int16)
                            amp_dev = self.device.type if self.device.type in ("cuda", "cpu") else "cpu"

                            wp_r_all = np.empty((n_ev,), dtype=np.float32)
                            ed_r_all = np.empty((n_ev,), dtype=np.float32)
                            bs = self._eval_batch_size
                            for eo in range(0, n_ev, bs):
                                ehi = min(n_ev, eo + bs)
                                nb = ehi - eo
                                lg = self._eval_eg0_logits(
                                    torch.from_numpy(as_r.board_tiles[eo:ehi].reshape(nb, BOARD_SQUARES)).to(self.device),
                                    torch.from_numpy(as_r.board_is_blank[eo:ehi].reshape(nb, BOARD_SQUARES)).to(self.device),
                                    torch.from_numpy(as_r.cross_sets[eo:ehi].reshape(nb, BOARD_SQUARES, 2).astype(np.int32)).to(self.device),
                                    torch.from_numpy(as_r.cross_scores[eo:ehi].reshape(nb, BOARD_SQUARES, 2)).to(self.device),
                                    torch.from_numpy(as_r.anchors[eo:ehi].reshape(nb, BOARD_SQUARES, 2)).to(self.device),
                                    torch.from_numpy(rep_unseen[eo:ehi]).to(self.device),
                                    torch.from_numpy(rep_leave[eo:ehi]).to(self.device),
                                    consec_r[eo:ehi],
                                    turns_r[eo:ehi],
                                )
                                wp_r_all[eo:ehi] = delta_logits_to_mover_wp(lg, leads_us[eo:ehi]).cpu().numpy()
                                ed_r_all[eo:ehi] = delta_logits_to_expected_delta(lg).cpu().numpy()

                            for ei_r, (ki, l_us, _tn, _ca) in enumerate(eval_meta):
                                key_r = (float(wp_r_all[ei_r]), float(l_us) + float(ed_r_all[ei_r]))
                                if ki not in slot_best or key_r < slot_best[ki]:
                                    slot_best[ki] = key_r

                        for ki, t in enumerate(ch):
                            ui, loc, wi = t[0], t[2], t[4]
                            if ki in slot_best:
                                ref_cell_wp[(ui, loc)][wi] = slot_best[ki][0]

            for (ui, loc), cwp in ref_cell_wp.items():
                emp_wp_final[(ui, loc)] = float(cwp @ slot_worlds[ui][2])

        # 5. Pick winning move for each unique slot, populate cache & assign all duplicate slots
        for ui, ei in enumerate(uniq_slots):
            ckey = uniq_keys[ui]
            cands = cand_lists[ui]
            if not cands:
                best_loc = 0
            else:
                # When refinement ran on top-`refine_top_r` bag-emptying contenders, rank ONLY refined
                # bag-emptying contenders against each other (avoids cross-depth bias vs unrefined 0-ply!)
                ref_set = set(ref_cands_by_ui.get(ui, ())) if self.mode in ("1ply", "c_fast_hybrid") else None
                best_loc = cands[0][0]
                best_wp = -1.0
                for loc, bwp, is_e in cands:
                    if is_e and ref_set and (loc not in ref_set):
                        continue
                    w = emp_wp_final.get((ui, loc), bwp) if is_e else bwp
                    if w > best_wp:
                        best_wp = w
                        best_loc = loc
            lo = int(csr_cur.move_offsets[ei])
            hi = int(csr_cur.move_offsets[ei + 1])
            if hi > lo:
                sig = move_sig_fn(csr_cur, lo + best_loc)
                cache[ckey] = sig
                for dup_ei in key_to_slots[ckey]:
                    acts_cur[dup_ei] = match_sig_fn(csr_cur, dup_ei, sig)
                # Populate proven bag==0 endgame WDL cells for the chosen emptying move into _move_eg_cache!
                if eg_cache is not None and eg_cache_budget > 0 and ui in blood_info_by_ui:
                    s0_b, s1_b, clo_2d, chi_2d, _alive, _cwp = blood_info_by_ui[ui]
                    chosen_j = -1
                    for j_c, ci_c in enumerate(range(s0_b, s1_b)):
                        if emp_meta[ci_c][2] == best_loc:
                            chosen_j = j_c
                            break
                    if chosen_j >= 0:
                        ci_ch = s0_b + chosen_j
                        proven_ws = np.flatnonzero(clo_2d[chosen_j] == chi_2d[chosen_j])
                        if proven_ws.size > 0:
                            bg_b = int(obs_cur.bag_size[ei])
                            w_t0_b, w_t1_b, _ = slot_worlds[ui]
                            bt_bytes = as_v.board_tiles[ci_ch].tobytes()
                            bb_bytes = as_v.board_is_blank[ci_ch].tobytes()
                            lv_ch = leave_all[ci_ch].astype(np.int16)
                            unseen_b = obs_cur.unseen_counts[ei].astype(np.int16)
                            lead_opp = -int(emp_meta[ci_ch][3])
                            opp_id = 1 - int(obs_cur.player_on_turn[ei])
                            bud_i = int(eg_cache_budget)
                            for wi_np in proven_ws:
                                wi = int(wi_np)
                                t0_w = int(w_t0_b[wi])
                                opp_rk = unseen_b.copy()
                                opp_rk[t0_w] -= 1
                                our_rk = lv_ch.copy()
                                our_rk[t0_w] += 1
                                if bg_b == 2:
                                    t1_w = int(w_t1_b[wi])
                                    opp_rk[t1_w] -= 1
                                    our_rk[t1_w] += 1
                                opp_wdl = 2 - int(clo_2d[chosen_j, wi])
                                c_sp = (1 - lead_opp) if opp_wdl == 2 else ((-lead_opp) if opp_wdl == 1 else (-1 - lead_opp))
                                ekey = (
                                    bt_bytes,
                                    bb_bytes,
                                    opp_rk.astype(np.uint8).tobytes(),
                                    our_rk.astype(np.uint8).tobytes(),
                                    lead_opp,
                                    opp_id,
                                    0,
                                    bud_i,
                                )
                                eg_cache[ekey] = (True, int(c_sp), 15)
            else:
                for dup_ei in key_to_slots[ckey]:
                    acts_cur[dup_ei] = 0
