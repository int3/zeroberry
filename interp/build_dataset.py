#!/usr/bin/env python3
"""Step 1: Build the dual-lens midgame residual dataset (ZeroBerry v1.0 AS-a+TTA vs HastyBot).

Generates strictly disjoint TRAIN and VAL midgame positions (`bag >= 8`, never touching
`TEST_SEED = 42` or `VAL_SEED = 100_000`), collects the deduplicated union of HastyBot's
top-K and ZeroBerry-Q's top-K legal moves per position, and records:
  - HastyBot fields: `score`, `klv2_leave`, `static_equity`
  - ZeroBerry-Q fields: `q_wp`, `q_spread`, `in_hasty_top`, `in_q_top`
  - ZeroBerry v1.0 primary AS-a + TTA fields: `as_wp`, `as_spread`, `as_delta_spread`, `as_opp_reply_score`

Saves compact `.npz` files to `artifacts/tmp/interp-pilot/` (gitignored) and writes a
summary JSON to `runs/interp-pilot/dataset_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_SQUARES, MOVE_MAX_TILES, Policy
from zeroberry.env import AfterstatePool, GameContext, VecGameEnv
from zeroberry.eval import TEST_SEED, VAL_SEED
from zeroberry.models.afterstate import AfterstateModelConfig, ZeroBerryASNet
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import encode_bonus_types, get_transpose_sq_perm

DEFAULT_WEIGHTS_DIR = Path("artifacts/weights/v1.0/nwl23")
DEFAULT_OUT_DIR = Path("artifacts/tmp/interp-pilot")
DEFAULT_SUMMARY_PATH = Path("runs/interp-pilot/dataset_summary.json")


def _load_as_model(ckpt_path: Path, ctx: GameContext, device: torch.device, compile_as: bool) -> tuple[ZeroBerryASNet, object]:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = AfterstateModelConfig.from_dict(payload["model_config"])
    bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    model = ZeroBerryASNet(
        config=cfg,
        bonus_types=bonus_types,
        tile_counts=ctx.tile_counts,
        tile_scores=ctx.tile_scores,
    )
    model.load_state_dict(payload["model_state_dict"])
    model = model.to(device).eval()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    fwd = torch.compile(model, dynamic=True) if (compile_as and device.type == "cuda") else model
    return model, fwd


@torch.inference_mode()
def _eval_as_tta_full(
    fwd: object,
    perm: torch.Tensor,
    device: torch.device,
    as_batch_size: int,
    as_view,
    lv_arr: np.ndarray,
    unseen_after_arr: np.ndarray,
    pre_sc: np.ndarray,
    parent_ci: np.ndarray,
    mt_arr: np.ndarray,
    ms_arr: np.ndarray,
    tp_arr: np.ndarray,
    bg_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate AS-a + TTA transpose, returning `(as_wp [N], as_spread_pts [N], as_opp_reply_pts [N])`."""
    n_items = int(mt_arr.shape[0])
    wp_out = np.empty((n_items,), dtype=np.float32)
    sp_out = np.empty((n_items,), dtype=np.float32)
    opp_out = np.empty((n_items,), dtype=np.float32)
    use_amp = device.type == "cuda"

    def _t(a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            a = np.ascontiguousarray(a)
        return torch.from_numpy(a).to(device, non_blocking=True)

    for s in range(0, n_items, as_batch_size):
        e = min(s + as_batch_size, n_items)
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

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            w_log, sp_norm, opp_norm = fwd(
                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t
            )
            w_log_t, sp_norm_t, opp_norm_t = fwd(
                bt_t[:, perm],
                bb_t[:, perm],
                cs_t[:, perm].flip(-1),
                csc_t[:, perm].flip(-1),
                anc_t[:, perm].flip(-1),
                np_t[:, perm],
                lv_t,
                un_t,
                sc_t,
                mt_t,
                ms_t,
                tp_t,
                bg_t,
            )

        probs = 0.5 * (
            torch.softmax(w_log.float(), dim=-1) + torch.softmax(w_log_t.float(), dim=-1)
        )
        wp = probs[:, 2] + 0.5 * probs[:, 1]
        sp = 0.5 * (sp_norm.float() + sp_norm_t.float()) * 100.0
        opp = (
            0.5 * (opp_norm.float() + opp_norm_t.float()) * 50.0
            if (opp_norm is not None and opp_norm_t is not None)
            else torch.zeros_like(sp)
        )

        wp_out[s:e] = wp.cpu().numpy()
        sp_out[s:e] = sp.cpu().numpy()
        opp_out[s:e] = opp.cpu().numpy()

    return wp_out, sp_out, opp_out


def collect_split(
    *,
    split_name: str,
    target_positions: int,
    master_seed_hasty: int,
    master_seed_q: int,
    ctx: GameContext,
    q_policy: NeuralQPolicy,
    as_fwd: object,
    as_pool: AfterstatePool,
    perm: torch.Tensor,
    device: torch.device,
    top_k: int = 24,
    min_bag: int = 8,
    max_bag: int = 100,
    sample_prob: float = 0.5,
    env_batch: int = 128,
    as_batch_size: int = 512,
    num_threads: int = 20,
) -> dict[str, np.ndarray]:
    """Collect `target_positions` midgame positions (50% Hasty-vs-Hasty, 50% Q-vs-Hasty)."""
    for s in (master_seed_hasty, master_seed_q):
        assert s != TEST_SEED and s != VAL_SEED and s >= 2_000_000, f"Unsafe seed {s}"

    rng = np.random.default_rng(master_seed_hasty ^ 0x5A5A5A5A)

    # Pre-allocated lists of chunks (concatenated once at end)
    pos_bt: list[np.ndarray] = []
    pos_bb: list[np.ndarray] = []
    pos_rack: list[np.ndarray] = []
    pos_unseen: list[np.ndarray] = []
    pos_scalars: list[np.ndarray] = []
    pos_source: list[np.ndarray] = []  # 0 = hasty-vs-hasty, 1 = q-vs-hasty
    pos_seed: list[np.ndarray] = []

    mv_pos_idx: list[np.ndarray] = []
    mv_type: list[np.ndarray] = []
    mv_row: list[np.ndarray] = []
    mv_col: list[np.ndarray] = []
    mv_dir: list[np.ndarray] = []
    mv_tlen: list[np.ndarray] = []
    mv_tplay: list[np.ndarray] = []
    mv_tiles: list[np.ndarray] = []
    mv_tblank: list[np.ndarray] = []
    mv_leave: list[np.ndarray] = []
    mv_bingo: list[np.ndarray] = []
    mv_score: list[np.ndarray] = []
    mv_klv2: list[np.ndarray] = []
    mv_eq: list[np.ndarray] = []
    mv_in_hasty: list[np.ndarray] = []
    mv_in_q: list[np.ndarray] = []
    mv_q_wp: list[np.ndarray] = []
    mv_q_sp: list[np.ndarray] = []
    mv_as_wp: list[np.ndarray] = []
    mv_as_sp: list[np.ndarray] = []
    mv_as_dsp: list[np.ndarray] = []
    mv_as_opp: list[np.ndarray] = []

    total_pos = 0
    total_moves = 0
    t_start = time.perf_counter()

    half_hasty = target_positions // 2
    half_q = target_positions - half_hasty
    plan = [
        (0, half_hasty, master_seed_hasty, "hasty_vs_hasty"),
        (1, half_q, master_seed_q, "q_vs_hasty"),
    ]

    # Separate exploratory Q policy for rolling out Q-vs-Hasty games with gentle diversity
    q_rollout_temp = 0.015

    with VecGameEnv(
        ctx,
        batch_size=env_batch,
        num_threads=num_threads,
        include_diagnostics=True,
    ) as vec:
        for src_id, src_target, m_seed, src_label in plan:
            collected_src = 0
            # Over-provision seeds (20k games > ~150k sampled positions)
            max_games = max(2000, src_target // 3)
            seed_pool = ctx.xoshiro_seeds(m_seed, max_games)
            seed_cursor = 0

            def _next_seeds(n: int) -> tuple[np.ndarray, np.ndarray]:
                nonlocal seed_cursor
                if seed_cursor + n > seed_pool.size:
                    raise RuntimeError(f"Exhausted seed pool for {src_label}")
                s_arr = seed_pool[seed_cursor : seed_cursor + n].copy()
                starts = ((np.arange(n) + seed_cursor) % 2).astype(np.int32)
                seed_cursor += n
                return s_arr, starts

            cur_seeds, cur_starts = _next_seeds(env_batch)
            vec.reset_paired(cur_seeds, cur_starts)
            obs, csr = vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)

            while collected_src < src_target:
                # Reset finished games immediately
                done = obs.game_over != 0
                if np.any(done):
                    done_idx = np.flatnonzero(done)
                    new_s, new_st = _next_seeds(done_idx.size)
                    cur_seeds[done_idx] = new_s
                    full_s = cur_seeds.copy()
                    full_st = np.zeros((env_batch,), dtype=np.int32)
                    full_st[done_idx] = new_st
                    vec.reset_paired(full_s, full_st, env_mask=done.astype(np.uint8))
                    obs, csr = vec.observe_and_gen_csr(
                        env_mask=done.astype(np.uint8),
                        sort_by_equity=True,
                        sort_moves=False,
                    )

                live = obs.game_over == 0
                live_envs = np.flatnonzero(live)
                if live_envs.size == 0:
                    continue

                offsets = csr.move_offsets
                eq_all = csr.static_equity
                assert eq_all is not None and csr.klv_leave_value is not None

                # Select positions to record: min_bag <= bag <= max_bag, num_moves >= 2, Bernoulli(sample_prob)
                elig = live & (obs.bag_size >= min_bag) & (obs.bag_size <= max_bag) & (csr.num_moves >= 2)
                pick_mask = elig & (rng.random(env_batch) < sample_prob)
                pick_envs = np.flatnonzero(pick_mask)
                rem = src_target - collected_src
                if pick_envs.size > rem:
                    pick_envs = pick_envs[:rem]
                    pick_mask = np.zeros((env_batch,), dtype=bool)
                    pick_mask[pick_envs] = True

                # Only run ZeroBerry-Q on envs that actually need it (picked envs, or seat-0 in q_vs_hasty)
                if src_id == 1:
                    q_need_mask = live & ((obs.player_on_turn == 0) | pick_mask)
                else:
                    q_need_mask = pick_mask
                if np.any(q_need_mask):
                    q_rank_all, q_wp_all, q_sp_all = q_policy.score_all_moves(obs, csr, q_need_mask)
                else:
                    q_rank_all = q_wp_all = q_sp_all = np.empty((0,), dtype=np.float32)

                if pick_envs.size > 0:
                    P = int(pick_envs.size)
                    cand_flat_list: list[np.ndarray] = []
                    cand_parent_ci: list[np.ndarray] = []
                    cand_in_h: list[np.ndarray] = []
                    cand_in_q: list[np.ndarray] = []

                    for ci, env_i in enumerate(pick_envs):
                        lo = int(offsets[env_i])
                        hi = int(offsets[env_i + 1])
                        n = hi - lo
                        eq_seg = eq_all[lo:hi]
                        qr_seg = q_rank_all[lo:hi]
                        k_eff = min(top_k, n)
                        if n <= k_eff:
                            h_loc = np.arange(n, dtype=np.int32)
                            q_loc = h_loc
                        else:
                            h_loc = np.argpartition(eq_seg, n - k_eff)[n - k_eff :].astype(np.int32)
                            q_loc = np.argpartition(qr_seg, n - k_eff)[n - k_eff :].astype(np.int32)
                        u_loc = np.unique(np.concatenate([h_loc, q_loc]))
                        in_h = np.isin(u_loc, h_loc).astype(np.uint8)
                        in_q = np.isin(u_loc, q_loc).astype(np.uint8)
                        cand_flat_list.append(lo + u_loc)
                        cand_parent_ci.append(np.full((u_loc.size,), ci, dtype=np.int32))
                        cand_in_h.append(in_h)
                        cand_in_q.append(in_q)

                    flat_idx = np.concatenate(cand_flat_list)
                    parent_ci = np.concatenate(cand_parent_ci)
                    in_h_arr = np.concatenate(cand_in_h)
                    in_q_arr = np.concatenate(cand_in_q)

                    pre_bt = obs.board_tiles[pick_envs].reshape(P, BOARD_SQUARES).copy()
                    pre_bb = obs.board_is_blank[pick_envs].reshape(P, BOARD_SQUARES).copy()
                    pre_rk = obs.my_rack[pick_envs].copy()
                    pre_un = obs.unseen_counts[pick_envs].copy()
                    pre_sc_full = obs.scalars[pick_envs].copy()
                    pre_sc6 = pre_sc_full[:, :6].copy()

                    mt_arr = csr.move_type[flat_idx].copy()
                    rw_arr = csr.row[flat_idx].copy()
                    cl_arr = csr.col[flat_idx].copy()
                    dr_arr = csr.dir[flat_idx].copy()
                    tl_arr = csr.tiles_length[flat_idx].copy()
                    tp_arr = csr.tiles_played[flat_idx].copy()
                    ti_arr = csr.tiles[flat_idx].copy()
                    tb_arr = csr.tile_is_blank[flat_idx].copy()
                    lv_arr = csr.leave_counts[flat_idx].copy()
                    bg_arr = csr.is_bingo[flat_idx].copy()
                    ms_arr = csr.score[flat_idx].copy()
                    klv_arr = csr.klv_leave_value[flat_idx].copy()
                    se_arr = eq_all[flat_idx].copy()

                    as_view = as_pool.compute(
                        pre_board_tiles=pre_bt,
                        pre_board_is_blank=pre_bb,
                        parent_idx=parent_ci,
                        move_type=mt_arr,
                        row=rw_arr,
                        col=cl_arr,
                        direction=dr_arr,
                        tiles_length=tl_arr,
                        tiles=ti_arr,
                        tile_is_blank=tb_arr,
                        copy_output=False,
                    )

                    # Exact unseen_after for exchanges (matches AfterStateRerankerPolicy)
                    unseen_after_arr = pre_un[parent_ci].copy()
                    exch_mask = mt_arr == 1
                    if np.any(exch_mask):
                        returned = (
                            pre_rk[parent_ci[exch_mask]].astype(np.int16)
                            - lv_arr[exch_mask].astype(np.int16)
                        )
                        unseen_after_arr[exch_mask] = np.clip(
                            unseen_after_arr[exch_mask].astype(np.int16) + returned, 0, 255
                        ).astype(np.uint8)

                    as_wp, as_sp, as_opp = _eval_as_tta_full(
                        as_fwd,
                        perm,
                        device,
                        as_batch_size,
                        as_view,
                        lv_arr,
                        unseen_after_arr,
                        pre_sc6,
                        parent_ci,
                        mt_arr,
                        ms_arr,
                        tp_arr,
                        bg_arr,
                    )
                    lead_pre = (pre_sc6[:, 0] - pre_sc6[:, 1]).astype(np.float32)
                    as_dsp = as_sp - lead_pre[parent_ci]

                    # Append position chunk
                    pos_bt.append(pre_bt)
                    pos_bb.append(pre_bb)
                    pos_rack.append(pre_rk)
                    pos_unseen.append(pre_un)
                    pos_scalars.append(pre_sc_full)
                    pos_source.append(np.full((P,), src_id, dtype=np.uint8))
                    pos_seed.append(cur_seeds[pick_envs].copy())

                    # Append move chunk
                    mv_pos_idx.append((parent_ci + total_pos).astype(np.int32))
                    mv_type.append(mt_arr)
                    mv_row.append(rw_arr)
                    mv_col.append(cl_arr)
                    mv_dir.append(dr_arr)
                    mv_tlen.append(tl_arr)
                    mv_tplay.append(tp_arr)
                    mv_tiles.append(ti_arr)
                    mv_tblank.append(tb_arr)
                    mv_leave.append(lv_arr)
                    mv_bingo.append(bg_arr)
                    mv_score.append(ms_arr.astype(np.int16))
                    mv_klv2.append(klv_arr)
                    mv_eq.append(se_arr)
                    mv_in_hasty.append(in_h_arr)
                    mv_in_q.append(in_q_arr)
                    mv_q_wp.append(q_wp_all[flat_idx].astype(np.float32))
                    mv_q_sp.append(q_sp_all[flat_idx].astype(np.float32))
                    mv_as_wp.append(as_wp)
                    mv_as_sp.append(as_sp)
                    mv_as_dsp.append(as_dsp)
                    mv_as_opp.append(as_opp)

                    total_pos += P
                    collected_src += P
                    total_moves += int(flat_idx.size)

                    if total_pos % 5000 < P or collected_src >= src_target:
                        dt = time.perf_counter() - t_start
                        print(
                            f"[{split_name}:{src_label}] pos={total_pos:,}/{target_positions:,} "
                            f"moves={total_moves:,} ({total_moves / max(total_pos, 1):.1f}/pos) "
                            f"rate={total_moves / max(dt, 1e-6):,.0f} as/s elapsed={dt:.1f}s",
                            flush=True,
                        )

                # Step games forward (Hasty-vs-Hasty or Q-vs-Hasty)
                actions = np.full((env_batch,), -1, dtype=np.int32)
                for env_i in live_envs:
                    lo = int(offsets[env_i])
                    hi = int(offsets[env_i + 1])
                    if hi <= lo:
                        continue
                    use_q = (src_id == 1) and (int(obs.player_on_turn[env_i]) == 0)
                    if use_q:
                        # Soft Boltzmann over top-8 Q moves for board diversity
                        seg = q_wp_all[lo:hi]
                        k_s = min(8, hi - lo)
                        top_loc = np.argpartition(seg, (hi - lo) - k_s)[(hi - lo) - k_s :]
                        logits = (seg[top_loc] - seg[top_loc].max()) / q_rollout_temp
                        p_s = np.exp(np.clip(logits, -30.0, 0.0))
                        p_s /= p_s.sum()
                        actions[env_i] = int(rng.choice(top_loc, p=p_s))
                    else:
                        seg = eq_all[lo:hi]
                        actions[env_i] = int(np.argmax(seg))

                obs, csr = vec.step_obs_gen_csr(
                    move_indices=actions,
                    auto_reply_policy=Policy.NONE,
                    env_mask=live.astype(np.uint8),
                    sort_by_equity=True,
                    sort_moves=False,
                )

    return {
        "pos_board_tiles": np.concatenate(pos_bt, axis=0),
        "pos_board_is_blank": np.concatenate(pos_bb, axis=0),
        "pos_my_rack": np.concatenate(pos_rack, axis=0),
        "pos_unseen": np.concatenate(pos_unseen, axis=0),
        "pos_scalars": np.concatenate(pos_scalars, axis=0),
        "pos_source": np.concatenate(pos_source, axis=0),
        "pos_seed": np.concatenate(pos_seed, axis=0),
        "mv_pos_idx": np.concatenate(mv_pos_idx, axis=0),
        "mv_type": np.concatenate(mv_type, axis=0),
        "mv_row": np.concatenate(mv_row, axis=0),
        "mv_col": np.concatenate(mv_col, axis=0),
        "mv_dir": np.concatenate(mv_dir, axis=0),
        "mv_tlen": np.concatenate(mv_tlen, axis=0),
        "mv_tplay": np.concatenate(mv_tplay, axis=0),
        "mv_tiles": np.concatenate(mv_tiles, axis=0),
        "mv_tblank": np.concatenate(mv_tblank, axis=0),
        "mv_leave": np.concatenate(mv_leave, axis=0),
        "mv_bingo": np.concatenate(mv_bingo, axis=0),
        "mv_score": np.concatenate(mv_score, axis=0),
        "mv_klv2": np.concatenate(mv_klv2, axis=0),
        "mv_eq": np.concatenate(mv_eq, axis=0),
        "mv_in_hasty": np.concatenate(mv_in_hasty, axis=0),
        "mv_in_q": np.concatenate(mv_in_q, axis=0),
        "mv_q_wp": np.concatenate(mv_q_wp, axis=0),
        "mv_q_sp": np.concatenate(mv_q_sp, axis=0),
        "mv_as_wp": np.concatenate(mv_as_wp, axis=0),
        "mv_as_sp": np.concatenate(mv_as_sp, axis=0),
        "mv_as_dsp": np.concatenate(mv_as_dsp, axis=0),
        "mv_as_opp": np.concatenate(mv_as_opp, axis=0),
    }


def extract_slice_a_pairs(
    data: dict[str, np.ndarray],
    max_score_diff: int = 2,
    max_pairs_per_pos: int = 12,
    seed: int = 424242,
) -> dict[str, np.ndarray]:
    """Slice A (Astra): Surgical matched-move pairs `(i, j)` in the same position playing
    the EXACT same tile multiset (`move_type == 0`, identical `leave_counts` and `tiles_played`),
    within `<= max_score_diff` immediate score, where at least one move is competitive
    (within 5 pts of position's best Hasty static equity or best AS delta-spread).
    Capped at `max_pairs_per_pos` per position so anagram/blank turns cannot dominate.
    """
    pos_idx = data["mv_pos_idx"]
    mtype = data["mv_type"]
    leave = data["mv_leave"]
    score = data["mv_score"].astype(np.int32)
    eq = data["mv_eq"]
    as_dsp = data["mv_as_dsp"]
    as_wp = data["mv_as_wp"]

    rng = np.random.default_rng(seed)
    n_pos = int(data["pos_scalars"].shape[0])
    counts = np.bincount(pos_idx, minlength=n_pos)
    offs = np.zeros((n_pos + 1,), dtype=np.int64)
    np.cumsum(counts, out=offs[1:])

    pair_i: list[int] = []
    pair_j: list[int] = []
    pair_pos: list[int] = []

    for p in range(n_pos):
        lo = int(offs[p])
        hi = int(offs[p + 1])
        if hi - lo < 2:
            continue
        best_eq = float(eq[lo:hi].max())
        best_as = float(as_dsp[lo:hi].max())
        groups: dict[bytes, list[int]] = {}
        for idx in range(lo, hi):
            if int(mtype[idx]) != 0:
                continue
            key = leave[idx].tobytes()
            groups.setdefault(key, []).append(idx)
        pos_pairs: list[tuple[int, int]] = []
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            for a_k in range(len(idxs)):
                i = idxs[a_k]
                ci = (eq[i] >= best_eq - 5.0) or (as_dsp[i] >= best_as - 5.0)
                for b_k in range(a_k + 1, len(idxs)):
                    j = idxs[b_k]
                    if abs(int(score[i]) - int(score[j])) > max_score_diff:
                        continue
                    cj = (eq[j] >= best_eq - 5.0) or (as_dsp[j] >= best_as - 5.0)
                    if not (ci or cj):
                        continue
                    pos_pairs.append((i, j))
        if len(pos_pairs) > max_pairs_per_pos:
            sel = rng.choice(len(pos_pairs), size=max_pairs_per_pos, replace=False)
            pos_pairs = [pos_pairs[int(k)] for k in sel]
        for i, j in pos_pairs:
            pair_i.append(i)
            pair_j.append(j)
            pair_pos.append(p)

    pi = np.asarray(pair_i, dtype=np.int32)
    pj = np.asarray(pair_j, dtype=np.int32)
    pp = np.asarray(pair_pos, dtype=np.int32)
    d_wp = (as_wp[pi] - as_wp[pj]).astype(np.float32) if pi.size else np.empty((0,), dtype=np.float32)
    d_sp = (as_dsp[pi] - as_dsp[pj]).astype(np.float32) if pi.size else np.empty((0,), dtype=np.float32)
    d_sc = (score[pi] - score[pj]).astype(np.int16) if pi.size else np.empty((0,), dtype=np.int16)
    return {
        "pair_i": pi,
        "pair_j": pj,
        "pair_pos": pp,
        "delta_wp": d_wp,
        "delta_sp": d_sp,
        "delta_score": d_sc,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Step-1 dual-lens residual dataset.")
    p.add_argument("--weights-dir", type=Path, default=DEFAULT_WEIGHTS_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    p.add_argument("--train-positions", type=int, default=80_000)
    p.add_argument("--val-positions", type=int, default=20_000)
    p.add_argument("--top-k", type=int, default=24)
    p.add_argument("--min-bag", type=int, default=8)
    p.add_argument("--max-bag", type=int, default=100)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--sample-prob", type=float, default=0.5)
    p.add_argument("--env-batch", type=int, default=128)
    p.add_argument("--as-batch-size", type=int, default=512)
    p.add_argument("--num-threads", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.summary_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    t0 = time.perf_counter()

    with GameContext() as ctx, AfterstatePool(ctx, num_threads=args.num_threads, initial_capacity=8192) as as_pool:
        q_ckpt = args.weights_dir / "zeroberry-q-1.8m.pt"
        as_ckpt = args.weights_dir / "zeroberry-as-7.2m-a.pt"
        print(f"Loading Q ({q_ckpt}) and AS-a ({as_ckpt}) on {device} (compile={args.compile})...", flush=True)
        q_policy = NeuralQPolicy.from_checkpoint(
            q_ckpt,
            ctx=ctx,
            device=device,
            use_bf16=True,
            rank_mode="wp",
            tta_transpose=False,
            compile_model=args.compile,
            seed=20261218,
        )
        _, as_fwd = _load_as_model(as_ckpt, ctx, device, args.compile)
        perm = get_transpose_sq_perm(device)

        summary: dict[str, object] = {
            "config": {
                "train_positions": args.train_positions,
                "val_positions": args.val_positions,
                "top_k": args.top_k,
                "min_bag": args.min_bag,
                "sample_prob": args.sample_prob,
                "seeds": {
                    "train_hasty": 2_500_001,
                    "train_q": 2_500_002,
                    "val_hasty": 2_600_001,
                    "val_q": 2_600_002,
                },
            }
        }

        for split_name, n_pos, sh, sq in [
            ("train", args.train_positions, 2_500_001 + args.seed_offset, 2_500_002 + args.seed_offset),
            ("val", args.val_positions, 2_600_001 + args.seed_offset, 2_600_002 + args.seed_offset),
        ]:
            if n_pos <= 0:
                continue
            print(f"\n=== Collecting {split_name} ({n_pos:,} positions) ===", flush=True)
            data = collect_split(
                split_name=split_name,
                target_positions=n_pos,
                master_seed_hasty=sh,
                master_seed_q=sq,
                ctx=ctx,
                q_policy=q_policy,
                as_fwd=as_fwd,
                as_pool=as_pool,
                perm=perm,
                device=device,
                top_k=args.top_k,
                min_bag=args.min_bag,
                max_bag=args.max_bag,
                sample_prob=args.sample_prob,
                env_batch=args.env_batch,
                as_batch_size=args.as_batch_size,
                num_threads=args.num_threads,
            )
            slice_a = extract_slice_a_pairs(data, max_score_diff=2)

            out_path = args.out_dir / f"{split_name}_dataset.npz"
            np.savez(out_path, **data)
            sa_path = args.out_dir / f"{split_name}_slice_a.npz"
            np.savez(sa_path, **slice_a)

            # Diagnostics
            n_mv = int(data["mv_pos_idx"].shape[0])
            n_sa = int(slice_a["pair_i"].shape[0])
            exact_sc_sa = int(np.sum(slice_a["delta_score"] == 0)) if n_sa else 0
            big_sa = int(np.sum(np.abs(slice_a["delta_sp"]) >= 3.0)) if n_sa else 0
            # Check disagreement rate between HastyBot #1 and AS-a #1
            pos_idx = data["mv_pos_idx"]
            counts = np.bincount(pos_idx, minlength=n_pos)
            offs = np.zeros((n_pos + 1,), dtype=np.int64)
            np.cumsum(counts, out=offs[1:])
            disagree = 0
            as_wp_gain_on_disagree = []
            as_sp_gain_on_disagree = []
            for i in range(n_pos):
                lo, hi = int(offs[i]), int(offs[i + 1])
                h_best = lo + int(np.argmax(data["mv_eq"][lo:hi]))
                a_best = lo + int(np.argmax(data["mv_as_wp"][lo:hi]))
                if h_best != a_best:
                    disagree += 1
                    as_wp_gain_on_disagree.append(float(data["mv_as_wp"][a_best] - data["mv_as_wp"][h_best]))
                    as_sp_gain_on_disagree.append(float(data["mv_as_dsp"][a_best] - data["mv_as_dsp"][h_best]))

            split_info = {
                "positions": n_pos,
                "candidate_moves": n_mv,
                "mean_candidates_per_pos": round(n_mv / max(n_pos, 1), 2),
                "hasty_as_disagree_rate": round(disagree / max(n_pos, 1), 4),
                "mean_as_wp_gain_on_disagree": round(float(np.mean(as_wp_gain_on_disagree)) if as_wp_gain_on_disagree else 0.0, 5),
                "mean_as_sp_gain_on_disagree": round(float(np.mean(as_sp_gain_on_disagree)) if as_sp_gain_on_disagree else 0.0, 3),
                "slice_a_pairs": n_sa,
                "slice_a_exact_same_score": exact_sc_sa,
                "slice_a_big_pref_ge3pts": big_sa,
                "slice_a_std_delta_sp": round(float(np.std(slice_a["delta_sp"])) if n_sa else 0.0, 3),
                "file_mb": round(out_path.stat().st_size / 1e6, 2),
            }
            summary[split_name] = split_info
            print(f"[{split_name}] Summary: {json.dumps(split_info, indent=2)}", flush=True)

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    args.summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone in {summary['elapsed_sec']}s. Wrote summary -> {args.summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
