#!/usr/bin/env python3
"""Zeroberry v1.2 Evaluation on Francis Desjardins & Gilles Blanchette's
Nigel Richards Endgame & 1-in-the-Bag Pre-Endgame Benchmark (elbbarcs.com).

Part 1 — 9 North American `bag == 1` Pre-Endgames (`OTCWL16` ex 1–2, `TWL06` ex 1–7):
  - Strictly zero-leak reconstruction via `zeroberry.gcg_redactor`.
  - Evaluates:
      (a) Full Zeroberry v1.2 (`Belief v2`, `bag1_m=48`, `late_eg_retry=False`),
      (b) Full Zeroberry v1.2 + `late_eg_retry=True` (`Belief v2`, `bag1_m=48`),
      (c) Full Zeroberry v1.2 + `late_eg_retry=True` Uniform (no belief, matching elbbarcs W-L-D),
      (d) Exact NWL23 all-legal brute-force oracle (`2M` movegens, uniform prior).
  - Records Stage-1 `AS` rank of optimal moves (e.g., `10M FLU` on `TWL06_ex1`) and Belief v2 posterior.

Part 2 — North American `RawData.zip` (`OTCWL16`, `OTCWL2.1`, `TWL06`, 135 games):
  - Filters to 100% NWL23-legal transcripts and matches every `bag == 0` endgame turn to `RawData.xlsx`.
  - Evaluates Full Zeroberry v1.2 (`eg_movegen_budget=256k`), Single-Pass `v1.2` (`Q` top-24 -> `AS ens3+TTA`,
    zero search/solver), and All-Legal `AS ens3+TTA` (zero search/solver) against exact NWL23 truth,
    Nigel Richards, Opponents, and Quackle v1.0.4.
  - Mines top standout Nigel games for web-demo curation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import (
    counts_to_rack_str,
    format_gcg_position,
    parse_gcg_position,
    rack_str_to_counts,
    reconstruct_public_state,
    redact_gcg_to_public_payload,
)
from zeroberry.macondo_bridge import csr_move_to_siu
from zeroberry.manifest import load_release_defaults
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import NeuralRackBeliefPolicy
from zeroberry.models.qnet import DEFAULT_TILE_COUNTS
from zeroberry.search import OnlineASSearchPolicy, SearchConfig

_POS_RE = re.compile(r"^(\d+[A-Oa-o]|[A-Oa-o]\d+)$")


def _clean_gcg_lines(gcg_text: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Parse raw `.gcg` into header lines + ordered turn records, folding withdrawn phonies (`--`)
    into North American void-challenge passes (`- +0 prev_cum`) and skipping `(RACK)` / `(time)` lines.
    """
    headers: list[str] = []
    raw_turns: list[dict[str, Any]] = []
    p1_nick: str | None = None
    p2_nick: str | None = None
    p1_full = ""
    p2_full = ""

    for raw in gcg_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            headers.append(s)
            if s.startswith("#player1 "):
                pts = s.split(None, 2)
                p1_nick = pts[1]
                p1_full = pts[2] if len(pts) > 2 else pts[1]
            elif s.startswith("#player2 "):
                pts = s.split(None, 2)
                p2_nick = pts[1]
                p2_full = pts[2] if len(pts) > 2 else pts[1]
            continue
        if not s.startswith(">"):
            continue
        colon = s.find(":")
        if colon < 0:
            continue
        nick = s[1:colon].strip()
        rest = s[colon + 1 :].strip().split()
        if not rest:
            continue
        if rest[0].startswith("("):
            continue  # end-of-game rack adjustment `(IU) +4 412`
        if p1_nick is None:
            p1_nick = nick
            p1_full = nick
        elif p2_nick is None and nick != p1_nick:
            p2_nick = nick
            p2_full = nick
        seat = 0 if nick == p1_nick else 1
        rack = rest[0]
        if len(rest) < 2:
            continue
        t1 = rest[1]
        if t1.startswith("("):
            # e.g. `(time) -20 393`
            continue
        if t1 == "--":
            # Withdrawn phony: replace immediately preceding move by same seat with a PASS!
            if raw_turns and raw_turns[-1]["seat"] == seat:
                prev_cum = int(rest[-1])
                raw_turns[-1] = {
                    "seat": seat,
                    "nick": nick,
                    "player_full": p1_full if seat == 0 else p2_full,
                    "rack": rack,
                    "action": "pass",
                    "score": 0,
                    "cum_score": prev_cum,
                    "raw_line": f">{nick}: {rack} - +0 {prev_cum}",
                    "was_phony_withdrawn": True,
                }
            continue
        if t1 == "-":
            sc = int(rest[2])
            cum = int(rest[3])
            raw_turns.append({
                "seat": seat, "nick": nick, "player_full": p1_full if seat == 0 else p2_full,
                "rack": rack, "action": "pass", "score": sc, "cum_score": cum, "raw_line": s,
            })
        elif t1.startswith("-"):
            sc = int(rest[2])
            cum = int(rest[3])
            raw_turns.append({
                "seat": seat, "nick": nick, "player_full": p1_full if seat == 0 else p2_full,
                "rack": rack, "action": "exchange", "exch": t1[1:], "score": sc, "cum_score": cum, "raw_line": s,
            })
        elif len(rest) >= 5 and _POS_RE.match(t1):
            word = rest[2]
            sc = int(rest[3])
            cum = int(rest[4])
            raw_turns.append({
                "seat": seat, "nick": nick, "player_full": p1_full if seat == 0 else p2_full,
                "rack": rack, "action": "place", "pos": t1, "word": word, "score": sc, "cum_score": cum, "raw_line": s,
            })
    return headers, raw_turns


def _match_turn_to_csr(
    turn: dict[str, Any], board_before: np.ndarray, csr
) -> int | None:
    """Match a parsed `.gcg` turn to its local CSR move index in `csr` (env 0), or None if illegal in NWL23."""
    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
    act = turn["action"]
    if act == "pass":
        idx = np.flatnonzero(csr.move_type[lo:hi] == 2)
        return int(idx[0]) if idx.size > 0 else None
    if act == "exchange":
        ex_cnt = rack_str_to_counts(turn["exch"])
        for ml in range(hi - lo):
            mi = lo + ml
            if int(csr.move_type[mi]) != 1:
                continue
            tl = int(csr.tiles_length[mi])
            if tl != int(ex_cnt.sum()):
                continue
            c = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
            for k in range(tl):
                c[int(csr.tiles[mi, k])] += 1
            if np.array_equal(c, ex_cnt):
                return ml
        return None
    # Placement (if empty board & vertical opening, check transposed horizontal move since MAGPIE
    # breaks empty-board symmetry by generating horizontal openings only!)
    r0, c0, d = parse_gcg_position(turn["pos"])
    if int(board_before.sum()) == 0 and d == 1:
        r0, c0, d = c0, r0, 0
    word = str(turn["word"])
    tlen = len(word)
    exp_tiles = np.zeros((tlen,), dtype=np.uint8)
    exp_blanks = np.zeros((tlen,), dtype=np.uint8)
    for k, ch in enumerate(word):
        rr = r0 + (k if d == 1 else 0)
        cc = c0 + (k if d == 0 else 0)
        if ch == ".":
            exp_tiles[k] = 0
        else:
            tid = ord(ch.upper()) - ord("A") + 1
            if int(board_before[rr, cc]) != 0:
                exp_tiles[k] = 0  # through-tile written explicitly in GCG!
            else:
                exp_tiles[k] = tid
                exp_blanks[k] = 1 if ch.islower() else 0

    for ml in range(hi - lo):
        mi = lo + ml
        if int(csr.move_type[mi]) != 0:
            continue
        if int(csr.row[mi]) != r0 or int(csr.col[mi]) != c0 or int(csr.tiles_length[mi]) != tlen:
            continue
        # 1-tile plays may have either orientation in CSR
        if tlen > 1 and int(csr.dir[mi]) != d:
            continue
        ok = True
        for k in range(tlen):
            t_c = int(csr.tiles[mi, k])
            b_c = int(csr.tile_is_blank[mi, k])
            if int(exp_tiles[k]) == 0:
                if t_c != 0:
                    ok = False
                    break
            else:
                if t_c != int(exp_tiles[k]) or b_c != int(exp_blanks[k]):
                    ok = False
                    break
        if ok:
            return ml
    return None


def _cgp_from_board_racks(
    bt: np.ndarray, bb: np.ndarray, my_rack: str, opp_rack: str, my_sc: int, opp_sc: int, consec: int
) -> str:
    rows = []
    for r in range(BOARD_DIM):
        parts = []
        emp = 0
        for c in range(BOARD_DIM):
            t = int(bt[r, c])
            if t == 0:
                emp += 1
            else:
                if emp > 0:
                    parts.append(str(emp))
                    emp = 0
                ch = chr(ord("A") + t - 1)
                if int(bb[r, c]) != 0:
                    ch = ch.lower()
                parts.append(ch)
        if emp > 0:
            parts.append(str(emp))
        rows.append("".join(parts))
    return f"{'/'.join(rows)} {my_rack}/{opp_rack} {my_sc}/{opp_sc} {consec} lex NWL23;"


def _replay_game_states(
    headers: list[str], turns: list[dict[str, Any]], ctx: GameContext
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Replay a GCG game verifying 100% NWL23 legality and computing exact board/bag/racks before each ply."""
    bt = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    bb = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    scores = [0, 0]
    bag = int(DEFAULT_TILE_COUNTS.sum()) - 14  # 86
    rack_sz = [7, 7]
    consec = 0
    states: list[dict[str, Any]] = []

    with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
        for ply, tr in enumerate(turns):
            seat = int(tr["seat"])
            my_rack_str = str(tr["rack"])
            my_rc = rack_str_to_counts(my_rack_str)
            board_used = np.zeros((ALPHABET_SIZE,), dtype=np.int32)
            for r in range(BOARD_DIM):
                for c in range(BOARD_DIM):
                    t = int(bt[r, c])
                    if t > 0:
                        board_used[0 if int(bb[r, c]) != 0 else t] += 1
            unseen = DEFAULT_TILE_COUNTS.astype(np.int32) - board_used - my_rc.astype(np.int32)
            if np.any(unseen < 0):
                return False, f"negative unseen at ply {ply}", []

            # Exact opp_rack when bag==0 (100% public!), else deterministic dummy rack for legality check
            if bag == 0:
                opp_rack_str = counts_to_rack_str(unseen.astype(np.uint8))
            else:
                # Try next opponent turn's rack ONLY if bag==0, otherwise dummy unseen subset for move-gen legality
                rem = int(rack_sz[1 - seat])
                dum = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                for tid in range(ALPHABET_SIZE):
                    tk = min(rem, int(unseen[tid]))
                    dum[tid] = tk
                    rem -= tk
                    if rem == 0:
                        break
                if rem != 0:
                    return False, f"unseen sum mismatch at ply {ply}", []
                opp_rack_str = counts_to_rack_str(dum)

            cgp = _cgp_from_board_racks(bt, bb, my_rack_str, opp_rack_str, scores[seat], scores[1 - seat], consec)
            vec.load_cgp(cgp, slot=0, turn_number=ply)
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            ml = _match_turn_to_csr(tr, bt, csr)
            if ml is None:
                return False, f"illegal NWL23 move at ply {ply}: {tr.get('pos','')} {tr.get('word', tr['action'])}", []

            prefix_gcg = "\n".join(headers + [t["raw_line"] for t in turns[:ply]])
            states.append({
                "ply": ply,
                "seat": seat,
                "player_full": tr["player_full"],
                "nick": tr["nick"],
                "bag": int(bag),
                "my_rack": my_rack_str,
                "opp_rack_exact": opp_rack_str if bag == 0 else None,
                "my_score": int(scores[seat]),
                "opp_score": int(scores[1 - seat]),
                "consec": int(consec),
                "cgp_exact_if_bag0": cgp if bag == 0 else None,
                "prefix_gcg": prefix_gcg,
                "played_ml": int(ml),
                "played_siu": csr_move_to_siu(bt, bb, csr, int(csr.move_offsets[0]) + int(ml)),
                "played_score": int(tr["score"]),
                "n_legal": int(csr.num_moves[0]),
            })

            # Apply move to board/bag/scores
            act = tr["action"]
            if act == "place":
                r0, c0, d = parse_gcg_position(tr["pos"])
                word = str(tr["word"])
                tp = 0
                for k, ch in enumerate(word):
                    rr = r0 + (k if d == 1 else 0)
                    cc = c0 + (k if d == 0 else 0)
                    if ch != "." and int(bt[rr, cc]) == 0:
                        bt[rr, cc] = ord(ch.upper()) - ord("A") + 1
                        bb[rr, cc] = 1 if ch.islower() else 0
                        tp += 1
                dr = min(bag, tp)
                bag -= dr
                rack_sz[seat] = rack_sz[seat] - tp + dr
                scores[seat] = int(tr["cum_score"])
                consec = 0 if int(tr["score"]) > 0 else (consec + 1)
            else:
                scores[seat] = int(tr["cum_score"])
                consec += 1

    return True, "ok", states


def _make_cfg(rel: dict[str, Any], num_threads: int = 4, ov: dict[str, Any] | None = None) -> SearchConfig:
    spec = dict(rel)
    if ov:
        spec.update(ov)
    return SearchConfig(
        prop_k=int(spec.get("as_top_k", 24)),
        search_m=int(spec.get("search_m", 18)),
        worlds_r1=int(spec.get("search_r1", 256)),
        halve_m2=int(spec.get("search_halve_m2", 6)),
        worlds_r2=int(spec.get("search_r2", 384)),
        halve_m3=int(spec.get("search_halve_m3", 3)),
        worlds_r3=int(spec.get("search_r3", 384)),
        leaf_mode=str(spec.get("search_leaf_mode", "as_ply2_k1")),
        stage1_leaf_mode="",
        stage3_leaf_mode=str(spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
        leaf_fast_single=True,
        rollout_as_min_bag=3,
        opp_as_k=2,
        late_bag_thresh=14,
        late_max_plies=int(spec.get("search_late_max_plies", 20)),
        hybrid_bag_thresh=0,
        late_worlds_cap=160,
        late_search_m=18,
        late_halve_m2=6,
        late_worlds_r2=256,
        late_stage1_tau_wp=0.08,
        late_prior_tau_wp=-1.0,
        late_rollout_as_k=4,
        late_peg_v2=True,
        late_peg_all_legal=True,
        late_peg_prop_k=0,
        calibrated_tau=tuple(spec["search_calibrated_tau"]),
        prior_tau_wp=0.045,
        early_exit_wp_gap=0.08,
        prune_wp_gap=0.07,
        adaptive_halve_z=2.0,
        eoc_stop_eps=0.0002,
        eoc_chunk_worlds=96,
        use_endgame_solver=True,
        eg_plies=15,
        eg_movegen_budget=int(spec.get("eg_movegen_budget", 256000)),
        eg_close_fw_margin=20,
        eg_margin=0,
        late_eg_solve=True,
        late_eg_max_bag=14,
        late_eg_movegen_budget=8000,
        late_eg_retry=bool(spec.get("late_eg_retry", False)),
        use_exact_bag1=True,
        bag1_m=int(spec.get("search_bag1_m", 48)),
        bag1_eg_movegen_budget=int(spec.get("search_bag1_eg_movegen_budget", 32000)),
        use_exact_bag2=True,
        bag2_m=28,
        bag2_eg_movegen_budget=32000,
        bag12_branch_and_bound=bool(spec.get("search_bag12_bnb", True)),
        num_threads=num_threads,
    )


def _eval_peg1_all(weights_dir: str, peg_dir: Path, gpu_id: int = 0) -> list[dict[str, Any]]:
    """Part 1: Evaluate all 9 North American `bag == 1` pre-endgames (strictly zero-leak!)."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)
    rel = load_release_defaults(weights_dir, preset="search")
    ctx = GameContext()
    as_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
        extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=4,
        coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
    )
    ro_pol = AfterStateRerankerPolicy.from_checkpoints(
        ctx=ctx, proposal_ckpt=rel["agent"], proposal_policy=as_pol.proposal_policy,
        as_ckpt=rel["rollout_as_checkpoint"], top_k=24, device=device, use_bf16=True,
        rank_mode="wp", tta_transpose=False, compile_models=False, num_threads=4,
    )
    belief_pol = NeuralRackBeliefPolicy.from_checkpoint(
        rel["belief_checkpoint"], ctx=ctx, device=device, observer_q_ckpt=rel["belief_observer_q"],
        use_bf16=True, num_samples=1024, defensive_eps=0.15, logit_scale=1.0,
        max_bag=86, min_bag=1, num_threads=4, q_policy=as_pol.proposal_policy,
    )
    sr_v12 = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 8, {"late_eg_retry": False}), rollout_as_policy=ro_pol)
    sr_ret = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 8, {"late_eg_retry": True}), rollout_as_policy=ro_pol)
    sr_oracle = OnlineASSearchPolicy(
        ctx, as_pol,
        _make_cfg(rel, 16, {
            "late_eg_retry": True, "search_bag12_bnb": False,
            "search_bag1_eg_movegen_budget": 256_000, "search_bag1_m": 2000,
        }),
        rollout_as_policy=ro_pol,
    )

    results = []
    live1 = np.array([True], dtype=np.bool_)
    try:
        with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1) as pv0:
            for gcg_p in sorted(peg_dir.glob("*.gcg")):
                headers, turns = _clean_gcg_lines(gcg_p.read_text(encoding="utf-8", errors="replace"))
                ok, msg, states = _replay_game_states(headers, turns, ctx)
                if not ok:
                    results.append({"file": gcg_p.name, "error": msg})
                    continue
                b1_states = [s for s in states if s["bag"] == 1]
                if not b1_states:
                    results.append({"file": gcg_p.name, "error": "no bag==1 turn found"})
                    continue
                # Take the first bag==1 turn (where the 1-in-the-bag puzzle occurs)
                st_rec = b1_states[0]
                payload = redact_gcg_to_public_payload(st_rec["prefix_gcg"], st_rec["my_rack"])
                pub = reconstruct_public_state(payload, hist_len=int(belief_pol.model.config.hist_len))
                assert pub.bag_size == 1, f"expected bag==1, got {pub.bag_size}"

                vec.load_cgp(pub.current_cgp, slot=0, turn_number=pub.turn_number)
                obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                n_moves = hi - lo

                opp_post = None
                bel_probs: dict[str, float] = {}
                if pub.has_prev_opp and pub.prev_opp_cgp is not None and pub.last_public_opp_move is not None:
                    pv0.load_cgp(pub.prev_opp_cgp, slot=0, turn_number=pub.prev_opp_turn_number)
                    h_b = hashlib.blake2b(f"elb:{gcg_p.name}:{pub.turn_number}".encode(), digest_size=8).digest()
                    inf_s = max(1, int.from_bytes(h_b[:4], "little") & 0x7FFFFFFF)
                    opp_post = belief_pol.infer(
                        obs, pv0, pub.prev_opp_board_tiles, pub.last_public_opp_move,
                        pub.last_opp_score, pub.opp_hist_array, np.random.default_rng(inf_s),
                    )
                    # Posterior probability over which single tile is in the bag!
                    unseen = obs.unseen_counts[0].astype(np.int32)
                    # opp_leaves holds the 7 opp rack tiles; bag tile = unseen - opp_rack!
                    if opp_post is not None and opp_post.opp_leaves.shape[0] > 0:
                        rem_bag = unseen[None, :] - opp_post.opp_leaves.astype(np.int32)
                        bag_t = np.argmax(rem_bag, axis=1)
                        w_p = opp_post.weights
                        for tid in np.flatnonzero(unseen > 0):
                            ch = "?" if tid == 0 else chr(ord("A") + int(tid) - 1)
                            bel_probs[ch] = round(float(w_p[bag_t == tid].sum()), 4)

                # Stage-1 all-legal AS ranking
                pass_i = np.flatnonzero(csr.move_type[lo:hi] == 2)
                f_inc = np.array([int(pass_i[0])], dtype=np.int32) if pass_i.size > 0 else None
                _, cl2, cw2, cs2, nc2 = as_pol.score_top_k(obs, csr, live1, top_k=n_moves, force_include_local=f_inc)
                nc = int(nc2[0])
                c_loc = cl2[0, :nc]; c_wp = cw2[0, :nc]; c_sp = cs2[0, :nc]
                as_rank_by_loc = {int(c_loc[i]): i for i in range(nc)}

                # Exact NWL23 brute-force oracle over ALL legal moves (uniform prior, 256k+retry = fast & exact!)
                o_all: dict[str, Any] = {}
                sr_oracle.bag1_fallback_worlds = 0
                sr_oracle._solve_bag1_exact(vec, obs, int(obs.player_on_turn[0]), c_loc, c_wp, c_sp, opp_posterior=None, out_exact_wp=o_all)
                ex_wp_all = o_all["exact_wp"]
                max_wp = float(np.max(ex_wp_all))
                opt_indices = [i for i in range(nc) if float(ex_wp_all[i]) >= max_wp - 1e-9]
                opt_locs = [int(c_loc[i]) for i in opt_indices]
                opt_sius = [csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + int(c_loc[i])) for i in opt_indices]
                opt_as_ranks = [as_rank_by_loc[int(c_loc[i])] for i in opt_indices]
                wp_by_loc = {int(c_loc[i]): float(ex_wp_all[i]) for i in range(nc)}

                # Belief-weighted exact WP on top-64 AS + human + opt moves (fast!)
                o_bel: dict[str, Any] = {}
                if opp_post is not None:
                    bel_idx_set = sorted(set(list(range(min(64, nc))) + opt_indices + ([as_rank_by_loc[st_rec["played_ml"]]] if st_rec["played_ml"] in as_rank_by_loc else [])))
                    bi_arr = np.asarray(bel_idx_set, dtype=np.int64)
                    sr_oracle._solve_bag1_exact(vec, obs, int(obs.player_on_turn[0]), c_loc[bi_arr], c_wp[bi_arr], c_sp[bi_arr], opp_posterior=opp_post, out_exact_wp=o_bel)
                    bwp_by_loc = {int(c_loc[bi_arr[i]]): float(o_bel["exact_wp"][i]) for i in range(bi_arr.size)}
                else:
                    bwp_by_loc = wp_by_loc

                # Run 3 Zeroberry configs!
                d_v12, d_ret, d_unif = {}, {}, {}
                pk_v12 = sr_v12.choose_move(vec, obs, csr, det_seed=1301, opp_posterior=opp_post, out_details=d_v12)
                pk_ret = sr_ret.choose_move(vec, obs, csr, det_seed=1301, opp_posterior=opp_post, out_details=d_ret)
                pk_unif = sr_ret.choose_move(vec, obs, csr, det_seed=1301, opp_posterior=None, out_details=d_unif)

                def _fmt(loc: int) -> dict[str, Any]:
                    siu = csr_move_to_siu(obs.board_tiles[0], obs.board_is_blank[0], csr, lo + int(loc))
                    uwp = wp_by_loc.get(int(loc), float("nan"))
                    bwp = bwp_by_loc.get(int(loc), float("nan"))
                    return {
                        "siu": siu,
                        "score": int(csr.score[lo + int(loc)]),
                        "as_rank": as_rank_by_loc.get(int(loc), -1),
                        "as_wp": round(float(c_wp[as_rank_by_loc[int(loc)]]), 4) if int(loc) in as_rank_by_loc else None,
                        "exact_unif_wp": round(uwp, 4),
                        "exact_unif_wld_of_8": round(uwp * 8.0, 2),
                        "exact_bel_wp": round(bwp, 4),
                        "is_unif_optimal": bool(uwp >= max_wp - 1e-9),
                        "is_bel_optimal": bool(bwp >= max(bwp_by_loc.values()) - 1e-9),
                    }

                results.append({
                    "file": gcg_p.name,
                    "player": st_rec["player_full"],
                    "rack": st_rec["my_rack"],
                    "score_diff": st_rec["my_score"] - st_rec["opp_score"],
                    "n_legal": n_moves,
                    "oracle_fallback_worlds": int(sr_oracle.bag1_fallback_worlds),
                    "oracle_max_unif_wp": round(max_wp, 4),
                    "oracle_max_unif_wld_of_8": round(max_wp * 8.0, 2),
                    "oracle_n_opt_moves": len(opt_locs),
                    "oracle_best_as_rank": int(min(opt_as_ranks)),
                    "oracle_opt_in_top48": bool(min(opt_as_ranks) < 48),
                    "oracle_top_moves": [{"siu": opt_sius[k], "as_rank": opt_as_ranks[k], "score": int(csr.score[lo + opt_locs[k]])} for k in range(min(5, len(opt_locs)))],
                    "belief_bag_probs": bel_probs,
                    "human_played": _fmt(st_rec["played_ml"]),
                    "zb_v12": {**_fmt(pk_v12), "mode": d_v12.get("mode"), "as_top1_wp": round(float(c_wp[0]), 4)},
                    "zb_v12_retry": {**_fmt(pk_ret), "mode": d_ret.get("mode")},
                    "zb_v12_retry_unif": {**_fmt(pk_unif), "mode": d_unif.get("mode")},
                })
                print(
                    f"[PEG1] {gcg_p.name:28s} | opt={max_wp*8:.1f}/8 (best_AS_rank={min(opt_as_ranks):3d}) | "
                    f"human={results[-1]['human_played']['siu']} ({results[-1]['human_played']['exact_unif_wld_of_8']}/8) | "
                    f"v1.2={results[-1]['zb_v12']['siu']} ({results[-1]['zb_v12']['exact_unif_wld_of_8']}/8) | "
                    f"v1.2+retry={results[-1]['zb_v12_retry']['siu']} ({results[-1]['zb_v12_retry']['exact_unif_wld_of_8']}/8) | "
                    f"unif={results[-1]['zb_v12_retry_unif']['siu']} ({results[-1]['zb_v12_retry_unif']['exact_unif_wld_of_8']}/8)",
                    flush=True,
                )
    finally:
        sr_oracle.close(); sr_ret.close(); sr_v12.close()
        belief_pol.close(); ro_pol.close(); as_pol.close(); ctx.close()
    return results


def _parse_rawdata_xlsx(xlsx_path: Path) -> list[dict[str, Any]]:
    NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        ss = []
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in root.findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        sroot = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        raw_rows = []
        for row in sroot.findall(".//m:sheetData/m:row", NS):
            vals = {}
            for c in row.findall("m:c", NS):
                col_str = re.match(r"[A-Z]+", c.attrib["r"]).group(0)
                col_i = 0
                for ch in col_str:
                    col_i = col_i * 26 + (ord(ch) - ord("A") + 1)
                t = c.attrib.get("t")
                v_el = c.find("m:v", NS)
                if v_el is None:
                    val = None
                elif t == "s":
                    val = ss[int(v_el.text)]
                else:
                    val = v_el.text
                vals[col_i - 1] = val
            if vals:
                mx = max(vals) + 1
                raw_rows.append([vals.get(k) for k in range(mx)])
    hdr = raw_rows[0]
    out = []
    for r in raw_rows[1:]:
        d = {hdr[i]: (r[i] if i < len(r) else None) for i in range(len(hdr))}
        out.append(d)
    return out


def _worker_eg(wid: int, gpu_id: int, weights_dir: str, task_q: mp.Queue, res_q: mp.Queue) -> None:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    try:
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
        rel = load_release_defaults(weights_dir, preset="search")
        ctx = GameContext()
        as_pol = AfterStateRerankerPolicy.from_checkpoints(
            ctx=ctx, proposal_ckpt=rel["agent"], as_ckpt=rel["as_checkpoint"],
            extra_as_ckpts=rel["as_extra_checkpoints"], top_k=24, device=device, use_bf16=True,
            rank_mode="wp", tta_transpose=True, compile_models=False, num_threads=2,
            coarse_head_ckpt=rel.get("coarse_q_checkpoint"), coarse_filter_k=64,
        )
        sr_v12 = OnlineASSearchPolicy(ctx, as_pol, _make_cfg(rel, 2, {"late_eg_retry": False}))
        live1 = np.array([True], dtype=np.bool_)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=2) as vec:
                while True:
                    item = task_q.get()
                    if item is None:
                        break
                    cgp = item["cgp"]
                    ply = int(item["ply"])
                    played_ml = int(item["played_ml"])
                    vec.load_cgp(cgp, slot=0, turn_number=ply)
                    obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    n_moves = hi - lo
                    lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])

                    # 1. Exact NWL23 truth (2M movegens, exact spread first_win=False)
                    o_idx, o_sp, o_dep, o_st = vec.solve_endgame(
                        plies=15, movegen_budget=2_000_000, first_win=False, return_stats=True
                    )
                    oracle_exact = bool(o_st["is_exact"][0])
                    oracle_opt_final_sp = lead_now + int(o_sp[0]) if int(o_idx[0]) >= 0 else None
                    # If not exact on spread, also check exact WDL via first_win=True
                    oracle_fw_win = None
                    if not oracle_exact:
                        fi, fsp, _, fst = vec.solve_endgame(
                            plies=15, movegen_budget=2_000_000, first_win=True, return_stats=True
                        )
                        if bool(fst["is_exact"][0]) and int(fi[0]) >= 0:
                            oracle_fw_win = (lead_now + int(fsp[0])) > 0

                    # 2. Full Zeroberry v1.2 (eg_movegen_budget=256k, eg_close_fw_margin=20)
                    d_v12: dict[str, Any] = {}
                    pk_v12 = int(sr_v12.choose_move(vec, obs, csr, det_seed=1302, out_details=d_v12))

                    # 3. Pure Single-Pass v1.2 (Q top-24 -> AS ens3+TTA, zero search / zero solver!)
                    pk_sp24 = int(as_pol(obs, csr, live1)[0])

                    # 4. All-Legal AS ens3+TTA (zero search / zero solver!)
                    _, cl_al, cw_al, cs_al, nc_al = as_pol.score_top_k(obs, csr, live1, top_k=n_moves)
                    pk_asal = int(cl_al[0, 0])

                    # Evaluate exact final spread of each distinct chosen move (played, v12, sp24, asal)
                    # by stepping 1 ply and solving opponent's exact bag==0 reply!
                    uniq = sorted({played_ml, pk_v12, pk_sp24, pk_asal})
                    final_sp_map: dict[int, tuple[int | None, bool]] = {}
                    for ml in uniq:
                        vec.load_cgp(cgp, slot=0, turn_number=ply)
                        _, _ = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        o2, _ = vec.step_obs_gen_csr(np.array([ml], dtype=np.int32), Policy.NONE, sort_moves=False, sort_by_equity=False)
                        if bool(o2.game_over[0]):
                            # After stepping 1 ply with Policy.NONE, MAGPIE has advanced the turn so
                            # o2.opp_score is always the mover's final score and o2.my_score is opponent's!
                            sp_end = int(o2.opp_score[0]) - int(o2.my_score[0])
                            final_sp_map[ml] = (sp_end, True)
                        else:
                            ri, rsp, _, rst = vec.solve_endgame(
                                plies=15, movegen_budget=2_000_000, first_win=False, return_stats=True
                            )
                            opp_lead = int(o2.my_score[0]) - int(o2.opp_score[0])
                            if int(ri[0]) >= 0:
                                final_sp_map[ml] = (-(opp_lead + int(rsp[0])), bool(rst["is_exact"][0]))
                            else:
                                final_sp_map[ml] = (None, False)

                    # Recompute true max final spread across oracle & tested moves (in case oracle capped slightly)
                    cand_sps = [v[0] for v in final_sp_map.values() if v[0] is not None]
                    if oracle_opt_final_sp is not None:
                        cand_sps.append(oracle_opt_final_sp)
                    best_sp = max(cand_sps) if cand_sps else None
                    has_win = (best_sp > 0) if best_sp is not None else bool(oracle_fw_win)

                    def _grade(ml: int) -> dict[str, Any]:
                        sp, ex = final_sp_map[ml]
                        pts_lost = max(0, best_sp - sp) if (best_sp is not None and sp is not None) else None
                        win_blunder = bool(has_win and sp is not None and sp <= 0)
                        return {"pts_lost": pts_lost, "final_sp": sp, "exact": ex, "win_blunder": win_blunder}

                    res_q.put({
                        "kind": "row",
                        "game_key": item["game_key"],
                        "move_num": int(item["move_num"]),
                        "player_name": item["player_name"],
                        "is_nigel": bool(item["is_nigel"]),
                        "is_top10": bool(item["is_top10"]),
                        "excel_player_pts_lost": item["excel_player_pts_lost"],
                        "excel_quackle_pts_lost": item["excel_quackle_pts_lost"],
                        "excel_player_win_blunder": item["excel_player_win_blunder"],
                        "excel_quackle_win_blunder": item["excel_quackle_win_blunder"],
                        "excel_has_win": item["excel_has_win"],
                        "n_legal": n_moves,
                        "oracle_exact": oracle_exact,
                        "oracle_best_sp": best_sp,
                        "has_win_nwl23": has_win,
                        "v12_is_exact": bool((d_v12.get("exact_solve") or {}).get("is_exact", False)),
                        "v12_mode": d_v12.get("mode"),
                        "human_nwl23": _grade(played_ml),
                        "zb_v12": _grade(pk_v12),
                        "zb_singlepass_q24": _grade(pk_sp24),
                        "zb_singlepass_all": _grade(pk_asal),
                    })
        finally:
            sr_v12.close(); as_pol.close(); ctx.close()
        res_q.put({"kind": "done", "wid": wid})
    except BaseException:
        import traceback
        res_q.put({"kind": "error", "wid": wid, "error": traceback.format_exc()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="artifacts/weights/v1.2/nwl23")
    ap.add_argument("--elbbarcs-dir", default="artifacts/tmp/elbbarcs")
    ap.add_argument("--out", default="runs/r13-nigel-elbbarcs/report.json")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--reuse-part1", default=None, help="Reuse part1_peg1_9_puzzles from an existing report JSON.")
    args = ap.parse_args()
    t0 = time.perf_counter()
    base = Path(args.elbbarcs_dir)

    # Part 1: 9 bag==1 pre-endgames
    if args.reuse_part1 and Path(args.reuse_part1).is_file():
        peg1_results = json.loads(Path(args.reuse_part1).read_text())["part1_peg1_9_puzzles"]
        print(f"=== PART 1: Reused {len(peg1_results)} bag==1 results from {args.reuse_part1} ===", flush=True)
    else:
        print("=== PART 1: 9 North American bag==1 Pre-Endgames ===", flush=True)
        peg1_results = _eval_peg1_all(args.weights_dir, base / "peg1", gpu_id=0)

    # Part 2: 135 North American RawData.zip games (OTCWL16 + OTCWL2.1 + TWL06)
    print("\n=== PART 2: North American RawData.zip Endgames (OTCWL16/OTCWL2.1/TWL06) ===", flush=True)
    xl_rows = _parse_rawdata_xlsx(base / "rawdata/RawData.xlsx")
    na_dicts = {"OTCWL16", "OTCWL2.1", "TWL06"}
    by_game: dict[str, list[dict[str, Any]]] = {}
    for r in xl_rows:
        if r.get("Dictionary") in na_dicts:
            gk = f"{r['Dictionary']}_{r['Game code']}"
            by_game.setdefault(gk, []).append(r)
    for gk in by_game:
        by_game[gk].sort(key=lambda r: int(r["Move"]))

    ctx = GameContext()
    eg_tasks = []
    legal_games = []
    skipped_games = []
    try:
        for gk, rows in sorted(by_game.items()):
            gcg_p = base / "rawdata/gcg" / f"{gk}.gcg"
            if not gcg_p.is_file():
                skipped_games.append((gk, "missing gcg"))
                continue
            headers, turns = _clean_gcg_lines(gcg_p.read_text(encoding="utf-8", errors="replace"))
            ok, msg, states = _replay_game_states(headers, turns, ctx)
            if not ok:
                skipped_games.append((gk, msg))
                continue
            b0_states = [s for s in states if s["bag"] == 0]
            if len(b0_states) < len(rows):
                skipped_games.append((gk, f"bag0 count {len(b0_states)} < excel rows {len(rows)}"))
                continue
            # Match each excel move (1-indexed within bag==0) to b0_states[m-1] verifying score diff!
            matched_rows = 0
            q_pts_tot = 0.0; n_pts_tot = 0.0; q_wb = 0; n_wb = 0
            for r in rows:
                m_i = int(r["Move"]) - 1
                if m_i < 0 or m_i >= len(b0_states):
                    continue
                st = b0_states[m_i]
                xl_sd = int(float(r["Score difference (player's POV)"]))
                if (st["my_score"] - st["opp_score"]) != xl_sd:
                    continue
                matched_rows += 1
                p_name = str(r["Player name"])
                is_nigel = "nigel" in p_name.lower()
                is_t10 = int(float(r.get("Player has been TOP 10 (excluding Nigel)?") or 0)) == 1
                p_loss = float(r["Player points lost"])
                q_loss = float(r["Quackle points lost"])
                p_wb = int(float(r.get("Player plays a non-winning move but there is a winning move?") or 0)) == 1
                q_wb_i = int(float(r.get("Quackle plays a non-winning move but there is a winning move?") or 0)) == 1
                has_w = int(float(r.get("# winning moves") or 0)) > 0
                if is_nigel:
                    n_pts_tot += p_loss; q_pts_tot += q_loss
                    if p_wb: n_wb += 1
                    if q_wb_i: q_wb += 1
                eg_tasks.append({
                    "game_key": gk,
                    "move_num": int(r["Move"]),
                    "ply": int(st["ply"]),
                    "cgp": st["cgp_exact_if_bag0"],
                    "played_ml": int(st["played_ml"]),
                    "player_name": p_name,
                    "is_nigel": is_nigel,
                    "is_top10": is_t10,
                    "excel_player_pts_lost": p_loss,
                    "excel_quackle_pts_lost": q_loss,
                    "excel_player_win_blunder": p_wb,
                    "excel_quackle_win_blunder": q_wb_i,
                    "excel_has_win": has_w,
                })
            # Check bag 1..7 closeness for standout mining
            b17 = [s for s in states if 1 <= s["bag"] <= 7]
            min_abs_lead_17 = min((abs(s["my_score"] - s["opp_score"]) for s in b17), default=999)
            r0 = rows[0]
            legal_games.append({
                "game_key": gk,
                "dict": r0["Dictionary"],
                "tournament": r0.get("Tournament"),
                "round": r0.get("Round"),
                "opponent": r0.get("Opponent name") if "nigel" in str(r0.get("Player name")).lower() else r0.get("Player name"),
                "winner": r0.get("Winner ('-' if draw)"),
                "comment": r0.get("Endgame comment") or "",
                "matched_eg_moves": matched_rows,
                "nigel_pts_lost": n_pts_tot,
                "quackle_pts_lost_on_nigel_turns": q_pts_tot,
                "nigel_outperforms_quackle_pts": round(q_pts_tot - n_pts_tot, 1),
                "quackle_win_blunders_on_nigel_turns": q_wb,
                "nigel_win_blunders": n_wb,
                "min_abs_lead_bag1_7": int(min_abs_lead_17),
                "n_eg_moves_total": len(rows),
            })
    finally:
        ctx.close()

    print(f"NWL23-legal NA games: {len(legal_games)}/{len(by_game)} ({len(skipped_games)} skipped), matched bag==0 moves: {len(eg_tasks)}", flush=True)
    if skipped_games:
        print("  Skipped sample:", skipped_games[:8], flush=True)

    gpu_ids = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    nw = min(int(args.workers), max(1, len(eg_tasks)))
    ctx_mp = mp.get_context("spawn")
    tq: mp.Queue = ctx_mp.Queue(); rq: mp.Queue = ctx_mp.Queue()
    for it in eg_tasks:
        tq.put(it)
    for _ in range(nw):
        tq.put(None)
    procs = [ctx_mp.Process(target=_worker_eg, args=(w, gpu_ids[w % len(gpu_ids)], args.weights_dir, tq, rq)) for w in range(nw)]
    for pr in procs: pr.start()
    eg_rows = []; dw = 0
    while dw < nw:
        m = rq.get()
        if m["kind"] == "error":
            tq.cancel_join_thread(); rq.cancel_join_thread()
            for pr in procs:
                if pr.is_alive(): pr.kill()
            print(f"FATAL EG worker {m['wid']}:\n{m['error']}", flush=True); os._exit(1)
        if m["kind"] == "done": dw += 1
        else: eg_rows.append(m)
    for pr in procs: pr.join()

    # Aggregate Part 2 results (ALL moves, Nigel-only turns, Top-10 Opponent turns)
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if n == 0: return {"n": 0}
        # Restrict NWL23 grading to moves where oracle finished exact (so spread loss is exact!)
        ex_sub = [x for x in sub if x["oracle_exact"] and x["zb_v12"]["pts_lost"] is not None]
        n_ex = len(ex_sub)
        def _stat(key: str) -> dict[str, Any]:
            pl = [float(x[key]["pts_lost"]) for x in ex_sub if x[key]["pts_lost"] is not None]
            wb = sum(1 for x in ex_sub if x[key]["win_blunder"])
            hw = sum(1 for x in ex_sub if x["has_win_nwl23"])
            return {
                "n_exact_eval": len(pl),
                "optimal_0pt_pct": round(100.0 * sum(1 for v in pl if v == 0) / max(len(pl), 1), 2),
                "mean_pts_lost": round(float(np.mean(pl)), 3) if pl else None,
                "win_blunders": wb,
                "win_blunder_rate_pct": round(100.0 * wb / max(hw, 1), 2),
                "n_winning_pos": hw,
            }
        xl_hw = sum(1 for x in sub if x["excel_has_win"])
        return {
            "n_moves": n,
            "n_oracle_exact_nwl23": n_ex,
            "v12_solver_exact_pct": round(100.0 * sum(1 for x in sub if x["v12_is_exact"]) / n, 2),
            "excel_human": {
                "optimal_0pt_pct": round(100.0 * sum(1 for x in sub if x["excel_player_pts_lost"] == 0) / n, 2),
                "mean_pts_lost": round(float(np.mean([x["excel_player_pts_lost"] for x in sub])), 3),
                "win_blunders": sum(1 for x in sub if x["excel_player_win_blunder"]),
                "win_blunder_rate_pct": round(100.0 * sum(1 for x in sub if x["excel_player_win_blunder"]) / max(xl_hw, 1), 2),
                "n_winning_pos": xl_hw,
            },
            "excel_quackle_v104": {
                "optimal_0pt_pct": round(100.0 * sum(1 for x in sub if x["excel_quackle_pts_lost"] == 0) / n, 2),
                "mean_pts_lost": round(float(np.mean([x["excel_quackle_pts_lost"] for x in sub])), 3),
                "win_blunders": sum(1 for x in sub if x["excel_quackle_win_blunder"]),
                "win_blunder_rate_pct": round(100.0 * sum(1 for x in sub if x["excel_quackle_win_blunder"]) / max(xl_hw, 1), 2),
                "n_winning_pos": xl_hw,
            },
            "nwl23_human": _stat("human_nwl23"),
            "nwl23_zb_v12_full": _stat("zb_v12"),
            "nwl23_zb_singlepass_q24": _stat("zb_singlepass_q24"),
            "nwl23_zb_singlepass_all_legal": _stat("zb_singlepass_all"),
        }

    # Standout games: rank by Quackle win blunders + Nigel vs Quackle pts advantage + tight bag 1..7
    standout = sorted(
        legal_games,
        key=lambda g: (g["quackle_win_blunders_on_nigel_turns"], g["nigel_outperforms_quackle_pts"], -g["min_abs_lead_bag1_7"]),
        reverse=True,
    )[:20]

    report = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "part1_peg1_9_puzzles": peg1_results,
        "part2_rawdata_summary": {
            "n_na_games_total": len(by_game),
            "n_nwl23_legal_games": len(legal_games),
            "n_skipped_games": len(skipped_games),
            "skipped_reasons": skipped_games[:20],
            "ALL_MOVES": _agg(eg_rows),
            "NIGEL_TURNS": _agg([x for x in eg_rows if x["is_nigel"]]),
            "TOP10_OPPONENT_TURNS": _agg([x for x in eg_rows if (not x["is_nigel"]) and x["is_top10"]]),
            "ALL_OPPONENT_TURNS": _agg([x for x in eg_rows if not x["is_nigel"]]),
        },
        "standout_nigel_games_top20": standout,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[DONE in {report['elapsed_sec']}s] Saved -> {out_p}", flush=True)
    print(json.dumps(report["part2_rawdata_summary"]["ALL_MOVES"], indent=2), flush=True)
    print(json.dumps(report["part2_rawdata_summary"]["NIGEL_TURNS"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
