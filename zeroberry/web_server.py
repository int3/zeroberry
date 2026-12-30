"""Local Python FastAPI + WebSocket inference server for the Zeroberry web UI.

Speaks the exact same JSON RPC + server-push protocol as `web/app/src/engine/worker.ts`
so the React frontend runs unchanged against native PyTorch (MPS / CUDA / CPU) +
`libmagpie_rl` without WASM or ONNX/WebGPU overhead.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import torch
import torch.nn.functional as F

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, BOARD_SQUARES, Policy
from zeroberry.env import CSRMovesView, GameContext, ObsView, VecGameEnv, default_data_dir
from zeroberry.gcg_redactor import (
    _board_to_cgp_rows,
    _deterministic_dummy_rack,
    counts_to_rack_str,
    format_gcg_position,
    parse_gcg_position,
    rack_str_to_counts,
    redact_gcg_to_public_payload,
    reconstruct_public_state,
)
from zeroberry.manifest import load_release_defaults, resolve_manifest_path
from zeroberry.models.afterstate import AfterStateRerankerPolicy
from zeroberry.models.belief import HIST_LEN, NeuralRackBeliefPolicy, PublicHistoryTracker
from zeroberry.models.qnet import DEFAULT_TILE_COUNTS, compute_rank_score_from_wp
from zeroberry.models.vleaf import CachedVLeafEvaluator
from zeroberry.rack_infer import (
    DEFAULT_LOGIT_Q_DEFENSIVE_EPS,
    PublicOppMove,
    RackPosterior,
    ZeroPriorLogitBMAInferrer,
    extract_public_opp_move,
)
from zeroberry.search import OnlineASSearchPolicy, SearchCancelledError, SearchConfig

LETTER_CHARS = "?ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_POS_H_RE = re.compile(r"^(\d+)([A-Oa-o])$")
_POS_V_RE = re.compile(r"^([A-Oa-o])(\d+)$")


_LOCAL_ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", re.IGNORECASE)


def _is_allowed_ws_origin(origin: str | None) -> bool:
    if origin is None:
        return True
    return bool(_LOCAL_ORIGIN_RE.match(origin.strip()))


def _detect_device(requested: str) -> str:
    req = requested.strip().lower()
    if req and req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _backend_tag(device: str) -> str:
    if device.startswith("cuda"):
        return "python-cuda"
    if device.startswith("mps"):
        return "python-mps"
    return "python-cpu"


def _counts_to_display_rack(counts: np.ndarray) -> str:
    """Match TS `countsToRackString`: A..Z first, then '?' blanks."""
    out: list[str] = []
    for i in range(1, ALPHABET_SIZE):
        c = int(counts[i])
        if c > 0:
            out.append(LETTER_CHARS[i] * c)
    blanks = int(counts[0])
    if blanks > 0:
        out.append("?" * blanks)
    return "".join(out)


def _format_csr_move(board_tiles: np.ndarray, csr: CSRMovesView, g: int) -> str:
    mt = int(csr.move_type[g])
    if mt == 2:
        return "pass"
    tlen = int(csr.tiles_length[g])
    tiles = csr.tiles[g]
    tib = csr.tile_is_blank[g]
    if mt == 1:
        chs = [LETTER_CHARS[int(tiles[k])] for k in range(tlen)]
        return f"(exch {''.join(chs)})"
    r0 = int(csr.row[g])
    c0 = int(csr.col[g])
    d = int(csr.dir[g])
    pos = format_gcg_position(r0, c0, d)
    bt_flat = board_tiles.reshape(-1)
    parts: list[str] = []
    for k in range(tlen):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (0 if d == 1 else k)
        t = int(tiles[k])
        if t == 0:
            bt = int(bt_flat[r * BOARD_DIM + c])
            parts.append(f"({LETTER_CHARS[bt]})" if bt > 0 else ".")
        else:
            ch = LETTER_CHARS[t]
            parts.append(ch.lower() if int(tib[k]) else ch)
    return f"{pos} {''.join(parts)}"


def _compute_rank_score_scalar(wp: float, spread_pts: float, sat_thresh: float = 0.94) -> float:
    sp_norm = spread_pts / 100.0
    sp_sig = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, sp_norm))))
    hi_t = 0.5 * (1.0 + sat_thresh)
    lo_t = 0.5 * (1.0 - sat_thresh)
    if wp > hi_t:
        return hi_t + (1.0 - hi_t) * wp + 0.02 * sp_sig
    if wp < lo_t:
        return lo_t * wp + 0.02 * (sp_sig - 1.0)
    return wp


def _hypergeom_at_least(pool_tot: int, pool_t: int, n_draw: int, need: int) -> float:
    """Exact P(X >= need) where X ~ Hypergeometric(pool_tot, pool_t, n_draw)."""
    if need <= 0:
        return 1.0
    if n_draw <= 0 or pool_t < need or pool_tot < n_draw or n_draw < need:
        return 0.0
    denom = math.comb(pool_tot, n_draw)
    if denom <= 0:
        return 0.0
    lo_fail = max(0, n_draw - (pool_tot - pool_t))
    hi_fail = min(need - 1, pool_t, n_draw)
    p_less = 0
    for d in range(lo_fail, hi_fail + 1):
        p_less += math.comb(pool_t, d) * math.comb(pool_tot - pool_t, n_draw - d)
    return max(0.0, min(1.0, 1.0 - (p_less / denom)))


def _classify_move(
    *,
    best_move: dict[str, Any] | None,
    played_move: dict[str, Any] | None,
    greedy_move: dict[str, Any] | None,
    candidates: list[dict[str, Any]],
    exact_solve: dict[str, Any] | None = None,
    is_phony: bool = False,
    is_unrated: bool = False,
    use_search_wp: bool = False,
) -> tuple[str, float, float]:
    """Exact mirror of `web/app/src/analyzer/classify.ts::classifyMove`."""
    if is_phony:
        return "phony", 0.0, 0.0
    if is_unrated or played_move is None or best_move is None:
        return "unrated", 0.0, 0.0

    def _wp(c: dict[str, Any]) -> float:
        return float(c["wp"] if use_search_wp else c["modelWp"])

    def _sp(c: dict[str, Any]) -> float:
        return float(c["spread"] if use_search_wp else c["modelSpread"])

    top_wps = sorted((_wp(c) for c in candidates[: min(8, len(candidates))]), reverse=True)
    top_wp = top_wps[0] if top_wps else _wp(best_move)
    second_wp = top_wps[1] if len(top_wps) > 1 else top_wp
    fourth_wp = top_wps[3] if len(top_wps) > 3 else (top_wps[-1] if top_wps else top_wp)
    has_meaningful_spread = (top_wp - second_wp >= 0.01) or (top_wp - fourth_wp >= 0.025)

    if exact_solve and exact_solve.get("isExact") and played_move["moveIdx"] == exact_solve["moveIdx"]:
        wp_loss = 0.0
        sp_loss = 0.0
    elif (
        exact_solve
        and exact_solve.get("isExact")
        and exact_solve.get("actualValid")
        and exact_solve.get("actualFinalSpread") is not None
    ):
        b_sp = float(exact_solve["finalSpread"])
        a_sp = float(exact_solve["actualFinalSpread"])
        b_wp = 1.0 if b_sp > 0 else (0.0 if b_sp < 0 else 0.5)
        a_wp = 1.0 if a_sp > 0 else (0.0 if a_sp < 0 else 0.5)
        wp_loss = max(0.0, b_wp - a_wp)
        sp_loss = max(0.0, b_sp - a_sp)
    else:
        wp_loss = max(0.0, _wp(best_move) - _wp(played_move))
        sp_loss = max(0.0, _sp(best_move) - _sp(played_move))

    if wp_loss <= 0.005:
        greedy_wp = _wp(greedy_move) if greedy_move is not None else _wp(played_move)
        if (_wp(played_move) - greedy_wp) >= 0.04 and (
            greedy_move is None or played_move["moveIdx"] != greedy_move["moveIdx"]
        ):
            return "!!", wp_loss, sp_loss
        if has_meaningful_spread:
            return "!", wp_loss, sp_loss
        return "", wp_loss, sp_loss
    if wp_loss <= 0.02:
        return "", wp_loss, sp_loss
    if wp_loss <= 0.05:
        return "?!", wp_loss, sp_loss
    if wp_loss <= 0.10:
        return "?", wp_loss, sp_loss
    return "??", wp_loss, sp_loss


def _compute_player_stats(
    turns: list[dict[str, Any]],
    player_index: int,
    name: str,
    final_score: int,
) -> dict[str, Any]:
    counts: dict[str, int] = {"!!": 0, "!": 0, "": 0, "?!": 0, "?": 0, "??": 0}
    sum_loss = 0.0
    rated = 0
    for t in turns:
        if t["playerIndex"] != player_index:
            continue
        ann = t["annotation"]
        if ann in ("phony", "unrated"):
            continue
        counts[ann] += 1
        sum_loss += float(t["wpLoss"])
        rated += 1
    avg_loss = (sum_loss / rated) if rated > 0 else 0.0
    acc = max(0.0, min(100.0, 100.0 * math.exp(-5.0 * avg_loss))) if rated > 0 else 100.0
    return {
        "playerIndex": player_index,
        "name": name,
        "finalScore": int(final_score),
        "turns": rated,
        "accuracyPct": round(acc, 1),
        "avgWpLossPct": round(avg_loss * 100.0, 2),
        "counts": counts,
    }


def _obs_to_dict(
    vec: VecGameEnv,
    obs: ObsView,
    *,
    override_racks: tuple[np.ndarray, np.ndarray] | None = None,
    override_seat: int | None = None,
    override_scores: tuple[int, int] | None = None,
    override_game_over: bool | None = None,
) -> dict[str, Any]:
    pot = int(override_seat) if override_seat is not None else int(obs.player_on_turn[0])
    if override_scores is not None:
        sc0, sc1 = int(override_scores[0]), int(override_scores[1])
        my_sc, opp_sc = (sc0, sc1) if pot == 0 else (sc1, sc0)
    else:
        s0, s1 = vec.get_scores()
        sc0, sc1 = int(s0[0]), int(s1[0])
        my_sc, opp_sc = int(obs.my_score[0]), int(obs.opp_score[0])
    if override_racks is not None:
        r0, r1 = override_racks
        my_r = r0 if pot == 0 else r1
    else:
        my_r = obs.my_rack[0].astype(np.int32)
        opp_r = vec.get_opp_racks()[0].astype(np.int32)
        r0, r1 = (my_r, opp_r) if pot == 0 else (opp_r, my_r)
    game_over = bool(override_game_over) if override_game_over is not None else bool(int(obs.game_over[0]) != 0)
    return {
        "boardTiles": obs.board_tiles[0].reshape(-1).astype(np.int32).tolist(),
        "boardIsBlank": obs.board_is_blank[0].reshape(-1).astype(np.int32).tolist(),
        "myRack": my_r.reshape(-1).astype(np.int32).tolist(),
        "unseenCounts": obs.unseen_counts[0].reshape(-1).astype(np.int32).tolist(),
        "rack0": r0.reshape(-1).astype(np.int32).tolist(),
        "rack1": r1.reshape(-1).astype(np.int32).tolist(),
        "score0": sc0,
        "score1": sc1,
        "myScore": my_sc,
        "oppScore": opp_sc,
        "bagSize": int(obs.bag_size[0]),
        "oppRackSize": int(obs.opp_rack_size[0]),
        "consecZero": int(obs.consecutive_scoreless[0]),
        "turnNumber": int(obs.turn_number[0]),
        "playerOnTurn": pot,
        "startingPlayer": int(obs.starting_player[0]),
        "gameOver": game_over,
        "endReason": int(obs.end_reason[0]),
    }


def _dedup_opening_mirrors(
    obs: ObsView,
    csr: CSRMovesView,
    cand_indices: list[int],
    force_include_move_idx: int | None = None,
    chosen_move_idx: int | None = None,
) -> list[int]:
    """Deduplicate vertical mirrored opening moves on an empty board (matching `worker.ts`)."""
    if int(np.count_nonzero(obs.board_tiles[0])) > 0:
        return cand_indices
    lo = int(csr.move_offsets[0])
    n_moves = int(csr.move_offsets[1]) - lo
    prefer_vertical = False
    if force_include_move_idx is not None and 0 <= force_include_move_idx < n_moves:
        g_f = lo + force_include_move_idx
        if int(csr.move_type[g_f]) == 0 and int(csr.dir[g_f]) == 1:
            prefer_vertical = True

    def _sig(m_idx: int) -> tuple[Any, ...] | None:
        g = lo + m_idx
        if int(csr.move_type[g]) != 0:
            return None
        d = int(csr.dir[g])
        anchor_offset = int(csr.col[g]) if d == 0 else int(csr.row[g])
        tlen = int(csr.tiles_length[g])
        tiles_t = tuple(int(csr.tiles[g, k]) for k in range(tlen))
        blanks_t = tuple(int(csr.tile_is_blank[g, k]) for k in range(tlen))
        return (anchor_offset, tlen, tiles_t, blanks_t)

    preferred_dir = 1 if prefer_vertical else 0
    seen: dict[tuple[Any, ...], int] = {}
    out: list[int] = []
    for m_idx in cand_indices:
        sig = _sig(m_idx)
        if sig is None:
            out.append(m_idx)
            continue
        d = int(csr.dir[lo + m_idx])
        if sig not in seen:
            seen[sig] = len(out)
            out.append(m_idx)
        else:
            prev_pos = seen[sig]
            prev_idx = out[prev_pos]
            if m_idx == chosen_move_idx:
                out[prev_pos] = m_idx
            elif prev_idx == chosen_move_idx:
                pass
            elif m_idx == force_include_move_idx:
                out[prev_pos] = m_idx
            elif prev_idx != force_include_move_idx and d == preferred_dir:
                out[prev_pos] = m_idx
    return out


def _match_gcg_move_in_csr(
    board_tiles: np.ndarray,
    csr: CSRMovesView,
    action: str,
    pos_str: str,
    word_str: str,
    exch_letters: str,
) -> int:
    lo = int(csr.move_offsets[0])
    hi = int(csr.move_offsets[1])
    bt_2d = board_tiles.reshape(BOARD_DIM, BOARD_DIM)
    if action == "pass":
        for g in range(lo, hi):
            if int(csr.move_type[g]) == 2:
                return g - lo
        return -1
    if action == "exchange":
        want = rack_str_to_counts(exch_letters)
        for g in range(lo, hi):
            if int(csr.move_type[g]) != 1:
                continue
            tlen = int(csr.tiles_length[g])
            cnt = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
            for k in range(tlen):
                cnt[int(csr.tiles[g, k])] += 1
            if np.array_equal(cnt, want):
                return g - lo
        return -1

    # Placement
    r0, c0, d = parse_gcg_position(pos_str)
    # Strip parentheses (e.g. `10K Q(U)IZ` -> `QUIZ`, or `.` through-tiles)
    clean_word = word_str.replace("(", "").replace(")", "")
    tlen = len(clean_word)
    want_tiles = np.zeros((tlen,), dtype=np.uint8)
    want_blanks = np.zeros((tlen,), dtype=np.uint8)
    for k, ch in enumerate(clean_word):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (k if d == 0 else 0)
        if ch == "." or int(bt_2d[r, c]) > 0:
            want_tiles[k] = 0
            want_blanks[k] = 0
        else:
            want_tiles[k] = ord(ch.upper()) - ord("A") + 1
            want_blanks[k] = 1 if ch.islower() else 0

    for g in range(lo, hi):
        if int(csr.move_type[g]) != 0:
            continue
        if int(csr.row[g]) != r0 or int(csr.col[g]) != c0 or int(csr.dir[g]) != d:
            continue
        if int(csr.tiles_length[g]) != tlen:
            continue
        if np.array_equal(csr.tiles[g, :tlen], want_tiles) and np.array_equal(
            csr.tile_is_blank[g, :tlen], want_blanks
        ):
            return g - lo
    return -1


@dataclass
class GcgEventState:
    event_index: int
    ply: int
    player_index: int
    rack: str
    played_move_idx: int
    prefix_gcg: str
    current_cgp: str
    turn_number: int
    obs_before: dict[str, Any]
    rack0: np.ndarray
    rack1: np.ndarray
    scores_before: tuple[int, int]


@dataclass
class SessionState:
    play_seed: int = 1
    play_starting_player: int = 0
    play_move_history: list[int] = field(default_factory=list)
    play_hist_by_seat: list[PublicHistoryTracker] = field(
        default_factory=lambda: [PublicHistoryTracker(hist_len=HIST_LEN), PublicHistoryTracker(hist_len=HIST_LEN)]
    )
    play_prev_opp_cgp: str | None = None
    play_prev_opp_turn: int = 0
    play_prev_opp_board: np.ndarray | None = None
    play_last_opp_move: PublicOppMove | None = None
    play_last_opp_score: int = 0
    play_last_opp_move_str: str = ""
    play_last_opp_seat: int = -1

    gcg_text: str = ""
    gcg_events: dict[int, GcgEventState] = field(default_factory=dict)

    state_lock: threading.Lock = field(default_factory=threading.Lock)
    disconnected: bool = False
    search_cancel_events: set[threading.Event] = field(default_factory=set)
    analysis_cancel_events: set[threading.Event] = field(default_factory=set)

    def register_search_cancel(self) -> threading.Event:
        ev = threading.Event()
        with self.state_lock:
            if self.disconnected:
                ev.set()
            else:
                self.search_cancel_events.add(ev)
        return ev

    def unregister_search_cancel(self, ev: threading.Event) -> None:
        with self.state_lock:
            self.search_cancel_events.discard(ev)

    def cancel_all_searches(self) -> None:
        with self.state_lock:
            for ev in self.search_cancel_events:
                ev.set()

    def register_analysis_cancel(self) -> threading.Event:
        ev = threading.Event()
        with self.state_lock:
            if self.disconnected:
                ev.set()
            else:
                self.analysis_cancel_events.add(ev)
        return ev

    def unregister_analysis_cancel(self, ev: threading.Event) -> None:
        with self.state_lock:
            self.analysis_cancel_events.discard(ev)

    def cancel_all_analyses(self) -> None:
        with self.state_lock:
            for ev in self.analysis_cancel_events:
                ev.set()

    def mark_disconnected(self) -> None:
        with self.state_lock:
            self.disconnected = True
            for ev in self.search_cancel_events:
                ev.set()
            for ev in self.analysis_cancel_events:
                ev.set()


class LocalZeroberryEngine:
    """Holds loaded native `v1.6` PyTorch models + MAGPIE `GameContext`."""

    def __init__(
        self,
        weights_dir: str | Path = "artifacts/weights/v1.6/nwl23",
        *,
        device: str = "auto",
        lexicon: str = "NWL23",
        num_threads: int = 0,
    ) -> None:
        self.weights_dir, self.manifest_path = resolve_manifest_path(weights_dir)
        self.raw_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.spec = load_release_defaults(self.manifest_path, preset="search")
        self.lexicon = str(self.raw_manifest.get("lexicon", lexicon))
        self.version = str(self.raw_manifest.get("release", "v1.6"))
        self.device = _detect_device(device)
        self.backend = _backend_tag(self.device)
        self.gpu_lock = threading.Lock()

        data_dir = default_data_dir()
        wmp_path = data_dir / "lexica" / f"{self.lexicon}.wmp"
        use_wmp = wmp_path.is_file()
        self.ctx = GameContext(data_dir=data_dir, lexicon=self.lexicon, use_wmp=use_wmp, use_rit=False)

        use_amp = self.device.startswith("cuda") or self.device.startswith("mps")
        amp_dtype = torch.float16 if self.device.startswith("mps") else (torch.bfloat16 if self.device.startswith("cuda") else torch.float32)
        if int(num_threads) > 0:
            pool_threads = int(num_threads)
        elif self.device.startswith("mps"):
            # Work-stealing C pool scales across all P+E cores on Apple Silicon (e.g. 10t on M4: 2.37x faster EG vs 4t)
            pool_threads = min(16, max(4, os.cpu_count() or 4))
        else:
            pool_threads = min(8, max(2, os.cpu_count() or 2))
        self.num_threads = pool_threads

        self.as_ens3 = AfterStateRerankerPolicy.from_checkpoints(
            ctx=self.ctx,
            proposal_ckpt=str(self.spec["agent"]),
            as_ckpt=str(self.spec["as_checkpoint"]),
            extra_as_ckpts=list(self.spec.get("as_extra_checkpoints") or []) or None,
            top_k=int(self.spec.get("as_top_k", 24)),
            device=self.device,
            use_bf16=use_amp,
            amp_dtype=amp_dtype,
            rank_mode=str(self.spec.get("rank_mode", "wp")),
            hybrid_bag_threshold=int(self.spec.get("hybrid_bag_threshold", 21)),
            tta_transpose=bool(self.spec.get("tta_transpose", True)),
            compile_models=False,
            num_threads=pool_threads,
            coarse_head_ckpt=self.spec.get("coarse_q_checkpoint"),
            coarse_filter_k=int(self.spec.get("coarse_q_k", 64)),
        )

        # Share Q + primary AS-a model weights (zero extra VRAM/RAM!) for fast single-pass Instant mode;
        # disable ANE on this lightweight wrapper to avoid duplicating CoreML handles (<=18 cands run in ~10-20ms on MPS).
        self.as_single = AfterStateRerankerPolicy(
            ctx=self.ctx,
            proposal_policy=self.as_ens3.proposal_policy,
            as_model=self.as_ens3.as_model,
            extra_as_models=None,
            top_k=16,
            device=self.device,
            use_bf16=use_amp,
            amp_dtype=amp_dtype,
            rank_mode="wp",
            hybrid_bag_threshold=int(self.spec.get("hybrid_bag_threshold", 21)),
            tta_transpose=False,
            num_threads=pool_threads,
            use_ane=False,
        )

        self.rollout_as: AfterStateRerankerPolicy | None = None
        if self.spec.get("rollout_as_checkpoint"):
            self.rollout_as = AfterStateRerankerPolicy.from_checkpoints(
                ctx=self.ctx,
                proposal_ckpt=str(self.spec["agent"]),
                proposal_policy=self.as_ens3.proposal_policy,
                as_ckpt=str(self.spec["rollout_as_checkpoint"]),
                extra_as_ckpts=None,
                top_k=int(self.spec.get("as_top_k", 24)),
                device=self.device,
                use_bf16=use_amp,
                amp_dtype=amp_dtype,
                rank_mode="wp",
                hybrid_bag_threshold=0,
                tta_transpose=False,
                compile_models=False,
                num_threads=pool_threads,
            )

        q_ane = getattr(self.as_ens3.proposal_policy, "_ane_runner", None)
        self.ane_active = bool(self.as_ens3._has_ane or (q_ane is not None and q_ane.ready))

        self.cached_vleaf: CachedVLeafEvaluator | None = None
        if self.spec.get("cached_vleaf_checkpoint"):
            self.cached_vleaf = CachedVLeafEvaluator.from_checkpoint(
                str(self.spec["cached_vleaf_checkpoint"]),
                ctx=self.ctx,
                base_as_ckpt=str(self.spec.get("cached_vleaf_base_as_checkpoint") or self.spec["as_checkpoint"]),
                device=self.device,
                use_bf16=use_amp,
                amp_dtype=amp_dtype,
                num_threads=pool_threads,
            )

        self.belief_mode: str = str(self.spec.get("belief_mode", "neural")).lower()
        self.belief_pol: Any | None = None
        self.logit_bma_inferrer: ZeroPriorLogitBMAInferrer | None = None
        bma_max_bag_val = self.spec.get("belief_bma_max_bag")
        if bma_max_bag_val is None:
            bma_max_bag_val = self.spec.get("belief_max_bag", 86)
        if self.belief_mode == "lagged_bma" and not self.spec.get("belief_checkpoint"):
            raise ValueError("belief_mode='lagged_bma' requires 'belief_checkpoint'")
        if self.belief_mode == "logit_bma":
            from zeroberry.rack_infer import build_bma_inferrer_from_cfg

            self.logit_bma_inferrer = build_bma_inferrer_from_cfg(
                self.ctx,
                self.as_ens3.proposal_policy,
                self.spec,
                default_particles=256,
                num_threads=pool_threads,
            )
        elif self.spec.get("belief_checkpoint"):
            neural_b = NeuralRackBeliefPolicy.from_checkpoint(
                str(self.spec["belief_checkpoint"]),
                ctx=self.ctx,
                device=self.device,
                observer_q_ckpt=str(self.spec["belief_observer_q"]) if self.spec.get("belief_observer_q") else None,
                compile_observer=False,
                use_bf16=False,
                amp_dtype=torch.float32,
                num_samples=int(self.spec.get("belief_samples", 1024)),
                defensive_eps=float(self.spec.get("belief_eps", 0.15)),
                logit_scale=float(self.spec.get("belief_scale", 1.0)),
                max_bag=int(self.spec.get("belief_max_bag", 86)),
                min_bag=int(self.spec.get("belief_min_bag", 1)),
                num_threads=pool_threads,
                q_policy=self.as_ens3.proposal_policy,
            )
            if self.belief_mode == "lagged_bma":
                from zeroberry.rack_infer import ZeroPriorLaggedBMAPolicy, build_bma_inferrer_from_cfg

                bma_inf = build_bma_inferrer_from_cfg(
                    self.ctx,
                    self.as_ens3.proposal_policy,
                    self.spec,
                    default_particles=128,
                    num_threads=pool_threads,
                )
                self.belief_pol = ZeroPriorLaggedBMAPolicy(neural_b, bma_inf)
            else:
                self.belief_pol = neural_b

        cal_tau = self.spec.get("search_calibrated_tau")
        tau_tuple = tuple(float(x) for x in cal_tau) if cal_tau is not None else None
        full_cfg = SearchConfig(
            prop_k=int(self.spec.get("as_top_k", 24)),
            search_m=int(self.spec.get("search_m", 18)),
            worlds_r1=int(self.spec.get("search_r1", 256)),
            halve_m2=int(self.spec.get("search_halve_m2", 6)),
            worlds_r2=int(self.spec.get("search_r2", 384)),
            halve_m3=int(self.spec.get("search_halve_m3", 3)),
            worlds_r3=int(self.spec.get("search_r3", 384)),
            leaf_mode=str(self.spec.get("search_leaf_mode", "as_ply2_k1")),
            stage1_leaf_mode=str(self.spec.get("search_stage1_leaf_mode", "cached_vleaf" if self.cached_vleaf else "as_ply2_k1")),
            stage3_leaf_mode=str(self.spec.get("search_stage3_leaf_mode", "as_sym_de_ply2")),
            leaf_fast_single=bool(self.spec.get("search_leaf_fast_single", True)),
            leaf_static_kv_cutoff=(
                None
                if self.spec.get("search_leaf_static_kv_cutoff") is None
                else int(self.spec["search_leaf_static_kv_cutoff"])
            ),
            s0_static_kv_cutoff=(
                None
                if self.spec.get("search_s0_static_kv_cutoff") is None
                else int(self.spec["search_s0_static_kv_cutoff"])
            ),
            leaf_static_kv_mode=str(self.spec.get("search_leaf_static_kv_mode", "streamed")),
            leaf_static_kv_min_bag=int(self.spec.get("search_leaf_static_kv_min_bag", 15)),
            rollout_as_min_bag=int(self.spec.get("search_rollout_as_min_bag", 3)),
            opp_as_k=int(self.spec.get("search_opp_as_k", 4)),
            late_bag_thresh=int(self.spec.get("search_late_bag", 14)),
            hybrid_bag_thresh=int(self.spec.get("search_hybrid_bag", 0)),
            late_worlds_cap=int(self.spec.get("search_late_worlds_cap", 160)),
            late_peg_v2=bool(self.spec.get("search_late_peg_v2", True)),
            late_peg_all_legal=bool(self.spec.get("search_late_peg_all_legal", True)),
            late_peg_prop_k=int(self.spec.get("search_late_peg_prop_k", 0)),
            late_search_m=int(self.spec.get("search_late_search_m", 18)),
            late_halve_m2=int(self.spec.get("search_late_halve_m2", 6)),
            late_worlds_r2=int(self.spec.get("search_late_worlds_r2", 256)),
            late_stage1_tau_wp=float(self.spec.get("search_late_stage1_tau_wp", 0.08)),
            late_prior_tau_wp=float(self.spec.get("search_late_tau_wp", -1.0)),
            late_rollout_as_k=int(self.spec.get("search_late_rollout_as_k", 8)),
            late_include_stick=bool(self.spec.get("search_late_include_stick", False)),
            calibrated_tau=tau_tuple,
            prior_tau_wp=float(self.spec.get("search_tau_wp", 0.045)),
            early_exit_wp_gap=float(self.spec.get("search_early_gap", 0.08)),
            prune_wp_gap=float(self.spec.get("search_prune_gap", 0.07)),
            adaptive_halve_z=float(self.spec.get("search_adaptive_halve_z", 2.0)),
            eoc_stop_eps=float(self.spec.get("search_eoc_stop_eps", 0.0)),
            eoc_chunk_worlds=int(self.spec.get("search_eoc_chunk_worlds", 96)),
            eoc_prune_cands=bool(self.spec.get("search_eoc_prune_cands", False)),
            late_eoc=bool(self.spec.get("search_late_eoc", False)),
            late_eoc_chunk_worlds=int(self.spec.get("search_late_eoc_chunk_worlds", 48)),
            late_s1_eoc=bool(self.spec.get("search_late_s1_eoc", False)),
            late_s1_eoc_chunk_worlds=int(self.spec.get("search_late_s1_eoc_chunk_worlds", 16)),
            use_endgame_solver=bool(self.spec.get("endgame_solver", True)),
            eg_backend=str(self.spec.get("eg_backend", "magpie")),
            blood_kwg_path=self.spec.get("blood_kwg_path"),
            blood_lib_path=self.spec.get("blood_lib_path"),
            blood_late_budget=int(self.spec.get("blood_late_budget", 0)),
            blood_late_s1_budget=int(self.spec.get("blood_late_s1_budget", 0)),
            blood_bag12_budget=int(self.spec.get("blood_bag12_budget", 0)),
            blood_late_line_cache=bool(self.spec.get("blood_late_line_cache", True)),
            blood_tt_bits=int(self.spec.get("blood_tt_bits", 15)),
            blood_peg_bag12=bool(self.spec.get("blood_peg_bag12", False)),
            blood_peg_budget=int(self.spec.get("blood_peg_budget", 256)),
            blood_peg_honest_opp_budget=int(self.spec.get("blood_peg_honest_opp_budget", 64)),
            blood_peg_eg0_checkpoint=self.spec.get("blood_peg_eg0_checkpoint"),
            allow_blood_fallback=True,
            bag2_honest_1tile=bool(self.spec.get("search_bag2_honest_1tile", self.spec.get("bag2_honest_1tile", False))),
            bag2_honest_opp_k=int(self.spec.get("search_bag2_honest_opp_k", 8)),
            bag2_honest_opp_budget=int(self.spec.get("search_bag2_honest_opp_budget", 2000)),
            inner_eg0_checkpoint=self.spec.get("inner_eg0_checkpoint"),
            inner_eg0_mode=str(self.spec.get("inner_eg0_mode", "1ply")),
            inner_eg0_proposer=str(self.spec.get("inner_eg0_proposer", "q")),
            inner_eg0_k=int(self.spec.get("inner_eg0_k", 8)),
            inner_eg0_refine_top_r=int(self.spec.get("inner_eg0_refine_top_r", 3)),
            inner_eg0_k_opp=int(self.spec.get("inner_eg0_k_opp", 8)),
            inner_eg0_c_budget=int(self.spec.get("inner_eg0_c_budget", 500)),
            inner_eg0_s23_only=bool(self.spec.get("inner_eg0_s23_only", False)),
            inner_eg0_max_bag=int(self.spec.get("inner_eg0_max_bag", 14)),
            eg_plies=int(self.spec.get("eg_plies", 15)),
            eg_soft_sec=float(self.spec.get("eg_soft_ms", 1000.0)) / 1000.0,
            eg_hard_sec=float(self.spec.get("eg_hard_ms", 3000.0)) / 1000.0,
            eg_movegen_budget=int(self.spec.get("eg_movegen_budget", 256_000)),
            eg_close_fw_margin=int(self.spec.get("eg_close_fw_margin", 20)),
            eg_close_fw_exact_only=bool(self.spec.get("eg_close_fw_exact_only", False)),
            eg_margin=int(self.spec.get("eg_margin", 0)),
            late_eg_solve=bool(self.spec.get("search_late_eg_solve", True)),
            late_eg_max_bag=int(self.spec.get("search_late_eg_max_bag", 14)),
            late_eg_soft_sec=float(self.spec.get("search_late_eg_soft_ms", 10.0)) / 1000.0,
            late_eg_hard_sec=float(self.spec.get("search_late_eg_hard_ms", 30.0)) / 1000.0,
            late_eg_movegen_budget=int(self.spec.get("search_late_eg_movegen_budget", 8_000)),
            late_s1_eg_movegen_budget=int(self.spec.get("search_late_s1_eg_movegen_budget", 0)),
            late_eg_retry=bool(self.spec.get("search_late_eg_retry", False)),
            late_s1_eg_retry=(
                None if self.spec.get("search_late_s1_eg_retry") is None else bool(self.spec.get("search_late_s1_eg_retry"))
            ),
            bag12_eg_retry=(
                None if self.spec.get("search_bag12_eg_retry") is None else bool(self.spec.get("search_bag12_eg_retry"))
            ),
            late_eg_no_trunc_fw=bool(self.spec.get("search_late_eg_no_trunc_fw", False)),
            bag12_eg_no_trunc_fw=(
                None
                if self.spec.get("search_bag12_eg_no_trunc_fw") is None
                else bool(self.spec.get("search_bag12_eg_no_trunc_fw"))
            ),
            late_eg_dual_fb=bool(self.spec.get("search_late_eg_dual_fb", False)),
            use_exact_bag1=bool(self.spec.get("search_exact_bag1", True)),
            bag1_m=int(self.spec.get("search_bag1_m", 48)),
            bag1_eg_soft_sec=float(self.spec.get("search_bag1_eg_soft_ms", 30.0)) / 1000.0,
            bag1_eg_hard_sec=float(self.spec.get("search_bag1_eg_hard_ms", 100.0)) / 1000.0,
            bag1_eg_movegen_budget=int(self.spec.get("search_bag1_eg_movegen_budget", 32_000)),
            use_exact_bag2=bool(self.spec.get("search_exact_bag2", True)),
            bag2_m=int(self.spec.get("search_bag2_m", 28)),
            bag2_eg_soft_sec=float(self.spec.get("search_bag2_eg_soft_ms", 50.0)) / 1000.0,
            bag2_eg_hard_sec=float(self.spec.get("search_bag2_eg_hard_ms", 150.0)) / 1000.0,
            bag2_eg_movegen_budget=int(self.spec.get("search_bag2_eg_movegen_budget", 32_000)),
            bag12_branch_and_bound=bool(self.spec.get("search_bag12_bnb", True)),
            bag12_interval_bnb=bool(self.spec.get("search_bag12_interval_bnb", False)),
            bag12_minimax_select=bool(self.spec.get("search_bag12_minimax_select", False)),
            bag12_escalate_budget=int(self.spec.get("search_bag12_escalate_budget", 0)),
            bag12_cand0_first=bool(self.spec.get("search_bag12_cand0_first", False)),
            infer_max_bag=int(self.spec.get("belief_max_bag", 86)),
            num_threads=pool_threads,
            seed=20261220,
        )
        self.search_full = OnlineASSearchPolicy(
            ctx=self.ctx,
            as_policy=self.as_ens3,
            cfg=full_cfg,
            cached_vleaf=self.cached_vleaf,
            rollout_as_policy=self.rollout_as,
        )

        fast_cfg = SearchConfig(
            prop_k=16,
            search_m=6,
            worlds_r1=32,
            halve_m2=0,
            worlds_r2=0,
            halve_m3=0,
            worlds_r3=0,
            leaf_mode="as_ply2_k1",
            stage1_leaf_mode="cached_vleaf" if self.cached_vleaf is not None else "as_ply2_k1",
            leaf_fast_single=True,
            late_bag_thresh=14,
            hybrid_bag_thresh=0,
            late_peg_v2=False,
            late_peg_all_legal=False,
            late_rollout_as_k=0,
            calibrated_tau=tau_tuple,
            prior_tau_wp=0.045,
            early_exit_wp_gap=0.08,
            prune_wp_gap=0.07,
            use_endgame_solver=True,
            eg_plies=15,
            eg_soft_sec=0.5,
            eg_hard_sec=1.5,
            eg_movegen_budget=max(1, int(self.spec.get("eg_movegen_budget", 256_000)) // 2),
            eg_close_fw_margin=20,
            eg_margin=0,
            late_eg_solve=True,
            late_eg_soft_sec=0.01,
            late_eg_hard_sec=0.03,
            late_eg_movegen_budget=int(self.spec.get("search_late_eg_movegen_budget", 8_000)),
            late_s1_eg_movegen_budget=int(self.spec.get("search_late_s1_eg_movegen_budget", 0)),
            late_eg_retry=bool(self.spec.get("search_late_eg_retry", False)),
            late_s1_eg_retry=(
                None if self.spec.get("search_late_s1_eg_retry") is None else bool(self.spec.get("search_late_s1_eg_retry"))
            ),
            bag12_eg_retry=(
                None if self.spec.get("search_bag12_eg_retry") is None else bool(self.spec.get("search_bag12_eg_retry"))
            ),
            late_eg_no_trunc_fw=bool(self.spec.get("search_late_eg_no_trunc_fw", False)),
            bag12_eg_no_trunc_fw=(
                None
                if self.spec.get("search_bag12_eg_no_trunc_fw") is None
                else bool(self.spec.get("search_bag12_eg_no_trunc_fw"))
            ),
            late_eg_dual_fb=bool(self.spec.get("search_late_eg_dual_fb", False)),
            use_exact_bag1=True,
            bag1_m=12,
            bag1_eg_soft_sec=0.03,
            bag1_eg_hard_sec=0.08,
            bag1_eg_movegen_budget=min(24_000, int(self.spec.get("search_bag1_eg_movegen_budget", 32_000))),
            use_exact_bag2=True,
            bag2_m=8,
            bag2_eg_soft_sec=0.04,
            bag2_eg_hard_sec=0.10,
            bag2_eg_movegen_budget=min(24_000, int(self.spec.get("search_bag2_eg_movegen_budget", 32_000))),
            bag12_branch_and_bound=bool(self.spec.get("search_bag12_bnb", True)),
            bag12_interval_bnb=bool(self.spec.get("search_bag12_interval_bnb", False)),
            bag12_minimax_select=bool(self.spec.get("search_bag12_minimax_select", False)),
            bag12_escalate_budget=int(self.spec.get("search_bag12_escalate_budget", 0)),
            bag12_cand0_first=bool(self.spec.get("search_bag12_cand0_first", False)),
            infer_max_bag=int(self.spec.get("belief_max_bag", 86)),
            num_threads=pool_threads,
            seed=20261221,
        )
        self.search_fast = OnlineASSearchPolicy(
            ctx=self.ctx,
            as_policy=self.as_single,
            cfg=fast_cfg,
            cached_vleaf=self.cached_vleaf,
            rollout_as_policy=self.rollout_as,
        )

        # Reusable single-slot VecGameEnvs (protected by self.gpu_lock)
        self._play_vec = VecGameEnv(self.ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        self._work_vec = VecGameEnv(self.ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        self._prev_vec = VecGameEnv(self.ctx, batch_size=1, num_threads=1, include_diagnostics=False)
        self._active_play_session_id: int | None = None

        self.web_manifest = self._build_web_manifest()

    def close(self) -> None:
        with self.gpu_lock:
            for obj in (
                self._play_vec,
                self._work_vec,
                self._prev_vec,
                self.search_full,
                self.search_fast,
                self.belief_pol,
                self.logit_bma_inferrer,
                self.cached_vleaf,
                self.rollout_as,
                self.as_single,
                self.as_ens3,
                self.as_ens3.proposal_policy,
                self.ctx,
            ):
                if obj is not None:
                    try:
                        obj.close()
                    except Exception:
                        pass

    def _build_web_manifest(self) -> dict[str, Any]:
        q_net = self.as_ens3.proposal_policy.model
        as_net = self.as_ens3.as_model
        sc = self.raw_manifest.get("search_config") or {}
        extra_as = [
            {
                "id": chr(ord("b") + idx),
                "filename": f"zeroberry-as-{chr(ord('b') + idx)}",
                "run_id": self.version,
                "step": 0,
                "num_parameters": int(m.num_parameters),
                "n_layers": int(m.config.n_layers),
                "d_model": int(m.config.d_model),
                "use_playable_cs": bool(m.config.use_playable_cs),
                "size_bytes": 0,
                "precision": self.device,
            }
            for idx, m in enumerate(self.as_ens3.extra_as_models)
        ]
        models: dict[str, Any] = {
            "q": {
                "run_id": self.version,
                "step": 0,
                "num_parameters": int(q_net.num_parameters),
                "n_layers": int(q_net.config.n_layers),
                "d_model": int(q_net.config.d_model),
                "size_bytes": 0,
                "precision": self.device,
            },
            "as": {
                "run_id": self.version,
                "step": 0,
                "num_parameters": int(as_net.num_parameters),
                "n_layers": int(as_net.config.n_layers),
                "d_model": int(as_net.config.d_model),
                "use_playable_cs": bool(as_net.config.use_playable_cs),
                "has_vleaf_outputs": bool(self.cached_vleaf is not None),
                "size_bytes": 0,
                "precision": self.device,
            },
        }
        if extra_as:
            models["extra_as"] = extra_as
        if self.rollout_as is not None:
            rm = self.rollout_as.as_model
            models["rollout_as"] = {
                "filename": "zeroberry-as-4l160",
                "run_id": self.version,
                "step": 0,
                "num_parameters": int(rm.num_parameters),
                "n_layers": int(rm.config.n_layers),
                "d_model": int(rm.config.d_model),
                "use_playable_cs": bool(rm.config.use_playable_cs),
                "size_bytes": 0,
                "precision": self.device,
            }
        if self.cached_vleaf is not None:
            vm = self.cached_vleaf.vleaf_model
            models["cached_vleaf"] = {
                "filename": "zeroberry-cached-vleaf",
                "run_id": self.version,
                "step": 0,
                "num_parameters": int(vm.num_parameters),
                "n_layers": int(vm.config.n_layers),
                "d_leaf": int(vm.config.d_leaf),
                "size_bytes": 0,
                "precision": self.device,
            }
        if self.belief_pol is not None:
            bm = self.belief_pol.model
            models["belief"] = {
                "run_id": self.version,
                "step": 0,
                "num_parameters": int(sum(p.numel() for p in bm.parameters())),
                "hist_len": int(bm.config.hist_len),
                "cf_dim": int(bm.config.cf_dim),
                "n_mix": int(bm.config.n_mix),
                "use_unif_component": bool(bm.config.use_unif_component),
                "size_bytes": 0,
                "precision": self.device,
            }
        return {
            "schema_version": 2,
            "version": self.version,
            "lexicon": self.lexicon,
            "as_top_k": int(sc.get("as_top_k", 24)),
            "rank_mode": "wp",
            "blowout_saturation_threshold": 0.94,
            "assets": {
                "kwg": "",
                "wasm_js": "",
                "wasm_bin": "",
                "q_model": "",
                "as_model": "",
                "extra_as_models": [e["filename"] for e in extra_as],
                "rollout_as_model": "zeroberry-as-4l160" if self.rollout_as else None,
                "cached_vleaf_model": "zeroberry-cached-vleaf" if self.cached_vleaf else None,
                "belief_model": "zeroberry-belief" if self.belief_pol else None,
            },
            "models": models,
            "belief_config": {
                "hist_len": int(self.belief_pol.model.config.hist_len),
                "cf_dim": int(self.belief_pol.model.config.cf_dim),
                "n_mix": int(self.belief_pol.model.config.n_mix),
                "use_unif_component": bool(self.belief_pol.model.config.use_unif_component),
                "defensive_eps": float(self.belief_pol.defensive_eps),
                "logit_scale": float(self.belief_pol.logit_scale),
                "min_bag": int(self.belief_pol.min_bag),
                "max_bag": int(self.belief_pol.max_bag),
            }
            if self.belief_pol is not None
            else None,
            "capabilities": {
                "spatial_aux": bool(q_net.spatial_aux_head is not None),
                "opp_reply_score": bool(as_net.opp_reply_score_head is not None),
                "tile_attention": True,
                "playable_cs": bool(as_net.config.use_playable_cs),
                "as_ensemble": bool(len(self.as_ens3.extra_as_models) >= 2),
                "rollout_as": bool(self.rollout_as is not None),
                "cached_vleaf": bool(self.cached_vleaf is not None),
                "rack_belief": bool(self.belief_pol is not None),
                "batched_q": True,
            },
            "search_config": {
                "calibrated_tau": list(sc.get("search_calibrated_tau", [0.0098, 0.0176, 0.0341, 0.0861])),
                "hybrid_bag_threshold": int(sc.get("search_hybrid_bag", 0)),
                "late_bag_thresh": int(sc.get("search_late_bag", 14)),
                "prior_tau_wp": float(sc.get("search_tau_wp", 0.045)),
                "stage1_leaf_mode": str(sc.get("search_stage1_leaf_mode", "cached_vleaf")),
                "adaptive_halve_z": float(sc.get("search_adaptive_halve_z", 2.0)),
                "leaf_fast_single": bool(sc.get("search_leaf_fast_single", True)),
                "opp_as_k": int(sc.get("search_opp_as_k", 4)),
                "rollout_as_min_bag": int(sc.get("search_rollout_as_min_bag", 3)),
                "worlds_r1": int(sc.get("search_r1", 256)),
                "worlds_r2": int(sc.get("search_r2", 384)),
                "worlds_r3": int(sc.get("search_r3", 384)),
            },
        }

    @torch.inference_mode()
    def _q_interpretability_and_scores(
        self,
        obs: ObsView,
        csr: CSRMovesView,
    ) -> tuple[np.ndarray, np.ndarray, list[float], list[float], float]:
        """Run ZeroberryQNet once on slot 0 to get per-move `(q_wp, q_spread)` + spatial aux + tile->board attn."""
        t0 = time.perf_counter()
        q_pol = self.as_ens3.proposal_policy
        q_net = q_pol.model
        dev = q_pol.device
        dtype = q_net.cls_base.dtype

        bt = torch.from_numpy(obs.board_tiles[0:1].copy()).to(dev, dtype=torch.long).reshape(1, BOARD_SQUARES)
        bb = torch.from_numpy(obs.board_is_blank[0:1].copy()).to(dev, dtype=dtype).reshape(1, BOARD_SQUARES)
        cs = torch.from_numpy(obs.cross_sets[0:1].copy()).to(dev, dtype=torch.int32).reshape(1, BOARD_SQUARES, 2)
        csc = torch.from_numpy(obs.cross_scores[0:1].copy()).to(dev, dtype=dtype).reshape(1, BOARD_SQUARES, 2)
        anc = torch.from_numpy(obs.anchors[0:1].copy()).to(dev, dtype=dtype).reshape(1, BOARD_SQUARES, 2)
        mr = torch.from_numpy(obs.my_rack[0:1].copy()).to(dev, dtype=dtype).reshape(1, ALPHABET_SIZE)
        un = torch.from_numpy(obs.unseen_counts[0:1].copy()).to(dev, dtype=dtype).reshape(1, ALPHABET_SIZE)
        sc = torch.from_numpy(obs.scalars[0:1, :6].copy()).to(dev, dtype=dtype).reshape(1, 6)

        with torch.amp.autocast(
            device_type=dev.type,
            dtype=q_pol.amp_dtype,
            enabled=q_pol.use_amp,
        ):
            b = 1
            my_score, opp_score, bag_size, opp_rack_sz, consec_zero, turn_num = (
                sc[:, 0], sc[:, 1], sc[:, 2], sc[:, 3], sc[:, 4], sc[:, 5]
            )
            global_feats = torch.stack(
                [
                    my_score / 400.0,
                    opp_score / 400.0,
                    (my_score - opp_score) / 100.0,
                    bag_size / 86.0,
                    (bag_size == 0).to(dtype),
                    (bag_size >= 7).to(dtype),
                    opp_rack_sz / 7.0,
                    mr.sum(dim=-1) / 7.0,
                    consec_zero / 6.0,
                    turn_num / 30.0,
                ],
                dim=-1,
            )
            cls_tok = q_net.cls_base.expand(b, -1, -1) + q_net.scalar_proj(global_feats).unsqueeze(1)
            cs_bits = ((cs.unsqueeze(-1) >> q_net.bit_shifts) & 1).to(dtype)
            cs_pop = cs_bits[:, :, :, 1:].sum(dim=-1) / 26.0
            sq_feats = torch.cat(
                [bb.unsqueeze(-1), (bt > 0).to(dtype).unsqueeze(-1), anc, csc / 30.0, cs_bits.reshape(b, BOARD_SQUARES, 54), cs_pop],
                dim=-1,
            )
            board_tok = (
                q_net.board_tile_emb(bt)
                + q_net.bonus_emb(q_net.bonus_types).unsqueeze(0)
                + q_net.row_emb(q_net.sq_rows).unsqueeze(0)
                + q_net.col_emb(q_net.sq_cols).unsqueeze(0)
                + q_net.sq_pos_emb
                + q_net.sq_feat_proj(sq_feats)
            )
            init_c = q_net.tile_init_counts.to(dtype).unsqueeze(0)
            t_score = q_net.tile_scores_norm.to(dtype).unsqueeze(0)
            tile_stats = torch.stack(
                [mr / 7.0, (mr > 0).to(dtype), (mr >= 2).to(dtype), un / init_c.clamp(min=1.0), un / 12.0, t_score, init_c / 12.0],
                dim=-1,
            )
            tile_tok = q_net.tile_token_emb.expand(b, -1, -1) + q_net.tile_stat_proj(tile_stats)
            x = torch.cat([cls_tok, board_tok, tile_tok], dim=1)

            n_blocks = len(q_net.blocks)
            tile_attn_flat: list[float] = [0.0] * (ALPHABET_SIZE * BOARD_SQUARES)
            for bi, blk in enumerate(q_net.blocks):
                if bi < n_blocks - 1:
                    x = blk(x)
                else:
                    # Explicit attention on last layer in FP32 to safely extract tile->board attention [27, 225]
                    with torch.amp.autocast(device_type=dev.type, enabled=False):
                        x32 = x.float()
                        s_len, d = x32.shape[1], x32.shape[2]
                        h32 = F.layer_norm(x32, blk.ln1.normalized_shape, blk.ln1.weight.float(), blk.ln1.bias.float(), blk.ln1.eps)
                        qkv = F.linear(h32, blk.qkv.weight.float(), blk.qkv.bias.float()).reshape(1, s_len, 3, blk.n_heads, blk.head_dim)
                        q_t = qkv[:, :, 0].permute(0, 2, 1, 3)
                        k_t = qkv[:, :, 1].permute(0, 2, 3, 1)
                        v_t = qkv[:, :, 2].permute(0, 2, 1, 3)
                        probs = F.softmax(torch.matmul(q_t, k_t) / math.sqrt(blk.head_dim), dim=-1)
                        tile_to_board = probs[0, :, 1 + BOARD_SQUARES :, 1 : 1 + BOARD_SQUARES].mean(dim=0)
                        tile_attn_flat = tile_to_board.cpu().numpy().reshape(-1).astype(np.float32).tolist()
                        attn_out = torch.matmul(probs, v_t).permute(0, 2, 1, 3).reshape(1, s_len, d)
                        x32 = x32 + F.linear(attn_out, blk.proj.weight.float(), blk.proj.bias.float())
                        h2 = F.layer_norm(x32, blk.ln2.normalized_shape, blk.ln2.weight.float(), blk.ln2.bias.float(), blk.ln2.eps)
                        ff = F.linear(F.gelu(F.linear(h2, blk.fc1.weight.float(), blk.fc1.bias.float())), blk.fc2.weight.float(), blk.fc2.bias.float())
                        x = (x32 + ff).to(dtype)

            trunk = q_net.trunk_ln(x)
            if q_net.spatial_aux_head is not None:
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    sq_f = trunk[:, 1 : 1 + BOARD_SQUARES, :].float()
                    sp_logits = F.linear(sq_f, q_net.spatial_aux_head.weight.float(), q_net.spatial_aux_head.bias.float())[0]
                    spatial_probs = torch.sigmoid(sp_logits).cpu().numpy().reshape(-1).astype(np.float32).tolist()
            else:
                spatial_probs = [0.0] * (BOARD_SQUARES * 4)

            lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
            n_moves = hi - lo
            if n_moves == 0:
                return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32), spatial_probs, tile_attn_flat, (time.perf_counter() - t0) * 1000.0

            cls_out = trunk[:, 0, :]
            sq_out = trunk[:, 1 : 1 + BOARD_SQUARES, :]
            tile_out = trunk[:, 1 + BOARD_SQUARES :, :]
            cls_h = q_net.q_cls_fc1(cls_out)
            sq_q = q_net.sq_q_proj(sq_out)
            tile_ctx = q_net.tile_ctx_proj(tile_out)
            sq_perim = q_net.sq_perim_proj(sq_out) if q_net.sq_perim_proj is not None else None
            board_empty = (bt == 0)
            cur_lead = (my_score - opp_score).float()

            m_env = torch.zeros((n_moves,), dtype=torch.long, device=dev)
            wdl_l, sp_p = q_net.score_moves_csr(
                cls_h,
                sq_q,
                tile_ctx,
                m_env,
                torch.from_numpy(csr.move_type[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.row[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.col[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.dir[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.tiles_length[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.tiles_played[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.tiles[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.tile_is_blank[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.score[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.leave_counts[lo:hi].copy()).to(dev),
                torch.from_numpy(csr.is_bingo[lo:hi].copy()).to(dev),
                cur_lead=cur_lead,
                sq_perim=sq_perim,
                board_empty=board_empty,
            )
        wdl_p = F.softmax(wdl_l.float(), dim=-1)
        q_wp = (wdl_p[:, 2] + 0.5 * wdl_p[:, 1]).cpu().numpy().astype(np.float32)
        q_sp = (sp_p.float() * 100.0).cpu().numpy().astype(np.float32)
        return q_wp, q_sp, spatial_probs, tile_attn_flat, (time.perf_counter() - t0) * 1000.0

    @torch.inference_mode()
    def _score_as_single_batch(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        move_indices: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run primary AS-a on explicit local `move_indices`; returns `(wdl [K,3], spread [K], opp_reply [K], ms)`."""
        t0 = time.perf_counter()
        k = len(move_indices)
        if k == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                0.0,
            )
        lo = int(csr.move_offsets[0])
        flat_idx = lo + np.asarray(move_indices, dtype=np.int64)
        parent_ci = np.zeros((k,), dtype=np.int32)
        as_v = self.as_single._pool.compute(
            pre_board_tiles=obs.board_tiles[0:1].reshape(1, BOARD_SQUARES),
            pre_board_is_blank=obs.board_is_blank[0:1].reshape(1, BOARD_SQUARES),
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
        un_after = np.repeat(obs.unseen_counts[0:1], k, axis=0).copy()
        mt_arr = csr.move_type[flat_idx]
        lv_arr = csr.leave_counts[flat_idx]
        ex_m = mt_arr == 1
        if np.any(ex_m):
            returned = obs.my_rack[0:1].astype(np.int16) - lv_arr[ex_m].astype(np.int16)
            un_after[ex_m] = np.clip(un_after[ex_m].astype(np.int16) + returned, 0, 255).astype(np.uint8)
        pre_sc = np.repeat(obs.scalars[0:1, :6], k, axis=0)

        dev = self.as_single.device
        model = self.as_single.as_model
        bt_t = torch.from_numpy(as_v.board_tiles.copy()).to(dev)
        bb_t = torch.from_numpy(as_v.board_is_blank.copy()).to(dev)
        cs_t = torch.from_numpy(as_v.cross_sets.copy()).to(dev)
        csc_t = torch.from_numpy(as_v.cross_scores.copy()).to(dev)
        anc_t = torch.from_numpy(as_v.anchors.copy()).to(dev)
        np_t = torch.from_numpy(as_v.newly_placed.copy()).to(dev)
        lv_t = torch.from_numpy(lv_arr.copy()).to(dev)
        un_t = torch.from_numpy(un_after).to(dev)
        sc_t = torch.from_numpy(pre_sc.copy()).to(dev)
        mt_t = torch.from_numpy(mt_arr.copy()).to(dev)
        ms_t = torch.from_numpy(csr.score[flat_idx].copy()).to(dev)
        tp_t = torch.from_numpy(csr.tiles_played[flat_idx].copy()).to(dev)
        bg_t = torch.from_numpy(csr.is_bingo[flat_idx].copy()).to(dev)

        with torch.amp.autocast(
            device_type=dev.type,
            dtype=self.as_single.amp_dtype,
            enabled=self.as_single.use_amp,
        ):
            wdl_l, sp_p, opp_p = model(
                bt_t, bb_t, cs_t, csc_t, anc_t, np_t, lv_t, un_t, sc_t, mt_t, ms_t, tp_t, bg_t
            )
        wdl_p = F.softmax(wdl_l.float(), dim=-1).cpu().numpy().astype(np.float32)
        sp_pts = (sp_p.float() * 100.0).cpu().numpy().astype(np.float32)
        opp_pts = (
            (opp_p.float() * 50.0).cpu().numpy().astype(np.float32)
            if opp_p is not None
            else np.full((k,), 32.0, dtype=np.float32)
        )
        return wdl_p, sp_pts, opp_pts, (time.perf_counter() - t0) * 1000.0

    def _build_candidate_dict(
        self,
        obs: ObsView,
        csr: CSRMovesView,
        m_idx: int,
        *,
        wdl: np.ndarray,
        model_spread: float,
        opp_reply: float,
        q_wp: float,
        q_sp: float,
        q_rank: int,
        as_rank: int,
        wp_override: float | None = None,
        spread_override: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lo = int(csr.move_offsets[0])
        g = lo + m_idx
        cur_lead = int(obs.my_score[0]) - int(obs.opp_score[0])
        sc = int(csr.score[g])
        model_wp = float(wdl[2] + 0.5 * wdl[1])
        wp = float(wp_override) if wp_override is not None else model_wp
        sp = float(spread_override) if spread_override is not None else float(model_spread)
        lv = csr.leave_counts[g].astype(np.int32)
        d: dict[str, Any] = {
            "moveIdx": int(m_idx),
            "moveStr": _format_csr_move(obs.board_tiles[0], csr, g),
            "moveType": int(csr.move_type[g]),
            "row": int(csr.row[g]),
            "col": int(csr.col[g]),
            "dir": int(csr.dir[g]),
            "tilesLength": int(csr.tiles_length[g]),
            "tilesPlayed": int(csr.tiles_played[g]),
            "tiles": csr.tiles[g].astype(np.int32).tolist(),
            "tileIsBlank": csr.tile_is_blank[g].astype(np.int32).tolist(),
            "score": sc,
            "leaveCounts": lv.tolist(),
            "leaveStr": _counts_to_display_rack(lv),
            "isBingo": bool(int(csr.is_bingo[g]) != 0),
            "wp": wp,
            "wdl": [float(wdl[0]), float(wdl[1]), float(wdl[2])],
            "spread": sp,
            "deltaSpread": sp - float(cur_lead + sc),
            "modelWp": model_wp,
            "modelSpread": float(model_spread),
            "oppReplyScore": float(opp_reply),
            "rankScore": _compute_rank_score_scalar(wp, sp),
            "qRank": int(q_rank),
            "asRank": int(as_rank),
            "qWp": float(q_wp),
            "qSpread": float(q_sp),
        }
        if extra:
            d.update(extra)
        return d

    def eval_position_instant(
        self,
        vec: VecGameEnv,
        obs: ObsView,
        csr: CSRMovesView,
        *,
        max_candidates_return: int = 8,
        force_include_move_idx: int | None = None,
    ) -> dict[str, Any]:
        """Single-pass Q -> AS-a + exact bag==0 solve (matching `worker.ts` Instant mode)."""
        t0 = time.perf_counter()
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        n_moves = hi - lo
        q_wp, q_sp, spatial_probs, tile_attn, q_ms = self._q_interpretability_and_scores(obs, csr)
        if n_moves == 0:
            return {
                "candidates": [],
                "bestMove": None,
                "playedMove": None,
                "greedyMove": None,
                "spatialProbs": spatial_probs,
                "tileToBoardAttn": tile_attn,
                "exactSolve": None,
                "qOverriddenByAs": False,
                "backend": self.backend,
                "latencyMs": (time.perf_counter() - t0) * 1000.0,
                "qLatencyMs": q_ms,
                "asLatencyMs": 0.0,
                "numLegalMoves": 0,
                "rackBeliefProbs": None,
            }

        bag_sz = int(obs.bag_size[0])
        lead_now = int(obs.my_score[0]) - int(obs.opp_score[0])
        q_rank_sc = compute_rank_score_from_wp(
            torch.from_numpy(q_wp), torch.from_numpy(q_sp / 100.0)
        ).numpy()
        q_order = np.argsort(-q_rank_sc).tolist()
        q_rank_map = {int(m): r + 1 for r, m in enumerate(q_order)}

        # Deduplicate vertical empty-board mirrors, select top-16 + greedy + played
        dedup_order = _dedup_opening_mirrors(obs, csr, q_order, force_include_move_idx)
        greedy_idx = int(np.argmax(csr.score[lo:hi]))
        cand_set: list[int] = list(dedup_order[:16])
        for extra_i in (greedy_idx, force_include_move_idx):
            if extra_i is not None and 0 <= extra_i < n_moves and extra_i not in cand_set:
                cand_set.append(int(extra_i))

        # Exact bag==0 endgame solve (only report exact solves in Instant mode, matching worker.ts)
        exact_solve: dict[str, Any] | None = None
        if bag_sz == 0:
            eff_pl0 = min(24, int(obs.my_rack[0].sum()) + int(obs.opp_rack_size[0]) + 5)
            b_idx, b_sp, b_dep = vec.solve_endgame(
                plies=15, movegen_budget=self.search_fast.cfg.eg_movegen_budget, first_win=False
            )
            if int(b_idx[0]) >= 0 and int(b_dep[0]) >= 2:
                eg_idx = int(b_idx[0])
                is_ex = int(b_dep[0]) >= eff_pl0
                if is_ex:
                    if eg_idx not in cand_set and 0 <= eg_idx < n_moves:
                        cand_set.append(eg_idx)
                    final_sp = int(lead_now + int(b_sp[0]))
                    exact_solve = {
                        "moveIdx": eg_idx,
                        "moveStr": _format_csr_move(obs.board_tiles[0], csr, lo + eg_idx),
                        "spreadDelta": int(b_sp[0]),
                        "finalSpread": final_sp,
                        "depth": int(b_dep[0]),
                        "isExact": True,
                        "pv": "",
                    }
                    if force_include_move_idx is not None and force_include_move_idx == eg_idx:
                        exact_solve["actualValid"] = True
                        exact_solve["actualFinalSpread"] = final_sp

        wdl_arr, sp_arr, opp_arr, as_ms = self._score_as_single_batch(obs, csr, cand_set)
        wp_arr = wdl_arr[:, 2] + 0.5 * wdl_arr[:, 1]
        r_sc = compute_rank_score_from_wp(
            torch.from_numpy(wp_arr), torch.from_numpy(sp_arr / 100.0)
        ).numpy()
        as_ord = np.argsort(-r_sc).tolist()
        as_rank_map = {cand_set[i]: r + 1 for r, i in enumerate(as_ord)}

        cand_dicts: dict[int, dict[str, Any]] = {}
        for i, m_idx in enumerate(cand_set):
            extra: dict[str, Any] = {}
            wp_ov: float | None = None
            sp_ov: float | None = None
            if exact_solve is not None and exact_solve["isExact"] and m_idx == exact_solve["moveIdx"]:
                fs = float(exact_solve["finalSpread"])
                wp_ov = 1.0 if fs > 0 else (0.0 if fs < 0 else 0.5)
                sp_ov = fs
                extra["isExactSolve"] = True
                extra["solveDepth"] = exact_solve["depth"]
            cand_dicts[m_idx] = self._build_candidate_dict(
                obs,
                csr,
                m_idx,
                wdl=wdl_arr[i],
                model_spread=float(sp_arr[i]),
                opp_reply=float(opp_arr[i]),
                q_wp=float(q_wp[m_idx]),
                q_sp=float(q_sp[m_idx]),
                q_rank=q_rank_map.get(m_idx, 1),
                as_rank=as_rank_map[m_idx],
                wp_override=wp_ov,
                spread_override=sp_ov,
                extra=extra or None,
            )

        ranked_ids = [cand_set[i] for i in as_ord]
        if exact_solve is not None and exact_solve["isExact"] and exact_solve["moveIdx"] in cand_dicts:
            eg_m = exact_solve["moveIdx"]
            ranked_ids = [eg_m] + [m for m in ranked_ids if m != eg_m]

        top_cands = [cand_dicts[m] for m in ranked_ids[:max_candidates_return]]
        top_ids = {c["moveIdx"] for c in top_cands}
        played_move = cand_dicts.get(force_include_move_idx) if force_include_move_idx is not None else None
        if played_move is not None and played_move["moveIdx"] not in top_ids:
            top_cands.append(played_move)
        best_move = top_cands[0] if top_cands else None
        greedy_move = cand_dicts.get(greedy_idx)
        q_top1 = dedup_order[0] if dedup_order else 0
        q_overridden = bool(best_move is not None and best_move["moveIdx"] != q_top1)

        return {
            "candidates": top_cands,
            "bestMove": best_move,
            "playedMove": played_move,
            "greedyMove": greedy_move,
            "spatialProbs": spatial_probs,
            "tileToBoardAttn": tile_attn,
            "exactSolve": exact_solve,
            "qOverriddenByAs": q_overridden,
            "backend": self.backend,
            "latencyMs": (time.perf_counter() - t0) * 1000.0,
            "qLatencyMs": q_ms,
            "asLatencyMs": as_ms,
            "numLegalMoves": n_moves,
            "rackBeliefProbs": None,
        }

    def infer_belief_with_ui(
        self,
        obs: ObsView,
        prev_opp_cgp: str | None,
        prev_opp_turn: int,
        prev_opp_board: np.ndarray | None,
        last_opp_move: PublicOppMove | None,
        last_opp_score: int,
        opp_hist_array: np.ndarray,
        last_opp_move_str: str,
        seed: int,
    ) -> tuple[RackPosterior | None, dict[str, Any] | None]:
        """Run rack belief (`Belief v2/v5` or stateless `ZeroPriorLogitBMAInferrer`) and compute UI summary."""
        if prev_opp_cgp is None or prev_opp_board is None or last_opp_move is None:
            return None, None
        bag_sz = int(obs.bag_size[0])
        opp_rs = int(obs.opp_rack_size[0])
        if opp_rs <= 0:
            return None, None

        t0 = time.perf_counter()
        bma_diag: dict[str, Any] = {}
        if self.logit_bma_inferrer is not None:
            if bag_sz < self.logit_bma_inferrer.min_bag or bag_sz > self.logit_bma_inferrer.max_bag:
                return None, None
            self._prev_vec.load_cgp(prev_opp_cgp, slot=0, turn_number=prev_opp_turn)
            opp_post = self.logit_bma_inferrer.infer(
                self._prev_vec,
                last_opp_move,
                obs.unseen_counts[0],
                bag_sz,
                np.random.default_rng(seed),
                out_diagnostics=bma_diag,
            )
            eff_eps = float(self.logit_bma_inferrer.defensive_eps)
            used_cf_q = True
        elif self.belief_pol is not None:
            if bag_sz < self.belief_pol.min_bag or bag_sz > self.belief_pol.max_bag:
                return None, None
            if hasattr(self.belief_pol, "reset"):
                self.belief_pol.reset()
            self._prev_vec.load_cgp(prev_opp_cgp, slot=0, turn_number=prev_opp_turn)
            opp_post = self.belief_pol.infer(
                obs,
                self._prev_vec,
                prev_opp_board,
                last_opp_move,
                int(last_opp_score),
                opp_hist_array,
                np.random.default_rng(seed),
            )
            eff_eps = float(self.belief_pol.defensive_eps)
            used_cf_q = bool(self.belief_pol.model.config.use_cf)
        else:
            return None, None
        if opp_post is None or opp_post.opp_leaves.shape[0] == 0:
            return None, None

        unseen = obs.unseen_counts[0].astype(np.int32)
        u_tot = int(unseen.sum())
        leaves = opp_post.opp_leaves.astype(np.int32)  # [N, 27]
        exch = opp_post.opp_exchanged.astype(np.int32) if opp_post.opp_exchanged is not None else None
        n_p = leaves.shape[0]
        w = opp_post.weights.astype(np.float64)
        w = w / max(float(w.sum()), 1e-12)

        k_keep = int(leaves[0].sum())
        k_exch = int(exch[0].sum()) if exch is not None else 0
        n_draw = max(0, opp_rs - k_keep)

        keep_probs = [float(np.sum(w * (leaves[:, t] >= 1))) for t in range(ALPHABET_SIZE)]
        unif_hold_probs = [_hypergeom_at_least(u_tot, int(unseen[t]), opp_rs, 1) for t in range(ALPHABET_SIZE)]

        # Compute exact P(opp holds >= c copies of tile t) across particles
        hold_probs = [0.0] * ALPHABET_SIZE
        copy_candidates: list[dict[str, Any]] = []
        # Deduplicate identical (leave, exch) pairs for ultra-fast exact marginalization
        if exch is not None:
            keys = np.concatenate([leaves, exch], axis=1)
        else:
            keys = leaves
        uniq_rows, inv_idx = np.unique(keys, axis=0, return_inverse=True)
        uniq_w = np.bincount(inv_idx, weights=w, minlength=uniq_rows.shape[0])

        for t in range(ALPHABET_SIZE):
            u_t = int(unseen[t])
            if u_t <= 0:
                continue
            max_c = min(u_t, opp_rs)
            for c in range(1, max_c + 1):
                p_c = 0.0
                for ri in range(uniq_rows.shape[0]):
                    wi = float(uniq_w[ri])
                    if wi <= 0.0:
                        continue
                    lv_row = uniq_rows[ri, :ALPHABET_SIZE]
                    ex_row = uniq_rows[ri, ALPHABET_SIZE:] if exch is not None else None
                    l_t = int(lv_row[t])
                    if l_t >= c:
                        p_c += wi
                        continue
                    if n_draw <= 0:
                        continue
                    e_t = int(ex_row[t]) if ex_row is not None else 0
                    rem_t = u_t - l_t - e_t
                    rem_tot = u_tot - k_keep - (int(ex_row.sum()) if ex_row is not None else 0)
                    p_c += wi * _hypergeom_at_least(rem_tot, rem_t, n_draw, c - l_t)
                if c == 1:
                    hold_probs[t] = float(max(0.0, min(1.0, p_c)))
                copy_candidates.append(
                    {
                        "tile": t,
                        "ch": LETTER_CHARS[t],
                        "prob": float(max(0.0, min(1.0, p_c))),
                        "uniformProb": _hypergeom_at_least(u_tot, u_t, opp_rs, c),
                        "copyIndex": c,
                    }
                )

        copy_candidates.sort(key=lambda x: (-x["prob"], -x["uniformProb"], x["tile"], x["copyIndex"]))
        predicted_rack = copy_candidates[:opp_rs]

        # Top kept leaves
        uniq_lv, inv_lv = np.unique(leaves, axis=0, return_inverse=True)
        lv_w = np.bincount(inv_lv, weights=w, minlength=uniq_lv.shape[0])
        top_ord = np.argsort(-lv_w)[:6]
        top_leaves = [
            {
                "rackStr": _counts_to_display_rack(uniq_lv[idx]) or "(empty)",
                "prob": float(lv_w[idx]),
            }
            for idx in top_ord
            if lv_w[idx] > 1e-4
        ]

        ui_belief = {
            "holdProbs": hold_probs,
            "keepProbs": keep_probs,
            "uniformHoldProbs": unif_hold_probs,
            "predictedRack": predicted_rack,
            "topLeaves": top_leaves,
            "unifGateProb": eff_eps,
            "kKeep": k_keep,
            "kExch": k_exch,
            "oppRackSize": opp_rs,
            "lastOppMoveStr": last_opp_move_str,
            "usedCounterfactualQ": used_cf_q,
            "beliefMode": "logit_bma" if self.logit_bma_inferrer is not None else "neural",
            "effectiveBeta": bma_diag.get("effective_beta"),
            "exactEnum": bma_diag.get("exact_enum"),
            "latencyMs": (time.perf_counter() - t0) * 1000.0,
        }
        return opp_post, ui_belief

    @torch.inference_mode()
    def compute_attribution(
        self,
        obs: ObsView,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Exact counterfactual Leave / Board attribution matching `worker.ts` lines 5222–5327."""
        t0 = time.perf_counter()
        k = len(candidates)
        if k == 0:
            return {"attributions": [], "latencyMs": 0.0}
        b = k + 1
        cur_lead = int(obs.my_score[0]) - int(obs.opp_score[0])
        rack_total = int(obs.my_rack[0].sum())

        bt = np.repeat(obs.board_tiles[0:1], b, axis=0)
        bb = np.repeat(obs.board_is_blank[0:1], b, axis=0)
        cs = np.repeat(obs.cross_sets[0:1], b, axis=0)
        csc = np.repeat(obs.cross_scores[0:1], b, axis=0)
        anc = np.repeat(obs.anchors[0:1], b, axis=0)
        np_arr = np.zeros((b, BOARD_SQUARES), dtype=np.uint8)
        lv = np.zeros((b, ALPHABET_SIZE), dtype=np.uint8)
        un = np.repeat(obs.unseen_counts[0:1], b, axis=0).copy()
        sc = np.repeat(obs.scalars[0:1, :6], b, axis=0)
        mt = np.zeros((b,), dtype=np.uint8)
        ms = np.zeros((b,), dtype=np.int32)
        tp = np.zeros((b,), dtype=np.uint8)
        bg = np.zeros((b,), dtype=np.uint8)

        my_rack_0 = obs.my_rack[0].astype(np.int16)
        for i, c in enumerate(candidates):
            lc = np.asarray(c["leaveCounts"], dtype=np.uint8).reshape(ALPHABET_SIZE)
            lv[i] = lc
            if int(c["moveType"]) == 1:
                returned = my_rack_0 - lc.astype(np.int16)
                un[i] = np.clip(un[i].astype(np.int16) + returned, 0, 255).astype(np.uint8)
            mt[i] = int(c["moveType"])
            ms[i] = 0
            tp[i] = int(c["tilesPlayed"])
            bg[i] = 0
        mt[k] = 0
        ms[k] = 0
        tp[k] = max(1, rack_total)
        bg[k] = 0

        dev = self.as_single.device
        with torch.amp.autocast(
            device_type=dev.type,
            dtype=self.as_single.amp_dtype,
            enabled=self.as_single.use_amp,
        ):
            _, sp_p, _ = self.as_single.as_model(
                torch.from_numpy(bt).to(dev),
                torch.from_numpy(bb).to(dev),
                torch.from_numpy(cs).to(dev),
                torch.from_numpy(csc).to(dev),
                torch.from_numpy(anc).to(dev),
                torch.from_numpy(np_arr).to(dev),
                torch.from_numpy(lv).to(dev),
                torch.from_numpy(un).to(dev),
                torch.from_numpy(sc).to(dev),
                torch.from_numpy(mt).to(dev),
                torch.from_numpy(ms).to(dev),
                torch.from_numpy(tp).to(dev),
                torch.from_numpy(bg).to(dev),
            )
        # Delta spread = sp_pred * 100 - cur_lead (since ms == 0!)
        cf_delta = (sp_p.float() * 100.0).cpu().numpy() - float(cur_lead)
        tempo_base = float(cf_delta[k])

        attrs: list[dict[str, Any]] = []
        for i, c in enumerate(candidates):
            v_pre = float(cf_delta[i])
            model_delta = float(c["modelSpread"]) - float(cur_lead + int(c["score"]))
            leave_val = v_pre - tempo_base
            board_val = (model_delta - v_pre) if int(c["moveType"]) == 0 else 0.0
            attrs.append(
                {
                    "moveIdx": int(c["moveIdx"]),
                    "leaveVal": leave_val,
                    "boardVal": board_val,
                    "tempoBase": tempo_base,
                }
            )
        return {"attributions": attrs, "latencyMs": (time.perf_counter() - t0) * 1000.0}

    def run_search(
        self,
        vec: VecGameEnv,
        obs: ObsView,
        csr: CSRMovesView,
        *,
        tier: str,
        opp_post: RackPosterior | None,
        ui_belief: dict[str, Any] | None,
        force_include_move_idx: int | None,
        skip_early_gap_exit: bool,
        cancel_event: threading.Event,
        progress_cb: Callable[[str, str, int, int, float], None] | None,
    ) -> dict[str, Any]:
        """Run literal Full `v1.1` (`tier=='full'`) or Quick (`tier=='fast'`) search and return full `PositionEval`."""
        t0 = time.perf_counter()
        search_pol = self.search_full if tier == "full" else self.search_fast
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        n_moves = hi - lo

        # First compute Q interpretability + base Q scores for UI overlays
        q_wp, q_sp, spatial_probs, tile_attn, q_ms = self._q_interpretability_and_scores(obs, csr)
        q_order = np.argsort(-q_wp).tolist()
        q_rank_map = {int(m): r + 1 for r, m in enumerate(q_order)}

        def _wrapped_progress(stage: str, detail: str, done: int, total: int) -> None:
            if progress_cb is not None:
                progress_cb(stage, detail, done, total, (time.perf_counter() - t0) * 1000.0)

        details: dict[str, Any] = {}
        det_seed = (
            int(obs.my_score[0]) * 1000003
            + int(obs.opp_score[0]) * 9176
            + int(obs.bag_size[0]) * 131
            + int(obs.turn_number[0]) * 17
            + 20261220
        ) & 0x7FFFFFFF
        chosen = search_pol.choose_move(
            vec,
            obs,
            csr,
            det_seed=det_seed,
            opp_posterior=opp_post,
            cancel_event=cancel_event,
            progress_cb=_wrapped_progress,
            skip_early_gap_exit=skip_early_gap_exit,
            force_include_move_idx=force_include_move_idx,
            out_details=details,
        )

        mode = str(details.get("mode", "early_exit"))
        stage1_locs = details.get("stage1_locs")
        stage1_wp = details.get("stage1_wp")
        stage1_sp = details.get("stage1_sp")
        stage1_map: dict[int, tuple[float, float, int]] = {}
        if stage1_locs is not None and stage1_wp is not None and stage1_sp is not None:
            for r_i in range(len(stage1_locs)):
                stage1_map[int(stage1_locs[r_i])] = (float(stage1_wp[r_i]), float(stage1_sp[r_i]), r_i + 1)

        as_top1_idx = int(stage1_locs[0]) if (stage1_locs is not None and len(stage1_locs) > 0) else chosen
        as_top1_str = _format_csr_move(obs.board_tiles[0], csr, lo + as_top1_idx) if n_moves > 0 else ""
        greedy_idx = int(np.argmax(csr.score[lo:hi])) if n_moves > 0 else 0

        # Build candidate list to return to UI (top searched + played + greedy)
        ordered_cands: list[tuple[int, float | None, float | None, dict[str, Any]]] = []
        exact_solve_ui: dict[str, Any] | None = None

        if mode in ("exact_bag0", "depth_bag0") and "exact_solve" in details:
            es = details["exact_solve"]
            eg_m = int(es["move_idx"])
            fs = float(es["final_spread"])
            is_ex = bool(es["is_exact"])
            exact_solve_ui = {
                "moveIdx": eg_m,
                "moveStr": _format_csr_move(obs.board_tiles[0], csr, lo + eg_m),
                "spreadDelta": int(es["spread_delta"]),
                "finalSpread": int(es["final_spread"]),
                "depth": int(es["depth"]),
                "isExact": is_ex,
                "pv": "",
            }
            eg_wp = (1.0 if fs > 0 else (0.0 if fs < 0 else 0.5)) if is_ex else None
            ordered_cands.append(
                (
                    eg_m,
                    eg_wp,
                    fs if is_ex else None,
                    {"isExactSolve": is_ex, "solveDepth": int(es["depth"]), "searchRank": 1, "searchUnit": "exact"},
                )
            )
            for m_i in q_order[:8]:
                if m_i != eg_m:
                    ordered_cands.append((int(m_i), None, None, {}))
        elif mode in ("exact_bag1", "exact_bag2") and "exact_bag_out" in details:
            eb = details["exact_bag_out"]
            eb_locs = eb["cand_locals"]
            eb_wps = eb["exact_wp"]
            eb_worlds = int(eb["worlds"])
            eb_items = []
            for idx in range(len(eb_locs)):
                m_i = int(eb_locs[idx])
                ew = float(eb_wps[idx])
                is_solved = ew >= 0.0
                p_wp = stage1_map[m_i][0] if m_i in stage1_map else float(q_wp[m_i])
                eb_items.append((1 if is_solved else 0, ew if is_solved else p_wp, p_wp, is_solved, m_i))
            eb_items.sort(key=lambda x: (-x[0], -x[1], -x[2]))
            for rk, (_, val_w, _, is_solved, m_i) in enumerate(eb_items[:12]):
                ordered_cands.append(
                    (
                        m_i,
                        val_w if is_solved else None,
                        None,
                        (
                            {"searchRank": rk + 1, "searchWorlds": eb_worlds, "searchUnit": "exact"}
                            if is_solved
                            else {"searchRank": rk + 1}
                        ),
                    )
                )
        elif mode in ("late_peg", "midgame_crn") and "searched_locs" in details:
            s_locs = details["searched_locs"]
            f_val = details["final_post_val"]
            f_se = details["final_se"]
            f_w = details["final_worlds"]
            f_tier = details["cand_stage_tier"]
            use_sp = bool(details.get("use_spread", False))
            items = []
            for i in range(len(s_locs)):
                m_i = int(s_locs[i])
                p_wp = stage1_map[m_i][0] if m_i in stage1_map else float(q_wp[m_i])
                items.append((int(f_tier[i]), float(f_val[i]), p_wp, i, m_i))
            items.sort(key=lambda x: (-x[0], -x[1], -x[2]))
            for rk, (_, pv, _, orig_i, m_i) in enumerate(items[:12]):
                wp_ov = None if use_sp else max(0.0, min(1.0, pv))
                sp_ov = pv * 100.0 if use_sp else None
                se_v = float(f_se[orig_i]) * (100.0 if use_sp else 1.0)
                ordered_cands.append(
                    (
                        m_i,
                        wp_ov,
                        sp_ov,
                        {
                            "searchRank": rk + 1,
                            "searchWorlds": int(f_w[orig_i]),
                            "searchSe": se_v,
                            "searchUnit": "spread" if use_sp else "wp",
                        },
                    )
                )
        else:
            # early_exit -> Stage 1 order
            if stage1_locs is not None:
                for rk, m_i in enumerate(stage1_locs[:12]):
                    ordered_cands.append((int(m_i), float(stage1_wp[rk]), float(stage1_sp[rk]), {"searchRank": rk + 1}))
            elif n_moves > 0:
                ordered_cands.append((chosen, float(q_wp[chosen]), float(q_sp[chosen]), {"searchRank": 1}))

        # Ensure chosen, force_include_move_idx, and greedy_idx are present for scoring/display
        present_ids = [x[0] for x in ordered_cands]
        for must_id in (chosen, force_include_move_idx, greedy_idx):
            if must_id is not None and 0 <= must_id < n_moves and must_id not in present_ids:
                ordered_cands.append((int(must_id), None, None, {}))
                present_ids.append(int(must_id))

        # Deduplicate empty-board opening mirrors for display while preserving chosen & played
        dedup_ids = _dedup_opening_mirrors(
            obs,
            csr,
            present_ids,
            force_include_move_idx=force_include_move_idx,
            chosen_move_idx=chosen,
        )
        dedup_set = set(dedup_ids)
        if chosen in present_ids:
            dedup_set.add(chosen)
        display_cands = [x for x in ordered_cands if x[0] in dedup_set]
        # Guarantee `chosen` is rank 0 if present
        display_cands.sort(key=lambda x: (0 if x[0] == chosen else 1))
        # Also score `force_include_move_idx` if its mirror was deduplicated, so `playedMove` is always populated
        score_cands = list(display_cands)
        if (
            force_include_move_idx is not None
            and 0 <= force_include_move_idx < n_moves
            and not any(x[0] == force_include_move_idx for x in score_cands)
        ):
            match_oc = next((x for x in ordered_cands if x[0] == force_include_move_idx), None)
            score_cands.append(match_oc if match_oc is not None else (int(force_include_move_idx), None, None, {}))

        score_ids = [x[0] for x in score_cands]
        wdl_arr, sp_arr, opp_arr, as_ms = self._score_as_single_batch(obs, csr, score_ids)

        cand_dicts: dict[int, dict[str, Any]] = {}
        final_list: list[dict[str, Any]] = []
        for i, (m_i, wp_ov, sp_ov, extra) in enumerate(score_cands):
            s1_wp, s1_sp, s1_rk = stage1_map.get(
                m_i, (float(wdl_arr[i, 2] + 0.5 * wdl_arr[i, 1]), float(sp_arr[i]), i + 1)
            )
            # Keep Stage-1 ens3+TTA prior in modelWp/modelSpread when available!
            wdl_use = wdl_arr[i].copy()
            if m_i in stage1_map:
                # Re-center WDL win/loss smoothly around Stage-1 ensemble WP for consistent display
                draw_p = float(wdl_use[1])
                win_p = max(0.0, min(1.0 - draw_p, s1_wp - 0.5 * draw_p))
                loss_p = max(0.0, 1.0 - win_p - draw_p)
                wdl_use = np.array([loss_p, draw_p, win_p], dtype=np.float32)
            c_dict = self._build_candidate_dict(
                obs,
                csr,
                m_i,
                wdl=wdl_use,
                model_spread=s1_sp,
                opp_reply=float(opp_arr[i]),
                q_wp=float(q_wp[m_i]),
                q_sp=float(q_sp[m_i]),
                q_rank=q_rank_map.get(m_i, 1),
                as_rank=s1_rk,
                wp_override=wp_ov,
                spread_override=sp_ov,
                extra=extra or None,
            )
            cand_dicts[m_i] = c_dict
            if m_i in dedup_set and len(final_list) < 10:
                final_list.append(c_dict)

        if force_include_move_idx is not None and force_include_move_idx in dedup_set and force_include_move_idx in cand_dicts:
            if not any(c["moveIdx"] == force_include_move_idx for c in final_list):
                final_list.append(cand_dicts[force_include_move_idx])

        ens_size = (1 + len(self.as_ens3.extra_as_models)) if tier == "full" else 1
        summary = {
            "tier": tier,
            "mode": mode,
            "candidatesSearched": int(len(details["searched_locs"])) if "searched_locs" in details else (int(len(details["exact_bag_out"]["cand_locals"])) if "exact_bag_out" in details else len(final_list)),
            "worldsEvaluated": int(details.get("worlds_evaluated", 0)),
            "finalistWorlds": int(details.get("finalist_worlds", details.get("exact_bag_out", {}).get("worlds", 0))),
            "usedBelief": bool(details.get("used_belief", opp_post is not None)),
            "usedSpreadMode": bool(details.get("use_spread", False)),
            "usedTta": bool(tier == "full" and self.as_ens3.tta_transpose),
            "ensembleSize": ens_size,
            "scoredAllLegal": bool(details.get("all_legal_peg", False)),
            "stagesRun": int(details.get("stages_run", 1)),
            "usedCachedVLeaf": bool(details.get("used_cached_vleaf", False)),
            "usedRolloutAs": bool(details.get("used_rollout_as", False)),
            "adaptiveHalved": bool(details.get("adaptive_halved", False)),
            "stageTimingsMs": details.get("stage_timings_ms", {}),
            "flippedFromAs": bool(chosen != as_top1_idx),
            "asTop1MoveStr": as_top1_str,
            "latencyMs": (time.perf_counter() - t0) * 1000.0,
        }

        return {
            "candidates": final_list,
            "bestMove": cand_dicts.get(chosen) or (final_list[0] if final_list else None),
            "playedMove": cand_dicts.get(force_include_move_idx) if force_include_move_idx is not None else None,
            "greedyMove": cand_dicts.get(greedy_idx),
            "spatialProbs": spatial_probs,
            "tileToBoardAttn": tile_attn,
            "exactSolve": exact_solve_ui,
            "qOverriddenByAs": bool(final_list and final_list[0]["moveIdx"] != (q_order[0] if q_order else 0)),
            "backend": self.backend,
            "latencyMs": (time.perf_counter() - t0) * 1000.0,
            "qLatencyMs": q_ms,
            "asLatencyMs": as_ms,
            "numLegalMoves": n_moves,
            "rackBeliefProbs": ui_belief["holdProbs"] if ui_belief is not None else None,
            "searchSummary": summary,
        }

    # ------------------------------------------------------------------
    # GCG Parser & Streaming Full-Game Analyzer
    # ------------------------------------------------------------------

    def _parse_gcg_raw(self, gcg_text: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        p1_nick, p1_name = "Player1", "Player 1"
        p2_nick, p2_name = "Player2", "Player 2"
        title, description, lexicon = "", "", self.lexicon
        header_lines: list[str] = []
        raw_events: list[dict[str, Any]] = []
        pending_note = ""

        for raw in gcg_text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#player1 "):
                parts = line.split(None, 2)
                p1_nick = parts[1] if len(parts) >= 2 else p1_nick
                p1_name = parts[2] if len(parts) >= 3 else p1_nick
                header_lines.append(line)
                continue
            if line.startswith("#player2 "):
                parts = line.split(None, 2)
                p2_nick = parts[1] if len(parts) >= 2 else p2_nick
                p2_name = parts[2] if len(parts) >= 3 else p2_nick
                header_lines.append(line)
                continue
            if line.startswith("#title "):
                title = line[7:].strip()
                header_lines.append(line)
                continue
            if line.startswith("#description "):
                description = line[13:].strip()
                header_lines.append(line)
                continue
            if line.startswith("#lexicon "):
                lexicon = line[9:].strip()
                header_lines.append(line)
                continue
            if line.startswith("#note "):
                note_txt = line[6:].strip()
                if raw_events:
                    raw_events[-1]["note"] = (raw_events[-1]["note"] + " " + note_txt).strip()
                else:
                    pending_note = (pending_note + " " + note_txt).strip()
                continue
            if line.startswith("#"):
                continue
            if not line.startswith(">"):
                continue

            colon = line.find(":")
            if colon < 0:
                continue
            nick = line[1:colon].strip()
            rest = line[colon + 1 :].strip().split()
            if not rest:
                continue
            p_idx = 0 if nick == p1_nick else 1

            ev_idx = len(raw_events)
            # End-of-game rack bonus / penalty: `>Nick: (XYZ) +10 420`
            if rest[0].startswith("("):
                sc = int(rest[1]) if len(rest) >= 2 else 0
                cum = int(rest[2]) if len(rest) >= 3 else 0
                raw_events.append(
                    {
                        "index": ev_idx,
                        "type": "end_rack_points" if sc >= 0 else "end_rack_penalty",
                        "playerIndex": p_idx,
                        "rack": "",
                        "cgpMove": rest[0],
                        "score": sc,
                        "cumScore": cum,
                        "scoreAdj": sc,
                        "note": "",
                        "raw_line": line,
                        "is_playable": False,
                    }
                )
                continue

            rack = rest[0]
            tok1 = rest[1] if len(rest) >= 2 else ""
            if tok1 == "--":
                sc = int(rest[2]) if len(rest) >= 3 else 0
                cum = int(rest[3]) if len(rest) >= 4 else 0
                raw_events.append(
                    {
                        "index": ev_idx,
                        "type": "phony_returned",
                        "playerIndex": p_idx,
                        "rack": rack,
                        "cgpMove": "--",
                        "score": sc,
                        "cumScore": cum,
                        "scoreAdj": sc,
                        "note": "",
                        "raw_line": line,
                        "is_playable": False,
                    }
                )
                continue
            if tok1.startswith("("):
                sc = int(rest[2]) if len(rest) >= 3 else 0
                cum = int(rest[3]) if len(rest) >= 4 else 0
                raw_events.append(
                    {
                        "index": ev_idx,
                        "type": "challenge_bonus" if "challenge" in tok1.lower() else "time_penalty",
                        "playerIndex": p_idx,
                        "rack": rack,
                        "cgpMove": tok1,
                        "score": sc,
                        "cumScore": cum,
                        "scoreAdj": sc,
                        "note": "",
                        "raw_line": line,
                        "is_playable": False,
                    }
                )
                continue
            if tok1 == "-":
                sc = int(rest[2]) if len(rest) >= 3 else 0
                cum = int(rest[3]) if len(rest) >= 4 else 0
                raw_events.append(
                    {
                        "index": ev_idx,
                        "type": "pass",
                        "playerIndex": p_idx,
                        "rack": rack,
                        "cgpMove": "-",
                        "action": "pass",
                        "pos": "-",
                        "word": "",
                        "exch": "",
                        "score": sc,
                        "cumScore": cum,
                        "scoreAdj": 0,
                        "note": pending_note,
                        "raw_line": line,
                        "is_playable": True,
                    }
                )
                pending_note = ""
                continue
            if tok1.startswith("-"):
                sc = int(rest[2]) if len(rest) >= 3 else 0
                cum = int(rest[3]) if len(rest) >= 4 else 0
                raw_events.append(
                    {
                        "index": ev_idx,
                        "type": "exchange",
                        "playerIndex": p_idx,
                        "rack": rack,
                        "cgpMove": tok1,
                        "action": "exchange",
                        "pos": tok1,
                        "word": "",
                        "exch": tok1[1:],
                        "score": sc,
                        "cumScore": cum,
                        "scoreAdj": 0,
                        "note": pending_note,
                        "raw_line": line,
                        "is_playable": True,
                    }
                )
                pending_note = ""
                continue
            if len(rest) >= 5 and (_POS_H_RE.match(tok1) or _POS_V_RE.match(tok1)):
                word = rest[2]
                sc = int(rest[3])
                cum = int(rest[4])
                raw_events.append(
                    {
                        "index": ev_idx,
                        "type": "play",
                        "playerIndex": p_idx,
                        "rack": rack,
                        "cgpMove": f"{tok1} {word}",
                        "action": "place",
                        "pos": tok1,
                        "word": word,
                        "exch": "",
                        "score": sc,
                        "cumScore": cum,
                        "scoreAdj": 0,
                        "note": pending_note,
                        "raw_line": line,
                        "is_playable": True,
                    }
                )
                pending_note = ""

        meta = {
            "player0Name": p1_name,
            "player0Nick": p1_nick,
            "player1Name": p2_name,
            "player1Nick": p2_nick,
            "title": title,
            "description": description,
            "lexicon": lexicon,
            "numEvents": len(raw_events),
            "events": [
                {
                    "index": e["index"],
                    "type": e["type"],
                    "playerIndex": e["playerIndex"],
                    "rack": e["rack"],
                    "cgpMove": e["cgpMove"],
                    "score": e["score"],
                    "cumScore": e["cumScore"],
                    "scoreAdj": e["scoreAdj"],
                    "note": e["note"],
                }
                for e in raw_events
            ],
            "_header_lines": header_lines,
        }
        return meta, raw_events

    def analyze_gcg(
        self,
        session: SessionState,
        gcg_text: str,
        *,
        send_event: Callable[[dict[str, Any]], None],
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        meta, raw_events = self._parse_gcg_raw(gcg_text)
        header_lines = meta.pop("_header_lines")
        playable = [e for e in raw_events if e["is_playable"]]
        total_plies = len(playable)
        if total_plies == 0:
            raise ValueError("No playable moves found in .gcg transcript")

        send_event({"type": "analysis-start", "meta": meta, "totalPlies": total_plies})

        session.gcg_text = gcg_text
        session.gcg_events = {}
        turns: list[dict[str, Any]] = []
        valid_lines_so_far: list[str] = []
        scores = [0, 0]

        # Build quick lookahead for each player's known rack at each event index (for UI rack display only!)
        next_rack_by_player: dict[tuple[int, int], str] = {}
        for i, ev in enumerate(raw_events):
            for p_i in (0, 1):
                for j in range(i, len(raw_events)):
                    if raw_events[j]["playerIndex"] == p_i and raw_events[j]["rack"]:
                        next_rack_by_player[(i, p_i)] = raw_events[j]["rack"]
                        break

        ply_num = 0
        last_obs_after: dict[str, Any] | None = None
        saw_end_rack_event = False
        for idx, ev in enumerate(raw_events):
            if cancel_event.is_set():
                raise SearchCancelledError("Analysis cancelled")
            if not ev["is_playable"]:
                if ev["type"] in ("end_rack_points", "end_rack_penalty"):
                    saw_end_rack_event = True
                scores[ev["playerIndex"]] = int(ev["cumScore"])
                continue

            # Check if immediately followed by phony_returned
            is_phony = (
                idx + 1 < len(raw_events)
                and raw_events[idx + 1]["type"] == "phony_returned"
                and raw_events[idx + 1]["playerIndex"] == ev["playerIndex"]
            )

            ply_num += 1
            p0_idx = int(ev["playerIndex"])
            scores_before = (int(scores[0]), int(scores[1]))
            prefix_gcg = "\n".join(header_lines + valid_lines_so_far) + "\n"
            payload = redact_gcg_to_public_payload(prefix_gcg, ev["rack"])
            hist_len = int(self.belief_pol.model.config.hist_len) if self.belief_pol is not None else HIST_LEN
            st = reconstruct_public_state(payload, hist_len=hist_len)

            # Reconstruct real racks strictly for UI obs display (NEVER fed to model/belief/search!)
            r0_str = next_rack_by_player.get((idx, 0), "")
            r1_str = next_rack_by_player.get((idx, 1), "")
            r0_cnt = rack_str_to_counts(r0_str) if r0_str else np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
            r1_cnt = rack_str_to_counts(r1_str) if r1_str else np.zeros((ALPHABET_SIZE,), dtype=np.uint8)

            self._work_vec.load_cgp(st.current_cgp, slot=0, turn_number=st.turn_number)
            obs_before_v, csr_before = self._work_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            obs_before_dict = _obs_to_dict(
                self._work_vec,
                obs_before_v,
                override_racks=(r0_cnt, r1_cnt),
                override_seat=p0_idx,
                override_scores=scores_before,
            )

            played_idx = (
                -1
                if is_phony
                else _match_gcg_move_in_csr(
                    obs_before_v.board_tiles[0],
                    csr_before,
                    ev["action"],
                    ev["pos"],
                    ev["word"],
                    ev["exch"],
                )
            )
            eval_before = self.eval_position_instant(
                self._work_vec,
                obs_before_v,
                csr_before,
                max_candidates_return=8,
                force_include_move_idx=played_idx if played_idx >= 0 else None,
            )

            # Determine next seat & real post-move scores
            next_seat = 1 - p0_idx
            for j in range(idx + 1, len(raw_events)):
                if raw_events[j]["is_playable"]:
                    next_seat = int(raw_events[j]["playerIndex"])
                    break

            if is_phony:
                scores_after = scores_before
            else:
                scores[p0_idx] = int(ev["cumScore"])
                scores_after = (int(scores[0]), int(scores[1]))

            # Format played_move_str BEFORE stepping _work_vec (obs_before_v/csr_before are zero-copy C views!)
            if played_idx >= 0 and not is_phony:
                played_move_str = _format_csr_move(
                    obs_before_v.board_tiles[0],
                    csr_before,
                    int(csr_before.move_offsets[0]) + played_idx,
                )
                self._work_vec.step_obs_gen_csr(
                    move_indices=np.array([played_idx], dtype=np.int32),
                    auto_reply_policy=Policy.NONE,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                obs_after_v, _ = self._work_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                mover_rem = self._work_vec.get_opp_racks()[0].astype(np.uint8)
                after_racks: list[np.ndarray] = []
                for p_i, pre_r in ((0, r0_cnt), (1, r1_cnt)):
                    nr_str = next_rack_by_player.get((idx + 1, p_i), "")
                    if nr_str:
                        after_racks.append(rack_str_to_counts(nr_str))
                    elif p_i == 1 - p0_idx:
                        after_racks.append(pre_r)
                    else:
                        after_racks.append(mover_rem)
                obs_after_dict = _obs_to_dict(
                    self._work_vec,
                    obs_after_v,
                    override_racks=(after_racks[0], after_racks[1]),
                    override_seat=next_seat,
                    override_scores=scores_after,
                )
                valid_lines_so_far.append(ev["raw_line"])
            else:
                if not is_phony:
                    # Keep unmatched non-phony move in transcript so subsequent turns preserve board tiles
                    valid_lines_so_far.append(ev["raw_line"])
                obs_after_dict = dict(obs_before_dict)
                obs_after_dict["playerOnTurn"] = next_seat
                obs_after_dict["score0"] = scores_after[0]
                obs_after_dict["score1"] = scores_after[1]
                obs_after_dict["myScore"] = scores_after[0] if next_seat == 0 else scores_after[1]
                obs_after_dict["oppScore"] = scores_after[1] if next_seat == 0 else scores_after[0]
                obs_after_dict["myRack"] = obs_before_dict["rack0"] if next_seat == 0 else obs_before_dict["rack1"]
                played_move_str = ev["cgpMove"]

            ann, wp_loss, sp_loss = _classify_move(
                best_move=eval_before["bestMove"],
                played_move=eval_before["playedMove"],
                greedy_move=eval_before["greedyMove"],
                candidates=eval_before["candidates"],
                exact_solve=eval_before["exactSolve"],
                is_phony=is_phony,
                is_unrated=(played_idx < 0 and not is_phony),
                use_search_wp=False,
            )
            best_wp = float(eval_before["bestMove"]["wp"]) if eval_before["bestMove"] else 0.5
            played_wp = float(eval_before["playedMove"]["wp"]) if eval_before["playedMove"] else best_wp
            played_sp = float(eval_before["playedMove"]["spread"]) if eval_before["playedMove"] else (
                float(eval_before["bestMove"]["spread"]) if eval_before["bestMove"] else 0.0
            )
            p0_wp_before = best_wp if p0_idx == 0 else (1.0 - best_wp)
            p0_wp_after = played_wp if p0_idx == 0 else (1.0 - played_wp)
            p0_sp_after = played_sp if p0_idx == 0 else -played_sp

            turn_dict = {
                "eventIndex": int(ev["index"]),
                "ply": ply_num,
                "playerIndex": p0_idx,
                "playerName": meta["player0Name"] if p0_idx == 0 else meta["player1Name"],
                "rack": ev["rack"],
                "playedMoveStr": played_move_str,
                "playedScore": int(ev["score"]),
                "cumScore0After": int(scores_after[0]),
                "cumScore1After": int(scores_after[1]),
                "note": ev["note"],
                "obsBefore": obs_before_dict,
                "obsAfter": obs_after_dict,
                "evalBefore": eval_before,
                "annotation": ann,
                "wpLoss": wp_loss,
                "spreadLoss": sp_loss,
                "p0WpAfter": p0_wp_after,
                "p0SpreadAfter": p0_sp_after,
                "p0WpBefore": p0_wp_before,
            }
            turns.append(turn_dict)
            last_obs_after = obs_after_dict
            session.gcg_events[int(ev["index"])] = GcgEventState(
                event_index=int(ev["index"]),
                ply=ply_num,
                player_index=p0_idx,
                rack=ev["rack"],
                played_move_idx=played_idx,
                prefix_gcg=prefix_gcg,
                current_cgp=st.current_cgp,
                turn_number=st.turn_number,
                obs_before=obs_before_dict,
                rack0=r0_cnt,
                rack1=r1_cnt,
                scores_before=scores_before,
            )
            send_event(
                {
                    "type": "analysis-progress",
                    "done": ply_num,
                    "total": total_plies,
                    "turn": turn_dict,
                }
            )

        final_obs: dict[str, Any] = dict(last_obs_after or (turns[-1]["obsAfter"] if turns else {}))
        if final_obs:
            pot_f = int(final_obs.get("playerOnTurn", 0))
            final_obs["score0"] = int(scores[0])
            final_obs["score1"] = int(scores[1])
            final_obs["myScore"] = int(scores[0] if pot_f == 0 else scores[1])
            final_obs["oppScore"] = int(scores[1] if pot_f == 0 else scores[0])
            if saw_end_rack_event:
                final_obs["gameOver"] = True

        p0_stats = _compute_player_stats(turns, 0, meta["player0Name"], scores[0])
        p1_stats = _compute_player_stats(turns, 1, meta["player1Name"], scores[1])
        return {
            "meta": meta,
            "turns": turns,
            "finalObs": final_obs,
            "playerStats": [p0_stats, p1_stats],
            "totalLatencyMs": (time.perf_counter() - t_start) * 1000.0,
            "backend": self.backend,
        }

    # ------------------------------------------------------------------
    # Play-vs-Zeroberry Helpers
    # ------------------------------------------------------------------

    def _record_play_move(
        self,
        session: SessionState,
        obs_before: ObsView,
        csr_before: CSRMovesView,
        move_idx: int,
    ) -> None:
        lo = int(csr_before.move_offsets[0])
        g = lo + move_idx
        seat = int(obs_before.player_on_turn[0])
        mt = int(csr_before.move_type[g])
        sc = int(csr_before.score[g])
        tp = int(csr_before.tiles_played[g])
        tlen = int(csr_before.tiles_length[g])
        r0 = int(csr_before.row[g])
        c0 = int(csr_before.col[g])
        d = int(csr_before.dir[g])
        placed_counts = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
        if mt == 0:
            for k in range(tlen):
                t = int(csr_before.tiles[g, k])
                if t > 0:
                    placed_counts[0 if int(csr_before.tile_is_blank[g, k]) else t] += 1

        # Build strictly zero-leak pre-move CGP for Belief v2 on the next turn:
        # `next_my_rack` is the NEXT player's own rack (not the mover's hidden rack!);
        # mover's rack is replaced with a deterministic public dummy rack from unseen tiles.
        bt_2d = obs_before.board_tiles[0].reshape(BOARD_DIM, BOARD_DIM)
        bb_2d = obs_before.board_is_blank[0].reshape(BOARD_DIM, BOARD_DIM)
        rows_str = _board_to_cgp_rows(bt_2d, bb_2d)
        next_my_rack = self._play_vec.get_opp_racks()[0].astype(np.uint8)
        bt_flat = obs_before.board_tiles[0].reshape(-1)
        bb_flat = obs_before.board_is_blank[0].reshape(-1)
        board_used = np.zeros((ALPHABET_SIZE,), dtype=np.int32)
        for sq in range(BOARD_SQUARES):
            t = int(bt_flat[sq])
            if t > 0:
                board_used[0 if int(bb_flat[sq]) else t] += 1
        prev_unseen = np.maximum(
            0,
            DEFAULT_TILE_COUNTS.astype(np.int32) - board_used - next_my_rack.astype(np.int32),
        ).astype(np.uint8)
        mover_rack_sz = int(obs_before.my_rack[0].sum())
        dummy_mover_rack = _deterministic_dummy_rack(prev_unseen, mover_rack_sz)
        session.play_prev_opp_cgp = (
            f"{rows_str} {counts_to_rack_str(dummy_mover_rack)}/{counts_to_rack_str(next_my_rack)} "
            f"{int(obs_before.my_score[0])}/{int(obs_before.opp_score[0])} "
            f"{int(obs_before.consecutive_scoreless[0])}"
        )
        session.play_prev_opp_turn = int(obs_before.turn_number[0])
        session.play_prev_opp_board = obs_before.board_tiles[0].copy()
        pub_mv = extract_public_opp_move(
            obs_before.board_tiles[0],
            int(obs_before.bag_size[0]),
            csr_before,
            g,
        )
        session.play_last_opp_move = pub_mv
        session.play_last_opp_score = sc
        session.play_last_opp_move_str = _format_csr_move(obs_before.board_tiles[0], csr_before, g)
        session.play_last_opp_seat = seat

        k_keep = max(0, mover_rack_sz - tp) if mt in (0, 1) else mover_rack_sz
        session.play_hist_by_seat[seat].push(
            pub_mv,
            score=sc,
            opp_spread_before=int(obs_before.my_score[0]) - int(obs_before.opp_score[0]),
            k_keep=k_keep,
        )
        session.play_move_history.append(int(move_idx))

    def _restore_play_to_ply(self, session: SessionState, target_ply: int) -> tuple[ObsView, CSRMovesView]:
        moves = list(session.play_move_history[: max(0, target_ply)])
        session.play_move_history = []
        hist_len = int(self.belief_pol.model.config.hist_len) if self.belief_pol is not None else HIST_LEN
        session.play_hist_by_seat = [PublicHistoryTracker(hist_len=hist_len), PublicHistoryTracker(hist_len=hist_len)]
        session.play_prev_opp_cgp = None
        session.play_prev_opp_board = None
        session.play_last_opp_move = None
        session.play_last_opp_score = 0
        session.play_last_opp_move_str = ""
        session.play_last_opp_seat = -1

        self._play_vec.reset_paired(
            np.array([session.play_seed], dtype=np.uint64),
            np.array([session.play_starting_player], dtype=np.int32),
        )
        obs, csr = self._play_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        for m_idx in moves:
            self._record_play_move(session, obs, csr, m_idx)
            obs, csr = self._play_vec.step_obs_gen_csr(
                move_indices=np.array([m_idx], dtype=np.int32),
                auto_reply_policy=Policy.NONE,
                sort_by_equity=False,
                sort_moves=False,
            )
        self._active_play_session_id = id(session)
        return obs, csr

    def _ensure_play_session(self, session: SessionState) -> None:
        if self._active_play_session_id != id(session):
            self._restore_play_to_ply(session, len(session.play_move_history))

    def _get_belief_for_context(
        self,
        session: SessionState,
        event_index: int | None,
    ) -> tuple[ObsView, CSRMovesView, VecGameEnv, RackPosterior | None, dict[str, Any] | None]:
        if event_index is not None:
            ev_st = session.gcg_events.get(int(event_index))
            if ev_st is None:
                raise ValueError(f"Unknown GCG eventIndex {event_index}")
            hist_len = int(self.belief_pol.model.config.hist_len) if self.belief_pol is not None else HIST_LEN
            payload = redact_gcg_to_public_payload(ev_st.prefix_gcg, ev_st.rack)
            st = reconstruct_public_state(payload, hist_len=hist_len)
            self._work_vec.load_cgp(st.current_cgp, slot=0, turn_number=st.turn_number)
            obs, csr = self._work_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            last_str = ""
            if st.last_public_opp_move is not None and st.prev_opp_board_tiles is not None:
                lm = st.last_public_opp_move
                if lm.move_type == 2:
                    last_str = "pass"
                elif lm.move_type == 1:
                    last_str = f"(exch {lm.tiles_played})"
                else:
                    last_str = format_gcg_position(lm.row, lm.col, lm.direction)
            opp_post, ui_belief = self.infer_belief_with_ui(
                obs,
                st.prev_opp_cgp if st.has_prev_opp else None,
                st.prev_opp_turn_number,
                st.prev_opp_board_tiles,
                st.last_public_opp_move,
                st.last_opp_score,
                st.opp_hist_array,
                last_str,
                seed=(event_index * 7919 + 12345) & 0x7FFFFFFF,
            )
            return obs, csr, self._work_vec, opp_post, ui_belief

        # Play mode
        self._ensure_play_session(session)
        obs, csr = self._play_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        pot = int(obs.player_on_turn[0])
        opp_seat = 1 - pot
        opp_post, ui_belief = None, None
        if session.play_last_opp_seat == opp_seat and session.play_prev_opp_cgp is not None:
            opp_hist = session.play_hist_by_seat[opp_seat].copy_array()
            opp_post, ui_belief = self.infer_belief_with_ui(
                obs,
                session.play_prev_opp_cgp,
                session.play_prev_opp_turn,
                session.play_prev_opp_board,
                session.play_last_opp_move,
                session.play_last_opp_score,
                opp_hist,
                session.play_last_opp_move_str,
                seed=(int(obs.turn_number[0]) * 7919 + session.play_seed + 12345) & 0x7FFFFFFF,
            )
        return obs, csr, self._play_vec, opp_post, ui_belief

    # ------------------------------------------------------------------
    # Unified Command Dispatcher (matches `worker.ts` 1-to-1)
    # ------------------------------------------------------------------

    def dispatch(
        self,
        session: SessionState,
        cmd: str,
        payload: dict[str, Any],
        send_event: Callable[[dict[str, Any]], None],
        *,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        if cmd == "init":
            return {"manifest": self.web_manifest, "backend": self.backend}

        if cmd == "cancelSearch":
            session.cancel_all_searches()
            return None

        if cmd == "cancelAnalysis":
            session.cancel_all_analyses()
            return None

        if session.disconnected:
            raise SearchCancelledError("Session disconnected")

        with self.gpu_lock:
            if session.disconnected:
                raise SearchCancelledError("Session disconnected")
            if cmd == "newGame":
                session.play_seed = int(payload.get("seed", 1))
                session.play_starting_player = int(payload.get("startingPlayer", 0))
                session.play_move_history = []
                obs, csr = self._restore_play_to_ply(session, 0)
                ev = self.eval_position_instant(self._play_vec, obs, csr) if payload.get("evaluate") else None
                return {"obs": _obs_to_dict(self._play_vec, obs), "eval": ev}

            if cmd == "evalPosition":
                self._ensure_play_session(session)
                max_k = int(payload.get("maxCandidatesReturn", 8))
                obs, csr = self._play_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                ev = self.eval_position_instant(self._play_vec, obs, csr, max_candidates_return=max_k)
                return {"obs": _obs_to_dict(self._play_vec, obs), "eval": ev}

            if cmd == "seekPlayPly":
                ply = int(payload.get("ply", 0))
                obs, _ = self._restore_play_to_ply(session, ply)
                return {"obs": _obs_to_dict(self._play_vec, obs)}

            if cmd in ("playHumanPlacement", "playHumanExchange", "playPass"):
                self._ensure_play_session(session)
                obs_b, csr_b = self._play_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                lo, hi = int(csr_b.move_offsets[0]), int(csr_b.move_offsets[1])
                matched = -1
                if cmd == "playPass":
                    for g in range(lo, hi):
                        if int(csr_b.move_type[g]) == 2:
                            matched = g - lo
                            break
                elif cmd == "playHumanExchange":
                    want = np.asarray(payload.get("counts", [0] * ALPHABET_SIZE), dtype=np.uint8)
                    for g in range(lo, hi):
                        if int(csr_b.move_type[g]) != 1:
                            continue
                        tlen = int(csr_b.tiles_length[g])
                        cnt = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
                        for k in range(tlen):
                            cnt[int(csr_b.tiles[g, k])] += 1
                        if np.array_equal(cnt, want):
                            matched = g - lo
                            break
                else:
                    placements = payload.get("placements", [])
                    want_set = {
                        (int(p["row"]), int(p["col"]), int(p["letter"]), 1 if p["isBlank"] else 0)
                        for p in placements
                    }
                    for g in range(lo, hi):
                        if int(csr_b.move_type[g]) != 0:
                            continue
                        if int(csr_b.tiles_played[g]) != len(want_set):
                            continue
                        r0, c0, d = int(csr_b.row[g]), int(csr_b.col[g]), int(csr_b.dir[g])
                        tlen = int(csr_b.tiles_length[g])
                        got: set[tuple[int, int, int, int]] = set()
                        for k in range(tlen):
                            t = int(csr_b.tiles[g, k])
                            if t > 0:
                                r = r0 + (k if d == 1 else 0)
                                c = c0 + (k if d == 0 else 0)
                                got.add((r, c, t, int(csr_b.tile_is_blank[g, k])))
                        if got == want_set:
                            matched = g - lo
                            break
                if matched < 0:
                    raise ValueError("Move is not legal in NWL23.")

                eval_before = None
                played_eval = None
                if payload.get("evaluateMove"):
                    eval_before = self.eval_position_instant(
                        self._play_vec, obs_b, csr_b, force_include_move_idx=matched
                    )
                    played_eval = eval_before["playedMove"]

                obs_b_dict = _obs_to_dict(self._play_vec, obs_b)
                move_str = _format_csr_move(obs_b.board_tiles[0], csr_b, lo + matched)
                score = int(csr_b.score[lo + matched])
                self._record_play_move(session, obs_b, csr_b, matched)
                obs_a, _ = self._play_vec.step_obs_gen_csr(
                    move_indices=np.array([matched], dtype=np.int32),
                    auto_reply_policy=Policy.NONE,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                return {
                    "obsBefore": obs_b_dict,
                    "obsAfter": _obs_to_dict(self._play_vec, obs_a),
                    "evalBefore": eval_before,
                    "playedEval": played_eval,
                    "moveStr": move_str,
                    "score": score,
                    "moveIdx": matched,
                }

            if cmd == "playAiMove":
                tier = str(payload.get("searchTier", "off"))
                client_search_id = payload.get("clientSearchId")
                req_cancel = cancel_event or threading.Event()
                obs_b, csr_b, vec, opp_post, ui_belief = self._get_belief_for_context(session, None)
                obs_b_dict = _obs_to_dict(vec, obs_b)
                lo = int(csr_b.move_offsets[0])
                if tier in ("fast", "full") and not req_cancel.is_set():
                    def _prog(stage: str, detail: str, done: int, total: int, elapsed_ms: float) -> None:
                        send_event(
                            {
                                "type": "search-progress",
                                "clientSearchId": client_search_id,
                                "stage": stage,
                                "detail": detail,
                                "done": done,
                                "total": total,
                                "elapsedMs": elapsed_ms,
                            }
                        )

                    try:
                        eval_before = self.run_search(
                            vec,
                            obs_b,
                            csr_b,
                            tier=tier,
                            opp_post=opp_post,
                            ui_belief=ui_belief,
                            force_include_move_idx=None,
                            skip_early_gap_exit=False,
                            cancel_event=req_cancel,
                            progress_cb=_prog,
                        )
                    except SearchCancelledError:
                        if session.disconnected:
                            raise
                        # Fall back cleanly to Instant move so canceling AI search never strands the game
                        eval_before = self.eval_position_instant(vec, obs_b, csr_b)
                        if ui_belief is not None:
                            eval_before["rackBeliefProbs"] = ui_belief["holdProbs"]
                else:
                    eval_before = self.eval_position_instant(vec, obs_b, csr_b)
                    if ui_belief is not None:
                        eval_before["rackBeliefProbs"] = ui_belief["holdProbs"]

                best = eval_before["bestMove"]
                chosen_idx = int(best["moveIdx"]) if best is not None else 0
                move_str = _format_csr_move(obs_b.board_tiles[0], csr_b, lo + chosen_idx)
                score = int(csr_b.score[lo + chosen_idx])
                self._record_play_move(session, obs_b, csr_b, chosen_idx)
                obs_a, _ = self._play_vec.step_obs_gen_csr(
                    move_indices=np.array([chosen_idx], dtype=np.int32),
                    auto_reply_policy=Policy.NONE,
                    sort_by_equity=False,
                    sort_moves=False,
                )
                return {
                    "obsBefore": obs_b_dict,
                    "obsAfter": _obs_to_dict(self._play_vec, obs_a),
                    "evalBefore": eval_before,
                    "playedEval": best,
                    "moveStr": move_str,
                    "score": score,
                    "belief": ui_belief,
                }

            if cmd == "searchPosition":
                req_cancel = cancel_event or threading.Event()
                if req_cancel.is_set():
                    raise SearchCancelledError("Search cancelled")
                tier = str(payload.get("tier", "full"))
                event_index = payload.get("eventIndex")
                force_inc = payload.get("forceIncludeMoveIdx")
                skip_early = bool(payload.get("skipEarlyGapExit", True))
                client_search_id = payload.get("clientSearchId")

                def _prog(stage: str, detail: str, done: int, total: int, elapsed_ms: float) -> None:
                    send_event(
                        {
                            "type": "search-progress",
                            "clientSearchId": client_search_id,
                            "stage": stage,
                            "detail": detail,
                            "done": done,
                            "total": total,
                            "elapsedMs": elapsed_ms,
                        }
                    )

                _prog("Stage 0: Belief v2", "Inferring opponent rack posterior…", 0, 1, 0.0)
                obs, csr, vec, opp_post, ui_belief = self._get_belief_for_context(session, event_index)
                if req_cancel.is_set():
                    raise SearchCancelledError("Search cancelled")
                ev_st = session.gcg_events.get(int(event_index)) if event_index is not None else None
                obs_dict = _obs_to_dict(
                    vec,
                    obs,
                    override_racks=(ev_st.rack0, ev_st.rack1) if ev_st is not None else None,
                    override_seat=ev_st.player_index if ev_st is not None else None,
                    override_scores=ev_st.scores_before if ev_st is not None else None,
                )
                ev = self.run_search(
                    vec,
                    obs,
                    csr,
                    tier=tier,
                    opp_post=opp_post,
                    ui_belief=ui_belief,
                    force_include_move_idx=int(force_inc) if force_inc is not None else None,
                    skip_early_gap_exit=skip_early,
                    cancel_event=req_cancel,
                    progress_cb=_prog,
                )
                return {"obs": obs_dict, "eval": ev, "belief": ui_belief}

            if cmd == "analyzeGcg":
                req_cancel = cancel_event or threading.Event()
                if req_cancel.is_set():
                    raise SearchCancelledError("Analysis cancelled")
                return self.analyze_gcg(
                    session,
                    str(payload.get("gcgText", "")),
                    send_event=send_event,
                    cancel_event=req_cancel,
                )

            if cmd == "computeAttribution":
                event_index = payload.get("eventIndex")
                candidates = list(payload.get("candidates") or [])
                if event_index is not None:
                    ev_st = session.gcg_events.get(int(event_index))
                    if ev_st is None:
                        return {"attributions": [], "latencyMs": 0.0}
                    self._work_vec.load_cgp(ev_st.current_cgp, slot=0, turn_number=ev_st.turn_number)
                    obs, _ = self._work_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                else:
                    self._ensure_play_session(session)
                    obs, _ = self._play_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                return self.compute_attribution(obs, candidates)

            if cmd == "computeBelief":
                event_index = payload.get("eventIndex")
                _, _, _, _, ui_belief = self._get_belief_for_context(session, event_index)
                return {"belief": ui_belief}

            raise ValueError(f"Unknown RPC command: {cmd!r}")


def create_app(
    engine: LocalZeroberryEngine,
    dist_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Zeroberry Local UI Server", version=engine.version)

    @app.get("/api/health")
    async def health() -> JSONResponse:
        return JSONResponse(
            {
                "ok": True,
                "mode": "python-local",
                "backend": engine.backend,
                "device": engine.device,
                "aneActive": engine.ane_active,
                "threads": engine.num_threads,
                "version": engine.version,
                "lexicon": engine.lexicon,
                "wsPath": "/ws",
            }
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        if not _is_allowed_ws_origin(ws.headers.get("origin")):
            await ws.close(code=1008)
            return
        await ws.accept()
        session = SessionState()
        loop = asyncio.get_running_loop()
        send_lock = asyncio.Lock()

        async def _send_json(msg: dict[str, Any]) -> None:
            try:
                text = json.dumps(msg, allow_nan=False)
            except Exception as exc:
                if "id" in msg:
                    text = json.dumps({"id": msg["id"], "ok": False, "error": f"Serialization error: {exc}"})
                else:
                    return
            async with send_lock:
                try:
                    await ws.send_text(text)
                except Exception:
                    pass

        def _send_from_thread(msg: dict[str, Any]) -> None:
            asyncio.run_coroutine_threadsafe(_send_json(msg), loop)

        active_tasks: set[asyncio.Task[Any]] = set()

        async def _handle_rpc(
            req_id: int,
            cmd: str,
            payload: dict[str, Any],
            cancel_ev: threading.Event | None,
        ) -> None:
            try:
                data = await asyncio.to_thread(
                    engine.dispatch, session, cmd, payload, _send_from_thread, cancel_event=cancel_ev
                )
                await _send_json({"id": req_id, "ok": True, "data": data})
            except SearchCancelledError as exc:
                await _send_json({"id": req_id, "ok": False, "error": str(exc)})
            except Exception as exc:
                await _send_json({"id": req_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
            finally:
                if cancel_ev is not None:
                    if cmd in ("searchPosition", "playAiMove"):
                        session.unregister_search_cancel(cancel_ev)
                    elif cmd == "analyzeGcg":
                        session.unregister_analysis_cancel(cancel_ev)

        try:
            while True:
                raw = await ws.receive_text()
                msg: Any = None
                try:
                    msg = json.loads(raw)
                    if not isinstance(msg, dict) or "id" not in msg or "cmd" not in msg:
                        raise ValueError("Malformed RPC frame: expected object with 'id' and 'cmd'")
                    req_id = int(msg["id"])
                    cmd = str(msg["cmd"])
                    payload = dict(msg.get("payload") or {})
                except Exception as exc:
                    err_id = msg.get("id") if isinstance(msg, dict) else None
                    if err_id is not None:
                        await _send_json({"id": err_id, "ok": False, "error": f"Invalid request: {exc}"})
                    else:
                        await _send_json({"type": "error", "error": f"Invalid request: {exc}"})
                    continue

                # Handle cancels immediately on event loop so they never wait behind gpu_lock!
                if cmd == "cancelSearch":
                    session.cancel_all_searches()
                    await _send_json({"id": req_id, "ok": True, "data": None})
                    continue
                if cmd == "cancelAnalysis":
                    session.cancel_all_analyses()
                    await _send_json({"id": req_id, "ok": True, "data": None})
                    continue

                cancel_ev: threading.Event | None = None
                if cmd in ("searchPosition", "playAiMove"):
                    cancel_ev = session.register_search_cancel()
                elif cmd == "analyzeGcg":
                    cancel_ev = session.register_analysis_cancel()

                task = asyncio.create_task(_handle_rpc(req_id, cmd, payload, cancel_ev))
                active_tasks.add(task)
                task.add_done_callback(active_tasks.discard)
        except WebSocketDisconnect:
            session.mark_disconnected()
        finally:
            session.mark_disconnected()

    if dist_dir is not None and dist_dir.is_dir():
        dist_root = dist_dir.resolve()
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")
        index_html = dist_dir / "index.html"

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str) -> Any:
            target = (dist_root / full_path).resolve()
            if full_path and target.is_file() and target.is_relative_to(dist_root):
                return FileResponse(str(target))
            return FileResponse(str(index_html))

    return app
