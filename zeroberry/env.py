# SPDX-License-Identifier: MIT
"""High-level NumPy-native Python API for the MIT Blood Scrabble engine & solver."""

from __future__ import annotations

import ctypes
import os
import struct
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from zeroberry._lib import (
    ALPHABET_SIZE,
    BOARD_DIM,
    BOARD_SQUARES,
    ENGINE_MOVE_BYTES,
    ENGINE_STATE_BYTES,
    MOVE_MAX_TILES,
    NUM_SCALARS,
    EngineError,
    EngineMoveC,
    EngineStateC,
    Policy,
    ScalarIndex,
    Status,
    check_status,
    default_data_dir,
    ensure_blood_thread,
    load_lib,
    slice_f32,
    slice_i16,
    slice_i32,
    slice_struct,
    slice_u8,
    slice_u32,
    slice_u64,
)

ENGINE_STATE_DTYPE = np.dtype(EngineStateC)
ENGINE_MOVE_DTYPE = np.dtype(EngineMoveC)
assert ENGINE_STATE_DTYPE.itemsize == ENGINE_STATE_BYTES
assert ENGINE_MOVE_DTYPE.itemsize == ENGINE_MOVE_BYTES

# Standard 15x15 crossword bonus layout and English 100-tile distribution.
_TW_SQUARES = (
    (0, 0), (0, 7), (0, 14),
    (7, 0), (7, 14),
    (14, 0), (14, 7), (14, 14),
)
_DW_SQUARES = (
    (1, 1), (2, 2), (3, 3), (4, 4), (7, 7),
    (1, 13), (2, 12), (3, 11), (4, 10),
    (13, 1), (12, 2), (11, 3), (10, 4),
    (13, 13), (12, 12), (11, 11), (10, 10),
)
_TL_SQUARES = (
    (1, 5), (1, 9),
    (5, 1), (5, 5), (5, 9), (5, 13),
    (9, 1), (9, 5), (9, 9), (9, 13),
    (13, 5), (13, 9),
)
_DL_SQUARES = (
    (0, 3), (0, 11),
    (2, 6), (2, 8),
    (3, 0), (3, 7), (3, 14),
    (6, 2), (6, 6), (6, 8), (6, 12),
    (7, 3), (7, 11),
    (8, 2), (8, 6), (8, 8), (8, 12),
    (11, 0), (11, 7), (11, 14),
    (12, 6), (12, 8),
    (14, 3), (14, 11),
)
_STD_TILE_COUNTS = np.array(
    [2, 9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1],
    dtype=np.uint8,
)
_STD_TILE_SCORES = np.array(
    [0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10],
    dtype=np.int32,
)


def _build_standard_layout() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lm = np.ones((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    wm = np.ones((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    for r, c in _TW_SQUARES:
        wm[r, c] = 3
    for r, c in _DW_SQUARES:
        wm[r, c] = 2
    for r, c in _TL_SQUARES:
        lm[r, c] = 3
    for r, c in _DL_SQUARES:
        lm[r, c] = 2
    bonus = ((wm << 4) | lm).astype(np.uint8)
    lm.setflags(write=False)
    wm.setflags(write=False)
    bonus.setflags(write=False)
    return lm, wm, bonus


_STD_LETTER_MULT, _STD_WORD_MULT, _STD_BONUS_RAW = _build_standard_layout()
_STD_TILE_COUNTS.setflags(write=False)
_STD_TILE_SCORES.setflags(write=False)

_EMPTY_U8 = np.empty(0, dtype=np.uint8)
_EMPTY_I32 = np.empty(0, dtype=np.int32)
_EMPTY_U32 = np.empty(0, dtype=np.uint32)
_EMPTY_U64 = np.empty(0, dtype=np.uint64)
_EMPTY_F32 = np.empty(0, dtype=np.float32)


@dataclass(frozen=True)
class ObsView:
    """Zero-copy view of pre-allocated observation buffers.

    For single-game `CrosswordGame`:
      board_tiles:     uint8  [15, 15]    (0=empty, 1..26=A..Z)
      board_is_blank:  uint8  [15, 15]    (0/1)
      cross_sets:      uint64 [15, 15, 2] (bitmask, dir 0=H, 1=V)
      cross_scores:    int32  [15, 15, 2] (integer points, dir 0=H, 1=V)
      anchors:         uint8  [15, 15, 2] (0/1)
      my_rack:         uint8  [27]        (0=blank, 1..26=A..Z)
      unseen_counts:   uint8  [27]        (bag + opponent rack; public info only)
      scalars:         int32  [10]        (indexed by ScalarIndex)

    For `VecGameEnv`, every array has leading dimension `B`.
    """

    board_tiles: np.ndarray
    board_is_blank: np.ndarray
    cross_sets: np.ndarray
    cross_scores: np.ndarray
    anchors: np.ndarray
    my_rack: np.ndarray
    unseen_counts: np.ndarray
    scalars: np.ndarray

    @property
    def my_score(self):
        return self.scalars[..., ScalarIndex.MY_SCORE]

    @property
    def opp_score(self):
        return self.scalars[..., ScalarIndex.OPP_SCORE]

    @property
    def bag_size(self):
        return self.scalars[..., ScalarIndex.BAG_SIZE]

    @property
    def opp_rack_size(self):
        return self.scalars[..., ScalarIndex.OPP_RACK_SIZE]

    @property
    def consecutive_scoreless(self):
        return self.scalars[..., ScalarIndex.CONSECUTIVE_SCORELESS]

    @property
    def turn_number(self):
        return self.scalars[..., ScalarIndex.TURN_NUMBER]

    @property
    def player_on_turn(self):
        return self.scalars[..., ScalarIndex.PLAYER_ON_TURN]

    @property
    def starting_player(self):
        return self.scalars[..., ScalarIndex.STARTING_PLAYER]

    @property
    def game_over(self):
        return self.scalars[..., ScalarIndex.GAME_OVER]

    @property
    def end_reason(self):
        return self.scalars[..., ScalarIndex.END_REASON]


@dataclass(frozen=True)
class MovesView:
    """Zero-copy view of all legal moves.

    For single-game `CrosswordGame`, sliced to `[N, ...]`.
    For `VecGameEnv`, shaped `[B, M, ...]` with valid count `num_moves[b]`.
    `static_equity` and `klv_leave_value` are None unless `include_diagnostics=True`.
    """

    move_type: np.ndarray
    row: np.ndarray
    col: np.ndarray
    dir: np.ndarray
    tiles_length: np.ndarray
    tiles_played: np.ndarray
    tiles: np.ndarray
    tile_is_blank: np.ndarray
    score: np.ndarray
    leave_counts: np.ndarray
    is_bingo: np.ndarray
    static_equity: np.ndarray | None = None
    klv_leave_value: np.ndarray | None = None


@dataclass(frozen=True)
class CSRMovesView:
    """Zero-copy flat CSR view of all legal moves across a batch of envs.

    Env `b`'s moves occupy `[move_offsets[b], move_offsets[b + 1])`.
    Every per-move array has leading dimension `total_moves == move_offsets[-1]`.
    `static_equity` and `klv_leave_value` are None unless `include_diagnostics=True`.
    All arrays (including `move_offsets`) are live views into reused internal buffers
    overwritten by the next CSR call; copy slices explicitly before stepping.
    """

    total_moves: int
    move_offsets: np.ndarray  # int32 [B + 1]
    move_env_idx: np.ndarray  # int32 [total_moves]
    move_type: np.ndarray  # uint8 [total_moves]
    row: np.ndarray  # uint8 [total_moves]
    col: np.ndarray  # uint8 [total_moves]
    dir: np.ndarray  # uint8 [total_moves]
    tiles_length: np.ndarray  # uint8 [total_moves]
    tiles_played: np.ndarray  # uint8 [total_moves]
    tiles: np.ndarray  # uint8 [total_moves, 15]
    tile_is_blank: np.ndarray  # uint8 [total_moves, 15]
    score: np.ndarray  # int32 [total_moves]
    leave_counts: np.ndarray  # uint8 [total_moves, 27]
    is_bingo: np.ndarray  # uint8 [total_moves]
    static_equity: np.ndarray | None = None
    klv_leave_value: np.ndarray | None = None

    @property
    def num_moves(self) -> np.ndarray:
        return self.move_offsets[1:] - self.move_offsets[:-1]


class _ObsBufferPool:
    def __init__(self, batch_size: int) -> None:
        self.batch_size = batch_size
        self.board_tiles = np.zeros((batch_size, BOARD_DIM, BOARD_DIM), dtype=np.uint8)
        self.board_is_blank = np.zeros((batch_size, BOARD_DIM, BOARD_DIM), dtype=np.uint8)
        self.cross_sets = np.zeros((batch_size, BOARD_DIM, BOARD_DIM, 2), dtype=np.uint64)
        self.cross_scores = np.zeros((batch_size, BOARD_DIM, BOARD_DIM, 2), dtype=np.int32)
        self.anchors = np.zeros((batch_size, BOARD_DIM, BOARD_DIM, 2), dtype=np.uint8)
        self.my_rack = np.zeros((batch_size, ALPHABET_SIZE), dtype=np.uint8)
        self.unseen_counts = np.zeros((batch_size, ALPHABET_SIZE), dtype=np.uint8)
        self.scalars = np.zeros((batch_size, NUM_SCALARS), dtype=np.int32)

    def ffi_args(self) -> tuple:
        return (
            *slice_u8(self.board_tiles),
            *slice_u8(self.board_is_blank),
            *slice_u64(self.cross_sets),
            *slice_i32(self.cross_scores),
            *slice_u8(self.anchors),
            *slice_u8(self.my_rack),
            *slice_u8(self.unseen_counts),
            *slice_i32(self.scalars),
        )

    def view(self, squeeze: bool = False) -> ObsView:
        if squeeze:
            return ObsView(
                board_tiles=self.board_tiles[0],
                board_is_blank=self.board_is_blank[0],
                cross_sets=self.cross_sets[0],
                cross_scores=self.cross_scores[0],
                anchors=self.anchors[0],
                my_rack=self.my_rack[0],
                unseen_counts=self.unseen_counts[0],
                scalars=self.scalars[0],
            )
        return ObsView(
            board_tiles=self.board_tiles,
            board_is_blank=self.board_is_blank,
            cross_sets=self.cross_sets,
            cross_scores=self.cross_scores,
            anchors=self.anchors,
            my_rack=self.my_rack,
            unseen_counts=self.unseen_counts,
            scalars=self.scalars,
        )


class _MoveBufferPool:
    def __init__(self, batch_size: int, max_moves: int, include_diagnostics: bool) -> None:
        self.batch_size = batch_size
        self.include_diagnostics = include_diagnostics
        self.allocate(max_moves)

    def allocate(self, max_moves: int) -> None:
        self.max_moves = int(max_moves)
        b, m = self.batch_size, self.max_moves
        self.move_type = np.zeros((b, m), dtype=np.uint8)
        self.row = np.zeros((b, m), dtype=np.uint8)
        self.col = np.zeros((b, m), dtype=np.uint8)
        self.dir = np.zeros((b, m), dtype=np.uint8)
        self.tiles_length = np.zeros((b, m), dtype=np.uint8)
        self.tiles_played = np.zeros((b, m), dtype=np.uint8)
        self.tiles = np.zeros((b, m, MOVE_MAX_TILES), dtype=np.uint8)
        self.tile_is_blank = np.zeros((b, m, MOVE_MAX_TILES), dtype=np.uint8)
        self.score = np.zeros((b, m), dtype=np.int32)
        self.leave_counts = np.zeros((b, m, ALPHABET_SIZE), dtype=np.uint8)
        self.is_bingo = np.zeros((b, m), dtype=np.uint8)
        if self.include_diagnostics:
            self.static_equity: np.ndarray | None = np.zeros((b, m), dtype=np.float32)
            self.klv_leave_value: np.ndarray | None = np.zeros((b, m), dtype=np.float32)
        else:
            self.static_equity = None
            self.klv_leave_value = None

    def ffi_args(self) -> tuple:
        return (
            *slice_u8(self.move_type),
            *slice_u8(self.row),
            *slice_u8(self.col),
            *slice_u8(self.dir),
            *slice_u8(self.tiles_length),
            *slice_u8(self.tiles_played),
            *slice_u8(self.tiles),
            *slice_u8(self.tile_is_blank),
            *slice_i32(self.score),
            *slice_u8(self.leave_counts),
            *slice_u8(self.is_bingo),
            *slice_f32(self.static_equity),
            *slice_f32(self.klv_leave_value),
        )

    def view_single(self, n: int) -> MovesView:
        return MovesView(
            move_type=self.move_type[0, :n],
            row=self.row[0, :n],
            col=self.col[0, :n],
            dir=self.dir[0, :n],
            tiles_length=self.tiles_length[0, :n],
            tiles_played=self.tiles_played[0, :n],
            tiles=self.tiles[0, :n],
            tile_is_blank=self.tile_is_blank[0, :n],
            score=self.score[0, :n],
            leave_counts=self.leave_counts[0, :n],
            is_bingo=self.is_bingo[0, :n],
            static_equity=(self.static_equity[0, :n] if self.static_equity is not None else None),
            klv_leave_value=(
                self.klv_leave_value[0, :n] if self.klv_leave_value is not None else None
            ),
        )

    def view_batch(self) -> MovesView:
        return MovesView(
            move_type=self.move_type,
            row=self.row,
            col=self.col,
            dir=self.dir,
            tiles_length=self.tiles_length,
            tiles_played=self.tiles_played,
            tiles=self.tiles,
            tile_is_blank=self.tile_is_blank,
            score=self.score,
            leave_counts=self.leave_counts,
            is_bingo=self.is_bingo,
            static_equity=self.static_equity,
            klv_leave_value=self.klv_leave_value,
        )


class _CSRMoveBufferPool:
    def __init__(self, max_total_moves: int, include_diagnostics: bool) -> None:
        self.include_diagnostics = include_diagnostics
        self.allocate(max_total_moves)

    def allocate(self, max_total_moves: int) -> None:
        self.max_total_moves = max(64, int(max_total_moves))
        t = self.max_total_moves
        self.move_env_idx = np.zeros((t,), dtype=np.int32)
        self.move_type = np.zeros((t,), dtype=np.uint8)
        self.row = np.zeros((t,), dtype=np.uint8)
        self.col = np.zeros((t,), dtype=np.uint8)
        self.dir = np.zeros((t,), dtype=np.uint8)
        self.tiles_length = np.zeros((t,), dtype=np.uint8)
        self.tiles_played = np.zeros((t,), dtype=np.uint8)
        self.tiles = np.zeros((t, MOVE_MAX_TILES), dtype=np.uint8)
        self.tile_is_blank = np.zeros((t, MOVE_MAX_TILES), dtype=np.uint8)
        self.score = np.zeros((t,), dtype=np.int32)
        self.leave_counts = np.zeros((t, ALPHABET_SIZE), dtype=np.uint8)
        self.is_bingo = np.zeros((t,), dtype=np.uint8)
        if self.include_diagnostics:
            self.static_equity: np.ndarray | None = np.zeros((t,), dtype=np.float32)
            self.klv_leave_value: np.ndarray | None = np.zeros((t,), dtype=np.float32)
        else:
            self.static_equity = None
            self.klv_leave_value = None

    def ffi_args(self) -> tuple:
        return (
            *slice_i32(self.move_env_idx),
            *slice_u8(self.move_type),
            *slice_u8(self.row),
            *slice_u8(self.col),
            *slice_u8(self.dir),
            *slice_u8(self.tiles_length),
            *slice_u8(self.tiles_played),
            *slice_u8(self.tiles),
            *slice_u8(self.tile_is_blank),
            *slice_i32(self.score),
            *slice_u8(self.leave_counts),
            *slice_u8(self.is_bingo),
            *slice_f32(self.static_equity),
            *slice_f32(self.klv_leave_value),
        )

    def view(self, total_moves: int, move_offsets: np.ndarray) -> CSRMovesView:
        n = int(total_moves)
        return CSRMovesView(
            total_moves=n,
            move_offsets=move_offsets,
            move_env_idx=self.move_env_idx[:n],
            move_type=self.move_type[:n],
            row=self.row[:n],
            col=self.col[:n],
            dir=self.dir[:n],
            tiles_length=self.tiles_length[:n],
            tiles_played=self.tiles_played[:n],
            tiles=self.tiles[:n],
            tile_is_blank=self.tile_is_blank[:n],
            score=self.score[:n],
            leave_counts=self.leave_counts[:n],
            is_bingo=self.is_bingo[:n],
            static_equity=(self.static_equity[:n] if self.static_equity is not None else None),
            klv_leave_value=(
                self.klv_leave_value[:n] if self.klv_leave_value is not None else None
            ),
        )


def _empty_obs_ffi_args() -> tuple:
    return (
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u64(_EMPTY_U64),
        *slice_i32(_EMPTY_I32),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_i32(_EMPTY_I32),
    )


def _empty_csr_ffi_args() -> tuple:
    return (
        *slice_i32(_EMPTY_I32),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_i32(_EMPTY_I32),
        *slice_u8(_EMPTY_U8),
        *slice_u8(_EMPTY_U8),
        *slice_f32(_EMPTY_F32),
        *slice_f32(_EMPTY_F32),
    )


class GameContext:
    """Shared read-only lexicon context (NWL23.kwg + optional NWL23.klv2 + layout/LD)."""

    def __init__(
        self,
        data_dir: Path | str | None = None,
        lexicon: str = "NWL23",
        use_wmp: bool = True,
        use_rit: bool = False,
        lib_path: Path | str | None = None,
    ) -> None:
        self._lib = load_lib(lib_path)
        self.data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        self.lexicon = str(lexicon)
        self.use_wmp = bool(use_wmp)
        self.use_rit = bool(use_rit)
        self._closed = False
        self._children: weakref.WeakSet = weakref.WeakSet()

        # Load required KWG lexicon
        kwg_path = self.data_dir / "lexica" / f"{self.lexicon}.kwg"
        if not kwg_path.is_file():
            raise EngineError(Status.ERR_LOAD_FAILED, f"Lexicon KWG not found: {kwg_path}")
        self._kwg_path = kwg_path
        self._kwg = np.ascontiguousarray(np.fromfile(kwg_path, dtype="<u4"), dtype=np.uint32)
        if self._kwg.size < 2:
            raise EngineError(Status.ERR_LOAD_FAILED, f"Invalid KWG file: {kwg_path}")

        # Load optional KLV2 leave table (used strictly for HastyBot baseline / diagnostics)
        klv_candidates = [
            self.data_dir / "lexica" / f"{self.lexicon}.klv2",
            self.data_dir / "leaves" / f"{self.lexicon}.klv2",
        ]
        klv_path = next((p for p in klv_candidates if p.is_file()), None)
        if klv_path is not None:
            raw = klv_path.read_bytes()
            if len(raw) < 8:
                raise EngineError(Status.ERR_LOAD_FAILED, f"Truncated KLV2 file: {klv_path}")
            kwg_sz = struct.unpack_from("<I", raw, 0)[0]
            off = 4 + 4 * kwg_sz
            if off + 4 > len(raw):
                raise EngineError(Status.ERR_LOAD_FAILED, f"Truncated KLV2 KWG section: {klv_path}")
            num_lv = struct.unpack_from("<I", raw, off)[0]
            if off + 4 + 4 * num_lv > len(raw):
                raise EngineError(Status.ERR_LOAD_FAILED, f"Truncated KLV2 leave floats: {klv_path}")
            self._klv_kwg = np.ascontiguousarray(
                np.frombuffer(raw, dtype="<u4", count=kwg_sz, offset=4), dtype=np.uint32
            )
            self._klv_vals = np.ascontiguousarray(
                np.frombuffer(raw, dtype="<f4", count=num_lv, offset=off + 4), dtype=np.float32
            )
            self._klv_wc = np.zeros((kwg_sz,), dtype=np.uint32)
            check_status(
                self._lib.zb_engine_klv_build_counts(
                    *slice_u32(self._klv_kwg), *slice_u32(self._klv_wc)
                ),
                "zb_engine_klv_build_counts",
            )
        else:
            self._klv_kwg = _EMPTY_U32
            self._klv_wc = _EMPTY_U32
            self._klv_vals = _EMPTY_F32

        self.letter_mult = _STD_LETTER_MULT
        self.word_mult = _STD_WORD_MULT
        self.bonus_raw = _STD_BONUS_RAW
        self.tile_counts = _STD_TILE_COUNTS
        self.tile_scores = _STD_TILE_SCORES

    def _lex_ffi_args(self) -> tuple:
        if self._closed:
            raise RuntimeError("GameContext has been closed")
        return (
            *slice_u32(self._kwg),
            *slice_u32(self._klv_kwg),
            *slice_u32(self._klv_wc),
            *slice_f32(self._klv_vals),
        )

    @property
    def handle(self) -> int:
        if self._closed:
            raise RuntimeError("GameContext has been closed")
        return id(self)

    def xoshiro_seeds(self, master_seed: int, count: int) -> np.ndarray:
        """Generate Xoshiro256++ seed sequence matching standard paired-seed evaluation."""
        if self._closed:
            raise RuntimeError("GameContext has been closed")
        if master_seed < 0:
            raise ValueError(f"master_seed must be non-negative, got {master_seed}")
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        seeds = np.empty((count,), dtype=np.uint64)
        if count > 0:
            check_status(
                self._lib.zb_engine_xoshiro_seeds(int(master_seed), *slice_u64(seeds), int(count)),
                "zb_engine_xoshiro_seeds",
            )
        return seeds

    def close(self) -> None:
        children = getattr(self, "_children", None)
        if children is not None:
            for child in list(children):
                child.close()
            children.clear()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class CrosswordGame:
    """Single-game stateful environment backed by the MIT Blood engine."""

    def __init__(
        self,
        ctx: GameContext,
        max_moves: int = 4096,
        initial_move_capacity: int = 2048,
        include_diagnostics: bool = False,
    ) -> None:
        if ctx._closed:
            raise RuntimeError("GameContext has been closed")
        self._ctx = ctx
        self._lib = ctx._lib
        self._closed = False
        ctx._children.add(self)

        self._states = np.zeros((1,), dtype=ENGINE_STATE_DTYPE)
        self._moves_cap = max(16, int(initial_move_capacity))
        self._moves_bufs = [
            np.zeros((self._moves_cap,), dtype=ENGINE_MOVE_DTYPE),
            np.zeros((self._moves_cap,), dtype=ENGINE_MOVE_DTYPE),
        ]
        self._offs_bufs = [
            np.zeros((2,), dtype=np.int32),
            np.zeros((2,), dtype=np.int32),
        ]
        self._active = 0
        self._csr_offs_dummy = np.zeros((2,), dtype=np.int32)
        self._num_moves_buf = np.zeros((1,), dtype=np.int32)

        self._obs_pool = _ObsBufferPool(batch_size=1)
        self._move_pool = _MoveBufferPool(
            batch_size=1,
            max_moves=max(16, int(max_moves)),
            include_diagnostics=include_diagnostics,
        )

    def _check_open(self) -> None:
        if self._closed or self._ctx._closed:
            raise RuntimeError("CrosswordGame has been closed")
        ensure_blood_thread(self._lib)

    @property
    def handle(self) -> int:
        self._check_open()
        return id(self)

    def reset_paired(self, seed: int, starting_player: int) -> None:
        self._check_open()
        seeds_arr = np.array([int(seed)], dtype=np.uint64)
        starts_arr = np.array([int(starting_player)], dtype=np.int32)
        check_status(
            self._lib.zb_engine_reset_paired_batch(
                *slice_struct(self._states, 1),
                *slice_u64(seeds_arr),
                *slice_i32(starts_arr),
                *slice_u8(_EMPTY_U8),
                1,
            ),
            "zb_engine_reset_paired_batch",
        )
        self._offs_bufs[0][:] = 0
        self._offs_bufs[1][:] = 0

    def get_obs(self) -> ObsView:
        self._check_open()
        check_status(
            self._lib.zb_engine_get_obs_batch(
                *slice_u32(self._ctx._kwg),
                *slice_struct(self._states, 1),
                *slice_u8(_EMPTY_U8),
                1,
                *self._obs_pool.ffi_args(),
            ),
            "zb_engine_get_obs_batch",
        )
        return self._obs_pool.view(squeeze=True)

    def gen_moves(
        self,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> MovesView:
        self._check_open()
        prev_idx = self._active
        next_idx = 1 - self._active
        empty_obs = _empty_obs_ffi_args()
        empty_csr = _empty_csr_ffi_args()
        rc = self._lib.zb_engine_step_obs_gen_csr(
            *self._ctx._lex_ffi_args(),
            *slice_struct(self._states, 1),
            *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
            *slice_i32(self._offs_bufs[prev_idx]),
            *slice_i32(_EMPTY_I32),
            int(Policy.NONE),
            *slice_u8(_EMPTY_U8),
            1,
            0,
            int(sort_by_equity),
            int(sort_moves),
            1,
            *empty_obs,
            *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
            *slice_i32(self._offs_bufs[next_idx]),
            *slice_i32(self._csr_offs_dummy),
            *empty_csr,
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(int(self._offs_bufs[next_idx][1]), self._moves_cap * 2)
            self._moves_cap = needed
            self._moves_bufs[next_idx] = np.zeros((needed,), dtype=ENGINE_MOVE_DTYPE)
            rc = self._lib.zb_engine_step_obs_gen_csr(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, 1),
                *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
                *slice_i32(self._offs_bufs[prev_idx]),
                *slice_i32(_EMPTY_I32),
                int(Policy.NONE),
                *slice_u8(_EMPTY_U8),
                1,
                0,
                int(sort_by_equity),
                int(sort_moves),
                1,
                *empty_obs,
                *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
                *slice_i32(self._offs_bufs[next_idx]),
                *slice_i32(self._csr_offs_dummy),
                *empty_csr,
            )
        check_status(rc, "zb_engine_step_obs_gen_csr")
        self._active = next_idx

        n = int(self._offs_bufs[next_idx][1])
        if n > self._move_pool.max_moves:
            self._move_pool.allocate(max(n, self._move_pool.max_moves * 2))
        rc = self._lib.zb_engine_unpack_moves_padded(
            *slice_struct(self._states, 1),
            *slice_u32(self._ctx._klv_kwg),
            *slice_u32(self._ctx._klv_wc),
            *slice_f32(self._ctx._klv_vals),
            *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
            *slice_i32(self._offs_bufs[next_idx]),
            *slice_u8(_EMPTY_U8),
            1,
            self._move_pool.max_moves,
            *slice_i32(self._num_moves_buf),
            *self._move_pool.ffi_args(),
        )
        check_status(rc, "zb_engine_unpack_moves_padded")
        return self._move_pool.view_single(int(self._num_moves_buf[0]))

    def play_move_idx(self, move_idx: int) -> None:
        self._check_open()
        check_status(
            self._lib.zb_engine_play_move_idx(
                *slice_struct(self._states, 1),
                *slice_struct(self._moves_bufs[self._active], self._moves_bufs[self._active].shape[0]),
                *slice_i32(self._offs_bufs[self._active]),
                0,
                int(move_idx),
            ),
            "zb_engine_play_move_idx",
        )

    def play_greedy(self) -> None:
        self._check_open()
        check_status(
            self._lib.zb_engine_play_policy_batch(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, 1),
                *slice_u8(_EMPTY_U8),
                int(Policy.GREEDY),
                1,
                1,
            ),
            "zb_engine_play_policy_batch(greedy)",
        )

    def play_hasty(self) -> None:
        self._check_open()
        check_status(
            self._lib.zb_engine_play_policy_batch(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, 1),
                *slice_u8(_EMPTY_U8),
                int(Policy.HASTY),
                1,
                1,
            ),
            "zb_engine_play_policy_batch(hasty)",
        )

    def get_scores(self) -> tuple[int, int]:
        self._check_open()
        s = self._states[0]["scores"]
        return int(s[0]), int(s[1])

    def get_rack(self, player_idx: int) -> np.ndarray:
        self._check_open()
        p = int(player_idx)
        if p not in (0, 1):
            raise EngineError(Status.ERR_INVALID_ARG, f"player_idx must be 0 or 1, got {p}")
        base = p * ALPHABET_SIZE
        return self._states[0]["racks"][base : base + ALPHABET_SIZE].copy()

    def move_list_capacity(self) -> int:
        self._check_open()
        return int(self._moves_cap)

    def format_move(self, move_idx: int) -> str:
        self._check_open()
        buf = np.zeros((128,), dtype=np.uint8)
        check_status(
            self._lib.zb_engine_format_move(
                *slice_struct(self._states, 1),
                *slice_struct(self._moves_bufs[self._active], self._moves_bufs[self._active].shape[0]),
                *slice_i32(self._offs_bufs[self._active]),
                0,
                int(move_idx),
                *slice_u8(buf),
            ),
            "zb_engine_format_move",
        )
        return bytes(buf).split(b"\x00", 1)[0].decode("utf-8", errors="replace")

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class VecGameEnv:
    """Multi-threaded vectorized Scrabble environment backed by the MIT Blood engine."""

    def __init__(
        self,
        ctx: GameContext,
        batch_size: int,
        num_threads: int | None = None,
        max_moves: int = 4096,
        initial_move_capacity: int = 2048,
        include_diagnostics: bool = False,
        initial_csr_capacity: int | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if ctx._closed:
            raise RuntimeError("GameContext has been closed")
        if num_threads is None:
            num_threads = min(batch_size, os.cpu_count() or 1, 20)
        self._ctx = ctx
        self._lib = ctx._lib
        self._closed = False
        self.batch_size = int(batch_size)
        self.num_threads = max(1, int(num_threads))
        self._include_diagnostics = bool(include_diagnostics)
        self._initial_max_moves = max(16, int(max_moves))
        self._initial_csr_capacity = (
            max(64, int(initial_csr_capacity))
            if initial_csr_capacity is not None
            else max(self.batch_size * 768, 4096)
        )
        ctx._children.add(self)

        self._states = np.zeros((self.batch_size,), dtype=ENGINE_STATE_DTYPE)
        init_stored = max(self.batch_size * 256, self._initial_csr_capacity, int(initial_move_capacity))
        self._moves_bufs = [
            np.zeros((init_stored,), dtype=ENGINE_MOVE_DTYPE),
            np.zeros((init_stored,), dtype=ENGINE_MOVE_DTYPE),
        ]
        self._offs_bufs = [
            np.zeros((self.batch_size + 1,), dtype=np.int32),
            np.zeros((self.batch_size + 1,), dtype=np.int32),
        ]
        self._active = 0

        self._obs_pool = _ObsBufferPool(self.batch_size)
        self._move_pool: _MoveBufferPool | None = None
        self._csr_pool: _CSRMoveBufferPool | None = None
        self._num_moves = np.zeros((self.batch_size,), dtype=np.int32)
        self._move_offsets = np.zeros((self.batch_size + 1,), dtype=np.int32)

    def _check_open(self) -> None:
        if self._closed or self._ctx._closed:
            raise RuntimeError("VecGameEnv has been closed")
        ensure_blood_thread(self._lib)

    def _ensure_padded_pool(self) -> _MoveBufferPool:
        if self._move_pool is None:
            self._move_pool = _MoveBufferPool(
                self.batch_size, self._initial_max_moves, self._include_diagnostics
            )
        return self._move_pool

    def _ensure_csr_pool(self) -> _CSRMoveBufferPool:
        if self._csr_pool is None:
            self._csr_pool = _CSRMoveBufferPool(
                self._initial_csr_capacity, self._include_diagnostics
            )
        return self._csr_pool

    @property
    def handle(self) -> int:
        self._check_open()
        return id(self)

    def _as_mask(self, env_mask: np.ndarray | None) -> np.ndarray | None:
        if env_mask is None:
            return None
        arr = np.ascontiguousarray(env_mask, dtype=np.uint8)
        if arr.shape != (self.batch_size,):
            raise ValueError(f"env_mask shape {arr.shape} != ({self.batch_size},)")
        return arr

    def reset_paired(
        self,
        seeds: np.ndarray,
        starting_players: np.ndarray,
        env_mask: np.ndarray | None = None,
    ) -> None:
        self._check_open()
        seeds_arr = np.ascontiguousarray(seeds, dtype=np.uint64)
        starts_arr = np.ascontiguousarray(starting_players, dtype=np.int32)
        if seeds_arr.shape != (self.batch_size,):
            raise ValueError(f"seeds shape {seeds_arr.shape} != ({self.batch_size},)")
        if starts_arr.shape != (self.batch_size,):
            raise ValueError(
                f"starting_players shape {starts_arr.shape} != ({self.batch_size},)"
            )
        mask = self._as_mask(env_mask)
        check_status(
            self._lib.zb_engine_reset_paired_batch(
                *slice_struct(self._states, self.batch_size),
                *slice_u64(seeds_arr),
                *slice_i32(starts_arr),
                *slice_u8(mask),
                self.batch_size,
            ),
            "zb_engine_reset_paired_batch",
        )
        if mask is None:
            self._offs_bufs[self._active][:] = 0

    def play_policy(self, policy: Policy | int, env_mask: np.ndarray | None = None) -> None:
        self._check_open()
        mask = self._as_mask(env_mask)
        check_status(
            self._lib.zb_engine_play_policy_batch(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, self.batch_size),
                *slice_u8(mask),
                int(policy),
                self.batch_size,
                self.num_threads,
            ),
            "zb_engine_play_policy_batch",
        )

    def observe_and_gen(
        self,
        env_mask: np.ndarray | None = None,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, MovesView, np.ndarray]:
        return self.step_obs_gen(
            move_indices=None,
            auto_reply_policy=Policy.NONE,
            env_mask=env_mask,
            sort_by_equity=sort_by_equity,
            sort_moves=sort_moves,
        )

    def step_obs_gen(
        self,
        move_indices: np.ndarray | None,
        auto_reply_policy: Policy | int = Policy.NONE,
        env_mask: np.ndarray | None = None,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, MovesView, np.ndarray]:
        self._check_open()
        moves_idx_arr: np.ndarray | None
        if move_indices is None:
            moves_idx_arr = None
        else:
            moves_idx_arr = np.ascontiguousarray(move_indices, dtype=np.int32)
            if moves_idx_arr.shape != (self.batch_size,):
                raise ValueError(
                    f"move_indices shape {moves_idx_arr.shape} != ({self.batch_size},)"
                )
        mask = self._as_mask(env_mask)
        move_pool = self._ensure_padded_pool()

        prev_idx = self._active
        next_idx = 1 - self._active
        empty_csr = _empty_csr_ffi_args()
        rc = self._lib.zb_engine_step_obs_gen_csr(
            *self._ctx._lex_ffi_args(),
            *slice_struct(self._states, self.batch_size),
            *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
            *slice_i32(self._offs_bufs[prev_idx]),
            *slice_i32(moves_idx_arr),
            int(auto_reply_policy),
            *slice_u8(mask),
            self.batch_size,
            0,
            int(sort_by_equity),
            int(sort_moves),
            self.num_threads,
            *self._obs_pool.ffi_args(),
            *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
            *slice_i32(self._offs_bufs[next_idx]),
            *slice_i32(self._move_offsets),
            *empty_csr,
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(int(self._offs_bufs[next_idx][-1]), self._moves_bufs[next_idx].shape[0] * 2)
            self._moves_bufs[next_idx] = np.zeros((needed,), dtype=ENGINE_MOVE_DTYPE)
            rc = self._lib.zb_engine_step_obs_gen_csr(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, self.batch_size),
                *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
                *slice_i32(self._offs_bufs[prev_idx]),
                *slice_i32(_EMPTY_I32),
                int(Policy.NONE),
                *slice_u8(mask),
                self.batch_size,
                0,
                int(sort_by_equity),
                int(sort_moves),
                self.num_threads,
                *self._obs_pool.ffi_args(),
                *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
                *slice_i32(self._offs_bufs[next_idx]),
                *slice_i32(self._move_offsets),
                *empty_csr,
            )
        check_status(rc, "zb_engine_step_obs_gen_csr")
        self._active = next_idx

        rc = self._lib.zb_engine_unpack_moves_padded(
            *slice_struct(self._states, self.batch_size),
            *slice_u32(self._ctx._klv_kwg),
            *slice_u32(self._ctx._klv_wc),
            *slice_f32(self._ctx._klv_vals),
            *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
            *slice_i32(self._offs_bufs[next_idx]),
            *slice_u8(mask),
            self.batch_size,
            move_pool.max_moves,
            *slice_i32(self._num_moves),
            *move_pool.ffi_args(),
        )
        if rc == Status.ERR_CAPACITY:
            needed_m = max(int(self._num_moves.max(initial=0)), move_pool.max_moves * 2)
            move_pool.allocate(needed_m)
            # Pass mask=None on regrow so previously masked-out slots are preserved in the new buffer!
            rc = self._lib.zb_engine_unpack_moves_padded(
                *slice_struct(self._states, self.batch_size),
                *slice_u32(self._ctx._klv_kwg),
                *slice_u32(self._ctx._klv_wc),
                *slice_f32(self._ctx._klv_vals),
                *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
                *slice_i32(self._offs_bufs[next_idx]),
                *slice_u8(_EMPTY_U8),
                self.batch_size,
                move_pool.max_moves,
                *slice_i32(self._num_moves),
                *move_pool.ffi_args(),
            )
        check_status(rc, "zb_engine_unpack_moves_padded")
        return self._obs_pool.view(squeeze=False), move_pool.view_batch(), self._num_moves

    def observe_and_gen_csr(
        self,
        env_mask: np.ndarray | None = None,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        return self.step_obs_gen_csr(
            move_indices=None,
            auto_reply_policy=Policy.NONE,
            env_mask=env_mask,
            sort_by_equity=sort_by_equity,
            sort_moves=sort_moves,
        )

    def step_obs_gen_csr(
        self,
        move_indices: np.ndarray | None,
        auto_reply_policy: Policy | int = Policy.NONE,
        env_mask: np.ndarray | None = None,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        self._check_open()
        moves_idx_arr: np.ndarray | None
        if move_indices is None:
            moves_idx_arr = None
        else:
            moves_idx_arr = np.ascontiguousarray(move_indices, dtype=np.int32)
            if moves_idx_arr.shape != (self.batch_size,):
                raise ValueError(
                    f"move_indices shape {moves_idx_arr.shape} != ({self.batch_size},)"
                )
        mask = self._as_mask(env_mask)
        csr_pool = self._ensure_csr_pool()

        prev_idx = self._active
        next_idx = 1 - self._active
        rc = self._lib.zb_engine_step_obs_gen_csr(
            *self._ctx._lex_ffi_args(),
            *slice_struct(self._states, self.batch_size),
            *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
            *slice_i32(self._offs_bufs[prev_idx]),
            *slice_i32(moves_idx_arr),
            int(auto_reply_policy),
            *slice_u8(mask),
            self.batch_size,
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            self.num_threads,
            *self._obs_pool.ffi_args(),
            *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
            *slice_i32(self._offs_bufs[next_idx]),
            *slice_i32(self._move_offsets),
            *csr_pool.ffi_args(),
        )
        if rc == Status.ERR_CAPACITY:
            needed_stored = int(self._offs_bufs[next_idx][-1])
            needed_csr = int(self._move_offsets[-1])
            if needed_stored > self._moves_bufs[next_idx].shape[0]:
                self._moves_bufs[next_idx] = np.zeros(
                    (max(needed_stored, self._moves_bufs[next_idx].shape[0] * 2),),
                    dtype=ENGINE_MOVE_DTYPE,
                )
            if needed_csr > csr_pool.max_total_moves:
                csr_pool.allocate(max(needed_csr, csr_pool.max_total_moves * 2))
            rc = self._lib.zb_engine_step_obs_gen_csr(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, self.batch_size),
                *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
                *slice_i32(self._offs_bufs[prev_idx]),
                *slice_i32(_EMPTY_I32),
                int(Policy.NONE),
                *slice_u8(mask),
                self.batch_size,
                csr_pool.max_total_moves,
                int(sort_by_equity),
                int(sort_moves),
                self.num_threads,
                *self._obs_pool.ffi_args(),
                *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
                *slice_i32(self._offs_bufs[next_idx]),
                *slice_i32(self._move_offsets),
                *csr_pool.ffi_args(),
            )
        check_status(rc, "zb_engine_step_obs_gen_csr")
        self._active = next_idx
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

    def repack_moves_csr(self, env_mask: np.ndarray | None = None) -> CSRMovesView:
        """Repack already-generated internal MoveLists for `env_mask` into flat CSR buffers
        without regenerating moves."""
        self._check_open()
        mask = self._as_mask(env_mask)
        csr_pool = self._ensure_csr_pool()
        act = self._active
        rc = self._lib.zb_engine_unpack_moves_csr(
            *slice_struct(self._states, self.batch_size),
            *slice_u32(self._ctx._klv_kwg),
            *slice_u32(self._ctx._klv_wc),
            *slice_f32(self._ctx._klv_vals),
            *slice_struct(self._moves_bufs[act], self._moves_bufs[act].shape[0]),
            *slice_i32(self._offs_bufs[act]),
            *slice_u8(mask),
            self.batch_size,
            csr_pool.max_total_moves,
            *slice_i32(self._move_offsets),
            *csr_pool.ffi_args(),
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.zb_engine_unpack_moves_csr(
                *slice_struct(self._states, self.batch_size),
                *slice_u32(self._ctx._klv_kwg),
                *slice_u32(self._ctx._klv_wc),
                *slice_f32(self._ctx._klv_vals),
                *slice_struct(self._moves_bufs[act], self._moves_bufs[act].shape[0]),
                *slice_i32(self._offs_bufs[act]),
                *slice_u8(mask),
                self.batch_size,
                csr_pool.max_total_moves,
                *slice_i32(self._move_offsets),
                *csr_pool.ffi_args(),
            )
        check_status(rc, "zb_engine_unpack_moves_csr")
        total_moves = int(self._move_offsets[-1])
        return csr_pool.view(total_moves, self._move_offsets)

    def _run_fork_csr(
        self,
        mode: int,
        flag: int,
        src_vec: VecGameEnv,
        se: np.ndarray,
        cm: np.ndarray | None,
        ws: np.ndarray | None,
        bt0: np.ndarray | None,
        bt1: np.ndarray | None,
        aux_racks: np.ndarray | None,
        aux_exch: np.ndarray | None,
        sort_by_equity: bool,
        sort_moves: bool,
        label: str,
    ) -> tuple[ObsView, CSRMovesView]:
        self._check_open()
        src_vec._check_open()
        if src_vec is self:
            raise ValueError("fork src_vec must be distinct from destination VecGameEnv")
        csr_pool = self._ensure_csr_pool()
        src_act = src_vec._active
        next_idx = 1 - self._active
        rc = self._lib.zb_engine_fork_csr(
            int(mode),
            int(flag),
            *self._ctx._lex_ffi_args(),
            *slice_struct(self._states, self.batch_size),
            *slice_struct(src_vec._states, src_vec.batch_size),
            *slice_struct(src_vec._moves_bufs[src_act], src_vec._moves_bufs[src_act].shape[0]),
            *slice_i32(src_vec._offs_bufs[src_act]),
            *slice_i32(se),
            *slice_i32(cm),
            *slice_u64(ws),
            *slice_u8(bt0),
            *slice_u8(bt1),
            *slice_u8(aux_racks),
            *slice_u8(aux_exch),
            self.batch_size,
            src_vec.batch_size,
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            self.num_threads,
            *self._obs_pool.ffi_args(),
            *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
            *slice_i32(self._offs_bufs[next_idx]),
            *slice_i32(self._move_offsets),
            *csr_pool.ffi_args(),
        )
        if rc == Status.ERR_CAPACITY:
            needed_stored = int(self._offs_bufs[next_idx][-1])
            needed_csr = int(self._move_offsets[-1])
            if needed_stored > self._moves_bufs[next_idx].shape[0]:
                self._moves_bufs[next_idx] = np.zeros(
                    (max(needed_stored, self._moves_bufs[next_idx].shape[0] * 2),),
                    dtype=ENGINE_MOVE_DTYPE,
                )
            if needed_csr > csr_pool.max_total_moves:
                csr_pool.allocate(max(needed_csr, csr_pool.max_total_moves * 2))
            active_mask = np.ascontiguousarray((se >= 0), dtype=np.uint8)
            prev_idx = self._active
            rc = self._lib.zb_engine_step_obs_gen_csr(
                *self._ctx._lex_ffi_args(),
                *slice_struct(self._states, self.batch_size),
                *slice_struct(self._moves_bufs[prev_idx], self._moves_bufs[prev_idx].shape[0]),
                *slice_i32(self._offs_bufs[prev_idx]),
                *slice_i32(_EMPTY_I32),
                int(Policy.NONE),
                *slice_u8(active_mask),
                self.batch_size,
                csr_pool.max_total_moves,
                int(sort_by_equity),
                int(sort_moves),
                self.num_threads,
                *self._obs_pool.ffi_args(),
                *slice_struct(self._moves_bufs[next_idx], self._moves_bufs[next_idx].shape[0]),
                *slice_i32(self._offs_bufs[next_idx]),
                *slice_i32(self._move_offsets),
                *csr_pool.ffi_args(),
            )
        check_status(rc, label)
        self._active = next_idx
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

    def fork_crn_csr(
        self,
        src_vec: VecGameEnv,
        src_env_idx: np.ndarray,
        cand_move_idx: np.ndarray,
        world_seeds: np.ndarray,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
        preserve_opp_leave: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        """Fork games from `src_vec` into `self` under Common Random Numbers (CRN)."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        ws = np.ascontiguousarray(world_seeds, dtype=np.uint64)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if ws.shape != (self.batch_size,):
            raise ValueError(f"world_seeds shape {ws.shape} != ({self.batch_size},)")
        return self._run_fork_csr(
            0, int(preserve_opp_leave), src_vec, se, cm, ws, None, None, None, None,
            sort_by_equity, sort_moves, "zb_engine_fork_csr(crn)",
        )

    def fork_bag1_exact_csr(
        self,
        src_vec: VecGameEnv,
        src_env_idx: np.ndarray,
        cand_move_idx: np.ndarray,
        bag_tile: np.ndarray,
        *,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        """Exact pure-rules bag==1 pre-endgame fork."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        bt = np.ascontiguousarray(bag_tile, dtype=np.uint8)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if bt.shape != (self.batch_size,):
            raise ValueError(f"bag_tile shape {bt.shape} != ({self.batch_size},)")
        return self._run_fork_csr(
            1, 0, src_vec, se, cm, None, bt, None, None, None,
            sort_by_equity, sort_moves, "zb_engine_fork_csr(bag1)",
        )

    def fork_bag2_exact_csr(
        self,
        src_vec: VecGameEnv,
        src_env_idx: np.ndarray,
        cand_move_idx: np.ndarray,
        bag_tile0: np.ndarray,
        bag_tile1: np.ndarray,
        *,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        """Exact pure-rules bag==2 pre-endgame fork."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        t0 = np.ascontiguousarray(bag_tile0, dtype=np.uint8)
        t1 = np.ascontiguousarray(bag_tile1, dtype=np.uint8)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if t0.shape != (self.batch_size,):
            raise ValueError(f"bag_tile0 shape {t0.shape} != ({self.batch_size},)")
        if t1.shape != (self.batch_size,):
            raise ValueError(f"bag_tile1 shape {t1.shape} != ({self.batch_size},)")
        return self._run_fork_csr(
            2, 0, src_vec, se, cm, None, t0, t1, None, None,
            sort_by_equity, sort_moves, "zb_engine_fork_csr(bag2)",
        )

    def copy_slot_from(self, src_vec: VecGameEnv, dst_idx: int = 0, src_idx: int = 0) -> None:
        """Copy full game state from `src_vec[src_idx]` into `self[dst_idx]`."""
        self._check_open()
        src_vec._check_open()
        d = int(dst_idx)
        s = int(src_idx)
        if d < 0 or d >= self.batch_size or s < 0 or s >= src_vec.batch_size:
            raise EngineError(Status.ERR_INVALID_ARG, f"copy_slot_from out of range: dst={d}, src={s}")
        self._states[d] = src_vec._states[s]
        self._states[d]["last_gen_valid"] = 0

    def fork_set_mover_rack_csr(
        self,
        src_vec: VecGameEnv,
        src_env_idx: np.ndarray,
        target_racks: np.ndarray,
        *,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        """Strictly public rack-inference fork: returns mover's hidden rack to bag, sets
        `target_racks[s, 27]` from the bag, extracts obs, and packs legal moves in CSR."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        tr = np.ascontiguousarray(target_racks, dtype=np.uint8)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if tr.shape != (self.batch_size, ALPHABET_SIZE):
            raise ValueError(f"target_racks shape {tr.shape} != ({self.batch_size}, {ALPHABET_SIZE})")
        return self._run_fork_csr(
            3, 0, src_vec, se, None, None, None, None, tr, None,
            sort_by_equity, sort_moves, "zb_engine_fork_csr(set_mover_rack)",
        )

    def fork_crn_opp_leave_csr(
        self,
        src_vec: VecGameEnv,
        src_env_idx: np.ndarray,
        cand_move_idx: np.ndarray,
        world_seeds: np.ndarray,
        opp_leaves: np.ndarray,
        opp_exchanged: np.ndarray | None = None,
        *,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> tuple[ObsView, CSRMovesView]:
        """Strictly public CRN fork using caller-supplied inferred opponent kept leaves
        `opp_leaves[S, 27]` (and optional `opp_exchanged[S, 27]` excluded from opp refill)."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        ws = np.ascontiguousarray(world_seeds, dtype=np.uint64)
        lv = np.ascontiguousarray(opp_leaves, dtype=np.uint8)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if ws.shape != (self.batch_size,):
            raise ValueError(f"world_seeds shape {ws.shape} != ({self.batch_size},)")
        if lv.shape != (self.batch_size, ALPHABET_SIZE):
            raise ValueError(f"opp_leaves shape {lv.shape} != ({self.batch_size}, {ALPHABET_SIZE})")
        if opp_exchanged is not None:
            ex: np.ndarray | None = np.ascontiguousarray(opp_exchanged, dtype=np.uint8)
            if ex.shape != (self.batch_size, ALPHABET_SIZE):
                raise ValueError(f"opp_exchanged shape {ex.shape} != ({self.batch_size}, {ALPHABET_SIZE})")
        else:
            ex = None
        return self._run_fork_csr(
            4, 0, src_vec, se, cm, ws, None, None, lv, ex,
            sort_by_equity, sort_moves, "zb_engine_fork_csr(crn_opp_leave)",
        )

    def get_scores(self) -> tuple[np.ndarray, np.ndarray]:
        self._check_open()
        scores = self._states["scores"]
        return scores[:, 0].copy(), scores[:, 1].copy()

    def get_opp_racks(self) -> np.ndarray:
        """Return opponent rack tile counts `[B, 27]` for each slot.

        PRIVILEGED / TRAINING-ONLY: Never pass to online search policies (except at
        bag == 0 where `unseen_counts` already equals opponent's exact rack).
        """
        self._check_open()
        racks = self._states["racks"].reshape(self.batch_size, 2, ALPHABET_SIZE)
        opp_idx = (1 - self._states["player_on_turn"]).astype(np.intp)
        return racks[np.arange(self.batch_size), opp_idx].copy()

    def load_cgp(self, cgp: str, *, slot: int = 0, turn_number: int = 0) -> None:
        """Load a CGP position string into `slot` of this VecGameEnv."""
        self._check_open()
        raw = np.frombuffer(cgp.encode("utf-8"), dtype=np.uint8)
        check_status(
            self._lib.zb_engine_load_cgp(
                *slice_struct(self._states, self.batch_size),
                int(slot),
                *slice_u8(raw),
                int(turn_number),
            ),
            "zb_engine_load_cgp",
        )

    def solve_endgame(
        self,
        env_mask: np.ndarray | None = None,
        *,
        plies: int = 0,
        soft_time_limit: float | None = None,
        hard_time_limit: float | None = None,
        first_win: bool = False,
        movegen_budget: int = 0,
        return_stats: bool = False,
        first_win_fallback_moves: int = 0,
        skip_word_pruning: bool = False,
        initial_window: tuple[int, int] | None = None,
        small_tt: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Solve exact pure-rules bag==0 endgames for active envs in parallel via MIT Blood.

        Strictly zero-prior (pure game rules; never touches KLV2).
        - When `movegen_budget > 0`, enforces deterministic hardware-invariant movegen budget
          with wall-clock timers disabled (passing positive `soft_time_limit` / `hard_time_limit`
          alongside `movegen_budget > 0` raises `ValueError`).
        - When `movegen_budget == 0`, uses wall-clock limits (default `0.05` / `0.15` s when omitted;
          pass `0.0` / `0.0` for unrestricted exact solving).
        """
        self._check_open()
        mask = self._as_mask(env_mask)
        best_idx = np.full((self.batch_size,), -1, dtype=np.int32)
        spread_delta = np.zeros((self.batch_size,), dtype=np.int32)
        depth = np.full((self.batch_size,), -1, dtype=np.int32)

        mb = int(movegen_budget)
        if mb < 0:
            raise ValueError(f"movegen_budget must be >= 0, got {mb}")
        if mb > 0:
            if (soft_time_limit is not None and float(soft_time_limit) > 0.0) or (
                hard_time_limit is not None and float(hard_time_limit) > 0.0
            ):
                raise ValueError(
                    "Cannot combine positive movegen_budget with positive soft_time_limit/hard_time_limit"
                )
            hard_ns = 0
        else:
            hard_s = 0.15 if hard_time_limit is None else float(hard_time_limit)
            hard_ns = int(max(0.0, hard_s) * 1e9) if hard_s > 0.0 else 0

        if int(first_win_fallback_moves) < 0 and not first_win:
            raise ValueError("first_win_fallback_moves < 0 requires first_win=True")
        has_win = 0
        wa = 0
        wb = 0
        if initial_window is not None:
            if first_win:
                raise ValueError("initial_window and first_win=True are mutually exclusive")
            wa, wb = int(initial_window[0]), int(initial_window[1])
            if wa >= wb:
                raise ValueError(f"initial_window requires alpha < beta, got ({wa}, {wb})")
            has_win = 1

        eff_plies = np.full((self.batch_size,), -1, dtype=np.int32)
        is_exact = np.zeros((self.batch_size,), dtype=np.uint8)
        movegens_spent = np.zeros((self.batch_size,), dtype=np.uint64)
        nodes_searched = np.zeros((self.batch_size,), dtype=np.uint64)

        tt_bits = 14 if small_tt else 18
        act = self._active
        check_status(
            self._lib.zb_engine_solve_endgame_batch(
                *slice_u32(self._ctx._kwg),
                *slice_struct(self._states, self.batch_size),
                *slice_struct(self._moves_bufs[act], self._moves_bufs[act].shape[0]),
                *slice_i32(self._offs_bufs[act]),
                *slice_u8(mask),
                self.batch_size,
                int(plies),
                int(bool(first_win)),
                has_win,
                wa,
                wb,
                mb,
                hard_ns,
                tt_bits,
                1,  # use_line_cache=True (SWAR line play-table cache)
                self.num_threads,
                *slice_i32(best_idx),
                *slice_i32(spread_delta),
                *slice_i32(depth),
                *slice_i32(eff_plies),
                *slice_u8(is_exact),
                *slice_u64(movegens_spent),
                *slice_u64(nodes_searched),
            ),
            "zb_engine_solve_endgame_batch",
        )
        if return_stats:
            stats = {
                "eff_plies": eff_plies,
                "is_exact": is_exact.astype(bool),
                "movegens_spent": movegens_spent,
                "nodes_searched": nodes_searched,
            }
            return best_idx, spread_delta, depth, stats
        return best_idx, spread_delta, depth

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


@dataclass(frozen=True)
class AfterstateView:
    """Post-move deterministic board representation for `N` `(parent_board, move)` items."""

    board_tiles: np.ndarray     # uint8  [N, 225]
    board_is_blank: np.ndarray  # uint8  [N, 225]
    cross_sets: np.ndarray      # uint32 [N, 225, 2]
    cross_scores: np.ndarray    # int16  [N, 225, 2]
    anchors: np.ndarray         # uint8  [N, 225, 2]
    newly_placed: np.ndarray    # uint8  [N, 225]


class AfterstatePool:
    """Multi-threaded incremental post-move board/cross-set/anchor generator (MIT Blood)."""

    def __init__(self, ctx: GameContext, num_threads: int = 16, initial_capacity: int = 4096) -> None:
        if ctx._closed:
            raise RuntimeError("GameContext has been closed")
        self._ctx = ctx
        self._lib = ctx._lib
        self._closed = False
        self.num_threads = max(1, int(num_threads))
        self._cap = 0
        self._allocate(max(64, int(initial_capacity)))
        ctx._children.add(self)

    def _allocate(self, cap: int) -> None:
        self._cap = int(cap)
        self._out_bt = np.zeros((self._cap, BOARD_SQUARES), dtype=np.uint8)
        self._out_bb = np.zeros((self._cap, BOARD_SQUARES), dtype=np.uint8)
        self._out_cs = np.zeros((self._cap, BOARD_SQUARES, 2), dtype=np.uint32)
        self._out_csc = np.zeros((self._cap, BOARD_SQUARES, 2), dtype=np.int16)
        self._out_anc = np.zeros((self._cap, BOARD_SQUARES, 2), dtype=np.uint8)
        self._out_np = np.zeros((self._cap, BOARD_SQUARES), dtype=np.uint8)

    @property
    def handle(self) -> int:
        if self._closed or self._ctx._closed:
            raise RuntimeError("AfterstatePool has been closed")
        ensure_blood_thread(self._lib)
        return id(self)

    def compute(
        self,
        pre_board_tiles: np.ndarray,
        pre_board_is_blank: np.ndarray,
        parent_idx: np.ndarray,
        move_type: np.ndarray,
        row: np.ndarray,
        col: np.ndarray,
        direction: np.ndarray,
        tiles_length: np.ndarray,
        tiles: np.ndarray,
        tile_is_blank: np.ndarray,
        copy_output: bool = False,
    ) -> AfterstateView:
        if self._closed or self._ctx._closed:
            raise RuntimeError("AfterstatePool has been closed")
        ensure_blood_thread(self._lib)
        pre_bt = np.ascontiguousarray(pre_board_tiles, dtype=np.uint8).reshape(-1, BOARD_SQUARES)
        pre_bb = np.ascontiguousarray(pre_board_is_blank, dtype=np.uint8).reshape(-1, BOARD_SQUARES)
        num_parents = int(pre_bt.shape[0])
        if pre_bb.shape != pre_bt.shape:
            raise ValueError(f"pre_board_is_blank shape {pre_bb.shape} != {pre_bt.shape}")

        p_idx = np.ascontiguousarray(parent_idx, dtype=np.int32).reshape(-1)
        n = int(p_idx.shape[0])
        if n == 0:
            return AfterstateView(
                board_tiles=self._out_bt[:0],
                board_is_blank=self._out_bb[:0],
                cross_sets=self._out_cs[:0],
                cross_scores=self._out_csc[:0],
                anchors=self._out_anc[:0],
                newly_placed=self._out_np[:0],
            )
        if n > self._cap:
            self._allocate(max(n, self._cap * 2))

        mt = np.ascontiguousarray(move_type, dtype=np.uint8).reshape(n)
        rw = np.ascontiguousarray(row, dtype=np.uint8).reshape(n)
        cl = np.ascontiguousarray(col, dtype=np.uint8).reshape(n)
        dr = np.ascontiguousarray(direction, dtype=np.uint8).reshape(n)
        tl = np.ascontiguousarray(tiles_length, dtype=np.uint8).reshape(n)
        ts = np.ascontiguousarray(tiles, dtype=np.uint8).reshape(n, MOVE_MAX_TILES)
        tb = np.ascontiguousarray(tile_is_blank, dtype=np.uint8).reshape(n, MOVE_MAX_TILES)

        rc = self._lib.zb_engine_afterstates_batch(
            *slice_u32(self._ctx._kwg),
            num_parents,
            *slice_u8(pre_bt),
            *slice_u8(pre_bb),
            n,
            *slice_i32(p_idx),
            *slice_u8(mt),
            *slice_u8(rw),
            *slice_u8(cl),
            *slice_u8(dr),
            *slice_u8(tl),
            *slice_u8(ts),
            *slice_u8(tb),
            self.num_threads,
            *slice_u8(self._out_bt[:n]),
            *slice_u8(self._out_bb[:n]),
            *slice_u32(self._out_cs[:n]),
            *slice_i16(self._out_csc[:n]),
            *slice_u8(self._out_anc[:n]),
            *slice_u8(self._out_np[:n]),
        )
        check_status(rc, "zb_engine_afterstates_batch")
        if copy_output:
            return AfterstateView(
                board_tiles=self._out_bt[:n].copy(),
                board_is_blank=self._out_bb[:n].copy(),
                cross_sets=self._out_cs[:n].copy(),
                cross_scores=self._out_csc[:n].copy(),
                anchors=self._out_anc[:n].copy(),
                newly_placed=self._out_np[:n].copy(),
            )
        return AfterstateView(
            board_tiles=self._out_bt[:n],
            board_is_blank=self._out_bb[:n],
            cross_sets=self._out_cs[:n],
            cross_scores=self._out_csc[:n],
            anchors=self._out_anc[:n],
            newly_placed=self._out_np[:n],
        )

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
