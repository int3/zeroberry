"""Zero-copy NumPy wrappers for MAGPIE single-game and C-batched VecGameEnv."""

from __future__ import annotations

import ctypes
import os
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from zeroberry._lib import (
    ALPHABET_SIZE,
    BOARD_DIM,
    MOVE_MAX_TILES,
    NUM_SCALARS,
    MagpieRLError,
    MRLMoveBuffers,
    MRLObsBuffers,
    Policy,
    ScalarIndex,
    Status,
    check_status,
    default_data_dir,
    f32_ptr,
    i16_ptr,
    i32_ptr,
    load_lib,
    u8_ptr,
    u32_ptr,
    u64_ptr,
)


@dataclass(frozen=True)
class ObsView:
    """Zero-copy view of pre-move observation arrays.

    For single-game `CrosswordGame`, leading batch dim is omitted:
      board_tiles:     uint8  [15, 15]    (0=empty, 1..26=A..Z, blank bit stripped)
      board_is_blank:  uint8  [15, 15]    (0/1)
      cross_sets:      uint64 [15, 15, 2] (bits 0..26, dir 0=H, 1=V)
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
        self.c_struct = MRLObsBuffers(
            board_tiles=u8_ptr(self.board_tiles),
            board_is_blank=u8_ptr(self.board_is_blank),
            cross_sets=u64_ptr(self.cross_sets),
            cross_scores=i32_ptr(self.cross_scores),
            anchors=u8_ptr(self.anchors),
            my_rack=u8_ptr(self.my_rack),
            unseen_counts=u8_ptr(self.unseen_counts),
            scalars=i32_ptr(self.scalars),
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
        max_moves = max(max_moves, 1)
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

        self.c_struct = MRLMoveBuffers(
            move_type=u8_ptr(self.move_type),
            row=u8_ptr(self.row),
            col=u8_ptr(self.col),
            dir=u8_ptr(self.dir),
            tiles_length=u8_ptr(self.tiles_length),
            tiles_played=u8_ptr(self.tiles_played),
            tiles=u8_ptr(self.tiles),
            tile_is_blank=u8_ptr(self.tile_is_blank),
            score=i32_ptr(self.score),
            leave_counts=u8_ptr(self.leave_counts),
            is_bingo=u8_ptr(self.is_bingo),
            static_equity=f32_ptr(self.static_equity),
            klv_leave_value=f32_ptr(self.klv_leave_value),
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
        max_total_moves = max(int(max_total_moves), 1)
        self.max_total_moves = max_total_moves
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

        self.c_struct = MRLMoveBuffers(
            move_type=u8_ptr(self.move_type),
            row=u8_ptr(self.row),
            col=u8_ptr(self.col),
            dir=u8_ptr(self.dir),
            tiles_length=u8_ptr(self.tiles_length),
            tiles_played=u8_ptr(self.tiles_played),
            tiles=u8_ptr(self.tiles),
            tile_is_blank=u8_ptr(self.tile_is_blank),
            score=i32_ptr(self.score),
            leave_counts=u8_ptr(self.leave_counts),
            is_bingo=u8_ptr(self.is_bingo),
            static_equity=f32_ptr(self.static_equity),
            klv_leave_value=f32_ptr(self.klv_leave_value),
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


class GameContext:
    """Shared read-only MAGPIE context (lexicon KWG, KLV2, optional WMP/RIT, layout, LD)."""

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
        self.lexicon = lexicon
        self.use_wmp = bool(use_wmp)
        self.use_rit = bool(use_rit)

        err_buf = ctypes.create_string_buffer(1024)
        handle = self._lib.mrl_ctx_create(
            str(self.data_dir).encode("utf-8"),
            lexicon.encode("utf-8"),
            int(self.use_wmp),
            int(self.use_rit),
            err_buf,
            len(err_buf),
        )
        if not handle:
            msg = err_buf.value.decode("utf-8", errors="replace")
            raise MagpieRLError(Status.ERR_LOAD_FAILED, msg)
        self._handle = ctypes.c_void_p(handle)
        self._children: weakref.WeakSet = weakref.WeakSet()

        # Cache immutable board layout & letter distribution once
        self.letter_mult = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
        self.word_mult = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
        self.bonus_raw = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
        check_status(
            self._lib.mrl_ctx_get_board_layout(
                self._handle,
                u8_ptr(self.letter_mult),
                u8_ptr(self.word_mult),
                u8_ptr(self.bonus_raw),
            ),
            "mrl_ctx_get_board_layout",
        )
        self.letter_mult.setflags(write=False)
        self.word_mult.setflags(write=False)
        self.bonus_raw.setflags(write=False)

        self.tile_counts = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
        self.tile_scores = np.zeros((ALPHABET_SIZE,), dtype=np.int32)
        check_status(
            self._lib.mrl_ctx_get_letter_dist(
                self._handle,
                u8_ptr(self.tile_counts),
                i32_ptr(self.tile_scores),
            ),
            "mrl_ctx_get_letter_dist",
        )
        self.tile_counts.setflags(write=False)
        self.tile_scores.setflags(write=False)

    @property
    def handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("GameContext has been closed")
        return self._handle

    def xoshiro_seeds(self, master_seed: int, count: int) -> np.ndarray:
        """Generate MAGPIE XoshiroPRNG seed sequence matching `magpie autoplay -seed`."""
        if master_seed < 0:
            raise ValueError(f"master_seed must be non-negative, got {master_seed}")
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        seeds = np.empty((count,), dtype=np.uint64)
        check_status(
            self._lib.mrl_xoshiro_seeds(int(master_seed), u64_ptr(seeds), int(count)),
            "mrl_xoshiro_seeds",
        )
        return seeds

    def close(self) -> None:
        children = getattr(self, "_children", None)
        if children is not None:
            for child in list(children):
                child.close()
            children.clear()
        if getattr(self, "_handle", None):
            self._lib.mrl_ctx_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class CrosswordGame:
    """Single crossword game with zero-copy NumPy observation & all-moves buffers."""

    def __init__(
        self,
        ctx: GameContext,
        initial_move_capacity: int = 2048,
        max_moves: int = 4096,
        include_diagnostics: bool = False,
    ) -> None:
        self._ctx = ctx
        self._lib = ctx._lib
        handle = self._lib.mrl_game_create(ctx.handle, int(initial_move_capacity))
        if not handle:
            raise MagpieRLError(Status.ERR_INTERNAL, "mrl_game_create failed")
        self._handle = ctypes.c_void_p(handle)
        ctx._children.add(self)
        self._obs_pool = _ObsBufferPool(1)
        self._move_pool = _MoveBufferPool(1, max_moves, include_diagnostics)

    @property
    def handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("CrosswordGame has been closed")
        return self._handle

    def reset_paired(self, seed: int, starting_player: int) -> None:
        check_status(
            self._lib.mrl_game_reset_paired(self.handle, int(seed), int(starting_player)),
            "mrl_game_reset_paired",
        )

    def get_obs(self) -> ObsView:
        check_status(
            self._lib.mrl_game_get_obs(self.handle, ctypes.byref(self._obs_pool.c_struct)),
            "mrl_game_get_obs",
        )
        return self._obs_pool.view(squeeze=True)

    def gen_moves(
        self,
        sort_by_equity: bool = False,
        sort_moves: bool = False,
    ) -> MovesView:
        num_moves = ctypes.c_int(0)
        rc = self._lib.mrl_game_gen_moves(
            self.handle,
            ctypes.byref(self._move_pool.c_struct),
            self._move_pool.max_moves,
            int(sort_by_equity),
            int(sort_moves),
            ctypes.byref(num_moves),
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(num_moves.value, self._move_pool.max_moves * 2)
            self._move_pool.allocate(needed)
            rc = self._lib.mrl_game_copy_moves(
                self.handle,
                ctypes.byref(self._move_pool.c_struct),
                self._move_pool.max_moves,
                ctypes.byref(num_moves),
            )
        check_status(rc, "mrl_game_gen_moves")
        return self._move_pool.view_single(num_moves.value)

    def play_move_idx(self, move_idx: int) -> None:
        check_status(
            self._lib.mrl_game_play_move_idx(self.handle, int(move_idx)),
            "mrl_game_play_move_idx",
        )

    def play_greedy(self) -> None:
        check_status(self._lib.mrl_game_play_greedy(self.handle), "mrl_game_play_greedy")

    def play_hasty(self) -> None:
        check_status(self._lib.mrl_game_play_hasty(self.handle), "mrl_game_play_hasty")

    def get_scores(self) -> tuple[int, int]:
        s0 = ctypes.c_int32(0)
        s1 = ctypes.c_int32(0)
        check_status(
            self._lib.mrl_game_get_scores(self.handle, ctypes.byref(s0), ctypes.byref(s1)),
            "mrl_game_get_scores",
        )
        return int(s0.value), int(s1.value)

    def get_rack(self, player_idx: int) -> np.ndarray:
        """Diagnostic/test helper returning player `player_idx`'s exact rack counts [27]."""
        rack = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
        check_status(
            self._lib.mrl_game_get_rack(self.handle, int(player_idx), u8_ptr(rack)),
            "mrl_game_get_rack",
        )
        return rack

    def move_list_capacity(self) -> int:
        return int(self._lib.mrl_game_get_move_list_capacity(self.handle))

    def format_move(self, move_idx: int) -> str:
        buf = ctypes.create_string_buffer(128)
        check_status(
            self._lib.mrl_game_format_move(self.handle, int(move_idx), buf, len(buf)),
            "mrl_game_format_move",
        )
        return buf.value.decode("utf-8", errors="replace")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mrl_game_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


class VecGameEnv:
    """C-batched multi-threaded vectorized crossword environment for Rung 0/1.

    Uses a persistent C pthread pool to step, extract observations, and generate
    all legal moves across `B` parallel games in a single GIL-releasing C call.

    Notes:
    - Returned `ObsView`, `MovesView`, and `num_moves` are live views into reused
      internal buffers overwritten by the next `observe_and_gen` / `step_obs_gen`
      call. Copy slices explicitly when storing trajectories in a rollout buffer.
    - Not safe for concurrent calls from multiple Python threads on the same
      instance; do not `fork()` after creating a `VecGameEnv` (use `spawn`).
    """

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
        if num_threads is None:
            num_threads = min(batch_size, os.cpu_count() or 1, 20)
        self._ctx = ctx
        self._lib = ctx._lib
        self.batch_size = int(batch_size)
        self.num_threads = int(num_threads)
        self._include_diagnostics = bool(include_diagnostics)
        self._initial_max_moves = int(max_moves)
        self._initial_csr_capacity = (
            int(initial_csr_capacity)
            if initial_csr_capacity is not None
            else max(self.batch_size * 768, 4096)
        )

        handle = self._lib.mrl_vec_create(
            ctx.handle,
            self.batch_size,
            self.num_threads,
            int(initial_move_capacity),
        )
        if not handle:
            raise MagpieRLError(Status.ERR_INTERNAL, "mrl_vec_create failed")
        self._handle = ctypes.c_void_p(handle)
        ctx._children.add(self)

        self._obs_pool = _ObsBufferPool(self.batch_size)
        self._move_pool: _MoveBufferPool | None = None
        self._csr_pool: _CSRMoveBufferPool | None = None
        self._num_moves = np.zeros((self.batch_size,), dtype=np.int32)
        self._move_offsets = np.zeros((self.batch_size + 1,), dtype=np.int32)
        self._scores0 = np.zeros((self.batch_size,), dtype=np.int32)
        self._scores1 = np.zeros((self.batch_size,), dtype=np.int32)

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
    def handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("VecGameEnv has been closed")
        return self._handle

    def _as_mask(self, env_mask: np.ndarray | None) -> np.ndarray | None:
        if env_mask is None:
            return None
        mask = np.ascontiguousarray(env_mask, dtype=np.uint8)
        if mask.shape != (self.batch_size,):
            raise ValueError(f"env_mask must have shape ({self.batch_size},), got {mask.shape}")
        return mask

    def reset_paired(
        self,
        seeds: np.ndarray,
        starting_players: np.ndarray,
        env_mask: np.ndarray | None = None,
    ) -> None:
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
            self._lib.mrl_vec_reset_paired(
                self.handle, u64_ptr(seeds_arr), i32_ptr(starts_arr), u8_ptr(mask)
            ),
            "mrl_vec_reset_paired",
        )

    def play_policy(self, policy: Policy | int, env_mask: np.ndarray | None = None) -> None:
        mask = self._as_mask(env_mask)
        check_status(
            self._lib.mrl_vec_play_policy(self.handle, int(policy), u8_ptr(mask)),
            "mrl_vec_play_policy",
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

        rc = self._lib.mrl_vec_step_obs_gen(
            self.handle,
            i32_ptr(moves_idx_arr),
            int(auto_reply_policy),
            u8_ptr(mask),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(move_pool.c_struct),
            move_pool.max_moves,
            int(sort_by_equity),
            int(sort_moves),
            i32_ptr(self._num_moves),
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(int(self._num_moves.max()), move_pool.max_moves * 2)
            move_pool.allocate(needed)
            # Refill ALL envs (env_mask=None) so masked-out envs keep their move lists
            rc = self._lib.mrl_vec_copy_moves(
                self.handle,
                u8_ptr(None),
                ctypes.byref(move_pool.c_struct),
                move_pool.max_moves,
                i32_ptr(self._num_moves),
            )
        check_status(rc, "mrl_vec_step_obs_gen")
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

        rc = self._lib.mrl_vec_step_obs_gen_csr(
            self.handle,
            i32_ptr(moves_idx_arr),
            int(auto_reply_policy),
            u8_ptr(mask),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_step_obs_gen_csr")
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

    def repack_moves_csr(self, env_mask: np.ndarray | None = None) -> CSRMovesView:
        """Repack already-generated internal MoveLists for `env_mask` into flat CSR buffers
        without regenerating moves (useful after resetting a subset of finished envs)."""
        mask = self._as_mask(env_mask)
        csr_pool = self._ensure_csr_pool()
        rc = self._lib.mrl_vec_copy_moves_csr(
            self.handle,
            u8_ptr(mask),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_copy_moves_csr")
        total_moves = int(self._move_offsets[-1])
        return csr_pool.view(total_moves, self._move_offsets)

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
        """Fork games from `src_vec` into `self` under Common Random Numbers (CRN), apply
        each active slot's candidate move, extract post-move obs, and pack legal opponent
        replies in CSR layout. Inactive slots (`src_env_idx[s] < 0`) get empty CSR ranges.
        Set `preserve_opp_leave=True` ONLY for offline self-play distillation labeling."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        ws = np.ascontiguousarray(world_seeds, dtype=np.uint64)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if ws.shape != (self.batch_size,):
            raise ValueError(f"world_seeds shape {ws.shape} != ({self.batch_size},)")

        csr_pool = self._ensure_csr_pool()
        rc = self._lib.mrl_vec_fork_crn_csr(
            self.handle,
            src_vec.handle,
            i32_ptr(se),
            i32_ptr(cm),
            u64_ptr(ws),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            int(preserve_opp_leave),
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            active_mask = np.ascontiguousarray((se >= 0), dtype=np.uint8)
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(active_mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_fork_crn_csr")
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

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
        """Exact pure-rules bag==1 pre-endgame fork: places `bag_tile[s]` in the 1-tile bag
        and the remaining 7 unseen tiles on opponent's rack, plays `cand_move_idx[s]`, and
        extracts post-move obs + CSR replies."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        bt = np.ascontiguousarray(bag_tile, dtype=np.uint8)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if bt.shape != (self.batch_size,):
            raise ValueError(f"bag_tile shape {bt.shape} != ({self.batch_size},)")

        csr_pool = self._ensure_csr_pool()
        rc = self._lib.mrl_vec_fork_bag1_exact_csr(
            self.handle,
            src_vec.handle,
            i32_ptr(se),
            i32_ptr(cm),
            u8_ptr(bt),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            active_mask = np.ascontiguousarray((se >= 0), dtype=np.uint8)
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(active_mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_fork_bag1_exact_csr")
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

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
        """Exact pure-rules bag==2 pre-endgame fork: sets the 2-tile bag in exact deterministic
        draw order (`bag_tile0` drawn first by mover, then `bag_tile1`) and deals the remaining
        7 unseen tiles to opponent's rack, plays `cand_move_idx[s]`, and extracts post-move obs
        + CSR replies."""
        se = np.ascontiguousarray(src_env_idx, dtype=np.int32)
        cm = np.ascontiguousarray(cand_move_idx, dtype=np.int32)
        bt0 = np.ascontiguousarray(bag_tile0, dtype=np.uint8)
        bt1 = np.ascontiguousarray(bag_tile1, dtype=np.uint8)
        if se.shape != (self.batch_size,):
            raise ValueError(f"src_env_idx shape {se.shape} != ({self.batch_size},)")
        if cm.shape != (self.batch_size,):
            raise ValueError(f"cand_move_idx shape {cm.shape} != ({self.batch_size},)")
        if bt0.shape != (self.batch_size,):
            raise ValueError(f"bag_tile0 shape {bt0.shape} != ({self.batch_size},)")
        if bt1.shape != (self.batch_size,):
            raise ValueError(f"bag_tile1 shape {bt1.shape} != ({self.batch_size},)")

        csr_pool = self._ensure_csr_pool()
        rc = self._lib.mrl_vec_fork_bag2_exact_csr(
            self.handle,
            src_vec.handle,
            i32_ptr(se),
            i32_ptr(cm),
            u8_ptr(bt0),
            u8_ptr(bt1),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            active_mask = np.ascontiguousarray((se >= 0), dtype=np.uint8)
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(active_mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_fork_bag2_exact_csr")
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

    def copy_slot_from(self, src_vec: VecGameEnv, dst_idx: int = 0, src_idx: int = 0) -> None:
        """Copy game slot `src_vec[src_idx]` into `self[dst_idx]`."""
        rc = self._lib.mrl_vec_copy_slot(self.handle, int(dst_idx), src_vec.handle, int(src_idx))
        check_status(rc, "mrl_vec_copy_slot")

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

        csr_pool = self._ensure_csr_pool()
        rc = self._lib.mrl_vec_fork_set_mover_rack_csr(
            self.handle,
            src_vec.handle,
            i32_ptr(se),
            u8_ptr(tr),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            active_mask = np.ascontiguousarray((se >= 0), dtype=np.uint8)
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(active_mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_fork_set_mover_rack_csr")
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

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
        ex = None
        if opp_exchanged is not None:
            ex = np.ascontiguousarray(opp_exchanged, dtype=np.uint8)
            if ex.shape != (self.batch_size, ALPHABET_SIZE):
                raise ValueError(f"opp_exchanged shape {ex.shape} != ({self.batch_size}, {ALPHABET_SIZE})")

        csr_pool = self._ensure_csr_pool()
        rc = self._lib.mrl_vec_fork_crn_opp_leave_csr(
            self.handle,
            src_vec.handle,
            i32_ptr(se),
            i32_ptr(cm),
            u64_ptr(ws),
            u8_ptr(lv),
            u8_ptr(ex),
            ctypes.byref(self._obs_pool.c_struct),
            ctypes.byref(csr_pool.c_struct),
            csr_pool.max_total_moves,
            int(sort_by_equity),
            int(sort_moves),
            i32_ptr(self._move_offsets),
            i32_ptr(csr_pool.move_env_idx),
        )
        if rc == Status.ERR_CAPACITY:
            active_mask = np.ascontiguousarray((se >= 0), dtype=np.uint8)
            needed = max(int(self._move_offsets[-1]), csr_pool.max_total_moves * 2)
            csr_pool.allocate(needed)
            rc = self._lib.mrl_vec_copy_moves_csr(
                self.handle,
                u8_ptr(active_mask),
                ctypes.byref(csr_pool.c_struct),
                csr_pool.max_total_moves,
                i32_ptr(self._move_offsets),
                i32_ptr(csr_pool.move_env_idx),
            )
        check_status(rc, "mrl_vec_fork_crn_opp_leave_csr")
        total_moves = int(self._move_offsets[-1])
        return self._obs_pool.view(squeeze=False), csr_pool.view(total_moves, self._move_offsets)

    def get_scores(self) -> tuple[np.ndarray, np.ndarray]:
        check_status(
            self._lib.mrl_vec_get_scores(
                self.handle, i32_ptr(self._scores0), i32_ptr(self._scores1)
            ),
            "mrl_vec_get_scores",
        )
        return self._scores0.copy(), self._scores1.copy()

    def get_opp_racks(self) -> np.ndarray:
        """Return opponent rack tile counts `[B, 27]` uint8 for every slot.

        Intended ONLY for simulated search worlds (where opponent racks are drawn
        strictly from public belief/bag) and offline self-play training targets.
        NEVER pass real-game opponent racks to any live root policy!
        """
        out = np.zeros((self.batch_size, ALPHABET_SIZE), dtype=np.uint8)
        check_status(
            self._lib.mrl_vec_get_opp_racks(self.handle, u8_ptr(out)),
            "mrl_vec_get_opp_racks",
        )
        return out

    def load_cgp(self, cgp: str, *, slot: int = 0, turn_number: int = 0) -> None:
        """Load a CGP position string into `slot` of this VecGameEnv."""
        check_status(
            self._lib.mrl_vec_load_cgp(
                self.handle, int(slot), cgp.encode("utf-8"), int(turn_number)
            ),
            "mrl_vec_load_cgp",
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
        """Solve exact pure-rules bag==0 endgames for active envs in parallel.

        Strictly zero-prior (`static_leaf_playouts = false`; never touches KLV2).
        - When `movegen_budget > 0`, enforces MAGPIE's deterministic hardware-invariant
          `MovegenBudget` with wall-clock timers disabled (passing positive
          `soft_time_limit` / `hard_time_limit` alongside `movegen_budget > 0`
          raises `ValueError`).
        - When `movegen_budget == 0`, uses wall-clock limits (default `0.05` / `0.15` s
          when omitted; pass `0.0` / `0.0` for unrestricted exact solving).
        - Optional Option-2 MAGPIE controls (zero-prior, pure rules):
          * `first_win_fallback_moves`: `0` = MAGPIE default (12), `<0` = skip depth-0
            greedy sweep (requires `first_win=True`).
          * `skip_word_pruning`: skip per-cell pruned GADDAG rebuilds on low-budget solves.
          * `initial_window`: `(alpha, beta)` in **absolute final-spread units** (`alpha < beta`,
            mutually exclusive with `first_win=True`).
          * `small_tt`: use a 256 KiB (`2^14`) L2-resident transposition table per slot.
        - Returns `(best_move_idx [B], spread_delta [B], depth [B])`, or a 4-tuple
          including `stats = {"eff_plies", "is_exact", "movegens_spent", "nodes_searched", "completed_full"}`
          when `return_stats=True`.
        """
        budget_u64 = int(movegen_budget)
        if budget_u64 < 0:
            raise ValueError(f"movegen_budget must be >= 0, got {movegen_budget}")
        if budget_u64 > 0:
            if (soft_time_limit is not None and float(soft_time_limit) > 0.0) or (
                hard_time_limit is not None and float(hard_time_limit) > 0.0
            ):
                raise ValueError(
                    "Cannot combine positive movegen_budget with wall-clock time limits "
                    f"(movegen_budget={budget_u64}, soft={soft_time_limit}, hard={hard_time_limit})"
                )
            eff_soft = 0.0
            eff_hard = 0.0
        else:
            eff_soft = 0.05 if soft_time_limit is None else float(soft_time_limit)
            eff_hard = 0.15 if hard_time_limit is None else float(hard_time_limit)

        mask = self._as_mask(env_mask)
        best_idx = np.full((self.batch_size,), -1, dtype=np.int32)
        spread_delta = np.zeros((self.batch_size,), dtype=np.int32)
        depth = np.full((self.batch_size,), -1, dtype=np.int32)

        if initial_window is not None:
            if first_win:
                raise ValueError("initial_window and first_win=True are mutually exclusive in MAGPIE")
            if len(initial_window) != 2 or int(initial_window[0]) >= int(initial_window[1]):
                raise ValueError(f"initial_window must be (alpha, beta) with alpha < beta, got {initial_window!r}")
        if int(first_win_fallback_moves) != 0 and not first_win:
            raise ValueError("first_win_fallback_moves requires first_win=True")

        use_v2 = (
            int(first_win_fallback_moves) != 0
            or bool(skip_word_pruning)
            or initial_window is not None
            or bool(small_tt)
        )
        if use_v2 or budget_u64 > 0 or return_stats:
            eff_plies = np.full((self.batch_size,), -1, dtype=np.int32)
            is_exact = np.zeros((self.batch_size,), dtype=np.uint8)
            mg_spent = np.zeros((self.batch_size,), dtype=np.uint64)
            nodes = np.zeros((self.batch_size,), dtype=np.uint64)
            if use_v2:
                if not hasattr(self._lib, "mrl_vec_solve_endgame_v2"):
                    raise RuntimeError("libmagpie_rl.so missing mrl_vec_solve_endgame_v2; rebuild via `make all`.")
                use_win = 1 if initial_window is not None else 0
                alpha0 = int(initial_window[0]) if initial_window is not None else 0
                beta0 = int(initial_window[1]) if initial_window is not None else 0
                check_status(
                    self._lib.mrl_vec_solve_endgame_v2(
                        self.handle,
                        u8_ptr(mask),
                        int(plies),
                        eff_soft,
                        eff_hard,
                        int(bool(first_win)),
                        budget_u64,
                        int(first_win_fallback_moves),
                        int(bool(skip_word_pruning)),
                        use_win,
                        alpha0,
                        beta0,
                        int(bool(small_tt)),
                        i32_ptr(best_idx),
                        i32_ptr(spread_delta),
                        i32_ptr(depth),
                        i32_ptr(eff_plies),
                        u8_ptr(is_exact),
                        u64_ptr(mg_spent),
                        u64_ptr(nodes),
                    ),
                    "mrl_vec_solve_endgame_v2",
                )
            else:
                check_status(
                    self._lib.mrl_vec_solve_endgame_ex(
                        self.handle,
                        u8_ptr(mask),
                        int(plies),
                        eff_soft,
                        eff_hard,
                        int(bool(first_win)),
                        budget_u64,
                        i32_ptr(best_idx),
                        i32_ptr(spread_delta),
                        i32_ptr(depth),
                        i32_ptr(eff_plies),
                        u8_ptr(is_exact),
                        u64_ptr(mg_spent),
                        u64_ptr(nodes),
                    ),
                    "mrl_vec_solve_endgame_ex",
                )
            if return_stats:
                stats = {
                    "eff_plies": eff_plies,
                    "is_exact": is_exact.astype(np.bool_),
                    "movegens_spent": mg_spent,
                    "nodes_searched": nodes,
                    "completed_full": (depth >= 1) & (eff_plies >= 1) & (depth >= eff_plies),
                }
                return best_idx, spread_delta, depth, stats
            return best_idx, spread_delta, depth

        check_status(
            self._lib.mrl_vec_solve_endgame(
                self.handle,
                u8_ptr(mask),
                int(plies),
                eff_soft,
                eff_hard,
                int(bool(first_win)),
                i32_ptr(best_idx),
                i32_ptr(spread_delta),
                i32_ptr(depth),
            ),
            "mrl_vec_solve_endgame",
        )
        return best_idx, spread_delta, depth

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mrl_vec_destroy(self._handle)
            self._handle = None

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
    """Persistent C thread-pool computing exact deterministic post-move boards/cross-sets/anchors."""

    def __init__(self, ctx: GameContext, num_threads: int = 16, initial_capacity: int = 4096) -> None:
        self._ctx = ctx
        self._lib = ctx._lib
        if not hasattr(self._lib, "mrl_afterstate_pool_create"):
            raise RuntimeError("libmagpie_rl.so missing mrl_afterstate_pool_create; rebuild via `make all`.")
        handle = self._lib.mrl_afterstate_pool_create(ctx.handle, int(num_threads))
        if not handle:
            raise RuntimeError("mrl_afterstate_pool_create failed")
        self._handle: int | None = handle
        self._cap = 0
        self._allocate(max(64, int(initial_capacity)))

    def _allocate(self, cap: int) -> None:
        self._cap = int(cap)
        self._bt = np.empty((self._cap, BOARD_DIM * BOARD_DIM), dtype=np.uint8)
        self._bb = np.empty((self._cap, BOARD_DIM * BOARD_DIM), dtype=np.uint8)
        self._cs = np.empty((self._cap, BOARD_DIM * BOARD_DIM, 2), dtype=np.uint32)
        self._csc = np.empty((self._cap, BOARD_DIM * BOARD_DIM, 2), dtype=np.int16)
        self._anc = np.empty((self._cap, BOARD_DIM * BOARD_DIM, 2), dtype=np.uint8)
        self._np = np.empty((self._cap, BOARD_DIM * BOARD_DIM), dtype=np.uint8)

    @property
    def handle(self) -> ctypes.c_void_p:
        if not self._handle:
            raise RuntimeError("AfterstatePool is closed")
        return ctypes.c_void_p(self._handle)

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
        pre_bt = np.ascontiguousarray(pre_board_tiles, dtype=np.uint8).reshape(-1, BOARD_DIM * BOARD_DIM)
        pre_bb = np.ascontiguousarray(pre_board_is_blank, dtype=np.uint8).reshape(-1, BOARD_DIM * BOARD_DIM)
        num_parents = int(pre_bt.shape[0])
        p_idx = np.ascontiguousarray(parent_idx, dtype=np.int32).reshape(-1)
        n_items = int(p_idx.shape[0])
        if n_items > self._cap:
            self._allocate(max(n_items, self._cap * 2))

        mt = np.ascontiguousarray(move_type, dtype=np.uint8).reshape(n_items)
        rw = np.ascontiguousarray(row, dtype=np.uint8).reshape(n_items)
        cl = np.ascontiguousarray(col, dtype=np.uint8).reshape(n_items)
        dr = np.ascontiguousarray(direction, dtype=np.uint8).reshape(n_items)
        tl = np.ascontiguousarray(tiles_length, dtype=np.uint8).reshape(n_items)
        ti = np.ascontiguousarray(tiles, dtype=np.uint8).reshape(n_items, MOVE_MAX_TILES)
        tb = np.ascontiguousarray(tile_is_blank, dtype=np.uint8).reshape(n_items, MOVE_MAX_TILES)

        rc = self._lib.mrl_afterstate_pool_compute(
            self.handle,
            num_parents,
            u8_ptr(pre_bt),
            u8_ptr(pre_bb),
            n_items,
            i32_ptr(p_idx),
            u8_ptr(mt),
            u8_ptr(rw),
            u8_ptr(cl),
            u8_ptr(dr),
            u8_ptr(tl),
            u8_ptr(ti),
            u8_ptr(tb),
            u8_ptr(self._bt),
            u8_ptr(self._bb),
            u32_ptr(self._cs),
            i16_ptr(self._csc),
            u8_ptr(self._anc),
            u8_ptr(self._np),
        )
        check_status(rc, "mrl_afterstate_pool_compute")
        if copy_output:
            return AfterstateView(
                board_tiles=self._bt[:n_items].copy(),
                board_is_blank=self._bb[:n_items].copy(),
                cross_sets=self._cs[:n_items].copy(),
                cross_scores=self._csc[:n_items].copy(),
                anchors=self._anc[:n_items].copy(),
                newly_placed=self._np[:n_items].copy(),
            )
        return AfterstateView(
            board_tiles=self._bt[:n_items],
            board_is_blank=self._bb[:n_items],
            cross_sets=self._cs[:n_items],
            cross_scores=self._csc[:n_items],
            anchors=self._anc[:n_items],
            newly_placed=self._np[:n_items],
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mrl_afterstate_pool_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()
