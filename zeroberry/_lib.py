# SPDX-License-Identifier: MIT
"""Low-level ctypes bindings for the MIT Blood Scrabble engine & solver library."""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from enum import IntEnum
from pathlib import Path

import numpy as np

BOARD_DIM = 15
BOARD_SQUARES = 225
ALPHABET_SIZE = 27
RACK_SIZE = 7
MOVE_MAX_TILES = 15
NUM_SCALARS = 10

ENGINE_STATE_BYTES = 544
ENGINE_MOVE_BYTES = 32


class MoveType(IntEnum):
    TILE_PLACEMENT = 0
    EXCHANGE = 1
    PASS = 2


class Policy(IntEnum):
    NONE = -1
    GREEDY = 0
    HASTY = 1


class EndReason(IntEnum):
    NONE = 0
    STANDARD = 1
    CONSECUTIVE_ZEROS = 2


class ScalarIndex(IntEnum):
    MY_SCORE = 0
    OPP_SCORE = 1
    BAG_SIZE = 2
    OPP_RACK_SIZE = 3
    CONSECUTIVE_SCORELESS = 4
    TURN_NUMBER = 5
    PLAYER_ON_TURN = 6
    STARTING_PLAYER = 7
    GAME_OVER = 8
    END_REASON = 9


class Status(IntEnum):
    OK = 0
    ERR_INVALID_ARG = -1
    ERR_LOAD_FAILED = -2
    ERR_GAME_OVER = -3
    ERR_CAPACITY = -4
    ERR_INVALID_MOVE_IDX = -5
    ERR_INTERNAL = -6


class EngineError(RuntimeError):
    """Raised when the native Blood Scrabble engine returns a non-zero error code."""

    def __init__(self, status: int, message: str = "") -> None:
        self.status = int(status)
        try:
            name = Status(self.status).name
        except ValueError:
            name = f"STATUS_{self.status}"
        detail = f"{name} ({self.status})"
        if message:
            detail = f"{detail}: {message}"
        super().__init__(detail)


# Backward-compatible alias for tests and downstream callers.
MagpieRLError = EngineError


class Xoshiro256ppC(ctypes.Structure):
    _fields_ = [("s", ctypes.c_uint64 * 4)]


class EngineStateC(ctypes.Structure):
    _fields_ = [
        ("prng", Xoshiro256ppC),
        ("scores", ctypes.c_int32 * 2),
        ("turn_number", ctypes.c_int32),
        ("board", ctypes.c_uint8 * 225),
        ("racks", ctypes.c_uint8 * 54),
        ("bag_tiles", ctypes.c_uint8 * 100),
        ("last_kept_leave", ctypes.c_uint8 * 54),
        ("last_exchanged", ctypes.c_uint8 * 54),
        ("bag_start", ctypes.c_uint8),
        ("bag_end", ctypes.c_uint8),
        ("consec_zeros", ctypes.c_uint8),
        ("player_on_turn", ctypes.c_uint8),
        ("starting_player", ctypes.c_uint8),
        ("game_over", ctypes.c_uint8),
        ("end_reason", ctypes.c_uint8),
        ("last_gen_valid", ctypes.c_uint8),
        ("has_kept_leave", ctypes.c_uint8 * 2),
        ("last_was_exchange", ctypes.c_uint8 * 2),
        ("_pad", ctypes.c_uint8),
    ]


class EngineMoveC(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_int32),
        ("equity", ctypes.c_float),
        ("move_type", ctypes.c_uint8),
        ("row", ctypes.c_uint8),
        ("col", ctypes.c_uint8),
        ("dir", ctypes.c_uint8),
        ("tiles_length", ctypes.c_uint8),
        ("tiles_played", ctypes.c_uint8),
        ("tiles", ctypes.c_uint8 * 15),
        ("_pad0", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8),
        ("_pad2", ctypes.c_uint8),
    ]


class EngineMatchResultC(ctypes.Structure):
    _fields_ = [
        ("num_pairs", ctypes.c_int64),
        ("num_games", ctypes.c_int64),
        ("p0_wins", ctypes.c_int64),
        ("p0_losses", ctypes.c_int64),
        ("draws", ctypes.c_int64),
        ("pair_sweeps", ctypes.c_int64),
        ("pair_splits", ctypes.c_int64),
        ("pair_losses", ctypes.c_int64),
        ("pair_other", ctypes.c_int64),
        ("total_turns", ctypes.c_int64),
        ("p0_win_rate", ctypes.c_double),
        ("p0_win_rate_se", ctypes.c_double),
        ("mean_spread", ctypes.c_double),
        ("mean_spread_se", ctypes.c_double),
        ("mean_p0_score", ctypes.c_double),
        ("mean_p1_score", ctypes.c_double),
    ]


# Backward-compatible struct alias
MRLMatchResult = EngineMatchResultC

assert ctypes.sizeof(EngineStateC) == ENGINE_STATE_BYTES
assert ctypes.sizeof(EngineMoveC) == ENGINE_MOVE_BYTES
assert ctypes.sizeof(EngineMatchResultC) == 128


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_lib_path() -> Path:
    env_override = os.environ.get("ZEROBERRY_LIB_PATH")
    if env_override:
        return Path(env_override)
    root = repo_root()
    build_dir = root / "build"
    if sys.platform == "darwin":
        dylib = build_dir / "libblood_endgame.dylib"
        if dylib.exists():
            return dylib
    so = build_dir / "libblood_endgame.so"
    if so.exists():
        return so
    toolchain_so = root / "artifacts/tmp/blood-toolchain/build/libblood_endgame.so"
    if toolchain_so.exists():
        return toolchain_so
    return build_dir / ("libblood_endgame.dylib" if sys.platform == "darwin" else "libblood_endgame.so")


def default_data_dir() -> Path:
    env_override = os.environ.get("ZEROBERRY_DATA_DIR")
    if env_override:
        return Path(env_override)
    root = repo_root()
    standalone = root / "data"
    if (standalone / "lexica").is_dir():
        return standalone
    legacy = root / "third_party/MAGPIE/data"
    if (legacy / "lexica").is_dir():
        return legacy
    return standalone


def default_kwg_path(lexicon: str = "NWL23") -> Path:
    return default_data_dir() / "lexica" / f"{lexicon}.kwg"


_C_U8_P = ctypes.POINTER(ctypes.c_uint8)
_C_I16_P = ctypes.POINTER(ctypes.c_int16)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_C_U32_P = ctypes.POINTER(ctypes.c_uint32)
_C_U64_P = ctypes.POINTER(ctypes.c_uint64)
_C_F32_P = ctypes.POINTER(ctypes.c_float)
_C_VOID_P = ctypes.c_void_p
_C_SZ = ctypes.c_size_t


def u8_ptr(arr: np.ndarray | None):
    return arr.ctypes.data_as(_C_U8_P) if arr is not None else ctypes.cast(0, _C_U8_P)


def i16_ptr(arr: np.ndarray | None):
    return arr.ctypes.data_as(_C_I16_P) if arr is not None else ctypes.cast(0, _C_I16_P)


def i32_ptr(arr: np.ndarray | None):
    return arr.ctypes.data_as(_C_I32_P) if arr is not None else ctypes.cast(0, _C_I32_P)


def u32_ptr(arr: np.ndarray | None):
    return arr.ctypes.data_as(_C_U32_P) if arr is not None else ctypes.cast(0, _C_U32_P)


def u64_ptr(arr: np.ndarray | None):
    return arr.ctypes.data_as(_C_U64_P) if arr is not None else ctypes.cast(0, _C_U64_P)


def f32_ptr(arr: np.ndarray | None):
    return arr.ctypes.data_as(_C_F32_P) if arr is not None else ctypes.cast(0, _C_F32_P)


def slice_u8(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return (ctypes.cast(0, _C_U8_P), 0)
    return (arr.ctypes.data_as(_C_U8_P), int(arr.size))


def slice_i16(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return (ctypes.cast(0, _C_I16_P), 0)
    return (arr.ctypes.data_as(_C_I16_P), int(arr.size))


def slice_i32(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return (ctypes.cast(0, _C_I32_P), 0)
    return (arr.ctypes.data_as(_C_I32_P), int(arr.size))


def slice_u32(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return (ctypes.cast(0, _C_U32_P), 0)
    return (arr.ctypes.data_as(_C_U32_P), int(arr.size))


def slice_u64(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return (ctypes.cast(0, _C_U64_P), 0)
    return (arr.ctypes.data_as(_C_U64_P), int(arr.size))


def slice_f32(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return (ctypes.cast(0, _C_F32_P), 0)
    return (arr.ctypes.data_as(_C_F32_P), int(arr.size))


def slice_struct(arr: np.ndarray | None, n_elems: int):
    if arr is None or n_elems == 0:
        return (_C_VOID_P(0), 0)
    return (_C_VOID_P(arr.ctypes.data), int(n_elems))


def check_status(rc: int, context: str = "") -> None:
    if rc != Status.OK:
        raise EngineError(rc, context)


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_THREAD_STATE = threading.local()


def ensure_blood_thread(lib: ctypes.CDLL) -> None:
    """Register the current OS thread once with Blood's embedding runtime."""
    entered = getattr(_THREAD_STATE, "entered_libs", None)
    lib_id = id(lib)
    if entered is None:
        entered = set()
        _THREAD_STATE.entered_libs = entered
    if lib_id not in entered:
        if hasattr(lib, "blood_thread_enter"):
            lib.blood_thread_enter()
        entered.add(lib_id)


def load_lib(path: Path | str | None = None) -> ctypes.CDLL:
    """Load and configure the MIT Blood Scrabble engine & solver shared library."""
    lib_path = Path(path) if path is not None else default_lib_path()
    lib_path = lib_path.resolve()
    if lib_path in _LIB_CACHE:
        lib = _LIB_CACHE[lib_path]
        ensure_blood_thread(lib)
        return lib
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Blood engine library not found at {lib_path}. "
            f"Run `make all` (or `./solvers/blood_endgame/build.sh`) first."
        )
    lib = ctypes.CDLL(str(lib_path))
    _configure_signatures(lib)
    ensure_blood_thread(lib)
    _LIB_CACHE[lib_path] = lib
    return lib


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i32 = ctypes.c_int32
    c_u8 = ctypes.c_uint8
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_sz = _C_SZ
    c_vp = _C_VOID_P

    if hasattr(lib, "blood_thread_enter"):
        lib.blood_thread_enter.argtypes = []
        lib.blood_thread_enter.restype = c_i32
    if hasattr(lib, "blood_last_trap_code"):
        lib.blood_last_trap_code.argtypes = []
        lib.blood_last_trap_code.restype = c_i32
    if hasattr(lib, "blood_last_trap_msg"):
        lib.blood_last_trap_msg.argtypes = []
        lib.blood_last_trap_msg.restype = ctypes.c_char_p

    lib.zb_engine_xoshiro_seeds.argtypes = [c_u64, _C_U64_P, c_sz, c_u64]
    lib.zb_engine_xoshiro_seeds.restype = c_i32

    lib.zb_engine_klv_build_counts.argtypes = [_C_U32_P, c_sz, _C_U32_P, c_sz]
    lib.zb_engine_klv_build_counts.restype = c_i32

    lib.zb_engine_reset_paired_batch.argtypes = [
        c_vp, c_sz, _C_U64_P, c_sz, _C_I32_P, c_sz, _C_U8_P, c_sz, c_u64,
    ]
    lib.zb_engine_reset_paired_batch.restype = c_i32

    lib.zb_engine_play_policy_batch.argtypes = [
        _C_U32_P, c_sz, _C_U32_P, c_sz, _C_U32_P, c_sz, _C_F32_P, c_sz,
        c_vp, c_sz, _C_U8_P, c_sz, c_i32, c_u64, c_u32,
    ]
    lib.zb_engine_play_policy_batch.restype = c_i32

    lib.zb_engine_get_obs_batch.argtypes = [
        _C_U32_P, c_sz, c_vp, c_sz, _C_U8_P, c_sz, c_u64,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U64_P, c_sz, _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_I32_P, c_sz,
    ]
    lib.zb_engine_get_obs_batch.restype = c_i32

    lib.zb_engine_step_obs_gen_csr.argtypes = [
        _C_U32_P, c_sz, _C_U32_P, c_sz, _C_U32_P, c_sz, _C_F32_P, c_sz,
        c_vp, c_sz, c_vp, c_sz, _C_I32_P, c_sz, _C_I32_P, c_sz,
        c_i32, _C_U8_P, c_sz, c_u64, c_u64, c_u8, c_u8, c_u32,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U64_P, c_sz, _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_I32_P, c_sz,
        c_vp, c_sz, _C_I32_P, c_sz, _C_I32_P, c_sz,
        _C_I32_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_I32_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_F32_P, c_sz, _C_F32_P, c_sz,
    ]
    lib.zb_engine_step_obs_gen_csr.restype = c_i32

    lib.zb_engine_unpack_moves_csr.argtypes = [
        c_vp, c_sz, _C_U32_P, c_sz, _C_U32_P, c_sz, _C_F32_P, c_sz,
        c_vp, c_sz, _C_I32_P, c_sz, _C_U8_P, c_sz, c_u64, c_u64,
        _C_I32_P, c_sz, _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_I32_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_F32_P, c_sz, _C_F32_P, c_sz,
    ]
    lib.zb_engine_unpack_moves_csr.restype = c_i32

    lib.zb_engine_unpack_moves_padded.argtypes = [
        c_vp, c_sz, _C_U32_P, c_sz, _C_U32_P, c_sz, _C_F32_P, c_sz,
        c_vp, c_sz, _C_I32_P, c_sz, _C_U8_P, c_sz, c_u64, c_u64,
        _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_I32_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_F32_P, c_sz, _C_F32_P, c_sz,
    ]
    lib.zb_engine_unpack_moves_padded.restype = c_i32

    lib.zb_engine_fork_csr.argtypes = [
        c_u8, c_u8,
        _C_U32_P, c_sz, _C_U32_P, c_sz, _C_U32_P, c_sz, _C_F32_P, c_sz,
        c_vp, c_sz, c_vp, c_sz, c_vp, c_sz, _C_I32_P, c_sz,
        _C_I32_P, c_sz, _C_I32_P, c_sz, _C_U64_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        c_u64, c_u64, c_u64, c_u8, c_u8, c_u32,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U64_P, c_sz, _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_I32_P, c_sz,
        c_vp, c_sz, _C_I32_P, c_sz, _C_I32_P, c_sz,
        _C_I32_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_I32_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_F32_P, c_sz, _C_F32_P, c_sz,
    ]
    lib.zb_engine_fork_csr.restype = c_i32

    lib.zb_engine_play_move_idx.argtypes = [
        c_vp, c_sz, c_vp, c_sz, _C_I32_P, c_sz, c_u64, c_i32,
    ]
    lib.zb_engine_play_move_idx.restype = c_i32

    lib.zb_engine_load_cgp.argtypes = [
        c_vp, c_sz, c_u64, _C_U8_P, c_sz, c_i32,
    ]
    lib.zb_engine_load_cgp.restype = c_i32

    lib.zb_engine_format_move.argtypes = [
        c_vp, c_sz, c_vp, c_sz, _C_I32_P, c_sz, c_u64, c_i32, _C_U8_P, c_sz,
    ]
    lib.zb_engine_format_move.restype = c_i32

    lib.zb_engine_afterstates_batch.argtypes = [
        _C_U32_P, c_sz, c_u64,
        _C_U8_P, c_sz, _C_U8_P, c_sz,
        c_u64, _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U8_P, c_sz,
        c_u32,
        _C_U8_P, c_sz, _C_U8_P, c_sz, _C_U32_P, c_sz, _C_I16_P, c_sz,
        _C_U8_P, c_sz, _C_U8_P, c_sz,
    ]
    lib.zb_engine_afterstates_batch.restype = c_i32

    lib.zb_engine_solve_endgame_batch.argtypes = [
        _C_U32_P, c_sz, c_vp, c_sz, c_vp, c_sz, _C_I32_P, c_sz,
        _C_U8_P, c_sz, c_u64, c_i32, c_u8, c_u8, c_i32, c_i32, c_u64, c_u64, c_u8, c_u8, c_u32,
        _C_I32_P, c_sz, _C_I32_P, c_sz, _C_I32_P, c_sz, _C_I32_P, c_sz,
        _C_U8_P, c_sz, _C_U64_P, c_sz, _C_U64_P, c_sz,
    ]
    lib.zb_engine_solve_endgame_batch.restype = c_i32

    lib.zb_engine_run_paired_match.argtypes = [
        _C_U32_P, c_sz, _C_U32_P, c_sz, _C_U32_P, c_sz, _C_F32_P, c_sz,
        c_i32, c_i32, _C_U64_P, c_sz, c_u64, c_u32,
        c_vp, c_sz, _C_I32_P, c_sz, _C_I32_P, c_sz,
    ]
    lib.zb_engine_run_paired_match.restype = c_i32
