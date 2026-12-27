"""Low-level ctypes bindings for libmagpie_rl.so."""

from __future__ import annotations

import ctypes
import os
import sys
from enum import IntEnum
from pathlib import Path

import numpy as np

BOARD_DIM = 15
BOARD_SQUARES = 225
ALPHABET_SIZE = 27
RACK_SIZE = 7
MOVE_MAX_TILES = 15
NUM_SCALARS = 10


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


class MagpieRLError(RuntimeError):
    """Raised when libmagpie_rl returns a non-zero error code."""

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


class MRLObsBuffers(ctypes.Structure):
    _fields_ = [
        ("board_tiles", ctypes.POINTER(ctypes.c_uint8)),
        ("board_is_blank", ctypes.POINTER(ctypes.c_uint8)),
        ("cross_sets", ctypes.POINTER(ctypes.c_uint64)),
        ("cross_scores", ctypes.POINTER(ctypes.c_int32)),
        ("anchors", ctypes.POINTER(ctypes.c_uint8)),
        ("my_rack", ctypes.POINTER(ctypes.c_uint8)),
        ("unseen_counts", ctypes.POINTER(ctypes.c_uint8)),
        ("scalars", ctypes.POINTER(ctypes.c_int32)),
    ]


class MRLMoveBuffers(ctypes.Structure):
    _fields_ = [
        ("move_type", ctypes.POINTER(ctypes.c_uint8)),
        ("row", ctypes.POINTER(ctypes.c_uint8)),
        ("col", ctypes.POINTER(ctypes.c_uint8)),
        ("dir", ctypes.POINTER(ctypes.c_uint8)),
        ("tiles_length", ctypes.POINTER(ctypes.c_uint8)),
        ("tiles_played", ctypes.POINTER(ctypes.c_uint8)),
        ("tiles", ctypes.POINTER(ctypes.c_uint8)),
        ("tile_is_blank", ctypes.POINTER(ctypes.c_uint8)),
        ("score", ctypes.POINTER(ctypes.c_int32)),
        ("leave_counts", ctypes.POINTER(ctypes.c_uint8)),
        ("is_bingo", ctypes.POINTER(ctypes.c_uint8)),
        ("static_equity", ctypes.POINTER(ctypes.c_float)),
        ("klv_leave_value", ctypes.POINTER(ctypes.c_float)),
    ]


class MRLMatchResult(ctypes.Structure):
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


_LIB_CACHE: ctypes.CDLL | None = None


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_data_dir() -> Path:
    return repo_root() / "third_party" / "MAGPIE" / "data"


def default_lib_path() -> Path:
    env_path = os.environ.get("MAGPIE_RL_LIB")
    if env_path:
        return Path(env_path)
    build_dir = repo_root() / "build"
    if sys.platform == "darwin":
        dylib = build_dir / "libmagpie_rl.dylib"
        if dylib.exists():
            return dylib
        so = build_dir / "libmagpie_rl.so"
        if so.exists():
            return so
        return dylib
    return build_dir / "libmagpie_rl.so"


def u8_ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def i32_ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def u64_ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint64)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def u32_ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def i16_ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int16)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))


def f32_ptr(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def check_status(rc: int, context: str = "") -> None:
    if rc != Status.OK:
        raise MagpieRLError(rc, context)


def load_lib(path: Path | str | None = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if path is None and _LIB_CACHE is not None:
        return _LIB_CACHE

    lib_path = Path(path) if path is not None else default_lib_path()
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Shared library not found at {lib_path}. Run `make all` first."
        )

    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    c_uint64 = ctypes.c_uint64
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_i16 = ctypes.POINTER(ctypes.c_int16)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    p_int = ctypes.POINTER(ctypes.c_int)
    p_obs = ctypes.POINTER(MRLObsBuffers)
    p_moves = ctypes.POINTER(MRLMoveBuffers)
    p_match = ctypes.POINTER(MRLMatchResult)

    # Context
    lib.mrl_ctx_create.argtypes = [c_char_p, c_char_p, c_int, c_int, c_char_p, c_int]
    lib.mrl_ctx_create.restype = c_void_p

    lib.mrl_ctx_destroy.argtypes = [c_void_p]
    lib.mrl_ctx_destroy.restype = None

    lib.mrl_ctx_get_board_layout.argtypes = [c_void_p, p_u8, p_u8, p_u8]
    lib.mrl_ctx_get_board_layout.restype = c_int

    lib.mrl_ctx_get_letter_dist.argtypes = [c_void_p, p_u8, p_i32]
    lib.mrl_ctx_get_letter_dist.restype = c_int

    lib.mrl_xoshiro_seeds.argtypes = [c_uint64, p_u64, c_int64]
    lib.mrl_xoshiro_seeds.restype = c_int

    # Single game
    lib.mrl_game_create.argtypes = [c_void_p, c_int]
    lib.mrl_game_create.restype = c_void_p

    lib.mrl_game_destroy.argtypes = [c_void_p]
    lib.mrl_game_destroy.restype = None

    lib.mrl_game_reset_paired.argtypes = [c_void_p, c_uint64, c_int]
    lib.mrl_game_reset_paired.restype = c_int

    lib.mrl_game_get_obs.argtypes = [c_void_p, p_obs]
    lib.mrl_game_get_obs.restype = c_int

    lib.mrl_game_gen_moves.argtypes = [c_void_p, p_moves, c_int, c_int, c_int, p_int]
    lib.mrl_game_gen_moves.restype = c_int

    lib.mrl_game_copy_moves.argtypes = [c_void_p, p_moves, c_int, p_int]
    lib.mrl_game_copy_moves.restype = c_int

    lib.mrl_game_play_move_idx.argtypes = [c_void_p, c_int]
    lib.mrl_game_play_move_idx.restype = c_int

    lib.mrl_game_play_greedy.argtypes = [c_void_p]
    lib.mrl_game_play_greedy.restype = c_int

    lib.mrl_game_play_hasty.argtypes = [c_void_p]
    lib.mrl_game_play_hasty.restype = c_int

    lib.mrl_game_get_scores.argtypes = [c_void_p, p_i32, p_i32]
    lib.mrl_game_get_scores.restype = c_int

    lib.mrl_game_get_rack.argtypes = [c_void_p, c_int, p_u8]
    lib.mrl_game_get_rack.restype = c_int

    lib.mrl_game_get_move_list_capacity.argtypes = [c_void_p]
    lib.mrl_game_get_move_list_capacity.restype = c_int

    lib.mrl_game_format_move.argtypes = [c_void_p, c_int, c_char_p, c_int]
    lib.mrl_game_format_move.restype = c_int

    # VecEnv
    lib.mrl_vec_create.argtypes = [c_void_p, c_int, c_int, c_int]
    lib.mrl_vec_create.restype = c_void_p

    lib.mrl_vec_destroy.argtypes = [c_void_p]
    lib.mrl_vec_destroy.restype = None

    lib.mrl_vec_reset_paired.argtypes = [c_void_p, p_u64, p_i32, p_u8]
    lib.mrl_vec_reset_paired.restype = c_int

    lib.mrl_vec_play_policy.argtypes = [c_void_p, c_int32, p_u8]
    lib.mrl_vec_play_policy.restype = c_int

    lib.mrl_vec_step_obs_gen.argtypes = [
        c_void_p,
        p_i32,
        c_int32,
        p_u8,
        p_obs,
        p_moves,
        c_int,
        c_int,
        c_int,
        p_i32,
    ]
    lib.mrl_vec_step_obs_gen.restype = c_int

    lib.mrl_vec_copy_moves.argtypes = [c_void_p, p_u8, p_moves, c_int, p_i32]
    lib.mrl_vec_copy_moves.restype = c_int

    lib.mrl_vec_step_obs_gen_csr.argtypes = [
        c_void_p,
        p_i32,
        c_int32,
        p_u8,
        p_obs,
        p_moves,
        c_int,
        c_int,
        c_int,
        p_i32,
        p_i32,
    ]
    lib.mrl_vec_step_obs_gen_csr.restype = c_int

    lib.mrl_vec_copy_moves_csr.argtypes = [c_void_p, p_u8, p_moves, c_int, p_i32, p_i32]
    lib.mrl_vec_copy_moves_csr.restype = c_int

    lib.mrl_vec_fork_crn_csr.argtypes = [
        c_void_p,
        c_void_p,
        p_i32,
        p_i32,
        p_u64,
        p_obs,
        p_moves,
        c_int,
        c_int,
        c_int,
        c_int,
        p_i32,
        p_i32,
    ]
    lib.mrl_vec_fork_crn_csr.restype = c_int

    if hasattr(lib, "mrl_vec_fork_bag1_exact_csr"):
        lib.mrl_vec_fork_bag1_exact_csr.argtypes = [
            c_void_p,
            c_void_p,
            p_i32,
            p_i32,
            p_u8,
            p_obs,
            p_moves,
            c_int,
            c_int,
            c_int,
            p_i32,
            p_i32,
        ]
        lib.mrl_vec_fork_bag1_exact_csr.restype = c_int

    if hasattr(lib, "mrl_vec_fork_bag2_exact_csr"):
        lib.mrl_vec_fork_bag2_exact_csr.argtypes = [
            c_void_p,
            c_void_p,
            p_i32,
            p_i32,
            p_u8,
            p_u8,
            p_obs,
            p_moves,
            c_int,
            c_int,
            c_int,
            p_i32,
            p_i32,
        ]
        lib.mrl_vec_fork_bag2_exact_csr.restype = c_int

    if hasattr(lib, "mrl_vec_copy_slot"):
        lib.mrl_vec_copy_slot.argtypes = [c_void_p, c_int, c_void_p, c_int]
        lib.mrl_vec_copy_slot.restype = c_int

    if hasattr(lib, "mrl_vec_fork_set_mover_rack_csr"):
        lib.mrl_vec_fork_set_mover_rack_csr.argtypes = [
            c_void_p,
            c_void_p,
            p_i32,
            p_u8,
            p_obs,
            p_moves,
            c_int,
            c_int,
            c_int,
            p_i32,
            p_i32,
        ]
        lib.mrl_vec_fork_set_mover_rack_csr.restype = c_int

    if hasattr(lib, "mrl_vec_fork_crn_opp_leave_csr"):
        lib.mrl_vec_fork_crn_opp_leave_csr.argtypes = [
            c_void_p,
            c_void_p,
            p_i32,
            p_i32,
            p_u64,
            p_u8,
            p_u8,
            p_obs,
            p_moves,
            c_int,
            c_int,
            c_int,
            p_i32,
            p_i32,
        ]
        lib.mrl_vec_fork_crn_opp_leave_csr.restype = c_int

    lib.mrl_vec_get_scores.argtypes = [c_void_p, p_i32, p_i32]
    lib.mrl_vec_get_scores.restype = c_int

    if hasattr(lib, "mrl_vec_solve_endgame"):
        lib.mrl_vec_solve_endgame.argtypes = [
            c_void_p,
            p_u8,
            c_int32,
            ctypes.c_double,
            ctypes.c_double,
            c_int32,
            p_i32,
            p_i32,
            p_i32,
        ]
        lib.mrl_vec_solve_endgame.restype = c_int
    if hasattr(lib, "mrl_vec_solve_endgame_ex"):
        lib.mrl_vec_solve_endgame_ex.argtypes = [
            c_void_p,
            p_u8,
            c_int32,
            ctypes.c_double,
            ctypes.c_double,
            c_int32,
            c_uint64,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u64,
            p_u64,
        ]
        lib.mrl_vec_solve_endgame_ex.restype = c_int
    if hasattr(lib, "mrl_vec_solve_endgame_v2"):
        lib.mrl_vec_solve_endgame_v2.argtypes = [
            c_void_p,
            p_u8,
            c_int32,
            ctypes.c_double,
            ctypes.c_double,
            c_int32,
            c_uint64,
            c_int32,
            c_int32,
            c_int32,
            c_int32,
            c_int32,
            c_int32,
            p_i32,
            p_i32,
            p_i32,
            p_i32,
            p_u8,
            p_u64,
            p_u64,
        ]
        lib.mrl_vec_solve_endgame_v2.restype = c_int

    # Paired match
    if hasattr(lib, "mrl_vec_get_opp_racks"):
        lib.mrl_vec_get_opp_racks.argtypes = [c_void_p, p_u8]
        lib.mrl_vec_get_opp_racks.restype = c_int
    if hasattr(lib, "mrl_vec_load_cgp"):
        lib.mrl_vec_load_cgp.argtypes = [c_void_p, c_int, c_char_p, c_int]
        lib.mrl_vec_load_cgp.restype = c_int

    lib.mrl_run_paired_match.argtypes = [
        c_void_p,
        c_int32,
        c_int32,
        p_u64,
        c_int64,
        c_int32,
        c_int32,
        p_match,
        p_i32,
        p_i32,
    ]
    lib.mrl_run_paired_match.restype = c_int

    # Deterministic After-State Pool
    if hasattr(lib, "mrl_afterstate_pool_create"):
        lib.mrl_afterstate_pool_create.argtypes = [c_void_p, c_int]
        lib.mrl_afterstate_pool_create.restype = c_void_p

        lib.mrl_afterstate_pool_destroy.argtypes = [c_void_p]
        lib.mrl_afterstate_pool_destroy.restype = None

        lib.mrl_afterstate_pool_compute.argtypes = [
            c_void_p,
            c_int,
            p_u8,
            p_u8,
            c_int,
            p_i32,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_u8,
            p_u32,
            p_i16,
            p_u8,
            p_u8,
        ]
        lib.mrl_afterstate_pool_compute.restype = c_int

    if path is None:
        _LIB_CACHE = lib
    return lib
