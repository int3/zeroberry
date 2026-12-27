# SPDX-License-Identifier: MIT
"""Clean Python ctypes wrapper for the MIT-licensed Blood endgame & PEG solver."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

DEFAULT_LIB_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts/tmp/blood-toolchain/build/libblood_endgame.so"
)


class BloodMove(ctypes.Structure):
    _fields_ = [
        ("score", ctypes.c_int32),
        ("move_type", ctypes.c_uint8),
        ("row", ctypes.c_uint8),
        ("col", ctypes.c_uint8),
        ("dir", ctypes.c_uint8),
        ("tiles_length", ctypes.c_uint8),
        ("tiles_played", ctypes.c_uint8),
        ("tiles", ctypes.c_uint8 * 15),
    ]


class BloodWdlResult(ctypes.Structure):
    _fields_ = [
        ("delta_lo", ctypes.c_int32),
        ("delta_hi", ctypes.c_int32),
        ("nodes", ctypes.c_uint64),
        ("movegens", ctypes.c_uint64),
        ("best_move", BloodMove),
        ("wdl_lo", ctypes.c_uint8),
        ("wdl_hi", ctypes.c_uint8),
        ("is_exact_wdl", ctypes.c_uint8),
        ("is_exact_spread", ctypes.c_uint8),
    ]


class BloodPegFamilyResult(ctypes.Structure):
    _fields_ = [
        ("best_cand", ctypes.c_int32),
        ("is_exact_argmax", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("_pad1", ctypes.c_uint8),
        ("_pad2", ctypes.c_uint8),
        ("exact_cells", ctypes.c_uint32),
        ("total_cells", ctypes.c_uint32),
        ("pruned_cells", ctypes.c_uint32),
        ("fallback_cands", ctypes.c_uint32),
        ("total_movegens", ctypes.c_uint64),
        ("total_nodes", ctypes.c_uint64),
        ("superset_passes", ctypes.c_uint64),
        ("sibling_refutations", ctypes.c_uint64),
    ]


assert ctypes.sizeof(BloodMove) == 28
assert ctypes.sizeof(BloodWdlResult) == 56
assert ctypes.sizeof(BloodPegFamilyResult) == 56

_U32P = ctypes.POINTER(ctypes.c_uint32)
_U64P = ctypes.POINTER(ctypes.c_uint64)
_U8P = ctypes.POINTER(ctypes.c_uint8)
_I32P = ctypes.POINTER(ctypes.c_int32)
_F64P = ctypes.POINTER(ctypes.c_double)


class BloodEndgameSolver:
    """ctypes wrapper over `libblood_endgame.so` (Phase 1 WDL/MTD(f) + Phase 2 PEG).

    Each C batch call uses its own Blood worker pool; concurrent Python calls from
    multiple threads should not share a single trap-status check.
    """

    def __init__(
        self,
        kwg_path: str | Path,
        lib_path: str | Path | None = None,
    ) -> None:
        self.lib_path = Path(lib_path) if lib_path is not None else DEFAULT_LIB_PATH
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"Blood solver shared library not found at {self.lib_path}. "
                "Build it via `bash solvers/blood_endgame/build.sh`."
            )
        self.kwg_path = Path(kwg_path)
        self.kwg = np.ascontiguousarray(np.fromfile(self.kwg_path, dtype=np.uint32))
        if self.kwg.size < 2:
            raise ValueError(f"Invalid KWG file: {self.kwg_path}")
        # Verify KWG sorted-sibling invariant once on load (required by O(1) separator & early-exit scan)
        tiles = (self.kwg >> 24).astype(np.uint8)
        is_end = ((self.kwg >> 22) & 1) != 0
        if self.kwg.size > 3:
            non_end = ~is_end[2:-1]
            if np.any(non_end & (tiles[3:] <= tiles[2:-1])):
                raise ValueError(f"KWG sibling lists are not strictly ascending in {self.kwg_path}")

        lib = ctypes.CDLL(str(self.lib_path))
        lib.zb_blood_gen_moves.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            ctypes.POINTER(BloodMove), ctypes.c_size_t,
        ]
        lib.zb_blood_gen_moves.restype = ctypes.c_uint64

        lib.zb_blood_classify_wdl_batch.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _I32P, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32,
            ctypes.POINTER(BloodWdlResult), ctypes.c_size_t,
        ]
        lib.zb_blood_classify_wdl_batch.restype = ctypes.c_int32

        lib.zb_blood_solve_spread_mtdf_batch.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _I32P, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint32,
            ctypes.POINTER(BloodWdlResult), ctypes.c_size_t,
        ]
        lib.zb_blood_solve_spread_mtdf_batch.restype = ctypes.c_int32

        lib.zb_blood_solve_peg_family.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _I32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8,
            _F64P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            ctypes.POINTER(BloodPegFamilyResult), ctypes.c_size_t,
        ]
        lib.zb_blood_solve_peg_family.restype = ctypes.c_int32

        lib.zb_blood_solve_peg_family_mt.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _I32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            ctypes.c_uint8, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint32,
            _F64P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            ctypes.POINTER(BloodPegFamilyResult), ctypes.c_size_t,
        ]
        lib.zb_blood_solve_peg_family_mt.restype = ctypes.c_int32

        lib.zb_blood_solve_peg_batch.argtypes = [
            _U32P, ctypes.c_size_t,
            _U64P, ctypes.c_size_t,
            _U64P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _I32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint32,
            _F64P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            ctypes.POINTER(BloodPegFamilyResult), ctypes.c_size_t,
        ]
        lib.zb_blood_solve_peg_batch.restype = ctypes.c_int32

        lib.zb_blood_solve_peg_batch_cells.argtypes = [
            _U32P, ctypes.c_size_t,
            _U64P, ctypes.c_size_t,
            _U64P, ctypes.c_size_t,
            _U64P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _I32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_uint32,
            _F64P, ctypes.c_size_t,
            _F64P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            ctypes.POINTER(BloodPegFamilyResult), ctypes.c_size_t,
        ]
        lib.zb_blood_solve_peg_batch_cells.restype = ctypes.c_int32

        lib.zb_blood_verify_inc_csets.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            ctypes.c_uint64, ctypes.c_uint64,
        ]
        lib.zb_blood_verify_inc_csets.restype = ctypes.c_int32

        lib.zb_blood_verify_superset_movegen.argtypes = [
            _U32P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            _U8P, ctypes.c_size_t,
            ctypes.c_uint64,
        ]
        lib.zb_blood_verify_superset_movegen.restype = ctypes.c_int32

        lib.blood_last_trap_code.argtypes = []
        lib.blood_last_trap_code.restype = ctypes.c_int32
        lib.blood_last_trap_msg.argtypes = []
        lib.blood_last_trap_msg.restype = ctypes.c_char_p
        self._lib = lib

    def _check(self, rc: int, op: str) -> None:
        trap = int(self._lib.blood_last_trap_code())
        if rc != 0 or trap != 0:
            msg = self._lib.blood_last_trap_msg()
            raise RuntimeError(f"{op} failed: rc={rc}, trap={trap}, msg={msg!r}")

    def gen_moves(
        self,
        board_tiles: np.ndarray,
        board_is_blank: np.ndarray,
        rack: np.ndarray,
        max_moves: int = 16384,
    ) -> list[dict]:
        bt = np.ascontiguousarray(board_tiles, dtype=np.uint8).reshape(225)
        bb = np.ascontiguousarray(board_is_blank, dtype=np.uint8).reshape(225)
        rk = np.ascontiguousarray(rack, dtype=np.uint8).reshape(27)
        buf = (BloodMove * max_moves)()
        n = int(
            self._lib.zb_blood_gen_moves(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                bt.ctypes.data_as(_U8P), 225,
                bb.ctypes.data_as(_U8P), 225,
                rk.ctypes.data_as(_U8P), 27,
                buf, max_moves,
            )
        )
        self._check(0, "zb_blood_gen_moves")
        out = []
        for i in range(n):
            m = buf[i]
            ln = int(m.tiles_length)
            out.append({
                "score": int(m.score),
                "move_type": int(m.move_type),
                "row": int(m.row),
                "col": int(m.col),
                "dir": int(m.dir),
                "tiles_length": ln,
                "tiles_played": int(m.tiles_played),
                "tiles": bytes(m.tiles[:ln]),
            })
        return out

    def classify_wdl_batch(
        self,
        boards_tiles: np.ndarray,
        boards_is_blank: np.ndarray,
        my_racks: np.ndarray,
        opp_racks: np.ndarray,
        consec_zeros: np.ndarray,
        cur_leads: np.ndarray,
        *,
        movegen_budget: int = 500,
        tt_bits: int = 15,
        use_line_cache: bool = False,
        num_threads: int = 1,
    ) -> dict[str, np.ndarray]:
        n = int(np.asarray(cur_leads).size)
        bt = np.ascontiguousarray(boards_tiles, dtype=np.uint8).reshape(n * 225)
        bb = np.ascontiguousarray(boards_is_blank, dtype=np.uint8).reshape(n * 225)
        mr = np.ascontiguousarray(my_racks, dtype=np.uint8).reshape(n * 27)
        orr = np.ascontiguousarray(opp_racks, dtype=np.uint8).reshape(n * 27)
        cz = np.ascontiguousarray(consec_zeros, dtype=np.uint8).reshape(n)
        ld = np.ascontiguousarray(cur_leads, dtype=np.int32).reshape(n)
        out = (BloodWdlResult * n)()
        rc = int(
            self._lib.zb_blood_classify_wdl_batch(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                bt.ctypes.data_as(_U8P), bt.size,
                bb.ctypes.data_as(_U8P), bb.size,
                mr.ctypes.data_as(_U8P), mr.size,
                orr.ctypes.data_as(_U8P), orr.size,
                cz.ctypes.data_as(_U8P), cz.size,
                ld.ctypes.data_as(_I32P), ld.size,
                n, int(movegen_budget), int(tt_bits), int(bool(use_line_cache)), int(num_threads),
                out, n,
            )
        )
        self._check(rc, "zb_blood_classify_wdl_batch")
        return {
            "wdl_lo": np.array([int(out[i].wdl_lo) for i in range(n)], dtype=np.uint8),
            "wdl_hi": np.array([int(out[i].wdl_hi) for i in range(n)], dtype=np.uint8),
            "is_exact_wdl": np.array([bool(out[i].is_exact_wdl) for i in range(n)], dtype=np.bool_),
            "delta_lo": np.array([int(out[i].delta_lo) for i in range(n)], dtype=np.int32),
            "delta_hi": np.array([int(out[i].delta_hi) for i in range(n)], dtype=np.int32),
            "movegens": np.array([int(out[i].movegens) for i in range(n)], dtype=np.uint64),
            "nodes": np.array([int(out[i].nodes) for i in range(n)], dtype=np.uint64),
            "best_move": [self._unpack_move(out[i].best_move) for i in range(n)],
        }

    def solve_spread_mtdf_batch(
        self,
        boards_tiles: np.ndarray,
        boards_is_blank: np.ndarray,
        my_racks: np.ndarray,
        opp_racks: np.ndarray,
        consec_zeros: np.ndarray,
        *,
        init_guesses: np.ndarray | None = None,
        movegen_budget: int = 0,
        tt_bits: int = 16,
        use_line_cache: bool = True,
        num_threads: int = 1,
    ) -> dict[str, np.ndarray]:
        n = int(np.asarray(consec_zeros).size)
        bt = np.ascontiguousarray(boards_tiles, dtype=np.uint8).reshape(n * 225)
        bb = np.ascontiguousarray(boards_is_blank, dtype=np.uint8).reshape(n * 225)
        mr = np.ascontiguousarray(my_racks, dtype=np.uint8).reshape(n * 27)
        orr = np.ascontiguousarray(opp_racks, dtype=np.uint8).reshape(n * 27)
        cz = np.ascontiguousarray(consec_zeros, dtype=np.uint8).reshape(n)
        gs = (
            np.zeros(n, dtype=np.int32)
            if init_guesses is None
            else np.ascontiguousarray(init_guesses, dtype=np.int32).reshape(n)
        )
        out = (BloodWdlResult * n)()
        rc = int(
            self._lib.zb_blood_solve_spread_mtdf_batch(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                bt.ctypes.data_as(_U8P), bt.size,
                bb.ctypes.data_as(_U8P), bb.size,
                mr.ctypes.data_as(_U8P), mr.size,
                orr.ctypes.data_as(_U8P), orr.size,
                cz.ctypes.data_as(_U8P), cz.size,
                gs.ctypes.data_as(_I32P), gs.size,
                n, int(movegen_budget), int(tt_bits), int(bool(use_line_cache)), int(num_threads),
                out, n,
            )
        )
        self._check(rc, "zb_blood_solve_spread_mtdf_batch")
        return {
            "delta_lo": np.array([int(out[i].delta_lo) for i in range(n)], dtype=np.int32),
            "delta_hi": np.array([int(out[i].delta_hi) for i in range(n)], dtype=np.int32),
            "is_exact_spread": np.array([bool(out[i].is_exact_spread) for i in range(n)], dtype=np.bool_),
            "movegens": np.array([int(out[i].movegens) for i in range(n)], dtype=np.uint64),
            "nodes": np.array([int(out[i].nodes) for i in range(n)], dtype=np.uint64),
            "best_move": [self._unpack_move(out[i].best_move) for i in range(n)],
        }

    @staticmethod
    def _unpack_move(m: BloodMove) -> dict:
        ln = int(m.tiles_length)
        return {
            "score": int(m.score),
            "move_type": int(m.move_type),
            "row": int(m.row),
            "col": int(m.col),
            "dir": int(m.dir),
            "tiles_length": ln,
            "tiles_played": int(m.tiles_played),
            "tiles": bytes(m.tiles[:ln]),
        }

    def solve_peg_family(
        self,
        cand_boards_tiles: np.ndarray,
        cand_boards_is_blank: np.ndarray,
        cand_leaves: np.ndarray,
        cand_after_lead_us: np.ndarray,
        cand_consec_zeros: np.ndarray,
        unseen_root: np.ndarray,
        w_t0: np.ndarray,
        w_t1: np.ndarray,
        w_probs: np.ndarray,
        bag_size: int,
        *,
        max_cell_budget: int = 256,
        tt_bits: int = 15,
    ) -> dict:
        nc = int(np.asarray(cand_after_lead_us).size)
        nw = int(np.asarray(w_probs).size)
        bt = np.ascontiguousarray(cand_boards_tiles, dtype=np.uint8).reshape(nc * 225)
        bb = np.ascontiguousarray(cand_boards_is_blank, dtype=np.uint8).reshape(nc * 225)
        lv = np.ascontiguousarray(cand_leaves, dtype=np.uint8).reshape(nc * 27)
        ld = np.ascontiguousarray(cand_after_lead_us, dtype=np.int32).reshape(nc)
        cz = np.ascontiguousarray(cand_consec_zeros, dtype=np.uint8).reshape(nc)
        ur = np.ascontiguousarray(unseen_root, dtype=np.uint8).reshape(27)
        t0 = np.ascontiguousarray(w_t0, dtype=np.uint8).reshape(nw)
        t1 = np.ascontiguousarray(w_t1, dtype=np.uint8).reshape(nw)
        pr = np.ascontiguousarray(w_probs, dtype=np.float64).reshape(nw)
        if (not np.all(np.isfinite(pr))) or np.any(pr < 0.0) or float(pr.sum()) <= 0.0:
            raise ValueError("w_probs must be finite, non-negative, and have positive sum")
        out_lo = np.zeros(nc, dtype=np.float64)
        out_hi = np.ones(nc, dtype=np.float64)
        out_res = (BloodPegFamilyResult * 1)()
        rc = int(
            self._lib.zb_blood_solve_peg_family(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                bt.ctypes.data_as(_U8P), bt.size,
                bb.ctypes.data_as(_U8P), bb.size,
                lv.ctypes.data_as(_U8P), lv.size,
                ld.ctypes.data_as(_I32P), ld.size,
                cz.ctypes.data_as(_U8P), cz.size,
                ur.ctypes.data_as(_U8P), 27,
                t0.ctypes.data_as(_U8P), nw,
                t1.ctypes.data_as(_U8P), nw,
                pr.ctypes.data_as(_F64P), nw,
                int(bag_size), nc, nw, int(max_cell_budget), int(tt_bits),
                out_lo.ctypes.data_as(_F64P), nc,
                out_hi.ctypes.data_as(_F64P), nc,
                out_res, 1,
            )
        )
        self._check(rc, "zb_blood_solve_peg_family")
        r = out_res[0]
        return {
            "best_cand": int(r.best_cand),
            "is_exact_argmax": bool(r.is_exact_argmax),
            "wp_lo": out_lo,
            "wp_hi": out_hi,
            "exact_cells": int(r.exact_cells),
            "total_cells": int(r.total_cells),
            "pruned_cells": int(r.pruned_cells),
            "fallback_cands": int(r.fallback_cands),
            "total_movegens": int(r.total_movegens),
            "total_nodes": int(r.total_nodes),
            "superset_passes": int(r.superset_passes),
            "sibling_refutations": int(r.sibling_refutations),
        }

    def solve_peg_batch_cells(
        self,
        cand_offsets: np.ndarray,
        world_offsets: np.ndarray,
        cell_offsets: np.ndarray,
        bag_sizes: np.ndarray,
        cand_boards_tiles: np.ndarray,
        cand_boards_is_blank: np.ndarray,
        cand_leaves: np.ndarray,
        cand_after_lead_us: np.ndarray,
        cand_consec_zeros: np.ndarray,
        unseen_roots: np.ndarray,
        w_t0_all: np.ndarray,
        w_t1_all: np.ndarray,
        w_probs_all: np.ndarray,
        *,
        max_cell_budget: int = 16,
        tt_bits: int = 13,
        num_threads: int = 8,
    ) -> dict[str, np.ndarray]:
        co = np.ascontiguousarray(cand_offsets, dtype=np.uint64).reshape(-1)
        wo = np.ascontiguousarray(world_offsets, dtype=np.uint64).reshape(-1)
        ce = np.ascontiguousarray(cell_offsets, dtype=np.uint64).reshape(-1)
        n_fams = int(co.size - 1)
        if n_fams <= 0:
            return {
                "wp_lo": np.zeros(0, dtype=np.float64),
                "wp_hi": np.zeros(0, dtype=np.float64),
                "cell_lo": np.zeros(0, dtype=np.uint8),
                "cell_hi": np.zeros(0, dtype=np.uint8),
                "best_cand": np.zeros(0, dtype=np.int32),
                "is_exact_argmax": np.zeros(0, dtype=np.bool_),
                "exact_cells": np.zeros(0, dtype=np.uint32),
                "total_cells": np.zeros(0, dtype=np.uint32),
            }
        tot_cands = int(co[-1])
        tot_worlds = int(wo[-1])
        tot_cells = int(ce[-1])
        bg = np.ascontiguousarray(bag_sizes, dtype=np.uint8).reshape(n_fams)
        bt = np.ascontiguousarray(cand_boards_tiles, dtype=np.uint8).reshape(tot_cands * 225)
        bb = np.ascontiguousarray(cand_boards_is_blank, dtype=np.uint8).reshape(tot_cands * 225)
        lv = np.ascontiguousarray(cand_leaves, dtype=np.uint8).reshape(tot_cands * 27)
        ld = np.ascontiguousarray(cand_after_lead_us, dtype=np.int32).reshape(tot_cands)
        cz = np.ascontiguousarray(cand_consec_zeros, dtype=np.uint8).reshape(tot_cands)
        ur = np.ascontiguousarray(unseen_roots, dtype=np.uint8).reshape(n_fams * 27)
        t0 = np.ascontiguousarray(w_t0_all, dtype=np.uint8).reshape(tot_worlds)
        t1 = np.ascontiguousarray(w_t1_all, dtype=np.uint8).reshape(tot_worlds)
        pr = np.ascontiguousarray(w_probs_all, dtype=np.float64).reshape(tot_worlds)
        if (not np.all(np.isfinite(pr))) or np.any(pr < 0.0):
            raise ValueError("w_probs_all must be finite and non-negative")

        out_lo = np.zeros(tot_cands, dtype=np.float64)
        out_hi = np.ones(tot_cands, dtype=np.float64)
        out_clo = np.zeros(tot_cells, dtype=np.uint8)
        out_chi = np.full(tot_cells, 2, dtype=np.uint8)
        out_res = (BloodPegFamilyResult * n_fams)()
        rc = int(
            self._lib.zb_blood_solve_peg_batch_cells(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                co.ctypes.data_as(_U64P), co.size,
                wo.ctypes.data_as(_U64P), wo.size,
                ce.ctypes.data_as(_U64P), ce.size,
                bg.ctypes.data_as(_U8P), bg.size,
                bt.ctypes.data_as(_U8P), bt.size,
                bb.ctypes.data_as(_U8P), bb.size,
                lv.ctypes.data_as(_U8P), lv.size,
                ld.ctypes.data_as(_I32P), ld.size,
                cz.ctypes.data_as(_U8P), cz.size,
                ur.ctypes.data_as(_U8P), ur.size,
                t0.ctypes.data_as(_U8P), t0.size,
                t1.ctypes.data_as(_U8P), t1.size,
                pr.ctypes.data_as(_F64P), pr.size,
                n_fams, int(max_cell_budget), int(tt_bits), int(num_threads),
                out_lo.ctypes.data_as(_F64P), out_lo.size,
                out_hi.ctypes.data_as(_F64P), out_hi.size,
                out_clo.ctypes.data_as(_U8P), out_clo.size,
                out_chi.ctypes.data_as(_U8P), out_chi.size,
                out_res, n_fams,
            )
        )
        self._check(rc, "zb_blood_solve_peg_batch_cells")
        return {
            "wp_lo": out_lo,
            "wp_hi": out_hi,
            "cell_lo": out_clo,
            "cell_hi": out_chi,
            "best_cand": np.array([int(out_res[i].best_cand) for i in range(n_fams)], dtype=np.int32),
            "is_exact_argmax": np.array([bool(out_res[i].is_exact_argmax) for i in range(n_fams)], dtype=np.bool_),
            "exact_cells": np.array([int(out_res[i].exact_cells) for i in range(n_fams)], dtype=np.uint32),
            "total_cells": np.array([int(out_res[i].total_cells) for i in range(n_fams)], dtype=np.uint32),
        }

    def solve_peg_family_mt(
        self,
        cand_boards_tiles: np.ndarray,
        cand_boards_is_blank: np.ndarray,
        cand_leaves: np.ndarray,
        cand_after_lead_us: np.ndarray,
        cand_consec_zeros: np.ndarray,
        unseen_root: np.ndarray,
        w_t0: np.ndarray,
        w_t1: np.ndarray,
        w_probs: np.ndarray,
        bag_size: int,
        *,
        max_cell_budget: int = 256,
        tt_bits: int = 16,
        num_threads: int = 1,
    ) -> dict:
        nc = int(np.asarray(cand_after_lead_us).size)
        nw = int(np.asarray(w_probs).size)
        bt = np.ascontiguousarray(cand_boards_tiles, dtype=np.uint8).reshape(nc * 225)
        bb = np.ascontiguousarray(cand_boards_is_blank, dtype=np.uint8).reshape(nc * 225)
        lv = np.ascontiguousarray(cand_leaves, dtype=np.uint8).reshape(nc * 27)
        ld = np.ascontiguousarray(cand_after_lead_us, dtype=np.int32).reshape(nc)
        cz = np.ascontiguousarray(cand_consec_zeros, dtype=np.uint8).reshape(nc)
        ur = np.ascontiguousarray(unseen_root, dtype=np.uint8).reshape(27)
        t0 = np.ascontiguousarray(w_t0, dtype=np.uint8).reshape(nw)
        t1 = np.ascontiguousarray(w_t1, dtype=np.uint8).reshape(nw)
        pr = np.ascontiguousarray(w_probs, dtype=np.float64).reshape(nw)
        if (not np.all(np.isfinite(pr))) or np.any(pr < 0.0) or float(pr.sum()) <= 0.0:
            raise ValueError("w_probs must be finite, non-negative, and have positive sum")
        out_lo = np.zeros(nc, dtype=np.float64)
        out_hi = np.ones(nc, dtype=np.float64)
        out_cell_lo = np.zeros(nc * nw, dtype=np.uint8)
        out_cell_hi = np.full(nc * nw, 2, dtype=np.uint8)
        out_res = (BloodPegFamilyResult * 1)()
        rc = int(
            self._lib.zb_blood_solve_peg_family_mt(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                bt.ctypes.data_as(_U8P), bt.size,
                bb.ctypes.data_as(_U8P), bb.size,
                lv.ctypes.data_as(_U8P), lv.size,
                ld.ctypes.data_as(_I32P), ld.size,
                cz.ctypes.data_as(_U8P), cz.size,
                ur.ctypes.data_as(_U8P), 27,
                t0.ctypes.data_as(_U8P), nw,
                t1.ctypes.data_as(_U8P), nw,
                pr.ctypes.data_as(_F64P), nw,
                int(bag_size), nc, nw, int(max_cell_budget), int(tt_bits), int(num_threads),
                out_lo.ctypes.data_as(_F64P), nc,
                out_hi.ctypes.data_as(_F64P), nc,
                out_cell_lo.ctypes.data_as(_U8P), nc * nw,
                out_cell_hi.ctypes.data_as(_U8P), nc * nw,
                out_res, 1,
            )
        )
        self._check(rc, "zb_blood_solve_peg_family_mt")
        r = out_res[0]
        return {
            "best_cand": int(r.best_cand),
            "is_exact_argmax": bool(r.is_exact_argmax),
            "wp_lo": out_lo,
            "wp_hi": out_hi,
            "cell_lo": out_cell_lo.reshape(nc, nw),
            "cell_hi": out_cell_hi.reshape(nc, nw),
            "exact_cells": int(r.exact_cells),
            "total_cells": int(r.total_cells),
            "pruned_cells": int(r.pruned_cells),
            "fallback_cands": int(r.fallback_cands),
            "total_movegens": int(r.total_movegens),
            "total_nodes": int(r.total_nodes),
            "superset_passes": int(r.superset_passes),
            "sibling_refutations": int(r.sibling_refutations),
        }

    def solve_peg_batch_cells(
        self,
        cand_offsets: np.ndarray,
        world_offsets: np.ndarray,
        cell_offsets: np.ndarray,
        bag_sizes: np.ndarray,
        cand_boards_tiles: np.ndarray,
        cand_boards_is_blank: np.ndarray,
        cand_leaves: np.ndarray,
        cand_after_lead_us: np.ndarray,
        cand_consec_zeros: np.ndarray,
        unseen_roots: np.ndarray,
        w_t0_all: np.ndarray,
        w_t1_all: np.ndarray,
        w_probs_all: np.ndarray,
        *,
        max_cell_budget: int = 16,
        tt_bits: int = 13,
        num_threads: int = 8,
    ) -> dict[str, np.ndarray]:
        co = np.ascontiguousarray(cand_offsets, dtype=np.uint64).reshape(-1)
        wo = np.ascontiguousarray(world_offsets, dtype=np.uint64).reshape(-1)
        ce = np.ascontiguousarray(cell_offsets, dtype=np.uint64).reshape(-1)
        n_fams = int(co.size - 1)
        if n_fams <= 0:
            return {
                "wp_lo": np.zeros(0, dtype=np.float64),
                "wp_hi": np.zeros(0, dtype=np.float64),
                "cell_lo": np.zeros(0, dtype=np.uint8),
                "cell_hi": np.zeros(0, dtype=np.uint8),
                "best_cand": np.zeros(0, dtype=np.int32),
                "is_exact_argmax": np.zeros(0, dtype=np.bool_),
                "exact_cells": np.zeros(0, dtype=np.uint32),
                "total_cells": np.zeros(0, dtype=np.uint32),
            }
        tot_cands = int(co[-1])
        tot_worlds = int(wo[-1])
        tot_cells = int(ce[-1])
        bg = np.ascontiguousarray(bag_sizes, dtype=np.uint8).reshape(n_fams)
        bt = np.ascontiguousarray(cand_boards_tiles, dtype=np.uint8).reshape(tot_cands * 225)
        bb = np.ascontiguousarray(cand_boards_is_blank, dtype=np.uint8).reshape(tot_cands * 225)
        lv = np.ascontiguousarray(cand_leaves, dtype=np.uint8).reshape(tot_cands * 27)
        ld = np.ascontiguousarray(cand_after_lead_us, dtype=np.int32).reshape(tot_cands)
        cz = np.ascontiguousarray(cand_consec_zeros, dtype=np.uint8).reshape(tot_cands)
        ur = np.ascontiguousarray(unseen_roots, dtype=np.uint8).reshape(n_fams * 27)
        t0 = np.ascontiguousarray(w_t0_all, dtype=np.uint8).reshape(tot_worlds)
        t1 = np.ascontiguousarray(w_t1_all, dtype=np.uint8).reshape(tot_worlds)
        pr = np.ascontiguousarray(w_probs_all, dtype=np.float64).reshape(tot_worlds)
        if (not np.all(np.isfinite(pr))) or np.any(pr < 0.0):
            raise ValueError("w_probs_all must be finite and non-negative")

        out_lo = np.zeros(tot_cands, dtype=np.float64)
        out_hi = np.ones(tot_cands, dtype=np.float64)
        out_clo = np.zeros(tot_cells, dtype=np.uint8)
        out_chi = np.full(tot_cells, 2, dtype=np.uint8)
        out_res = (BloodPegFamilyResult * n_fams)()
        rc = int(
            self._lib.zb_blood_solve_peg_batch_cells(
                self.kwg.ctypes.data_as(_U32P), self.kwg.size,
                co.ctypes.data_as(_U64P), co.size,
                wo.ctypes.data_as(_U64P), wo.size,
                ce.ctypes.data_as(_U64P), ce.size,
                bg.ctypes.data_as(_U8P), bg.size,
                bt.ctypes.data_as(_U8P), bt.size,
                bb.ctypes.data_as(_U8P), bb.size,
                lv.ctypes.data_as(_U8P), lv.size,
                ld.ctypes.data_as(_I32P), ld.size,
                cz.ctypes.data_as(_U8P), cz.size,
                ur.ctypes.data_as(_U8P), ur.size,
                t0.ctypes.data_as(_U8P), t0.size,
                t1.ctypes.data_as(_U8P), t1.size,
                pr.ctypes.data_as(_F64P), pr.size,
                n_fams, int(max_cell_budget), int(tt_bits), int(num_threads),
                out_lo.ctypes.data_as(_F64P), out_lo.size,
                out_hi.ctypes.data_as(_F64P), out_hi.size,
                out_clo.ctypes.data_as(_U8P), out_clo.size,
                out_chi.ctypes.data_as(_U8P), out_chi.size,
                out_res, n_fams,
            )
        )
        self._check(rc, "zb_blood_solve_peg_batch_cells")
        return {
            "wp_lo": out_lo,
            "wp_hi": out_hi,
            "cell_lo": out_clo,
            "cell_hi": out_chi,
            "best_cand": np.array([int(out_res[i].best_cand) for i in range(n_fams)], dtype=np.int32),
            "is_exact_argmax": np.array([bool(out_res[i].is_exact_argmax) for i in range(n_fams)], dtype=np.bool_),
            "exact_cells": np.array([int(out_res[i].exact_cells) for i in range(n_fams)], dtype=np.uint32),
            "total_cells": np.array([int(out_res[i].total_cells) for i in range(n_fams)], dtype=np.uint32),
        }
