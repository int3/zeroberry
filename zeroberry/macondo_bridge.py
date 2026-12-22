"""Persistent SIU bridge to `macondo-zig` for paired-seed head-to-head evals.

Translates MAGPIE board/rack/move state into Macondo CGP + SIU 0.3 notation,
queries a persistent `macondo-zig` process over stdin/stdout pipes, and maps
Macondo's chosen SIU move back to the exact MAGPIE CSR move index (raising an
error if any discrepancy occurs).
"""

from __future__ import annotations

import math
import re
import struct
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from zeroberry.env import CSRMovesView, ObsView


_SPREAD_SCALE = 130.0
_DECIDED_THRESHOLD = 0.97
_DECIDED_TIE_WINDOW = 0.01

_SIU_COORD_RE = re.compile(r"^(?:(\d+)([A-Oa-o])|([A-Oa-o])(\d+))$")


def _tile_char(tile_id: int, is_blank: bool) -> str:
    """Convert MAGPIE tile ID (1..26) + blank flag to letter ('A'..'Z' / 'a'..'z')."""
    if tile_id == 0:
        return "?"
    ch = chr(ord("A") + tile_id - 1)
    return ch.lower() if is_blank else ch


def board_to_cgp_rows(board_tiles: np.ndarray, board_is_blank: np.ndarray) -> str:
    """Encode a 15x15 MAGPIE board into the 15 slash-separated CGP rows."""
    rows: list[str] = []
    for r in range(15):
        parts: list[str] = []
        empty = 0
        for c in range(15):
            t = int(board_tiles[r, c])
            if t == 0:
                empty += 1
            else:
                if empty > 0:
                    parts.append(str(empty))
                    empty = 0
                parts.append(_tile_char(t, bool(board_is_blank[r, c])))
        if empty > 0:
            parts.append(str(empty))
        rows.append("".join(parts))
    return "/".join(rows)


def rack_counts_to_str(rack_counts: np.ndarray) -> str:
    """Encode MAGPIE `my_rack[27]` (idx 0 = blank `?`, 1..26 = A..Z) as CGP rack."""
    chars: list[str] = []
    for tid in range(1, 27):
        cnt = int(rack_counts[tid])
        if cnt > 0:
            chars.append(chr(ord("A") + tid - 1) * cnt)
    blanks = int(rack_counts[0])
    if blanks > 0:
        chars.append("?" * blanks)
    return "".join(chars)


def csr_move_to_siu(
    board_tiles_before: np.ndarray,
    board_is_blank_before: np.ndarray,
    csr: CSRMovesView,
    move_idx: int,
    *,
    is_opponent_last_move: bool = False,
) -> str:
    """Format a MAGPIE CSR move into SIU 0.3 notation (`8B.ARIdEST`, `8G.S(CAT)TER`, `ex.ABC`, `pass`).

    When `is_opponent_last_move=True`, exchanges are formatted as `ex.<count>`
    (e.g. `ex.3`) so the opponent's private exchanged tiles are never leaked into CGP `lm`.
    """
    mtype = int(csr.move_type[move_idx])
    if mtype == 2:
        return "pass"
    if mtype == 1:
        tlen = int(csr.tiles_played[move_idx])
        if is_opponent_last_move:
            return f"ex.{tlen}"
        tids = csr.tiles[move_idx, :tlen]
        chars = ["?" if int(t) == 0 else chr(ord("A") + int(t) - 1) for t in tids]
        return "ex." + "".join(chars)

    # Tile placement (mtype == 0)
    r0 = int(csr.row[move_idx])
    c0 = int(csr.col[move_idx])
    d = int(csr.dir[move_idx])
    tlen = int(csr.tiles_length[move_idx])
    coord = f"{r0 + 1}{chr(ord('A') + c0)}" if d == 0 else f"{chr(ord('A') + c0)}{r0 + 1}"

    out: list[str] = []
    in_paren = False
    for k in range(tlen):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (k if d == 0 else 0)
        bt = int(board_tiles_before[r, c])
        if bt != 0:
            if not in_paren:
                out.append("(")
                in_paren = True
            out.append(_tile_char(bt, bool(board_is_blank_before[r, c])))
        else:
            if in_paren:
                out.append(")")
                in_paren = False
            tid = int(csr.tiles[move_idx, k])
            is_bl = bool(csr.tile_is_blank[move_idx, k])
            out.append(_tile_char(tid, is_bl))
    if in_paren:
        out.append(")")
    return f"{coord}.{''.join(out)}"


def obs_to_cgp(
    obs: ObsView,
    env_idx: int = 0,
    *,
    lexicon: str = "NWL23",
    last_move_siu: str | None = None,
    last_move_score: int | None = None,
) -> str:
    """Build a Macondo CGP string from a MAGPIE `ObsView` slice."""
    board_str = board_to_cgp_rows(obs.board_tiles[env_idx], obs.board_is_blank[env_idx])
    rack_str = rack_counts_to_str(obs.my_rack[env_idx])
    my_sc = int(obs.my_score[env_idx])
    opp_sc = int(obs.opp_score[env_idx])
    scoreless = int(obs.consecutive_scoreless[env_idx])
    parts = [f"{board_str} {rack_str}/ {my_sc}/{opp_sc} {scoreless} lex {lexicon};"]
    if last_move_siu is not None:
        if last_move_score is not None:
            parts.append(f"lm {last_move_siu} {int(last_move_score)};")
        else:
            parts.append(f"lm {last_move_siu};")
    return " ".join(parts)


def siu_move_to_csr_idx(
    siu_move: str,
    board_tiles: np.ndarray,
    board_is_blank: np.ndarray,
    csr: CSRMovesView,
    env_idx: int = 0,
) -> int:
    """Match a SIU 0.3 move string to its exact global index in `csr` for `env_idx`."""
    lo = int(csr.move_offsets[env_idx])
    hi = int(csr.move_offsets[env_idx + 1])
    s = siu_move.strip()

    if s.lower() == "pass":
        for idx in range(lo, hi):
            if int(csr.move_type[idx]) == 2:
                return idx
        raise ValueError(f"SIU move 'pass' not found in {hi - lo} MAGPIE legal moves")

    if s.startswith("ex.") or s.startswith("exch."):
        tiles_str = s.split(".", 1)[1].upper()
        if not tiles_str or any(ch != "?" and not ("A" <= ch <= "Z") for ch in tiles_str):
            raise ValueError(f"Invalid executable SIU exchange '{siu_move}' (expected letters/?)")
        want = [0] * 27
        for ch in tiles_str:
            if ch == "?":
                want[0] += 1
            else:
                want[ord(ch) - ord("A") + 1] += 1
        want_arr = np.asarray(want, dtype=np.int32)
        for idx in range(lo, hi):
            if int(csr.move_type[idx]) != 1:
                continue
            tlen = int(csr.tiles_played[idx])
            if tlen != len(tiles_str):
                continue
            got = np.zeros(27, dtype=np.int32)
            for k in range(tlen):
                got[int(csr.tiles[idx, k])] += 1
            if np.array_equal(got, want_arr):
                return idx
        raise ValueError(f"SIU exchange '{siu_move}' not found in MAGPIE legal moves")

    if "." not in s:
        raise ValueError(f"Unrecognized SIU move syntax: {siu_move!r}")
    coord, word_raw = s.split(".", 1)
    m = _SIU_COORD_RE.match(coord)
    if not m:
        raise ValueError(f"Invalid SIU coordinate: {coord!r} (from {siu_move!r})")
    if m.group(1) is not None:
        # Horizontal: row digits then col letter
        d = 0
        r0 = int(m.group(1)) - 1
        c0 = ord(m.group(2).upper()) - ord("A")
    else:
        # Vertical: col letter then row digits
        d = 1
        c0 = ord(m.group(3).upper()) - ord("A")
        r0 = int(m.group(4)) - 1

    # Strip parentheses around through-tiles; compute exact newly placed (r, c, tid, is_blank) set.
    # Matching on newly placed tiles is invariant to 1-tile axis choice and through-tile casing.
    letters = [ch for ch in word_raw if ch not in "()"]
    want_placed: set[tuple[int, int, int, bool]] = set()
    for k, ch in enumerate(letters):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (k if d == 0 else 0)
        if not (0 <= r < 15 and 0 <= c < 15):
            raise ValueError(f"SIU placement out of bounds: {siu_move!r}")
        want_tid = ord(ch.upper()) - ord("A") + 1
        want_bl = ch.islower()
        bt = int(board_tiles[r, c])
        if bt != 0:
            if bt != want_tid:
                raise ValueError(
                    f"SIU through-tile mismatch at ({r},{c}): got {ch!r}, board has tile {bt}"
                )
        else:
            want_placed.add((r, c, want_tid, want_bl))

    want_n_placed = len(want_placed)
    for idx in range(lo, hi):
        if int(csr.move_type[idx]) != 0:
            continue
        if int(csr.tiles_played[idx]) != want_n_placed:
            continue
        mr0 = int(csr.row[idx])
        mc0 = int(csr.col[idx])
        md = int(csr.dir[idx])
        mlen = int(csr.tiles_length[idx])
        got_placed: set[tuple[int, int, int, bool]] = set()
        for k in range(mlen):
            r = mr0 + (k if md == 1 else 0)
            c = mc0 + (k if md == 0 else 0)
            if int(board_tiles[r, c]) == 0:
                got_placed.add((r, c, int(csr.tiles[idx, k]), bool(csr.tile_is_blank[idx, k])))
        if got_placed == want_placed:
            return idx

    raise ValueError(
        f"SIU placement '{siu_move}' (r={r0}, c={c0}, d={d}, placed={sorted(want_placed)}) "
        f"not matched in {hi - lo} MAGPIE legal moves"
    )


def _hex_to_f32(hex_str: str) -> float:
    return struct.unpack(">f", bytes.fromhex(hex_str))[0]


def rank_ml_moves(
    moves: list[str],
    scores: list[int],
    tiles_played: list[int],
    values: list[float],
    spreads: list[float] | None,
    spread_now: int,
    *,
    decided_threshold: float = _DECIDED_THRESHOLD,
) -> int:
    """Replicate Macondo `zigcore/src/game/mlbot.zig:rank()` exactly.

    Returns index into `moves` of the winning move.
    """
    n = len(moves)
    assert n >= 1
    if n == 1:
        return 0

    # Sort by value desc; within 1e-6 prefer more tiles played (mlbot.zig:byValue)
    # Using stable pairwise comparison key via cmp_to_key to match mlbot.zig exactly.
    from functools import cmp_to_key

    def _cmp_val(a: int, b: int) -> int:
        va, vb = values[a], values[b]
        if abs(va - vb) < 1e-6:
            if tiles_played[a] != tiles_played[b]:
                return -1 if tiles_played[a] > tiles_played[b] else 1
            return -1 if a < b else 1
        return -1 if va > vb else 1

    order = sorted(range(n), key=cmp_to_key(_cmp_val))
    best = values[order[0]]
    if (
        decided_threshold > 0.0
        and spreads is not None
        and (best >= decided_threshold or best <= -decided_threshold)
    ):
        k = 0
        while k < n and values[order[k]] >= best - _DECIDED_TIE_WINDOW:
            k += 1

        def _exp_final_spread(i: int) -> float:
            after = float(spread_now + scores[i])
            x = max(-0.999999, min(0.999999, float(spreads[i])))
            return after + _SPREAD_SCALE * math.atanh(x)

        top_k = order[:k]
        top_k.sort(key=_exp_final_spread, reverse=True)
        return top_k[0]

    return order[0]


def _siu_tiles_played(siu_move: str) -> int:
    if siu_move == "pass":
        return 0
    if siu_move.startswith("ex.") or siu_move.startswith("exch."):
        return len(siu_move.split(".", 1)[1])
    word = siu_move.split(".", 1)[1]
    in_paren = False
    cnt = 0
    for ch in word:
        if ch == "(":
            in_paren = True
        elif ch == ")":
            in_paren = False
        elif not in_paren:
            cnt += 1
    return cnt


@dataclass
class MacondoBotSpec:
    """Configuration for a Macondo SIU opponent."""

    kind: str  # "hasty", "ml", "sim", "auto"
    model: str = "macondo-tf"
    ml_candidates: int = 50
    quick_eg_plies: int = 0
    quick_eg_margin: int = 60
    sim_depth: int = 2
    sim_candidates: int = 50
    sim_iterations: int = 0  # 0 => best-arm Stop99 (cap=1000, bestcap=10000)
    sim_cap: int = 1000
    sim_bestcap: int = 10000
    sim_stopcondition: str = "99"
    sim_no_eg_leaves: bool = False
    movetime_ms: int = 0  # 0 => uncapped Stop99 (explicit 600_000ms safety ceiling in go auto)
    infer_budget: int = 200
    infer_time_ms: int = 0  # 0 => uncapped inferbudget (explicit 180_000ms safety ceiling in go auto)
    threads: int = 1
    triton_url: str = ""
    lexicon: str = "NWL23"


class MacondoSIUClient:
    """Persistent `macondo-zig` SIU 0.3 subprocess client."""

    def __init__(
        self,
        spec: MacondoBotSpec,
        macondo_dir: str | Path = "artifacts/external/macondo",
    ) -> None:
        self.spec = spec
        self.macondo_dir = Path(macondo_dir).resolve()
        bin_path = self.macondo_dir / "macondo-zig"
        if not bin_path.is_file():
            raise FileNotFoundError(f"macondo-zig not found at {bin_path}")

        self.proc = subprocess.Popen(
            [str(bin_path)],
            cwd=str(self.macondo_dir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._stdin = self.proc.stdin
        self._stdout = self.proc.stdout

        self._send("siu")
        self._read_until("siuok")
        self._send("setoption name DataPath value ./data")
        self._send(f"setoption name Lexicon value {spec.lexicon}")
        self._send(f"setoption name Threads value {max(1, int(spec.threads))}")
        if spec.kind == "ml":
            if not spec.triton_url:
                raise ValueError("MacondoBotSpec(kind='ml') requires triton_url")
            self._send(f"setoption name TritonUrl value {spec.triton_url}")
            self._send(f"setoption name Model value {spec.model}")

        self._send("siunewgame")
        self.diag: dict[str, Any] = {
            "provenance": "",
            "modes": {"sim": 0, "peg": 0, "endgame": 0, "static": 0, "other": 0},
            "infer_ran": 0,
            "infer_skipped_noinfo": 0,
            "infer_skipped_other": 0,
            "infer_movetime_trunc": 0,
            "infer_sims_sum": 0,
            "infer_measured_sum": 0,
            "infer_bits_sum": 0.0,
            "infer_bits_count": 0,
            "ml_calls": 0,
            "ml_cands_sum": 0,
        }
        self.last_turn_diag: dict[str, Any] = {}

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._send("quit")
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=2.0)

    def __enter__(self) -> MacondoSIUClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _send(self, cmd: str) -> None:
        self._stdin.write(cmd + "\n")
        self._stdin.flush()

    def _readline(self) -> str:
        line = self._stdout.readline()
        if not line:
            stderr = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"macondo-zig exited unexpectedly (rc={self.proc.poll()}): {stderr[:500]}")
        return line.rstrip("\r\n")

    def _read_until(self, prefix: str) -> list[str]:
        lines: list[str] = []
        while True:
            line = self._readline()
            lines.append(line)
            if line.startswith("info string error ") or line.startswith("info string ignored "):
                raise RuntimeError(f"macondo-zig error: {line}")
            if line == prefix or line.startswith(prefix + " "):
                return lines

    def _record_auto_diag(self, lines: list[str]) -> None:
        """Parse and accumulate SIU provenance, phase mode, and inference diagnostics."""
        td: dict[str, Any] = {
            "mode": "",
            "infer_ran": False,
            "infer_skipped": "",
            "infer_trunc": False,
            "infer_sims": 0,
            "infer_measured": 0,
            "infer_bits": None,
        }
        for ln in lines:
            if ln.startswith("info string provenance "):
                self.diag["provenance"] = ln[len("info string provenance "):].strip()
            elif ln.startswith("info string mode "):
                m = ln[len("info string mode "):].strip()
                td["mode"] = m
                modes = self.diag["modes"]
                modes[m if m in modes else "other"] += 1
            elif ln.startswith("info infer status movetime"):
                self.diag["infer_movetime_trunc"] += 1
                td["infer_trunc"] = True
            elif ln.startswith("info infer skipped "):
                reason = ln[len("info infer skipped "):].strip()
                td["infer_skipped"] = reason
                if reason == "NoInformation":
                    self.diag["infer_skipped_noinfo"] += 1
                else:
                    self.diag["infer_skipped_other"] += 1
            elif ln.startswith("info infer leaves "):
                self.diag["infer_ran"] += 1
                td["infer_ran"] = True
                toks = ln.split()
                for idx in range(len(toks) - 1):
                    k, v = toks[idx], toks[idx + 1]
                    if k == "sims":
                        self.diag["infer_sims_sum"] += int(v)
                        td["infer_sims"] = int(v)
                    elif k == "measured":
                        self.diag["infer_measured_sum"] += int(v)
                        td["infer_measured"] = int(v)
                    elif k == "bits":
                        try:
                            bval = float(v)
                            if math.isfinite(bval):
                                self.diag["infer_bits_sum"] += bval
                                self.diag["infer_bits_count"] += 1
                                td["infer_bits"] = bval
                        except ValueError:
                            pass
        self.last_turn_diag = td

    def new_game(self) -> None:
        self._send("siunewgame")

    def warmup(self) -> None:
        """Load wordmap/lexicon (and Triton metadata if ML) outside timed games."""
        self._send(
            f"position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEIRST?/ 0/0 0 lex {self.spec.lexicon};"
        )
        self._send("go gen top 2")
        self._read_until("bestmove")
        if self.spec.kind == "ml":
            self._send("mleval oppbingo 0 8B.ARIdEST")
            self._read_until("mlevalok")
        self._send("siunewgame")

    def choose_move(
        self,
        cgp: str,
        *,
        spread_now: int,
        bag_size: int,
        opp_turns_since_bingo: int = 0,
        sim_seed: int = 1,
    ) -> tuple[str, float]:
        """Return `(siu_move, elapsed_ms)` for the given CGP position."""
        t0 = time.perf_counter()
        self._send(f"position cgp {cgp}")

        spec = self.spec
        if spec.kind == "hasty":
            self._send("go gen top 1")
            lines = self._read_until("bestmove")
            best = lines[-1].split()[1]
            return best, (time.perf_counter() - t0) * 1000.0

        if spec.kind == "ml":
            # Match Macondo autoplay.zig: on bag == 0, play quick endgame if configured, else static best.
            if bag_size == 0:
                if spec.quick_eg_plies > 0 and (
                    spec.quick_eg_margin <= 0 or abs(spread_now) <= spec.quick_eg_margin
                ):
                    self._send(f"go endgame depth {int(spec.quick_eg_plies)} winout")
                    lines = self._read_until("bestmove")
                    return lines[-1].split()[1], (time.perf_counter() - t0) * 1000.0
                self._send("go gen top 1")
                lines = self._read_until("bestmove")
                return lines[-1].split()[1], (time.perf_counter() - t0) * 1000.0

            self._send(f"go gen top {int(spec.ml_candidates)}")
            lines = self._read_until("bestmove")
            cand_moves: list[str] = []
            cand_scores: list[int] = []
            for ln in lines:
                if ln.startswith("info gen move "):
                    toks = ln.split()
                    mv_idx = toks.index("move") + 1
                    sc_idx = toks.index("score") + 1
                    cand_moves.append(toks[mv_idx])
                    cand_scores.append(int(toks[sc_idx]))
            if not cand_moves:
                raise RuntimeError(
                    f"macondo-zig `go gen top {int(spec.ml_candidates)}` returned zero `info gen move` candidates "
                    f"(fail-closed; refusing silent static fallback): {lines[:5]}"
                )
            if len(cand_moves) == 1:
                return cand_moves[0], (time.perf_counter() - t0) * 1000.0

            self._send(f"mleval oppbingo {int(opp_turns_since_bingo)} " + " ".join(cand_moves))
            ml_lines = self._read_until("mlevalok")
            self.diag["ml_calls"] += 1
            self.diag["ml_cands_sum"] += len(cand_moves)
            vals: list[float] = []
            spreads: list[float] = []
            for ln in ml_lines:
                if ln.startswith("mleval "):
                    toks = ln.split()
                    val_idx = toks.index("value") + 1
                    sp_idx = toks.index("spread") + 1
                    v = _hex_to_f32(toks[val_idx])
                    s = _hex_to_f32(toks[sp_idx])
                    if not (math.isfinite(v) and -1.05 <= v <= 1.05 and math.isfinite(s) and -1.05 <= s <= 1.05):
                        raise RuntimeError(f"Decoded mleval out of range (value={v}, spread={s}) from {ln!r}")
                    vals.append(v)
                    spreads.append(s)
            if len(vals) != len(cand_moves):
                raise RuntimeError(
                    f"mleval returned {len(vals)} rows for {len(cand_moves)} moves: {ml_lines[:3]}"
                )
            tiles_pl = [_siu_tiles_played(m) for m in cand_moves]
            best_idx = rank_ml_moves(cand_moves, cand_scores, tiles_pl, vals, spreads, spread_now)
            return cand_moves[best_idx], (time.perf_counter() - t0) * 1000.0

        if spec.kind == "sim":
            if bag_size == 0:
                if spec.quick_eg_plies > 0 and (
                    spec.quick_eg_margin <= 0 or abs(spread_now) <= spec.quick_eg_margin
                ):
                    self._send(f"go endgame depth {int(spec.quick_eg_plies)} winout")
                    lines = self._read_until("bestmove")
                    return lines[-1].split()[1], (time.perf_counter() - t0) * 1000.0
                self._send("go gen top 1")
                lines = self._read_until("bestmove")
                return lines[-1].split()[1], (time.perf_counter() - t0) * 1000.0

            parts = [
                f"go sim depth {int(spec.sim_depth)}",
                f"candidates {int(spec.sim_candidates)}",
                f"seed {int(sim_seed)}",
            ]
            if spec.sim_iterations > 0:
                parts.append(f"iterations {int(spec.sim_iterations)}")
            else:
                parts.append(f"stopcondition {spec.sim_stopcondition}")
                parts.append(f"cap {int(spec.sim_cap)}")
                parts.append(f"bestcap {int(spec.sim_bestcap)}")
            if spec.sim_no_eg_leaves:
                parts.append("leaves 0")
            if spec.movetime_ms > 0:
                parts.append(f"movetime {int(spec.movetime_ms)}")
            self._send(" ".join(parts))
            lines = self._read_until("bestmove")
            return lines[-1].split()[1], (time.perf_counter() - t0) * 1000.0

        if spec.kind == "auto":
            parts = ["go auto", f"seed {int(sim_seed)}"]
            if spec.sim_candidates > 0:
                parts.append(f"candidates {int(spec.sim_candidates)}")
            if spec.sim_cap > 0:
                parts.append(f"cap {int(spec.sim_cap)}")
            if spec.sim_bestcap > 0:
                parts.append(f"bestcap {int(spec.sim_bestcap)}")
            # Upstream goAuto defaults to movetime=180_000ms and infertime=20_000ms, which can
            # silently truncate inferbudget=200 on 1 CPU thread. When movetime_ms/infer_time_ms==0
            # (uncapped Stop99/budget mode), pass generous ceilings so budgets never clip on wall clock.
            eff_movetime_ms = int(spec.movetime_ms) if spec.movetime_ms > 0 else 600_000
            parts.append(f"movetime {eff_movetime_ms}")
            if spec.infer_budget >= 0:
                parts.append(f"inferbudget {int(spec.infer_budget)}")
                if spec.infer_budget > 0:
                    eff_infer_ms = int(spec.infer_time_ms) if spec.infer_time_ms > 0 else 180_000
                    parts.append(f"infertime {eff_infer_ms}")
            self._send(" ".join(parts))
            lines = self._read_until("bestmove")
            self._record_auto_diag(lines)
            return lines[-1].split()[1], (time.perf_counter() - t0) * 1000.0

        raise ValueError(f"Unsupported MacondoBotSpec.kind: {spec.kind!r}")
