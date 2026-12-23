"""Strictly zero-leak GCG redactor & public-state reconstructor for Macondo `CUSTOM_BOT`.

Macondo's native `autoplay` invokes `CUSTOM_BOT` with `--gcg=<file> --rack=<tiles>`.
Because the `.gcg` file includes historical racks and exchanged tile letters on every
move line, `redact_gcg_to_public_payload()` MUST run on the client side BEFORE sending
any data to the ZeroBerry server, stripping 100% of historical racks and private exchange
tile letters so ZeroBerry sees strictly public game history + its own current rack.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM
from zeroberry.env import CSRMovesView
from zeroberry.models.belief import HIST_LEN, PublicHistoryTracker
from zeroberry.models.qnet import DEFAULT_TILE_COUNTS
from zeroberry.rack_infer import PublicOppMove

_POS_H_RE = re.compile(r"^(\d+)([A-Oa-o])$")
_POS_V_RE = re.compile(r"^([A-Oa-o])(\d+)$")


def parse_gcg_position(pos: str) -> tuple[int, int, int]:
    """Parse GCG position (`8G` -> horizontal, `J6` -> vertical) into `(row, col, dir)`.
    `dir == 0` is horizontal, `dir == 1` is vertical.
    """
    m = _POS_H_RE.match(pos.strip())
    if m:
        row = int(m.group(1)) - 1
        col = ord(m.group(2).upper()) - ord("A")
        return row, col, 0
    m = _POS_V_RE.match(pos.strip())
    if m:
        col = ord(m.group(1).upper()) - ord("A")
        row = int(m.group(2)) - 1
        return row, col, 1
    raise ValueError(f"Unrecognized GCG position: {pos!r}")


def format_gcg_position(row: int, col: int, direction: int) -> str:
    col_ch = chr(ord("A") + int(col))
    row_s = str(int(row) + 1)
    return f"{row_s}{col_ch}" if int(direction) == 0 else f"{col_ch}{row_s}"


def rack_str_to_counts(rack_str: str) -> np.ndarray:
    cnt = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    for ch in rack_str.strip():
        if ch == "?":
            cnt[0] += 1
        elif "A" <= ch.upper() <= "Z":
            cnt[ord(ch.upper()) - ord("A") + 1] += 1
        else:
            raise ValueError(f"Invalid rack char {ch!r} in {rack_str!r}")
    return cnt


def counts_to_rack_str(counts: np.ndarray) -> str:
    parts: list[str] = []
    for t in range(ALPHABET_SIZE):
        c = int(counts[t])
        if c > 0:
            ch = "?" if t == 0 else chr(ord("A") + t - 1)
            parts.append(ch * c)
    return "".join(parts)


def redact_gcg_to_public_payload(gcg_text: str, my_rack: str) -> dict[str, Any]:
    """Strip ALL historical racks and ALL private exchanged tile letters from a `.gcg` string.

    Returns a JSON-serializable strictly public payload containing ONLY:
      - `my_rack`: current player's own rack (from `--rack`)
      - `my_seat`: 0 (player1) or 1 (player2)
      - `public_moves`: list of public move dicts (zero historical racks, zero exchange letters)
    """
    p1_nick: str | None = None
    p2_nick: str | None = None
    public_moves: list[dict[str, Any]] = []

    for raw_line in gcg_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#player1 "):
            parts = line.split()
            if len(parts) >= 2:
                p1_nick = parts[1]
            continue
        if line.startswith("#player2 "):
            parts = line.split()
            if len(parts) >= 2:
                p2_nick = parts[1]
            continue
        if not line.startswith(">"):
            continue
        # Format: `>nick: RACK <ACTION...> +SCORE CUM`
        colon_i = line.find(":")
        if colon_i < 0:
            continue
        nick = line[1:colon_i].strip()
        rest = line[colon_i + 1 :].strip().split()
        if len(rest) < 3:
            continue
        if p1_nick is None:
            p1_nick = nick
        elif p2_nick is None and nick != p1_nick:
            p2_nick = nick
        seat = 0 if nick == p1_nick else 1

        # Token 0 (`rest[0]`) is ALWAYS the historical rack — DISCARD IT COMPLETELY!
        # Tokens after rack:
        #   - Pass:            `- +0 0` (len == 4, rest[1] == "-")
        #   - Exchange:        `-XYZ +0 0` (len == 4, rest[1].startswith("-") and len > 1)
        #   - Placement:       `8G BRIERY +30 30` (len == 5)
        #   - Phony/Challenge: `--` or `(challenge)` — not present in autoplay, skip gracefully
        tok1 = rest[1]
        if tok1 == "-":
            score = int(rest[2])
            cum_score = int(rest[3])
            public_moves.append(
                {
                    "seat": seat,
                    "action": "pass",
                    "score": score,
                    "cum_score": cum_score,
                }
            )
        elif tok1.startswith("-") and tok1 != "--":
            # REDACT private exchanged letters -> keep ONLY the public tile count!
            exch_count = len(tok1) - 1
            score = int(rest[2])
            cum_score = int(rest[3])
            public_moves.append(
                {
                    "seat": seat,
                    "action": "exchange",
                    "exch_count": int(exch_count),
                    "score": score,
                    "cum_score": cum_score,
                }
            )
        elif len(rest) >= 5 and (_POS_H_RE.match(tok1) or _POS_V_RE.match(tok1)):
            pos = tok1
            word = rest[2]
            score = int(rest[3])
            cum_score = int(rest[4])
            public_moves.append(
                {
                    "seat": seat,
                    "action": "place",
                    "pos": pos,
                    "word": word,
                    "score": score,
                    "cum_score": cum_score,
                }
            )
        elif tok1.startswith("("):
            # End-of-game rack adjustment line (e.g. `(AEI) +6 412`), ignore
            continue

    my_seat = 0 if not public_moves else (1 - int(public_moves[-1]["seat"]))
    return {
        "my_rack": my_rack.strip(),
        "my_seat": int(my_seat),
        "public_moves": public_moves,
    }


def _board_to_cgp_rows(bt: np.ndarray, bb: np.ndarray) -> str:
    rows: list[str] = []
    for r in range(BOARD_DIM):
        parts: list[str] = []
        empty = 0
        for c in range(BOARD_DIM):
            t = int(bt[r, c])
            if t == 0:
                empty += 1
            else:
                if empty > 0:
                    parts.append(str(empty))
                    empty = 0
                ch = chr(ord("A") + t - 1)
                if int(bb[r, c]) != 0:
                    ch = ch.lower()
                parts.append(ch)
        if empty > 0:
            parts.append(str(empty))
        rows.append("".join(parts))
    return "/".join(rows)


def _deterministic_dummy_rack(unseen: np.ndarray, size: int) -> np.ndarray:
    """Pick a deterministic strictly public subset of `unseen` of cardinality `size`."""
    rem = int(size)
    out = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
    for t in range(ALPHABET_SIZE):
        take = min(rem, int(unseen[t]))
        if take > 0:
            out[t] = take
            rem -= take
        if rem == 0:
            break
    if rem != 0:
        raise ValueError(f"Unseen pool sum {int(unseen.sum())} < requested dummy rack size {size}")
    return out


@dataclass
class ReconstructedPublicState:
    current_cgp: str
    turn_number: int
    bag_size: int
    my_rack_counts: np.ndarray
    board_tiles: np.ndarray
    board_is_blank: np.ndarray
    has_prev_opp: bool
    prev_opp_cgp: str | None
    prev_opp_turn_number: int
    prev_opp_board_tiles: np.ndarray | None
    last_public_opp_move: PublicOppMove | None
    last_opp_score: int
    opp_hist_array: np.ndarray


def reconstruct_public_state(
    payload: dict[str, Any],
    *,
    hist_len: int = HIST_LEN,
) -> ReconstructedPublicState:
    """Reconstruct exact public board, scores, CGP, opponent history, and pre-opponent CGP
    solely from a redacted public payload.
    """
    my_rack_str = str(payload["my_rack"])
    my_rack_counts = rack_str_to_counts(my_rack_str)
    my_seat = int(payload["my_seat"])
    opp_seat = 1 - my_seat
    public_moves: list[dict[str, Any]] = list(payload["public_moves"])

    bt = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    bb = np.zeros((BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    scores = [0, 0]
    bag = int(DEFAULT_TILE_COUNTS.sum()) - 14  # 86
    rack_sz = [7, 7]
    consec_scoreless = 0
    hist_tracker = PublicHistoryTracker(hist_len=hist_len)

    # Track board/state immediately before the most recent move if it was by opp_seat
    has_prev_opp = False
    prev_opp_bt: np.ndarray | None = None
    prev_opp_bb: np.ndarray | None = None
    prev_opp_scores: tuple[int, int] = (0, 0)
    prev_opp_consec = 0
    prev_opp_turn = 0
    prev_opp_rack_sz_opp = 7
    last_pub_opp: PublicOppMove | None = None
    last_opp_score = 0

    for ply_i, mv in enumerate(public_moves):
        seat = int(mv["seat"])
        action = str(mv["action"])
        sc = int(mv["score"])
        bag_before = bag
        spread_before = scores[seat] - scores[1 - seat]
        is_last = ply_i == (len(public_moves) - 1)

        if is_last and seat == opp_seat:
            has_prev_opp = True
            prev_opp_bt = bt.copy()
            prev_opp_bb = bb.copy()
            prev_opp_scores = (scores[opp_seat], scores[my_seat])
            prev_opp_consec = consec_scoreless
            prev_opp_turn = ply_i
            prev_opp_rack_sz_opp = rack_sz[opp_seat]
            last_opp_score = sc

        if action == "place":
            r0, c0, d = parse_gcg_position(str(mv["pos"]))
            word = str(mv["word"])
            tlen = len(word)
            tiles_arr = np.zeros((15,), dtype=np.uint8)
            blanks_arr = np.zeros((15,), dtype=np.uint8)
            placed_counts = np.zeros((ALPHABET_SIZE,), dtype=np.uint8)
            t_played = 0
            for k, ch in enumerate(word):
                r = r0 + (k if d == 1 else 0)
                c = c0 + (k if d == 0 else 0)
                if ch == ".":
                    # Through-tile already on board; MAGPIE CSR encodes played-through squares as 0
                    # (`PLAYED_THROUGH_MARKER`), NOT the existing board letter, so leave tiles_arr[k]
                    # and blanks_arr[k] as 0 to match `extract_public_opp_move` & `_match_placement_in_csr`.
                    t_ex = int(bt[r, c])
                    if t_ex == 0:
                        raise ValueError(f"Through-tile '.' at empty square ({r},{c}) on ply {ply_i}")
                else:
                    is_bl = ch.islower()
                    tid = ord(ch.upper()) - ord("A") + 1
                    if int(bt[r, c]) == 0:
                        tiles_arr[k] = tid
                        blanks_arr[k] = 1 if is_bl else 0
                        bt[r, c] = tid
                        bb[r, c] = 1 if is_bl else 0
                        placed_counts[0 if is_bl else tid] += 1
                        t_played += 1
            drawn = min(bag, t_played)
            bag -= drawn
            rack_sz[seat] = rack_sz[seat] - t_played + drawn
            scores[seat] = int(mv["cum_score"])
            consec_scoreless = 0 if sc > 0 else (consec_scoreless + 1)
            pub_mv = PublicOppMove(
                move_type=0,
                tiles_played=t_played,
                bag_before=bag_before,
                row=r0,
                col=c0,
                direction=d,
                tiles_length=tlen,
                tiles=tiles_arr,
                tile_is_blank=blanks_arr,
                placed_counts=placed_counts,
            )
            kk_o = max(0, rack_sz[seat] - drawn)
        elif action == "exchange":
            ex_k = int(mv["exch_count"])
            scores[seat] = int(mv["cum_score"])
            consec_scoreless += 1
            pub_mv = PublicOppMove(move_type=1, tiles_played=ex_k, bag_before=bag_before)
            kk_o = max(0, 7 - ex_k)
        else:
            scores[seat] = int(mv["cum_score"])
            consec_scoreless += 1
            pub_mv = PublicOppMove(move_type=2, tiles_played=0, bag_before=bag_before)
            kk_o = rack_sz[seat]

        if seat == opp_seat:
            hist_tracker.push(pub_mv, sc, spread_before, kk_o)
            if is_last:
                last_pub_opp = pub_mv

    # Compute exact public unseen counts after all moves: standard dist - board tiles - my_rack
    board_used = np.zeros((ALPHABET_SIZE,), dtype=np.int32)
    for r in range(BOARD_DIM):
        for c in range(BOARD_DIM):
            t = int(bt[r, c])
            if t > 0:
                board_used[0 if int(bb[r, c]) != 0 else t] += 1
    unseen_now = DEFAULT_TILE_COUNTS.astype(np.int32) - board_used - my_rack_counts.astype(np.int32)
    if np.any(unseen_now < 0):
        raise ValueError(f"Negative unseen tile counts after replay: {unseen_now}")
    unseen_u8 = unseen_now.astype(np.uint8)
    expected_unseen = bag + rack_sz[opp_seat]
    if int(unseen_u8.sum()) != expected_unseen:
        raise ValueError(f"Unseen sum {int(unseen_u8.sum())} != bag({bag}) + opp_rack({rack_sz[opp_seat]})")

    # Build current CGP (player on turn = my_seat is ALWAYS written first for game_load_cgp!)
    opp_rack_cur = unseen_u8 if bag == 0 else _deterministic_dummy_rack(unseen_u8, rack_sz[opp_seat])
    cur_cgp = (
        f"{_board_to_cgp_rows(bt, bb)} "
        f"{counts_to_rack_str(my_rack_counts)}/{counts_to_rack_str(opp_rack_cur)} "
        f"{scores[my_seat]}/{scores[opp_seat]} {consec_scoreless}"
    )

    # Build strictly public pre-opponent-move CGP for Belief v2 counterfactual features
    # (opponent is player on turn = written first! `fork_set_mover_rack_csr` immediately
    # overwrites opponent's rack with placed_counts + candidate_leave, so dummy rack is ignored!)
    prev_opp_cgp: str | None = None
    if has_prev_opp and prev_opp_bt is not None and prev_opp_bb is not None:
        prev_board_used = np.zeros((ALPHABET_SIZE,), dtype=np.int32)
        for r in range(BOARD_DIM):
            for c in range(BOARD_DIM):
                t = int(prev_opp_bt[r, c])
                if t > 0:
                    prev_board_used[0 if int(prev_opp_bb[r, c]) != 0 else t] += 1
        prev_unseen = DEFAULT_TILE_COUNTS.astype(np.int32) - prev_board_used - my_rack_counts.astype(np.int32)
        if np.all(prev_unseen >= 0) and int(prev_unseen.sum()) >= prev_opp_rack_sz_opp:
            dummy_prev_opp = _deterministic_dummy_rack(prev_unseen.astype(np.uint8), prev_opp_rack_sz_opp)
            prev_opp_cgp = (
                f"{_board_to_cgp_rows(prev_opp_bt, prev_opp_bb)} "
                f"{counts_to_rack_str(dummy_prev_opp)}/{counts_to_rack_str(my_rack_counts)} "
                f"{prev_opp_scores[0]}/{prev_opp_scores[1]} {prev_opp_consec}"
            )
        else:
            has_prev_opp = False

    return ReconstructedPublicState(
        current_cgp=cur_cgp,
        turn_number=len(public_moves),
        bag_size=bag,
        my_rack_counts=my_rack_counts,
        board_tiles=bt.reshape(-1),
        board_is_blank=bb.reshape(-1),
        has_prev_opp=has_prev_opp,
        prev_opp_cgp=prev_opp_cgp,
        prev_opp_turn_number=prev_opp_turn,
        prev_opp_board_tiles=(prev_opp_bt.reshape(-1) if prev_opp_bt is not None else None),
        last_public_opp_move=last_pub_opp,
        last_opp_score=last_opp_score,
        opp_hist_array=hist_tracker.copy_array(),
    )


def csr_move_to_custom_bot_json(
    board_tiles_before: np.ndarray,
    csr: CSRMovesView,
    global_move_idx: int,
    my_rack_counts: np.ndarray,
) -> dict[str, Any]:
    """Convert a CSR move to Macondo `CUSTOM_BOT` JSON response format."""
    mtype = int(csr.move_type[global_move_idx])
    if mtype == 2:
        return {"action": "pass"}
    if mtype == 1:
        exch = my_rack_counts.astype(np.int16) - csr.leave_counts[global_move_idx].astype(np.int16)
        if np.any(exch < 0):
            raise ValueError(f"Invalid exchange counts: {exch}")
        return {"action": "exchange", "tiles": counts_to_rack_str(exch.astype(np.uint8))}
    # Placement
    r0 = int(csr.row[global_move_idx])
    c0 = int(csr.col[global_move_idx])
    d = int(csr.dir[global_move_idx])
    tlen = int(csr.tiles_length[global_move_idx])
    tiles = csr.tiles[global_move_idx]
    blanks = csr.tile_is_blank[global_move_idx]
    bt2d = board_tiles_before.reshape(BOARD_DIM, BOARD_DIM)
    chars: list[str] = []
    for k in range(tlen):
        r = r0 + (k if d == 1 else 0)
        c = c0 + (k if d == 0 else 0)
        if int(bt2d[r, c]) != 0:
            chars.append(".")
        else:
            ch = chr(ord("A") + int(tiles[k]) - 1)
            chars.append(ch.lower() if int(blanks[k]) != 0 else ch)
    return {
        "action": "place",
        "position": format_gcg_position(r0, c0, d),
        "tiles": "".join(chars),
    }
