"""Unit tests for strictly zero-leak GCG redaction & Macondo CUSTOM_BOT reconstruction."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import (
    csr_move_to_custom_bot_json,
    reconstruct_public_state,
    redact_gcg_to_public_payload,
)

SAMPLE_GCG_A = """#character-encoding UTF-8
#player1 p1 BestBot
#player2 p2 ZeroBerry
>p1: BEIRRSY 8G BRIERY +30 30
>p2: ABEEGIL -AB +0 0
>p1: ADKNSTT J6 KN.AD +24 54
>p2: ?EEGILQ 10J .I +22 22
>p1: ?AILOST -?LO +0 54
"""

SAMPLE_GCG_B = """#character-encoding UTF-8
#player1 p1 BestBot
#player2 p2 ZeroBerry
>p1: ZZZZZZZ 8G BRIERY +30 30
>p2: QQQQQQQ -XY +0 0
>p1: XXXXXXX J6 KN.AD +24 54
>p2: JJJJJJJ 10J .I +22 22
>p1: VVVVVVV -ZQX +0 54
"""


def test_gcg_redactor_strips_all_racks_and_exchange_letters():
    """Mutating every historical rack and exchanged letter string must yield bit-identical redacted payloads."""
    p_a = redact_gcg_to_public_payload(SAMPLE_GCG_A, my_rack="AEINRST")
    p_b = redact_gcg_to_public_payload(SAMPLE_GCG_B, my_rack="AEINRST")
    assert p_a == p_b
    assert p_a["my_seat"] == 1
    assert p_a["public_moves"][1] == {"seat": 1, "action": "exchange", "exch_count": 2, "score": 0, "cum_score": 0}
    assert p_a["public_moves"][4] == {"seat": 0, "action": "exchange", "exch_count": 3, "score": 0, "cum_score": 54}
    # Ensure zero leaked historical rack strings in serialized JSON
    raw = json.dumps(p_a)
    for secret in ("BEIRRSY", "ADKNSTT", "?AILOST", "?LO", "ABEEGIL"):
        assert secret not in raw

    st_a = reconstruct_public_state(p_a)
    st_b = reconstruct_public_state(p_b)
    assert st_a.current_cgp == st_b.current_cgp
    assert st_a.prev_opp_cgp == st_b.prev_opp_cgp
    assert np.array_equal(st_a.opp_hist_array, st_b.opp_hist_array)
    assert st_a.last_public_opp_move is not None
    assert st_a.last_public_opp_move.move_type == 1
    assert st_a.last_public_opp_move.tiles_played == 3


def test_custom_bot_end_to_end_full_game_in_macondo_autoplay():
    """Play a complete full game inside Macondo native autoplay with a zero-leak redacting CUSTOM_BOT."""
    macondo_bin = Path("artifacts/external/macondo/macondo")
    if not macondo_bin.exists():
        return

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bot = td_p / "greedy_custom_bot.py"
        bot.write_text(
            f"""#!/usr/bin/env python3
import sys, json
import numpy as np
from pathlib import Path
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import redact_gcg_to_public_payload, reconstruct_public_state, csr_move_to_custom_bot_json

gcg_p = [a.split("=",1)[1] for a in sys.argv[1:] if a.startswith("--gcg=")][0]
rack = [a.split("=",1)[1] for a in sys.argv[1:] if a.startswith("--rack=")][0]
payload = redact_gcg_to_public_payload(Path(gcg_p).read_text(), rack)
st = reconstruct_public_state(payload)
with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
    with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as vec:
        vec.load_cgp(st.current_cgp, slot=0, turn_number=st.turn_number)
        obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
        lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
        best_loc = int(np.argmax(csr.score[lo:hi]))
        mv = csr_move_to_custom_bot_json(st.board_tiles, csr, lo + best_loc, st.my_rack_counts)
print(json.dumps(mv), flush=True)
"""
        )
        os.chmod(bot, 0o755)
        cfg = {
            "numGames": 1,
            "gamePairs": True,
            "threads": 1,
            "block": True,
            "seed": 777,
            "outputDir": td,
            "experimentId": "zb_custom_smoke",
            "player1": {"botCode": "HASTY_BOT"},
            "player2": {
                "botCode": "CUSTOM_BOT",
                "externalEngineBinary": os.path.abspath(".venv/bin/python"),
                "externalEngineArgs": [str(bot)],
            },
        }
        p = subprocess.run(
            [str(macondo_bin)],
            input=f"autoplay '{json.dumps(cfg)}'\nexit\n",
            text=True,
            capture_output=True,
            timeout=120,
        )
        assert p.returncode == 0, f"Macondo failed: {p.stderr}"
        games_txt = (td_p / "games-zb_custom_smoke.txt").read_text().strip().splitlines()
        assert len(games_txt) == 3, f"Expected header + 2 paired games, got: {games_txt}\nSTDOUT:\n{p.stdout[-1500:]}\nSTDERR:\n{p.stderr[-1500:]}"


def test_gcg_redactor_playthrough_matches_magpie_csr():
    """Regression test: played-through squares ('.') must be encoded as 0 (PLAYED_THROUGH_MARKER)
    in `PublicOppMove.tiles` & `tile_is_blank` so `_match_placement_in_csr` matches MAGPIE CSR."""
    from zeroberry.models.belief import _match_placement_in_csr

    gcg_pt = """#character-encoding UTF-8
#player1 p1 BestBot
#player2 p2 ZeroBerry
>p1: BEIRRSY 8G BRIERY +30 30
>p2: ABEEGIL -AB +0 0
>p1: ADKNSTT J6 KN.AD +24 54
"""
    payload = redact_gcg_to_public_payload(gcg_pt, my_rack="EEGILOT")
    st = reconstruct_public_state(payload)
    assert st.last_public_opp_move is not None
    pm = st.last_public_opp_move
    assert pm.move_type == 0
    assert pm.tiles_played == 4
    # Index 2 is '.' (played through 'R' on 8J), so tiles[2] MUST be 0!
    assert int(pm.tiles[2]) == 0
    assert int(pm.tile_is_blank[2]) == 0

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as prev_vec, \
             VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as fork_vec:
            prev_vec.load_cgp(st.prev_opp_cgp, slot=0, turn_number=st.prev_opp_turn_number)
            # Fork with a rack guaranteed to contain the placed tiles (A, D, K, N) + 3 dummy unseen tiles
            rack = pm.placed_counts.copy()
            obs_p, _ = prev_vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            rem_u = (obs_p.unseen_counts[0].astype(np.int32) + obs_p.my_rack[0].astype(np.int32) - rack.astype(np.int32))
            need = 7 - int(rack.sum())
            for tid in range(27):
                take = min(need, int(rem_u[tid]))
                rack[tid] += take
                need -= take
                if need == 0:
                    break
            _, csr_f = fork_vec.fork_set_mover_rack_csr(
                prev_vec, np.array([0], dtype=np.int32), rack[None, :], sort_by_equity=False, sort_moves=False
            )
            lo, hi = int(csr_f.move_offsets[0]), int(csr_f.move_offsets[1])
            matched = _match_placement_in_csr(csr_f, lo, hi, pm)
            assert matched >= 0, "Play-through PublicOppMove failed to match MAGPIE CSR!"
