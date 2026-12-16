#!/usr/bin/env python3
"""Thin strictly zero-leak HTTP client for Macondo native `autoplay` (`CUSTOM_BOT`).

Invoked by Macondo once per turn:
    zeroberry_custom_bot_client.py --url=http://127.0.0.1:8765 --gcg=<file> --lexicon=NWL23 --rack=<tiles>

Reads `--gcg=<file>`, strips 100% of historical racks and private exchange letters
via `redact_gcg_to_public_payload`, POSTs ONLY the strictly public JSON payload to
the local ZeroBerry HTTP server, and prints the returned move JSON to stdout.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import urllib.request

_POS_H_RE = re.compile(r"^(\d+)([A-Oa-o])$")
_POS_V_RE = re.compile(r"^([A-Oa-o])(\d+)$")


def _redact_gcg_stdlib(gcg_text: str, my_rack: str) -> dict:
    """Pure-stdlib mirror of zeroberry.gcg_redactor.redact_gcg_to_public_payload (15ms startup)."""
    p1_nick = None
    p2_nick = None
    public_moves = []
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
        tok1 = rest[1]
        if tok1 == "-":
            public_moves.append({"seat": seat, "action": "pass", "score": int(rest[2]), "cum_score": int(rest[3])})
        elif tok1.startswith("-") and tok1 != "--":
            public_moves.append({"seat": seat, "action": "exchange", "exch_count": len(tok1) - 1, "score": int(rest[2]), "cum_score": int(rest[3])})
        elif len(rest) >= 5 and (_POS_H_RE.match(tok1) or _POS_V_RE.match(tok1)):
            public_moves.append({"seat": seat, "action": "place", "pos": tok1, "word": rest[2], "score": int(rest[3]), "cum_score": int(rest[4])})
    my_seat = 0 if not public_moves else (1 - int(public_moves[-1]["seat"]))
    return {"my_rack": my_rack.strip(), "my_seat": int(my_seat), "public_moves": public_moves}


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    url = "http://127.0.0.1:8765/choose_move"
    gcg_path = ""
    rack = ""
    lexicon = "NWL23"
    for a in args_list:
        if a.startswith("--url="):
            url = a.split("=", 1)[1]
        elif a.startswith("--gcg="):
            gcg_path = a.split("=", 1)[1]
        elif a.startswith("--rack="):
            rack = a.split("=", 1)[1]
        elif a.startswith("--lexicon="):
            lexicon = a.split("=", 1)[1]

    if not gcg_path or not rack:
        raise SystemExit(f"Missing --gcg or --rack in args: {args_list}")
    if lexicon.upper() != "NWL23":
        raise SystemExit(f"Unsupported lexicon {lexicon!r}; ZeroBerry is trained on NWL23")

    gcg_text = Path(gcg_path).read_text(encoding="utf-8")
    payload = _redact_gcg_stdlib(gcg_text, rack)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=600.0) as resp:
        resp_body = resp.read().decode("utf-8").strip()
    print(resp_body, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
