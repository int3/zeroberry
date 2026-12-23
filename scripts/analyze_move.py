#!/usr/bin/env python3
"""Analyze a single move from a .gcg game and print a clean, paste-ready plain-text table
(formatted with 2-space indent so Hacker News renders it as a monospace code block).

Examples:
    .venv/bin/python scripts/analyze_move.py johnson --ply 22 --copy
    .venv/bin/python scripts/analyze_move.py trigo --move TRIGO --copy
    .venv/bin/python scripts/analyze_move.py path/to/game.gcg --ply 15 --tier full
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

GAMES_DIR = ROOT_DIR / "web" / "app" / "src" / "data" / "games"

CURATED_PUBLIC_IDS = {
    "00_schoenbrun_richards_2013_trigo.gcg": "schoenbrun-richards-2013-trigo",
    "01_richards_peltier_56313.gcg": "richards-peltier-56313",
    "02_johnson_richards_55430.gcg": "johnson-richards-55430",
    "03_meller_krafchick_62035.gcg": "meller-krafchick-62035",
    "04_anderson_krafchick_55268.gcg": "anderson-krafchick-55268",
    "05_sokol_meller_48356.gcg": "sokol-meller-48356",
    "06_sokol_smylie_49174.gcg": "sokol-smylie-49174",
    "08_bassett_bouchard_weinstein_19440.gcg": "bassett-bouchard-weinstein-19440",
    "09_smylie_sherman_44068.gcg": "smylie-sherman-44068",
    "10_walton_sokol_48349.gcg": "walton-sokol-48349",
}


def resolve_gcg(spec: str) -> tuple[Path, str | None]:
    p = Path(spec)
    if p.is_file():
        return p, CURATED_PUBLIC_IDS.get(p.name)
    needle = spec.lower()
    matches = sorted(f for f in GAMES_DIR.glob("*.gcg") if needle in f.name.lower())
    if len(matches) == 1:
        return matches[0], CURATED_PUBLIC_IDS.get(matches[0].name)
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise SystemExit(f"Ambiguous game match for {spec!r}: {names}")
    raise SystemExit(f"Could not find .gcg file matching {spec!r}")


def format_mode_label(ev: dict) -> str:
    ss = ev.get("searchSummary")
    if not ss:
        return "Instant (1-Pass)"
    tier = "Full Search" if ss.get("tier") == "full" else "Quick Search"
    mode_map = {
        "exact_bag0": "Exact Bag=0",
        "depth_bag0": "Endgame Search",
        "exact_bag1": "Exact Bag=1",
        "exact_bag2": "Exact Bag=2",
        "late_peg": "Late PEG",
        "midgame_crn": "CRN Search",
        "early_exit": "Early Exit",
    }
    parts = [mode_map.get(ss.get("mode", ""), str(ss.get("mode", "")))]
    worlds = int(ss.get("worldsEvaluated") or 0)
    if worlds > 0:
        parts.append(f"{worlds:,} worlds")
    if ss.get("usedBelief"):
        parts.append("Belief v2")
    return f"{tier} ({', '.join(parts)})"


def format_text(
    *,
    version: str,
    game_title: str,
    turn: dict,
    ev: dict,
    top_k: int,
    share_url: str | None,
) -> str:
    obs = turn["obsBefore"]
    lines = [
        f"Zeroberry {version} — {format_mode_label(ev)}",
        f"{game_title} · Ply {turn['ply']} ({turn['playerName']})",
    ]
    diff = int(obs["myScore"]) - int(obs["oppScore"])
    diff_str = f"+{diff}" if diff >= 0 else str(diff)
    lines.append(
        f"Rack: {turn['rack']} · Bag: {obs['bagSize']} · "
        f"Score: {obs['myScore']}-{obs['oppScore']} ({diff_str}) · "
        f"Played: {turn['playedMoveStr']} (+{turn['playedScore']})"
    )

    rows = list(ev["candidates"][:top_k])
    played_mv = ev.get("playedMove")
    played_idx = played_mv["moveIdx"] if played_mv is not None else None
    if played_mv is not None and not any(c["moveIdx"] == played_idx for c in rows):
        rows.append(played_mv)

    if rows:
        lines.append("")
        move_w = max(14, *(len(c["moveStr"]) for c in rows))
        leave_w = max(5, *(len(c.get("leaveStr") or "-") for c in rows))
        show_worlds = any((c.get("searchWorlds") or 0) > 0 for c in rows)
        worlds_hdr = f"  {'Worlds':>6}" if show_worlds else ""
        lines.append(
            f"  {'#':>2}  {'Move':<{move_w}}  {'Pts':>4}  {'Win%':>6}  {'Spread':>7}  {'Leave':<{leave_w}}{worlds_hdr}  Note"
        )
        for idx, c in enumerate(rows):
            rk = c.get("searchRank") or c.get("asRank") or (idx + 1)
            wp_s = f"{c['wp'] * 100.0:.1f}%"
            sp_s = f"{c['spread']:+.1f}"
            pts_s = f"+{c['score']}"
            lv_s = c.get("leaveStr") or "-"
            w_val = c.get("searchWorlds") or 0
            worlds_col = f"  {(str(w_val) if w_val > 0 else '-'):>6}" if show_worlds else ""
            tags = []
            if idx == 0:
                tags.append("Exact" if c.get("isExactSolve") else "Best")
            if played_idx is not None and c["moveIdx"] == played_idx:
                tags.append("Played")
            row_s = f"  {rk:>2}  {c['moveStr']:<{move_w}}  {pts_s:>4}  {wp_s:>6}  {sp_s:>7}  {lv_s:<{leave_w}}{worlds_col}  {', '.join(tags)}"
            lines.append(row_s.rstrip())

    if share_url:
        lines.append("")
        lines.append(share_url)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze a single move from a .gcg file and print paste-ready text.")
    p.add_argument("gcg", help="Path to a .gcg file or curated game substring (e.g. 'johnson', 'trigo').")
    p.add_argument("--ply", type=int, default=None, help="1-indexed ply number to analyze.")
    p.add_argument("--move", default=None, help="Case-insensitive substring matching playedMoveStr (e.g. 'EELLT', 'TRIGO').")
    p.add_argument("--tier", choices=("instant", "fast", "full"), default="full", help="Evaluation tier (default: full).")
    p.add_argument("--top", type=int, default=8, help="Max candidate moves to print (default: 8).")
    p.add_argument("--weights-dir", default=str(ROOT_DIR / "artifacts" / "weights" / "v1.2" / "nwl23"))
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--copy", action="store_true", help="Copy output to clipboard (pbcopy on macOS).")
    args = p.parse_args(argv)

    if args.ply is None and not args.move:
        p.error("Provide either --ply N or --move SUBSTR.")

    gcg_path, public_id = resolve_gcg(args.gcg)
    gcg_text = gcg_path.read_text(encoding="utf-8")

    from zeroberry.web_server import LocalZeroberryEngine, SessionState

    engine = LocalZeroberryEngine(
        weights_dir=args.weights_dir,
        device=args.device,
        num_threads=args.threads,
    )
    try:
        session = SessionState()
        rep = engine.dispatch(session, "analyzeGcg", {"gcgText": gcg_text}, lambda _: None)
        turns = rep["turns"]
        target = None
        if args.ply is not None:
            target = next((t for t in turns if t["ply"] == args.ply), None)
        elif args.move:
            needle = args.move.lower()
            target = next((t for t in turns if needle in t["playedMoveStr"].lower()), None)
        if target is None:
            raise SystemExit(f"No matching turn found in {gcg_path.name} ({len(turns)} plies).")

        if args.tier == "instant":
            ev = target["evalBefore"]
        else:
            played_mv = target["evalBefore"].get("playedMove")
            res = engine.dispatch(
                session,
                "searchPosition",
                {
                    "tier": args.tier,
                    "eventIndex": target["eventIndex"],
                    "forceIncludeMoveIdx": played_mv["moveIdx"] if played_mv is not None else None,
                    "skipEarlyGapExit": True,
                },
                lambda _: None,
            )
            ev = res["eval"]

        game_title = f"{rep['meta']['player0Name']} vs. {rep['meta']['player1Name']}"
        share_url = f"https://zeroberry.jezng.com/#game={public_id}&ply={target['ply']}" if public_id else None
        out = format_text(
            version=engine.version,
            game_title=game_title,
            turn=target,
            ev=ev,
            top_k=args.top,
            share_url=share_url,
        )
        print(out)
        if args.copy:
            subprocess.run(["pbcopy"], input=out, text=True, check=True)
            print("\n(Copied to clipboard.)", file=sys.stderr)
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
