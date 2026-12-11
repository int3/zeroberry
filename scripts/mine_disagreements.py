#!/usr/bin/env python3
"""Mine strong disagreements between a trained neural Q-model and HastyBot on VAL_SEED,
judge them with 4-ply MAGPIE Monte Carlo sims, and export board + spatial heatmaps for the UI."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from zeroberry._lib import BOARD_DIM, BOARD_SQUARES, MOVE_MAX_TILES, MoveType, Policy, repo_root
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.eval import VAL_SEED
from zeroberry.models.policy import NeuralQPolicy
from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet, encode_bonus_types


def _rack_to_str(rack_counts: np.ndarray) -> str:
    chars: list[str] = []
    # Blanks first ('?'), then A..Z
    chars.extend("?" * int(rack_counts[0]))
    for i in range(1, 27):
        c = int(rack_counts[i])
        if c > 0:
            chars.extend(chr(ord("A") + i - 1) * c)
    return "".join(chars)


def _board_to_cgp(board_tiles: np.ndarray, board_is_blank: np.ndarray) -> str:
    bt = board_tiles.reshape(BOARD_DIM, BOARD_DIM)
    bb = board_is_blank.reshape(BOARD_DIM, BOARD_DIM)
    rows: list[str] = []
    for r in range(BOARD_DIM):
        parts: list[str] = []
        empty_run = 0
        for c in range(BOARD_DIM):
            t = int(bt[r, c])
            if t == 0:
                empty_run += 1
            else:
                if empty_run > 0:
                    parts.append(str(empty_run))
                    empty_run = 0
                ch = chr(ord("a" if bb[r, c] else "A") + t - 1)
                parts.append(ch)
        if empty_run > 0:
            parts.append(str(empty_run))
        rows.append("".join(parts))
    return "/".join(rows)


def _move_to_magpie_cmd(
    move_type: int,
    row: int,
    col: int,
    dir_: int,
    tiles_length: int,
    tiles: np.ndarray,
    tile_is_blank: np.ndarray,
) -> str:
    """Format a move into MAGPIE CLI `addmoves` input syntax (dot for played-through, `ex` for exchange)."""
    if move_type == int(MoveType.PASS):
        return "pass"
    if move_type == int(MoveType.EXCHANGE):
        letters: list[str] = []
        for k in range(int(tiles_length)):
            t = int(tiles[k])
            letters.append("?" if t == 0 else chr(ord("A") + t - 1))
        return f"ex {''.join(letters)}"
    # Tile placement
    coord = f"{row + 1}{chr(ord('A') + col)}" if dir_ == 0 else f"{chr(ord('A') + col)}{row + 1}"
    word: list[str] = []
    for k in range(int(tiles_length)):
        t = int(tiles[k])
        if t == 0:
            word.append(".")
        else:
            ch = chr(ord("a" if tile_is_blank[k] else "A") + t - 1)
            word.append(ch)
    return f"{coord} {''.join(word)}"


def _move_to_display(
    move_type: int,
    row: int,
    col: int,
    dir_: int,
    tiles_length: int,
    tiles: np.ndarray,
    tile_is_blank: np.ndarray,
    board_tiles: np.ndarray,
    board_is_blank: np.ndarray,
) -> tuple[str, list[dict[str, Any]]]:
    """Return human-readable move string + list of newly placed tiles `{r, c, letter, is_blank}`."""
    if move_type == int(MoveType.PASS):
        return "pass", []
    if move_type == int(MoveType.EXCHANGE):
        letters = ["?" if int(tiles[k]) == 0 else chr(ord("A") + int(tiles[k]) - 1) for k in range(int(tiles_length))]
        return f"(exch {''.join(letters)})", []

    bt = board_tiles.reshape(BOARD_DIM, BOARD_DIM)
    bb = board_is_blank.reshape(BOARD_DIM, BOARD_DIM)
    coord = f"{row + 1}{chr(ord('A') + col)}" if dir_ == 0 else f"{chr(ord('A') + col)}{row + 1}"
    dr, dc = int(dir_), 1 - int(dir_)
    word_parts: list[str] = []
    placed: list[dict[str, Any]] = []
    in_paren = False
    for k in range(int(tiles_length)):
        rr = int(row) + k * dr
        cc = int(col) + k * dc
        t = int(tiles[k])
        if t == 0:
            bt_ch = chr(ord("a" if bb[rr, cc] else "A") + int(bt[rr, cc]) - 1)
            if not in_paren:
                word_parts.append("(")
                in_paren = True
            word_parts.append(bt_ch)
        else:
            if in_paren:
                word_parts.append(")")
                in_paren = False
            ch = chr(ord("a" if tile_is_blank[k] else "A") + t - 1)
            word_parts.append(ch)
            placed.append({"r": rr, "c": cc, "letter": ch.upper(), "is_blank": bool(tile_is_blank[k])})
    if in_paren:
        word_parts.append(")")
    return f"{coord} {''.join(word_parts)}", placed


def _run_magpie_batch_sims(
    positions: list[dict[str, Any]],
    plies: int = 4,
    iterations: int = 2400,
    min_play_iters: int = 800,
    threads: int = 20,
) -> list[dict[str, Any]]:
    """Run 4-ply MAGPIE Monte Carlo sims on all candidate disagreement pairs in one CLI call."""
    magpie_dir = repo_root() / "third_party" / "MAGPIE"
    magpie_bin = magpie_dir / "bin" / "magpie"
    if not magpie_bin.exists():
        raise FileNotFoundError(f"MAGPIE CLI not found at {magpie_bin}")

    lines = [
        f"set -lex NWL23 -pat none -pegadjust none -poolshift 0 "
        f"-plies {plies} -iterations {iterations} -minplayiterations {min_play_iters} "
        f"-threads {threads} -scondition 99.9 -seed 42"
    ]
    for i, pos in enumerate(positions):
        lines.append(f"cgp {pos['cgp']}")
        lines.append(f"a {pos['model_move_cmd']}, {pos['hasty_move_cmd']}")
        lines.append("sim -")
        # Use a harmless unknown marker? No, just parse each sim block in order via 'Iters:' boundary!

    script = "\n".join(lines) + "\n"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(magpie_bin)],
        input=script,
        text=True,
        capture_output=True,
        cwd=str(magpie_dir),
        check=True,
    )
    elapsed = time.perf_counter() - t0
    print(f"[disagree] Ran {len(positions)} 4-ply MAGPIE sims in {elapsed:.2f}s", flush=True)

    # Split output into per-sim blocks using the board header marker
    blocks = proc.stdout.split("ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯ")
    # blocks[0] is startup banner; blocks[1:] correspond 1-to-1 to each sim output!
    sim_blocks = blocks[1:]
    if len(sim_blocks) != len(positions):
        print(
            f"[warn] Expected {len(positions)} sim blocks, parsed {len(sim_blocks)} "
            f"(stderr={proc.stderr[:200]!r})",
            flush=True,
        )

    # Row regex inside MAGPIE sim output table:
    #   "1: N6 ZEE    67    39.26 59.81 59.67 506 ..."
    #   "2: (exch EI)    0     23.33 18.44 14.14 407 ..."
    #   "3: pass         0     18.47 4.40 -1000.00 407 ..."
    row_re = re.compile(
        r"\b([12]):\s+(\(exch\s+[A-Z?]+\)|pass|[0-9A-O]+\s+[A-Za-z()]+)\s+"
        r"(?:[A-Z?]*\s+)?"  # optional leave column if present
        r"(-?\d+)\s+"      # score
        r"([\d.]+)\s+"     # Wp%
        r"(-?[\d.]+)\s+"   # Sim Eq
        r"(-?[\d.]+)\s+"   # StEq
        r"(\d+)"           # Iters
    )

    def _norm_mv(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip())

    judged: list[dict[str, Any]] = []
    for pos, blk in zip(positions, sim_blocks):
        found: dict[str, dict[str, float]] = {}
        for m in row_re.finditer(blk):
            mv_str = _norm_mv(m.group(2))
            found[mv_str] = {
                "score": int(m.group(3)),
                "wp_pct": float(m.group(4)),
                "sim_eq": float(m.group(5)),
                "st_eq": float(m.group(6)),
                "iters": int(m.group(7)),
            }

        m_key = _norm_mv(pos["model_move"])
        h_key = _norm_mv(pos["hasty_move"])
        m_sim = found.get(m_key)
        h_sim = found.get(h_key)

        if m_sim is None or h_sim is None:
            # Fallback: match by score + move type prefix if parenthesis formatting differed slightly
            entries = list(found.items())
            if len(entries) == 2:
                # Match whichever has the closer score/prefix
                (k0, v0), (k1, v1) = entries
                if v0["score"] == pos["model_score"] and v1["score"] == pos["hasty_score"]:
                    m_sim, h_sim = v0, v1
                elif v1["score"] == pos["model_score"] and v0["score"] == pos["hasty_score"]:
                    m_sim, h_sim = v1, v0

        if m_sim is None or h_sim is None:
            continue

        sim_eq_delta = m_sim["sim_eq"] - h_sim["sim_eq"]
        sim_wp_delta = m_sim["wp_pct"] - h_sim["wp_pct"]
        # Require non-contradictory signals across sim equity and win probability
        if (sim_eq_delta >= 2.0 and sim_wp_delta >= -0.2) or (
            sim_wp_delta >= 0.5 and sim_eq_delta >= -0.5
        ):
            verdict = "smart_win"
        elif (sim_eq_delta <= -2.0 and sim_wp_delta <= 0.2) or (
            sim_wp_delta <= -0.5 and sim_eq_delta <= 0.5
        ):
            verdict = "blind_spot"
        else:
            verdict = "tossup"

        out = dict(pos)
        out["sim"] = {
            "plies": plies,
            "model_wp_pct": round(m_sim["wp_pct"], 2),
            "hasty_wp_pct": round(h_sim["wp_pct"], 2),
            "model_sim_eq": round(m_sim["sim_eq"], 2),
            "hasty_sim_eq": round(h_sim["sim_eq"], 2),
            "sim_eq_delta": round(sim_eq_delta, 2),
            "sim_wp_delta": round(sim_wp_delta, 2),
            "iters_model": m_sim["iters"],
            "iters_hasty": h_sim["iters"],
            "verdict": verdict,
        }
        judged.append(out)
    return judged


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mine & MAGPIE-sim neural vs HastyBot disagreements.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--rank-mode", choices=["wp", "spread", "hybrid"], default="hybrid")
    p.add_argument("--num-games", type=int, default=300)
    p.add_argument("--max-disagreements", type=int, default=160)
    p.add_argument("--seed-offset", type=int, default=30000)
    p.add_argument("--sim-plies", type=int, default=4)
    p.add_argument("--sim-iters", type=int, default=2400)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("runs/disagreements/top_disagreements.json"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    payload_ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(payload_ckpt["model_config"])
    run_id = payload_ckpt.get("run_id", args.checkpoint.parent.name)

    with GameContext(lexicon="NWL23", use_wmp=True, use_rit=False) as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
        model = ZeroBerryQNet(
            config=mcfg,
            bonus_types=bonus_types,
            tile_counts=ctx.tile_counts,
            tile_scores=ctx.tile_scores,
        )
        model.load_state_dict(payload_ckpt["model_state_dict"])
        model = model.to(device).eval()

        pol = NeuralQPolicy(
            model=model,
            device=device,
            use_bf16=(device.type == "cuda"),
            rank_mode=args.rank_mode,
            seed=42,
        )

        # Generate VAL_SEED games (offset past confirm & probe seeds)
        all_seeds = ctx.xoshiro_seeds(VAL_SEED, args.seed_offset + args.num_games)
        seeds = all_seeds[args.seed_offset : args.seed_offset + args.num_games]

        candidates: list[dict[str, Any]] = []
        batch_size = 64

        with VecGameEnv(ctx, batch_size=batch_size, num_threads=20, include_diagnostics=True) as vec:
            for offset in range(0, args.num_games, batch_size):
                chunk = min(batch_size, args.num_games - offset)
                active = np.zeros((batch_size,), dtype=np.uint8)
                active[:chunk] = 1
                b_seeds = np.zeros((batch_size,), dtype=np.uint64)
                b_starts = np.zeros((batch_size,), dtype=np.int32)
                b_seeds[:chunk] = seeds[offset : offset + chunk]
                b_starts[:chunk] = (np.arange(offset, offset + chunk) & 1).astype(np.int32)

                vec.reset_paired(b_seeds, b_starts, env_mask=active)
                opp_first = (b_starts == 1).astype(np.uint8) & active
                if np.any(opp_first):
                    vec.play_policy(Policy.HASTY, env_mask=opp_first)

                # Generate moves unsorted? No: sort_by_equity=True, sort_moves=True ONLY so index 0
                # is HastyBot's exact move; model ignores move order & diagnostics (verified by unit test!).
                obs, csr = vec.observe_and_gen_csr(
                    env_mask=active, sort_by_equity=True, sort_moves=True
                )
                per_game_kept = np.zeros((chunk,), dtype=np.int32)

                while True:
                    live = (active == 1) & (obs.game_over == 0)
                    if not np.any(live):
                        break
                    rank_all, wp_all, sp_all = pol.score_all_moves(obs, csr, live)
                    actions = pol(obs, csr, live)
                    offsets = csr.move_offsets

                    for env_i in np.flatnonzero(live):
                        lo = int(offsets[env_i])
                        hi = int(offsets[env_i + 1])
                        n_m = hi - lo
                        if n_m < 2 or int(obs.bag_size[env_i]) < 1 or per_game_kept[env_i] >= 2:
                            continue
                        a_model_local = int(actions[env_i])
                        a_hasty_local = 0  # index 0 is HastyBot's top static-equity play
                        if a_model_local == a_hasty_local:
                            continue

                        fm = lo + a_model_local
                        fh = lo + a_hasty_local
                        m_wp = float(wp_all[fm])
                        h_wp = float(wp_all[fh])
                        m_sp = float(sp_all[fm])
                        h_sp = float(sp_all[fh])
                        st_h = float(csr.static_equity[fh]) if csr.static_equity is not None else 0.0
                        st_m = float(csr.static_equity[fm]) if csr.static_equity is not None else 0.0
                        hasty_gap = st_h - st_m if np.isfinite(st_m) else 25.0
                        model_gap = m_sp - h_sp
                        strength = max(abs(model_gap), abs(hasty_gap))
                        if strength < 6.0 and int(csr.move_type[fm]) == int(csr.move_type[fh]):
                            continue

                        bt = obs.board_tiles[env_i].reshape(BOARD_DIM, BOARD_DIM).copy()
                        bb = obs.board_is_blank[env_i].reshape(BOARD_DIM, BOARD_DIM).copy()
                        rack_str = _rack_to_str(obs.my_rack[env_i])
                        cgp = (
                            f"{_board_to_cgp(bt, bb)} {rack_str}/ "
                            f"{int(obs.my_score[env_i])}/{int(obs.opp_score[env_i])} "
                            f"{int(obs.consecutive_scoreless[env_i])}"
                        )
                        m_cmd = _move_to_magpie_cmd(
                            int(csr.move_type[fm]), int(csr.row[fm]), int(csr.col[fm]),
                            int(csr.dir[fm]), int(csr.tiles_length[fm]),
                            csr.tiles[fm], csr.tile_is_blank[fm],
                        )
                        h_cmd = _move_to_magpie_cmd(
                            int(csr.move_type[fh]), int(csr.row[fh]), int(csr.col[fh]),
                            int(csr.dir[fh]), int(csr.tiles_length[fh]),
                            csr.tiles[fh], csr.tile_is_blank[fh],
                        )
                        m_disp, m_placed = _move_to_display(
                            int(csr.move_type[fm]), int(csr.row[fm]), int(csr.col[fm]),
                            int(csr.dir[fm]), int(csr.tiles_length[fm]),
                            csr.tiles[fm], csr.tile_is_blank[fm], bt, bb,
                        )
                        h_disp, h_placed = _move_to_display(
                            int(csr.move_type[fh]), int(csr.row[fh]), int(csr.col[fh]),
                            int(csr.dir[fh]), int(csr.tiles_length[fh]),
                            csr.tiles[fh], csr.tile_is_blank[fh], bt, bb,
                        )

                        # Compute spatial heatmaps if model has Rung 2 spatial aux heads
                        heatmaps = None
                        if model.spatial_aux_head is not None:
                            with torch.inference_mode():
                                x_tok = model.encode_trunk(
                                    board_tiles=torch.from_numpy(obs.board_tiles[env_i : env_i + 1]).to(device),
                                    board_is_blank=torch.from_numpy(obs.board_is_blank[env_i : env_i + 1]).to(device),
                                    cross_sets=torch.from_numpy(obs.cross_sets[env_i : env_i + 1].astype(np.int32)).to(device),
                                    cross_scores=torch.from_numpy(obs.cross_scores[env_i : env_i + 1]).to(device),
                                    anchors=torch.from_numpy(obs.anchors[env_i : env_i + 1]).to(device),
                                    my_rack=torch.from_numpy(obs.my_rack[env_i : env_i + 1]).to(device),
                                    unseen_counts=torch.from_numpy(obs.unseen_counts[env_i : env_i + 1]).to(device),
                                    scalars=torch.from_numpy(obs.scalars[env_i : env_i + 1, :6]).to(device),
                                )
                                sp_probs = torch.sigmoid(model.spatial_aux_logits(x_tok)[0]).cpu().numpy()  # [225, 4]
                                empty_flat = (bt.reshape(BOARD_SQUARES) == 0).astype(np.float32)[:, None]
                                sp_probs = sp_probs * empty_flat
                                heatmaps = {
                                    "my_placed": np.round(sp_probs[:, 0].reshape(15, 15), 4).tolist(),
                                    "opp_reply": np.round(sp_probs[:, 1].reshape(15, 15), 4).tolist(),
                                    "my_placed_win": np.round(sp_probs[:, 2].reshape(15, 15), 4).tolist(),
                                    "opp_reply_opp_win": np.round(sp_probs[:, 3].reshape(15, 15), 4).tolist(),
                                }

                        candidates.append(
                            {
                                "id": f"g{offset + int(env_i)}_t{int(obs.turn_number[env_i])}",
                                "game_seed": int(b_seeds[env_i]),
                                "turn": int(obs.turn_number[env_i]),
                                "bag_size": int(obs.bag_size[env_i]),
                                "my_score": int(obs.my_score[env_i]),
                                "opp_score": int(obs.opp_score[env_i]),
                                "rack": rack_str,
                                "cgp": cgp,
                                "board_tiles": bt.tolist(),
                                "board_is_blank": bb.tolist(),
                                "model_move": m_disp,
                                "model_move_cmd": m_cmd,
                                "model_move_type": int(csr.move_type[fm]),
                                "model_placed": m_placed,
                                "model_score": int(csr.score[fm]),
                                "model_leave": _rack_to_str(csr.leave_counts[fm]),
                                "model_wp": round(m_wp * 100.0, 2),
                                "model_spread": round(m_sp, 2),
                                "model_klv": round(float(csr.klv_leave_value[fm]), 2) if csr.klv_leave_value is not None else None,
                                "hasty_move": h_disp,
                                "hasty_move_cmd": h_cmd,
                                "hasty_move_type": int(csr.move_type[fh]),
                                "hasty_placed": h_placed,
                                "hasty_score": int(csr.score[fh]),
                                "hasty_leave": _rack_to_str(csr.leave_counts[fh]),
                                "hasty_wp": round(h_wp * 100.0, 2),
                                "hasty_spread": round(h_sp, 2),
                                "hasty_klv": round(float(csr.klv_leave_value[fh]), 2) if csr.klv_leave_value is not None else None,
                                "hasty_static_eq_gap": round(hasty_gap, 2),
                                "model_spread_gap": round(model_gap, 2),
                                "disagreement_strength": round(strength, 2),
                                "heatmaps": heatmaps,
                            }
                        )
                        per_game_kept[env_i] += 1

                    obs, csr = vec.step_obs_gen_csr(
                        move_indices=actions,
                        auto_reply_policy=Policy.HASTY,
                        env_mask=live.astype(np.uint8),
                        sort_by_equity=True,
                        sort_moves=True,
                    )

        print(f"[disagree] Found {len(candidates)} candidate disagreements from {args.num_games} games", flush=True)
        # Sort by disagreement strength & take top max_disagreements for MAGPIE 4-ply sims
        candidates.sort(key=lambda x: x["disagreement_strength"], reverse=True)
        selected = candidates[: args.max_disagreements]
        judged = _run_magpie_batch_sims(
            selected,
            plies=args.sim_plies,
            iterations=args.sim_iters,
            min_play_iters=max(args.sim_iters // 3, 400),
            threads=20,
        )

    smart_wins = [x for x in judged if x["sim"]["verdict"] == "smart_win"]
    blind_spots = [x for x in judged if x["sim"]["verdict"] == "blind_spot"]
    tossups = [x for x in judged if x["sim"]["verdict"] == "tossup"]
    smart_wins.sort(key=lambda x: x["sim"]["sim_eq_delta"], reverse=True)
    blind_spots.sort(key=lambda x: x["sim"]["sim_eq_delta"])

    summary = {
        "run_id": run_id,
        "checkpoint": str(args.checkpoint),
        "rank_mode": args.rank_mode,
        "val_seed": VAL_SEED,
        "seed_offset": args.seed_offset,
        "num_games_scanned": args.num_games,
        "sim_plies": args.sim_plies,
        "sim_iters": args.sim_iters,
        "total_judged": len(judged),
        "smart_wins_count": len(smart_wins),
        "blind_spots_count": len(blind_spots),
        "tossups_count": len(tossups),
        "mean_sim_eq_delta": round(float(np.mean([x["sim"]["sim_eq_delta"] for x in judged])), 3) if judged else 0.0,
        "mean_sim_wp_delta": round(float(np.mean([x["sim"]["sim_wp_delta"] for x in judged])), 3) if judged else 0.0,
        "smart_win_rate": round(len(smart_wins) / max(len(smart_wins) + len(blind_spots), 1), 4),
    }
    print(
        f"[disagree] Judged {len(judged)}: smart_wins={len(smart_wins)}, "
        f"blind_spots={len(blind_spots)}, tossups={len(tossups)}, "
        f"mean_eq_delta={summary['mean_sim_eq_delta']:+.2f}, "
        f"mean_wp_delta={summary['mean_sim_wp_delta']:+.2f}%",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "summary": summary,
                "disagreements": smart_wins + blind_spots + tossups,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[disagree] Wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
