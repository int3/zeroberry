"""Independent multi-ply / full-game CRN rollout verifier for Step 3 & Step 4.

Reconstructs exact public board positions into `VecGameEnv` via CGP, forks `R` shared
Common-Random-Numbers worlds (`preserve_opp_leave=False`) for two competing moves `(a, b)`,
and plays every world out to game end with pure-C `Policy.HASTY` (zero neural nets!)
— and optionally with `ZeroBerry-Q` — to verify whether ZeroBerry / our extracted rule is
genuinely right rather than exploiting a neural quirk.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM, Policy
from zeroberry.env import GameContext, VecGameEnv
from zeroberry.gcg_redactor import _board_to_cgp_rows, _deterministic_dummy_rack, counts_to_rack_str

Z_95 = 1.959963984540054


def build_cgp_from_state(
    board_tiles: np.ndarray,
    board_is_blank: np.ndarray,
    my_rack: np.ndarray,
    unseen_counts: np.ndarray,
    my_score: int,
    opp_score: int,
    opp_rack_size: int,
    consec_scoreless: int = 0,
) -> str:
    """Construct a valid MAGPIE CGP string from public state arrays (mover is player 0)."""
    bt = np.asarray(board_tiles, dtype=np.uint8).reshape(BOARD_DIM, BOARD_DIM)
    bb = np.asarray(board_is_blank, dtype=np.uint8).reshape(BOARD_DIM, BOARD_DIM)
    rk = np.asarray(my_rack, dtype=np.uint8).reshape(ALPHABET_SIZE)
    un = np.asarray(unseen_counts, dtype=np.uint8).reshape(ALPHABET_SIZE)
    opp_dummy = _deterministic_dummy_rack(un, int(opp_rack_size))
    return (
        f"{_board_to_cgp_rows(bt, bb)} "
        f"{counts_to_rack_str(rk)}/{counts_to_rack_str(opp_dummy)} "
        f"{int(my_score)}/{int(opp_score)} {int(consec_scoreless)}"
    )


def find_matching_move_idx(
    csr,
    env_i: int,
    move_type: int,
    row: int,
    col: int,
    direction: int,
    tiles_length: int,
    tiles: np.ndarray,
    tile_is_blank: np.ndarray,
) -> int:
    """Locate the local move index inside `csr` for env `env_i` matching exact move fields."""
    lo = int(csr.move_offsets[env_i])
    hi = int(csr.move_offsets[env_i + 1])
    mt = csr.move_type[lo:hi]
    cand = np.flatnonzero(mt == int(move_type))
    if int(move_type) == 2:
        return int(cand[0]) if cand.size > 0 else -1
    if int(move_type) == 1:
        tlen = csr.tiles_length[lo:hi]
        ti = csr.tiles[lo:hi]
        for idx in cand:
            if int(tlen[idx]) == int(tiles_length) and np.array_equal(ti[idx, :tiles_length], tiles[:tiles_length]):
                return int(idx)
        return -1
    # Tile placement
    rw = csr.row[lo:hi]
    cl = csr.col[lo:hi]
    dr = csr.dir[lo:hi]
    tlen = csr.tiles_length[lo:hi]
    ti = csr.tiles[lo:hi]
    tb = csr.tile_is_blank[lo:hi]
    for idx in cand:
        if (
            int(rw[idx]) == int(row)
            and int(cl[idx]) == int(col)
            and int(dr[idx]) == int(direction)
            and int(tlen[idx]) == int(tiles_length)
            and np.array_equal(ti[idx, :tiles_length], tiles[:tiles_length])
            and np.array_equal(tb[idx, :tiles_length], tile_is_blank[:tiles_length])
        ):
            return int(idx)
    return -1


@dataclass(frozen=True)
class CRNCompareResult:
    worlds: int
    wp_a: float
    wp_b: float
    delta_wp: float
    delta_wp_se: float
    delta_wp_z: float
    spread_a: float
    spread_b: float
    delta_spread: float
    delta_spread_se: float
    delta_spread_z: float


def compare_two_moves_crn_hasty(
    ctx: GameContext,
    cgp: str,
    move_a_idx: int,
    move_b_idx: int,
    *,
    turn_number: int = 10,
    num_worlds: int = 256,
    seed: int = 777_001,
    num_threads: int = 20,
    src_vec: VecGameEnv | None = None,
    sim_vec: VecGameEnv | None = None,
) -> CRNCompareResult:
    """Run `num_worlds` paired Common-Random-Numbers full-game playouts with pure-C `Policy.HASTY`
    (zero neural nets!) comparing `move_a_idx` vs `move_b_idx` from `cgp`."""
    own_src = src_vec is None
    own_sim = sim_vec is None
    R = int(num_worlds)
    batch = 2 * R

    if own_src:
        src_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    if own_sim:
        sim_vec = VecGameEnv(ctx, batch_size=batch, num_threads=num_threads, include_diagnostics=False)

    try:
        src_vec.load_cgp(cgp, slot=0, turn_number=int(turn_number))
        src_vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)

        w_seeds = ctx.xoshiro_seeds(seed, R)
        src_ids = np.zeros((batch,), dtype=np.int32)
        cand_ids = np.empty((batch,), dtype=np.int32)
        cand_ids[:R] = int(move_a_idx)
        cand_ids[R:] = int(move_b_idx)
        ws_full = np.concatenate([w_seeds, w_seeds])

        obs, _ = sim_vec.fork_crn_csr(
            src_vec,
            src_ids,
            cand_ids,
            ws_full,
            sort_by_equity=False,
            sort_moves=False,
            preserve_opp_leave=False,
        )

        # Play every forked world out to terminal with pure-C Policy.HASTY (fast, zero neural bias!)
        for _ in range(120):
            live = obs.game_over == 0
            if not np.any(live):
                break
            sim_vec.play_policy(Policy.HASTY, env_mask=live.astype(np.uint8))
            # Check game_over via observe_and_gen_csr only every few plies? No, single C call is tiny,
            # or even better: step with no move gen via get_obs? VecGameEnv exposes step_obs_gen_csr
            # or play_policy + observe_and_gen_csr; play_policy ignores game_over envs safely!
            # Actually let's check game_over every 4 plies to save move-gen overhead!
            obs, _ = sim_vec.observe_and_gen_csr(env_mask=live.astype(np.uint8), sort_by_equity=False, sort_moves=False)

        s0, s1 = sim_vec.get_scores()
        # In load_cgp, mover is ALWAYS seat 0!
        sp = (s0 - s1).astype(np.float64)
        win = (s0 > s1).astype(np.float64) + 0.5 * (s0 == s1).astype(np.float64)

        sp_a, sp_b = sp[:R], sp[R:]
        wp_a, wp_b = win[:R], win[R:]
        d_sp = sp_a - sp_b
        d_wp = wp_a - wp_b

        m_dsp = float(d_sp.mean())
        se_dsp = float(d_sp.std(ddof=1) / math.sqrt(R)) if R > 1 else 0.0
        z_dsp = m_dsp / max(se_dsp, 1e-9)

        m_dwp = float(d_wp.mean())
        se_dwp = float(d_wp.std(ddof=1) / math.sqrt(R)) if R > 1 else 0.0
        z_dwp = m_dwp / max(se_dwp, 1e-9)

        return CRNCompareResult(
            worlds=R,
            wp_a=float(wp_a.mean()),
            wp_b=float(wp_b.mean()),
            delta_wp=m_dwp,
            delta_wp_se=se_dwp,
            delta_wp_z=z_dwp,
            spread_a=float(sp_a.mean()),
            spread_b=float(sp_b.mean()),
            delta_spread=m_dsp,
            delta_spread_se=se_dsp,
            delta_spread_z=z_dsp,
        )
    finally:
        if own_src:
            src_vec.close()
        if own_sim:
            sim_vec.close()


def compare_batch_positions_crn_hasty(
    ctx: GameContext,
    dataset: dict[str, np.ndarray],
    pos_indices: np.ndarray,
    move_a_global: np.ndarray,
    move_b_global: np.ndarray,
    *,
    worlds_per_pos: int = 128,
    seed_base: int = 880_000,
    num_threads: int = 20,
) -> dict[str, float]:
    """Verify a set of positions `(pos_idx, move_a, move_b)` via independent full-game Hasty CRN rollouts.
    Returns aggregated paired win-rate and spread advantage of `move_a` over `move_b`."""
    n = int(len(pos_indices))
    assert n > 0
    R = int(worlds_per_pos)
    src_vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=True)
    sim_vec = VecGameEnv(ctx, batch_size=2 * R, num_threads=num_threads, include_diagnostics=False)

    per_pos_dwp = []
    per_pos_dsp = []
    matched = 0
    try:
        for k in range(n):
            p = int(pos_indices[k])
            ia = int(move_a_global[k])
            ib = int(move_b_global[k])
            sc = dataset["pos_scalars"][p]
            cgp = build_cgp_from_state(
                dataset["pos_board_tiles"][p],
                dataset["pos_board_is_blank"][p],
                dataset["pos_my_rack"][p],
                dataset["pos_unseen"][p],
                int(sc[0]),
                int(sc[1]),
                int(sc[3]),
                int(sc[4]),
            )
            src_vec.load_cgp(cgp, slot=0, turn_number=int(sc[5]))
            _, csr = src_vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
            la = find_matching_move_idx(
                csr, 0,
                int(dataset["mv_type"][ia]), int(dataset["mv_row"][ia]), int(dataset["mv_col"][ia]),
                int(dataset["mv_dir"][ia]), int(dataset["mv_tlen"][ia]),
                dataset["mv_tiles"][ia], dataset["mv_tblank"][ia],
            )
            lb = find_matching_move_idx(
                csr, 0,
                int(dataset["mv_type"][ib]), int(dataset["mv_row"][ib]), int(dataset["mv_col"][ib]),
                int(dataset["mv_dir"][ib]), int(dataset["mv_tlen"][ib]),
                dataset["mv_tiles"][ib], dataset["mv_tblank"][ib],
            )
            if la < 0 or lb < 0 or la == lb:
                continue
            matched += 1
            res = compare_two_moves_crn_hasty(
                ctx, cgp, la, lb,
                turn_number=int(sc[5]),
                num_worlds=R,
                seed=seed_base + k * 997,
                num_threads=num_threads,
                src_vec=src_vec,
                sim_vec=sim_vec,
            )
            per_pos_dwp.append(res.delta_wp)
            per_pos_dsp.append(res.delta_spread)
    finally:
        src_vec.close()
        sim_vec.close()

    arr_wp = np.asarray(per_pos_dwp, dtype=np.float64)
    arr_sp = np.asarray(per_pos_dsp, dtype=np.float64)
    m_wp = float(arr_wp.mean()) if matched else 0.0
    se_wp = float(arr_wp.std(ddof=1) / math.sqrt(matched)) if matched > 1 else 0.0
    m_sp = float(arr_sp.mean()) if matched else 0.0
    se_sp = float(arr_sp.std(ddof=1) / math.sqrt(matched)) if matched > 1 else 0.0
    return {
        "n_positions": matched,
        "worlds_per_pos": R,
        "mean_delta_wp": round(m_wp, 5),
        "ci95_delta_wp": round(Z_95 * se_wp, 5),
        "z_delta_wp": round(m_wp / max(se_wp, 1e-9), 2),
        "mean_delta_spread": round(m_sp, 3),
        "ci95_delta_spread": round(Z_95 * se_sp, 3),
        "z_delta_spread": round(m_sp / max(se_sp, 1e-9), 2),
        "frac_positions_positive_wp": round(float(np.mean(arr_wp > 0.0)) if matched else 0.0, 4),
        "frac_positions_positive_sp": round(float(np.mean(arr_sp > 0.0)) if matched else 0.0, 4),
    }
