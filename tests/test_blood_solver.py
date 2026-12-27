"""Unit & parity tests for the clean-sheet MIT Blood endgame & PEG solver.

Automatically skips cleanly if `libblood_endgame.so` has not been built locally.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOOD_DIR = REPO_ROOT / "solvers/blood_endgame"
LIB_PATH = REPO_ROOT / "artifacts/tmp/blood-toolchain/build/libblood_endgame.so"
KWG_PATH = REPO_ROOT / "third_party/MAGPIE/data/lexica/NWL23.kwg"

sys.path.insert(0, str(BLOOD_DIR))
from blood_solver import (  # noqa: E402
    BloodEndgameSolver,
    BloodMove,
    BloodPegFamilyResult,
    BloodWdlResult,
)

NEED_BLOOD = pytest.mark.skipif(
    not (LIB_PATH.exists() and KWG_PATH.exists()),
    reason="Blood solver cdylib or NWL23.kwg not present locally",
)


def _board_to_cgp_str(bt225: np.ndarray, bb225: np.ndarray) -> str:
    bt, bb = bt225.reshape(15, 15), bb225.reshape(15, 15)
    rows = []
    for r in range(15):
        s, empty = [], 0
        for c in range(15):
            t = int(bt[r, c])
            if t == 0:
                empty += 1
            else:
                if empty > 0:
                    s.append(str(empty))
                    empty = 0
                ch = chr(ord("A") + t - 1)
                if int(bb[r, c]) != 0:
                    ch = ch.lower()
                s.append(ch)
        if empty > 0:
            s.append(str(empty))
        rows.append("".join(s))
    return "/".join(rows)


def _rack_str(rk: np.ndarray) -> str:
    return ("?" * int(rk[0])) + "".join(
        chr(ord("A") + t - 1) * int(rk[t]) for t in range(1, 27) if int(rk[t]) > 0
    )


def _harvest_fast_positions(n_bag0: int = 12):
    from zeroberry.env import GameContext, VecGameEnv

    ctx = GameContext()
    vec = VecGameEnv(ctx, batch_size=32, num_threads=4, include_diagnostics=False)
    seeds = np.arange(90_000_000, 90_000_032, dtype=np.uint64)
    vec.reset_paired(seeds, np.zeros(32, dtype=np.int32))
    obs, csr = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)

    bag0_slots = []
    b1_fam = None
    b2_fam = None

    for _step in range(80):
        active = obs.game_over == 0
        if not np.any(active):
            break
        for ei in np.flatnonzero(active):
            ei_i = int(ei)
            bg = int(obs.bag_size[ei_i])
            r1 = int(obs.my_rack[ei_i].sum())
            r2 = int(obs.unseen_counts[ei_i].sum())
            if bg == 0 and 1 <= r1 <= 4 and 1 <= r2 <= 4 and len(bag0_slots) < n_bag0:
                bag0_slots.append((
                    obs.board_tiles[ei_i].copy(),
                    obs.board_is_blank[ei_i].copy(),
                    obs.my_rack[ei_i].copy(),
                    obs.unseen_counts[ei_i].copy(),
                    int(obs.consecutive_scoreless[ei_i]),
                    int(obs.my_score[ei_i]) - int(obs.opp_score[ei_i]),
                ))
            elif bg in (1, 2) and ((bg == 1 and b1_fam is None) or (bg == 2 and b2_fam is None)):
                lo, hi = int(csr.move_offsets[ei_i]), int(csr.move_offsets[ei_i + 1])
                mt = csr.move_type[lo:hi]
                tp = csr.tiles_played[lo:hi]
                emp = np.flatnonzero((mt == 0) & (tp >= bg))
                if emp.size >= 3:
                    sc = csr.score[lo + emp]
                    top = emp[np.argsort(-sc)[:4]]
                    b_s = _board_to_cgp_str(obs.board_tiles[ei_i].reshape(225), obs.board_is_blank[ei_i].reshape(225))
                    rk_s = _rack_str(obs.my_rack[ei_i])
                    cgp = f"{b_s} {rk_s}/ {int(obs.my_score[ei_i])}/{int(obs.opp_score[ei_i])} {int(obs.consecutive_scoreless[ei_i])}"
                    info = {
                        "cgp": cgp,
                        "bag": bg,
                        "unseen": obs.unseen_counts[ei_i].copy(),
                        "cur_lead": int(obs.my_score[ei_i]) - int(obs.opp_score[ei_i]),
                        "cands": [int(x) for x in top],
                    }
                    if bg == 1:
                        b1_fam = info
                    else:
                        b2_fam = info

        if len(bag0_slots) >= n_bag0 and b1_fam is not None and b2_fam is not None:
            break

        acts = np.zeros(32, dtype=np.int32)
        for ei in np.flatnonzero(active):
            ei_i = int(ei)
            lo, hi = int(csr.move_offsets[ei_i]), int(csr.move_offsets[ei_i + 1])
            acts[ei_i] = int(np.argmax(csr.score[lo:hi]))
        obs, csr = vec.step_obs_gen_csr(acts, sort_by_equity=False, sort_moves=False)

    vec.close()
    return ctx, bag0_slots, b1_fam, b2_fam


def test_blood_struct_sizes():
    assert ctypes.sizeof(BloodMove) == 28
    assert ctypes.sizeof(BloodWdlResult) == 56
    assert ctypes.sizeof(BloodPegFamilyResult) == 56


@NEED_BLOOD
def test_blood_c_abi_input_validation():
    solver = BloodEndgameSolver(KWG_PATH, LIB_PATH)
    bt = np.zeros((1, 225), dtype=np.uint8)
    bb = np.zeros((1, 225), dtype=np.uint8)
    mr = np.zeros((1, 27), dtype=np.uint8)
    orr = np.zeros((1, 27), dtype=np.uint8)
    cz = np.zeros((1,), dtype=np.uint8)
    ld = np.zeros((1,), dtype=np.int32)

    # Invalid tile code > 26 must be rejected
    bt_bad = bt.copy()
    bt_bad[0, 112] = 27
    with pytest.raises(RuntimeError):
        solver.classify_wdl_batch(bt_bad, bb, mr, orr, cz, ld)

    # Invalid rack count > 7 must be rejected
    mr_bad = mr.copy()
    mr_bad[0, 5] = 8
    with pytest.raises(RuntimeError):
        solver.classify_wdl_batch(bt, bb, mr_bad, orr, cz, ld)

    # Invalid bag_size == 3 in PEG must be rejected
    unseen = np.zeros((27,), dtype=np.uint8)
    unseen[1] = 2
    with pytest.raises(RuntimeError):
        solver.solve_peg_family(
            bt, bb, mr, ld, cz, unseen,
            np.array([1], dtype=np.uint8), np.array([1], dtype=np.uint8),
            np.array([1.0], dtype=np.float64), bag_size=3,
        )


@NEED_BLOOD
def test_blood_phase1_and_phase2_parity():
    from zeroberry.env import VecGameEnv

    solver = BloodEndgameSolver(KWG_PATH, LIB_PATH)
    ctx, bag0_slots, b1_fam, b2_fam = _harvest_fast_positions(n_bag0=10)
    assert len(bag0_slots) >= 8
    assert b1_fam is not None and b2_fam is not None

    n = len(bag0_slots)
    bt = np.stack([x[0].reshape(225) for x in bag0_slots])
    bb = np.stack([x[1].reshape(225) for x in bag0_slots])
    mr = np.stack([x[2] for x in bag0_slots])
    orr = np.stack([x[3] for x in bag0_slots])
    cz = np.array([x[4] for x in bag0_slots], dtype=np.uint8)

    # 1. Exact move-set parity vs MAGPIE on all 10 bag0 positions
    vec = VecGameEnv(ctx, batch_size=n, num_threads=4, include_diagnostics=False)
    for i in range(n):
        cgp = f"{_board_to_cgp_str(bt[i], bb[i])} {_rack_str(mr[i])}/{_rack_str(orr[i])} 300/300 {int(cz[i])}"
        vec.load_cgp(cgp, slot=i)
    _, csr_mag = vec.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
    for i in range(n):
        b_moves = solver.gen_moves(bt[i], bb[i], mr[i])
        b_set = {
            (m["move_type"], m["row"], m["col"], m["dir"], m["tiles_length"], m["tiles_played"], m["score"], m["tiles"])
            for m in b_moves
        }
        lo, hi = int(csr_mag.move_offsets[i]), int(csr_mag.move_offsets[i + 1])
        m_set = set()
        for k in range(lo, hi):
            ln = int(csr_mag.tiles_length[k])
            t_bytes = bytes(
                (int(csr_mag.tiles[k, j]) | (0x80 if int(csr_mag.tile_is_blank[k, j]) else 0))
                if int(csr_mag.tiles[k, j]) != 0 else 0
                for j in range(ln)
            )
            m_set.add((
                int(csr_mag.move_type[k]), int(csr_mag.row[k]), int(csr_mag.col[k]),
                int(csr_mag.dir[k]), ln, int(csr_mag.tiles_played[k]), int(csr_mag.score[k]), t_bytes,
            ))
        assert b_set == m_set

    # 2. Incremental cross-sets + 128-bit line hashes exact parity
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u8p = ctypes.POINTER(ctypes.c_uint8)
    rc_cs = solver._lib.zb_blood_verify_inc_csets(
        solver.kwg.ctypes.data_as(u32p), solver.kwg.size,
        bt.reshape(-1).ctypes.data_as(u8p), bt.size,
        bb.reshape(-1).ctypes.data_as(u8p), bb.size,
        mr.reshape(-1).ctypes.data_as(u8p), mr.size,
        n, 50,
    )
    assert rc_cs == 0

    # 3. Exact minimax spread (MTD(f) lc=0 and lc=1) + best_move optimality + WDL parity vs MAGPIE
    _, mag_delta, _, mag_st = vec.solve_endgame(
        first_win=False, movegen_budget=0, soft_time_limit=0.2, hard_time_limit=0.5, return_stats=True
    )
    vec.close()
    n_exact_mag = int(mag_st["is_exact"].sum())
    assert n_exact_mag >= 6, f"Expected >=6 exact MAGPIE positions, got {n_exact_mag}"

    for use_lc in (False, True):
        r_m = solver.solve_spread_mtdf_batch(
            bt, bb, mr, orr, cz, movegen_budget=0, tt_bits=15, use_line_cache=use_lc, num_threads=2
        )
        for i in range(n):
            if not bool(mag_st["is_exact"][i]):
                continue
            assert r_m["is_exact_spread"][i]
            v_root = int(r_m["delta_lo"][i])
            assert v_root == int(r_m["delta_hi"][i]) == int(mag_delta[i])
            # Verify best_move actually achieves V(root): score(bm) - V(child) == V(root)!
            bm = r_m["best_move"][i]
            bt_c, bb_c = bt[i].copy(), bb[i].copy()
            mr_c, orr_c = mr[i].copy(), orr[i].copy()
            if bm["move_type"] == 2:  # PASS
                cz_c = int(cz[i]) + 1
                if cz_c >= 6:
                    pts = np.array([0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10])
                    assert int(np.dot(orr_c, pts) - np.dot(mr_c, pts)) == v_root
                else:
                    rc = solver.solve_spread_mtdf_batch(
                        bt_c[None], bb_c[None], orr_c[None], mr_c[None], np.array([cz_c], dtype=np.uint8),
                        movegen_budget=0, tt_bits=14, use_line_cache=False, num_threads=1,
                    )
                    assert rc["is_exact_spread"][0]
                    assert -int(rc["delta_lo"][0]) == v_root
            else:
                step = 1 if bm["dir"] == 0 else 15
                sq = bm["row"] * 15 + bm["col"]
                for code in bm["tiles"]:
                    if code != 0:
                        assert bt_c[sq] == 0
                        is_blk = 1 if (code & 0x80) else 0
                        letter = code & 0x7F
                        bt_c[sq] = letter
                        bb_c[sq] = is_blk
                        rk_t = 0 if is_blk else letter
                        assert mr_c[rk_t] > 0
                        mr_c[rk_t] -= 1
                    sq += step
                if int(mr_c.sum()) == 0:
                    pts = np.array([0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10])
                    assert bm["score"] + 2 * int(np.dot(orr_c, pts)) == v_root
                else:
                    rc = solver.solve_spread_mtdf_batch(
                        bt_c[None], bb_c[None], orr_c[None], mr_c[None], np.array([0], dtype=np.uint8),
                        movegen_budget=0, tt_bits=14, use_line_cache=False, num_threads=1,
                    )
                    assert rc["is_exact_spread"][0]
                    assert bm["score"] - int(rc["delta_lo"][0]) == v_root

    # Verify exact WDL win/draw/loss threshold transitions at lead = -delta - 1, -delta, -delta + 1
    for shift in (-1, 0, 1):
        test_leads = np.array([-int(mag_delta[i]) + shift for i in range(n)], dtype=np.int32)
        r_w = solver.classify_wdl_batch(
            bt, bb, mr, orr, cz, test_leads, movegen_budget=0, tt_bits=15, use_line_cache=False, num_threads=2
        )
        expected_wdl = 0 if shift < 0 else (1 if shift == 0 else 2)
        for i in range(n):
            if bool(mag_st["is_exact"][i]):
                assert r_w["is_exact_wdl"][i]
                assert int(r_w["wdl_lo"][i]) == int(r_w["wdl_hi"][i]) == expected_wdl

    # 4. Phase 2: u64 superset movegen across ALL candidates + PEG family exact parity vs Phase 1
    vec1 = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    for fam in (b1_fam, b2_fam):
        bag = fam["bag"]
        unseen = fam["unseen"]
        tiles_u = [t for t in range(27) if int(unseen[t]) > 0]
        w_t0_l, w_t1_l, w_p_l = [], [], []
        tot_u = int(unseen.sum())
        if bag == 1:
            for t in tiles_u:
                w_t0_l.append(t)
                w_t1_l.append(0)
                w_p_l.append(float(unseen[t]) / tot_u)
        else:
            denom = tot_u * (tot_u - 1) / 2.0
            for idx_a, a in enumerate(tiles_u):
                ca = int(unseen[a])
                if ca >= 2:
                    w_t0_l.append(a)
                    w_t1_l.append(a)
                    w_p_l.append((ca * (ca - 1) / 2.0) / denom)
                for b in tiles_u[idx_a + 1 :]:
                    w_t0_l.append(a)
                    w_t1_l.append(b)
                    w_p_l.append((ca * int(unseen[b])) / denom)
        w_t0 = np.array(w_t0_l, dtype=np.uint8)
        w_t1 = np.array(w_t1_l, dtype=np.uint8)
        w_probs = np.array(w_p_l, dtype=np.float64)
        ord_w = np.argsort(-w_probs)
        w_t0, w_t1, w_probs = w_t0[ord_w], w_t1[ord_w], w_probs[ord_w]
        W = len(w_probs)

        c_bt, c_bb, c_lv, c_ld, c_cz = [], [], [], [], []
        for m_idx in fam["cands"]:
            vec1.load_cgp(fam["cgp"], slot=0)
            obs_p, csr_p = vec1.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            lv = csr_p.leave_counts[m_idx].copy()
            sc = int(csr_p.score[m_idx])
            obs_a, _ = vec1.step_obs_gen_csr(np.array([m_idx], dtype=np.int32), sort_by_equity=False, sort_moves=False)
            c_bt.append(obs_a.board_tiles[0].reshape(225).copy())
            c_bb.append(obs_a.board_is_blank[0].reshape(225).copy())
            c_lv.append(lv)
            c_ld.append(fam["cur_lead"] + sc)
            c_cz.append(int(obs_a.consecutive_scoreless[0]))

        opp_racks = np.zeros((W, 27), dtype=np.uint8)
        for w in range(W):
            opp_racks[w] = unseen
            opp_racks[w, int(w_t0[w])] -= 1
            if bag == 2:
                opp_racks[w, int(w_t1[w])] -= 1
        # Verify u64 superset movegen across ALL candidates (not just cand 0!)
        for ci in range(len(c_ld)):
            rc_sup = solver._lib.zb_blood_verify_superset_movegen(
                solver.kwg.ctypes.data_as(u32p), solver.kwg.size,
                c_bt[ci].ctypes.data_as(u8p), 225,
                c_bb[ci].ctypes.data_as(u8p), 225,
                opp_racks.reshape(-1).ctypes.data_as(u8p), opp_racks.size,
                W,
            )
            assert rc_sup == 0

        peg = solver.solve_peg_family(
            np.stack(c_bt), np.stack(c_bb), np.stack(c_lv),
            np.array(c_ld, dtype=np.int32), np.array(c_cz, dtype=np.uint8),
            unseen, w_t0, w_t1, w_probs, bag, max_cell_budget=64, tt_bits=14,
        )
        assert peg["fallback_cands"] == 0
        p1_los, p1_his = [], []
        for ci in range(len(c_ld)):
            bt_w = np.repeat(c_bt[ci][None, :], W, axis=0)
            bb_w = np.repeat(c_bb[ci][None, :], W, axis=0)
            our_racks = np.repeat(c_lv[ci][None, :], W, axis=0)
            for w in range(W):
                our_racks[w, int(w_t0[w])] += 1
                if bag == 2:
                    our_racks[w, int(w_t1[w])] += 1
            cz_w = np.full(W, c_cz[ci], dtype=np.uint8)
            opp_leads = np.full(W, -c_ld[ci], dtype=np.int32)
            p1 = solver.classify_wdl_batch(
                bt_w, bb_w, opp_racks, our_racks, cz_w, opp_leads,
                movegen_budget=256, tt_bits=14, use_line_cache=False, num_threads=2,
            )
            p1_lo = float(np.sum(w_probs * (2 - p1["wdl_hi"].astype(np.float64)) * 0.5))
            p1_hi = float(np.sum(w_probs * (2 - p1["wdl_lo"].astype(np.float64)) * 0.5))
            p1_los.append(p1_lo)
            p1_his.append(p1_hi)
            assert peg["wp_lo"][ci] <= p1_hi + 1e-9
            assert p1_lo <= peg["wp_hi"][ci] + 1e-9
            # When BOTH are exact, require strict equality!
            if (peg["wp_hi"][ci] - peg["wp_lo"][ci] < 1e-9) and (p1_hi - p1_lo < 1e-9):
                assert abs(peg["wp_lo"][ci] - p1_lo) < 1e-9
        # If PEG certifies exact argmax, best_cand must be consistent with Phase 1 upper bounds!
        if peg["is_exact_argmax"]:
            bc = peg["best_cand"]
            for ci in range(len(c_ld)):
                if ci != bc:
                    assert p1_his[bc] >= p1_los[ci] - 1e-9

    # 5. Exercise PEG shared_pool overflow fallback path cleanly with 64 duplicate b2 candidates
    bt64 = np.repeat(c_bt[0][None, :], 64, axis=0)
    bb64 = np.repeat(c_bb[0][None, :], 64, axis=0)
    lv64 = np.repeat(c_lv[0][None, :], 64, axis=0)
    ld64 = np.full(64, c_ld[0], dtype=np.int32)
    cz64 = np.full(64, c_cz[0], dtype=np.uint8)
    peg64 = solver.solve_peg_family(
        bt64, bb64, lv64, ld64, cz64, unseen, w_t0, w_t1, w_probs, bag, max_cell_budget=4, tt_bits=13
    )
    assert peg64["wp_lo"][0] <= peg64["wp_hi"][0] + 1e-9

    # 6. Verify deterministic within-family parallel PEG (`1T == 4T`) & exact per-cell bounds
    mt1 = solver.solve_peg_family_mt(
        np.stack(c_bt), np.stack(c_bb), np.stack(c_lv),
        np.array(c_ld, dtype=np.int32), np.array(c_cz, dtype=np.uint8),
        unseen, w_t0, w_t1, w_probs, bag, max_cell_budget=64, tt_bits=14, num_threads=1,
    )
    mt4 = solver.solve_peg_family_mt(
        np.stack(c_bt), np.stack(c_bb), np.stack(c_lv),
        np.array(c_ld, dtype=np.int32), np.array(c_cz, dtype=np.uint8),
        unseen, w_t0, w_t1, w_probs, bag, max_cell_budget=64, tt_bits=14, num_threads=4,
    )
    assert mt1["best_cand"] == mt4["best_cand"]
    assert mt1["is_exact_argmax"] == mt4["is_exact_argmax"]
    assert mt1["exact_cells"] == mt4["exact_cells"]
    assert mt1["pruned_cells"] == mt4["pruned_cells"]
    assert mt1["total_movegens"] == mt4["total_movegens"]
    assert mt1["total_nodes"] == mt4["total_nodes"]
    assert np.array_equal(mt1["cell_lo"], mt4["cell_lo"])
    assert np.array_equal(mt1["cell_hi"], mt4["cell_hi"])
    assert np.all(mt1["cell_lo"] <= mt1["cell_hi"])
    assert np.all(mt1["cell_hi"] <= 2)
    assert np.allclose(mt1["wp_lo"], mt4["wp_lo"], atol=0.0, rtol=0.0)
    assert np.allclose(mt1["wp_hi"], mt4["wp_hi"], atol=0.0, rtol=0.0)
    # Per-cell bounds must marginalize identically to candidate wp_lo / wp_hi
    marg_lo = (mt1["cell_lo"].astype(np.float64) * 0.5) @ w_probs
    marg_hi = (mt1["cell_hi"].astype(np.float64) * 0.5) @ w_probs
    assert np.allclose(marg_lo, mt1["wp_lo"], atol=1e-12)
    assert np.allclose(marg_hi, mt1["wp_hi"], atol=1e-12)
    # Must remain consistent with Phase 1 bounds
    for ci in range(len(c_ld)):
        assert mt1["wp_lo"][ci] <= p1_his[ci] + 1e-9
        assert p1_los[ci] <= mt1["wp_hi"][ci] + 1e-9

    vec1.close()
    ctx.close()


def test_blood_search_integration_and_determinism() -> None:
    """Verify eg_backend='blood', 'magpie_v2', and blood_peg_bag12 (+ bag2_honest_1tile)
    inside OnlineASSearchPolicy, including 1T == 4T determinism."""
    import torch
    from zeroberry.env import GameContext, VecGameEnv
    from zeroberry.models.afterstate import AfterStateRerankerPolicy, AfterstateModelConfig, ZeroBerryASNet
    from zeroberry.models.policy import NeuralQPolicy
    from zeroberry.models.qnet import ModelConfig, ZeroBerryQNet
    from zeroberry.search import OnlineASSearchPolicy, SearchConfig, _obs_slot_to_public_cgp

    torch.manual_seed(77)
    with GameContext() as ctx:
        q_net = ZeroBerryQNet(ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_q_hidden=32)).eval()
        q_pol = NeuralQPolicy(q_net, device="cpu", use_bf16=False)
        as_net = ZeroBerryASNet(AfterstateModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_head_hidden=32)).eval()
        as_pol = AfterStateRerankerPolicy(
            ctx=ctx, proposal_policy=q_pol, as_model=as_net, top_k=12,
            device="cpu", use_bf16=False, rank_mode="wp", tta_transpose=False, num_threads=1,
        )
        # Invalid eg_backend rejected cleanly
        with pytest.raises(ValueError, match="eg_backend"):
            OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, cfg=SearchConfig(eg_backend="invalid"))

        # Harvest one bag==1 and one bag==2 position deterministically
        cgps: dict[int, str] = {}
        with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v:
            for sd in range(200, 240):
                v.reset_paired(sd, 0)
                obs, csr = v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                for _ in range(60):
                    if int(obs.game_over[0]) != 0:
                        break
                    bg = int(obs.bag_size[0])
                    if bg in (1, 2) and bg not in cgps:
                        cgps[bg] = _obs_slot_to_public_cgp(obs, 0)
                    if len(cgps) == 2:
                        break
                    lo, hi = int(csr.move_offsets[0]), int(csr.move_offsets[1])
                    act = int(np.argmax(csr.score[lo:hi])) if hi > lo else 0
                    obs, csr = v.step_obs_gen_csr(np.array([act], dtype=np.int32), sort_moves=False, sort_by_equity=False)
                if len(cgps) == 2:
                    break
        assert 1 in cgps and 2 in cgps

        cfg1 = SearchConfig(
            eg_backend="blood", blood_late_budget=64, blood_late_s1_budget=32,
            blood_peg_bag12=True, blood_peg_budget=64, blood_peg_honest_opp_budget=32,
            use_exact_bag1=True, bag1_m=6, use_exact_bag2=True, bag2_m=6, eg_margin=0,
            bag2_honest_1tile=True, bag2_honest_opp_k=4, bag12_no_decided_skip=True,
            late_eg_solve=True, late_eg_no_trunc_fw=True, late_eg_retry=True,
            num_threads=1, seed=123,
        )
        cfg4 = SearchConfig(
            eg_backend="blood", blood_late_budget=64, blood_late_s1_budget=32,
            blood_peg_bag12=True, blood_peg_budget=64, blood_peg_honest_opp_budget=32,
            use_exact_bag1=True, bag1_m=6, use_exact_bag2=True, bag2_m=6, eg_margin=0,
            bag2_honest_1tile=True, bag2_honest_opp_k=4, bag12_no_decided_skip=True,
            late_eg_solve=True, late_eg_no_trunc_fw=True, late_eg_retry=True,
            num_threads=4, seed=123,
        )
        s1 = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=as_pol, cfg=cfg1)
        s4 = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=as_pol, cfg=cfg4)
        try:
            with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v:
                for bg in (1, 2):
                    v.load_cgp(cgps[bg], slot=0, turn_number=24)
                    obs, csr = v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                    d1: dict = {}
                    d4: dict = {}
                    m1 = s1.choose_move(v, obs, csr, det_seed=999, out_details=d1)
                    m4 = s4.choose_move(v, obs, csr, det_seed=999, out_details=d4)
                    assert m1 == m4
                    assert np.allclose(d1["exact_bag_out"]["exact_wp"], d4["exact_bag_out"]["exact_wp"], atol=1e-12)

            # Verify eg_backend="blood_late" keeps Bag 1/2 identical to MAGPIE while loading Blood for Late 3..14
            cfg_bl = SearchConfig(
                eg_backend="blood_late", blood_late_budget=64, blood_late_s1_budget=32,
                use_exact_bag1=True, bag1_m=6, use_exact_bag2=True, bag2_m=6, eg_margin=0,
                bag1_eg_movegen_budget=2000, bag2_eg_movegen_budget=2000,
                bag12_no_decided_skip=True, late_eg_solve=True, late_eg_no_trunc_fw=True,
                late_eg_retry=True, num_threads=2, seed=123,
            )
            cfg_mg = SearchConfig(
                eg_backend="magpie",
                use_exact_bag1=True, bag1_m=6, use_exact_bag2=True, bag2_m=6, eg_margin=0,
                bag1_eg_movegen_budget=2000, bag2_eg_movegen_budget=2000,
                bag12_no_decided_skip=True, late_eg_solve=True, late_eg_no_trunc_fw=True,
                late_eg_retry=True, num_threads=2, seed=123,
            )
            s_bl = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=as_pol, cfg=cfg_bl)
            s_mg = OnlineASSearchPolicy(ctx=ctx, as_policy=as_pol, rollout_as_policy=as_pol, cfg=cfg_mg)
            try:
                assert s_bl._blood_solver is not None
                with VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False) as v:
                    for bg in (1, 2):
                        v.load_cgp(cgps[bg], slot=0, turn_number=24)
                        obs, csr = v.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
                        dbl: dict = {}
                        dmg: dict = {}
                        mbl = s_bl.choose_move(v, obs, csr, det_seed=999, out_details=dbl)
                        mmg = s_mg.choose_move(v, obs, csr, det_seed=999, out_details=dmg)
                        assert mbl == mmg
                        assert np.allclose(dbl["exact_bag_out"]["exact_wp"], dmg["exact_bag_out"]["exact_wp"], atol=1e-12)
            finally:
                s_bl.close()
                s_mg.close()
        finally:
            s1.close()
            s4.close()
            as_pol.close()


@NEED_BLOOD
def test_blood_peg_batch_cells_parity():
    """Verify zb_blood_solve_peg_batch_cells 1T == 4T, batch-order permutation invariance across >=8 families,
    exact parity vs solve_peg_family, and synthetic _move_eg_cache key WDL soundness vs MAGPIE."""
    from zeroberry.env import AfterstatePool, VecGameEnv

    solver = BloodEndgameSolver(KWG_PATH, LIB_PATH)
    ctx, _bag0, b1_fam, b2_fam = _harvest_fast_positions(n_bag0=4)
    assert b1_fam is not None and b2_fam is not None

    pool = AfterstatePool(ctx, num_threads=2, initial_capacity=64)
    vec = VecGameEnv(ctx, batch_size=1, num_threads=1, include_diagnostics=False)
    base_fams = []
    try:
        for info in (b1_fam, b2_fam):
            vec.load_cgp(info["cgp"], slot=0, turn_number=24)
            obs, csr = vec.observe_and_gen_csr(sort_moves=False, sort_by_equity=False)
            lo0 = int(csr.move_offsets[0])
            cands = np.asarray(info["cands"], dtype=np.int32)
            g_arr = lo0 + cands
            as_v = pool.compute(
                obs.board_tiles, obs.board_is_blank, np.zeros((cands.size,), dtype=np.int32),
                csr.move_type[g_arr], csr.row[g_arr], csr.col[g_arr], csr.dir[g_arr],
                csr.tiles_length[g_arr], csr.tiles[g_arr], csr.tile_is_blank[g_arr], copy_output=True,
            )
            unseen = obs.unseen_counts[0].astype(np.uint8)
            bg = int(info["bag"])
            if bg == 1:
                w_t0 = np.flatnonzero(unseen > 0).astype(np.uint8)
                w_t1 = np.zeros_like(w_t0)
                w_pr = unseen[w_t0].astype(np.float64)
            else:
                ls = np.flatnonzero(unseen > 0)
                t0s, t1s, prs = [], [], []
                for i_a in range(ls.size):
                    a = int(ls[i_a])
                    if unseen[a] >= 2:
                        t0s.append(a); t1s.append(a); prs.append(float(unseen[a] * (unseen[a] - 1) // 2))
                    for i_b in range(i_a + 1, ls.size):
                        b = int(ls[i_b])
                        t0s.append(a); t1s.append(b); prs.append(float(unseen[a] * unseen[b]))
                w_t0 = np.asarray(t0s, dtype=np.uint8)
                w_t1 = np.asarray(t1s, dtype=np.uint8)
                w_pr = np.asarray(prs, dtype=np.float64)
            w_pr /= w_pr.sum()
            base_fams.append({
                "bg": bg,
                "bt": as_v.board_tiles.reshape(cands.size, 225).astype(np.uint8),
                "bb": as_v.board_is_blank.reshape(cands.size, 225).astype(np.uint8),
                "lv": csr.leave_counts[g_arr].astype(np.uint8),
                "ld": (int(obs.my_score[0]) - int(obs.opp_score[0]) + csr.score[g_arr].astype(np.int32)).astype(np.int32),
                "cz": np.zeros((cands.size,), dtype=np.uint8),
                "ur": unseen,
                "t0": w_t0, "t1": w_t1, "pr": w_pr,
            })
    finally:
        pool.close()
        vec.close()

    # Build 8 families (varied lead shifts so PegWorkspace is reused across 4 threads!)
    fams_data = []
    for rep, shift in enumerate([0, -15, +15, -30]):
        for bf in base_fams:
            d = dict(bf)
            d["ld"] = (bf["ld"] + shift).astype(np.int32)
            fams_data.append(d)

    def _pack(flist):
        co = [0]; wo = [0]; ce = [0]
        for f in flist:
            nc = int(f["ld"].size); nw = int(f["pr"].size)
            co.append(co[-1] + nc); wo.append(wo[-1] + nw); ce.append(ce[-1] + nc * nw)
        return (
            np.asarray(co, dtype=np.uint64), np.asarray(wo, dtype=np.uint64), np.asarray(ce, dtype=np.uint64),
            np.array([f["bg"] for f in flist], dtype=np.uint8),
            np.concatenate([f["bt"] for f in flist], axis=0),
            np.concatenate([f["bb"] for f in flist], axis=0),
            np.concatenate([f["lv"] for f in flist], axis=0),
            np.concatenate([f["ld"] for f in flist], axis=0),
            np.concatenate([f["cz"] for f in flist], axis=0),
            np.stack([f["ur"] for f in flist], axis=0),
            np.concatenate([f["t0"] for f in flist], axis=0),
            np.concatenate([f["t1"] for f in flist], axis=0),
            np.concatenate([f["pr"] for f in flist], axis=0),
        )

    args = _pack(fams_data)
    r1 = solver.solve_peg_batch_cells(*args, max_cell_budget=64, tt_bits=14, num_threads=1)
    r4 = solver.solve_peg_batch_cells(*args, max_cell_budget=64, tt_bits=14, num_threads=4)
    assert np.array_equal(r1["cell_lo"], r4["cell_lo"])
    assert np.array_equal(r1["cell_hi"], r4["cell_hi"])
    assert np.allclose(r1["wp_lo"], r4["wp_lo"], atol=1e-12)
    assert np.allclose(r1["wp_hi"], r4["wp_hi"], atol=1e-12)
    assert np.array_equal(r1["best_cand"], r4["best_cand"])
    assert np.all(r1["cell_lo"] <= r1["cell_hi"])

    # Verify exact batch-order permutation invariance (reverse order!) & exact parity vs solve_peg_family
    perm = list(reversed(range(len(fams_data))))
    args_p = _pack([fams_data[i] for i in perm])
    rp = solver.solve_peg_batch_cells(*args_p, max_cell_budget=64, tt_bits=14, num_threads=4)
    co, wo, ce = args[0], args[1], args[2]
    cop, wop, cep = args_p[0], args_p[1], args_p[2]
    for pi, fi in enumerate(perm):
        f = fams_data[fi]
        nc = int(f["ld"].size); nw = int(f["pr"].size)
        clo = r1["cell_lo"][int(ce[fi]):int(ce[fi + 1])].reshape(nc, nw)
        chi = r1["cell_hi"][int(ce[fi]):int(ce[fi + 1])].reshape(nc, nw)
        clop = rp["cell_lo"][int(cep[pi]):int(cep[pi + 1])].reshape(nc, nw)
        chip = rp["cell_hi"][int(cep[pi]):int(cep[pi + 1])].reshape(nc, nw)
        assert np.array_equal(clo, clop)
        assert np.array_equal(chi, chip)
        assert int(r1["best_cand"][fi]) == int(rp["best_cand"][pi])
        assert np.allclose((clo * 0.5) @ f["pr"], r1["wp_lo"][int(co[fi]):int(co[fi + 1])], atol=1e-11)
        assert np.allclose((chi * 0.5) @ f["pr"], r1["wp_hi"][int(co[fi]):int(co[fi + 1])], atol=1e-11)
        # Parity vs single-family solve_peg_family
        rs = solver.solve_peg_family(
            f["bt"], f["bb"], f["lv"], f["ld"], f["cz"], f["ur"], f["t0"], f["t1"], f["pr"],
            f["bg"], max_cell_budget=64, tt_bits=14,
        )
        assert np.allclose(rs["wp_lo"], r1["wp_lo"][int(co[fi]):int(co[fi + 1])], atol=1e-12)
        assert np.allclose(rs["wp_hi"], r1["wp_hi"][int(co[fi]):int(co[fi + 1])], atol=1e-12)

    # Verify empty cand_offsets rejected cleanly
    with pytest.raises(ValueError):
        solver.solve_peg_batch_cells(
            np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64),
            np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.float64),
        )

    # Verify proven-cell WDL values match exact MAGPIE on a bag==0 CGP reconstructed from cell_lo == cell_hi
    f0 = base_fams[0]
    nc0, nw0 = int(f0["ld"].size), int(f0["pr"].size)
    clo0 = r1["cell_lo"][int(ce[0]):int(ce[1])].reshape(nc0, nw0)
    chi0 = r1["cell_hi"][int(ce[0]):int(ce[1])].reshape(nc0, nw0)
    proven_pairs = list(zip(*np.nonzero(clo0 == chi0)))[:6]
    if proven_pairs:
        with VecGameEnv(ctx, batch_size=len(proven_pairs), num_threads=2, include_diagnostics=False) as v_chk:
            leads_opp = []
            expected_opp_wdl = []
            for si, (ci, wi) in enumerate(proven_pairs):
                t0_w = int(f0["t0"][wi])
                opp_rk = f0["ur"].astype(np.int16).copy(); opp_rk[t0_w] -= 1
                our_rk = f0["lv"][ci].astype(np.int16).copy(); our_rk[t0_w] += 1
                ld_opp = -int(f0["ld"][ci])
                sc_opp = 300 + max(0, ld_opp)
                sc_our = 300 + max(0, -ld_opp)
                cgp = f"{_board_to_cgp_str(f0['bt'][ci], f0['bb'][ci])} {_rack_str(opp_rk)}/{_rack_str(our_rk)} {sc_opp}/{sc_our} 0"
                v_chk.load_cgp(cgp, slot=si)
                leads_opp.append(ld_opp)
                expected_opp_wdl.append(2 - int(clo0[ci, wi]))
            v_chk.observe_and_gen_csr(sort_by_equity=False, sort_moves=False)
            _, m_sp, _, m_st = v_chk.solve_endgame(first_win=True, movegen_budget=32000, return_stats=True)
            for si in range(len(proven_pairs)):
                if bool(m_st["is_exact"][si]):
                    fin = leads_opp[si] + int(m_sp[si])
                    m_wdl = 2 if fin > 0 else (1 if fin == 0 else 0)
                    assert m_wdl == expected_opp_wdl[si]
