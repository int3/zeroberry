"""Unit tests enforcing all anti-cheating & scientific-hygiene invariants for interp/."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from zeroberry import GameContext, VecGameEnv
from zeroberry.env import AfterstatePool
from zeroberry.eval import TEST_SEED
from interp.eval_cyborg import evaluate_cyborg_vs_hasty
from interp.primitives import extract_primitives


def _sample_afterstates(seed: int = 2_999_123, n_envs: int = 16, plies: int = 8):
    with (
        GameContext() as ctx,
        VecGameEnv(ctx, batch_size=n_envs, num_threads=4, include_diagnostics=True) as vec,
        AfterstatePool(ctx, num_threads=4) as pool,
    ):
        seeds = ctx.xoshiro_seeds(seed, n_envs)
        vec.reset_paired(seeds, np.zeros(n_envs, dtype=np.int32))
        for _ in range(plies):
            vec.play_policy(1)
        obs, csr = vec.observe_and_gen_csr(sort_by_equity=True, sort_moves=False)
        cands, parents = [], []
        for e in range(n_envs):
            lo, hi = int(csr.move_offsets[e]), int(csr.move_offsets[e + 1])
            if hi > lo and obs.game_over[e] == 0:
                k = min(8, hi - lo)
                cands.append(np.arange(lo, lo + k))
                parents.append(np.full(k, e, dtype=np.int32))
        flat = np.concatenate(cands)
        par = np.concatenate(parents)
        asv = pool.compute(
            obs.board_tiles.reshape(n_envs, 225),
            obs.board_is_blank.reshape(n_envs, 225),
            par,
            csr.move_type[flat],
            csr.row[flat],
            csr.col[flat],
            csr.dir[flat],
            csr.tiles_length[flat],
            csr.tiles[flat],
            csr.tile_is_blank[flat],
            copy_output=True,
        )
        return (
            asv.board_tiles.copy(),
            asv.cross_sets.copy(),
            asv.cross_scores.copy(),
            asv.anchors.copy(),
            asv.newly_placed.copy(),
            csr.leave_counts[flat].copy(),
            obs.unseen_counts[par].copy(),
            (obs.my_score[par] - obs.opp_score[par]).astype(np.float32),
            obs.bag_size[par].astype(np.float32),
            csr.move_type[flat].copy(),
            csr.score[flat].astype(np.float32),
            csr.tiles_played[flat].astype(np.float32),
            csr.is_bingo[flat].copy(),
            csr.klv_leave_value[flat].copy(),
        )


def _apply_d4(bt, cs, csc, anc, npm, do_transpose: bool, rot_k: int):
    n = bt.shape[0]
    bt_s = bt.reshape(n, 15, 15)
    np_s = npm.reshape(n, 15, 15)
    cs_s = cs.reshape(n, 15, 15, 2)
    csc_s = csc.reshape(n, 15, 15, 2)
    anc_s = anc.reshape(n, 15, 15, 2)
    swap_hv = False
    if do_transpose:
        bt_s = np.transpose(bt_s, (0, 2, 1))
        np_s = np.transpose(np_s, (0, 2, 1))
        cs_s = np.transpose(cs_s, (0, 2, 1, 3))
        csc_s = np.transpose(csc_s, (0, 2, 1, 3))
        anc_s = np.transpose(anc_s, (0, 2, 1, 3))
        swap_hv = not swap_hv
    if rot_k > 0:
        bt_s = np.rot90(bt_s, k=rot_k, axes=(1, 2))
        np_s = np.rot90(np_s, k=rot_k, axes=(1, 2))
        cs_s = np.rot90(cs_s, k=rot_k, axes=(1, 2))
        csc_s = np.rot90(csc_s, k=rot_k, axes=(1, 2))
        anc_s = np.rot90(anc_s, k=rot_k, axes=(1, 2))
        if rot_k % 2 == 1:
            swap_hv = not swap_hv
    if swap_hv:
        cs_s = cs_s[..., ::-1]
        csc_s = csc_s[..., ::-1]
        anc_s = anc_s[..., ::-1]
    return bt_s.copy(), cs_s.copy(), csc_s.copy(), anc_s.copy(), np_s.copy()


def test_primitives_d4_symmetry_invariance():
    bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv = _sample_afterstates()
    f0 = extract_primitives(bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv)
    for do_t in (False, True):
        for k in range(4):
            bt_s, cs_s, csc_s, anc_s, np_s = _apply_d4(bt, cs, csc, anc, npm, do_t, k)
            fs = extract_primitives(bt_s, cs_s, csc_s, anc_s, np_s, lv, un, lead, bag, mt, ms, tp, bg, klv)
            for name in f0:
                np.testing.assert_allclose(fs[name], f0[name], atol=1e-4, rtol=1e-4, err_msg=f"Failed D4 ({do_t},{k}) on {name}")


def test_eval_cyborg_blocks_test_seed_without_explicit_unlock():
    with pytest.raises(RuntimeError, match="TEST_SEED=42"):
        evaluate_cyborg_vs_hasty(master_seed=TEST_SEED, num_pairs=2, allow_test=False)


def test_final_rules_invariants_if_present():
    rules_path = Path(__file__).resolve().parent / "rules.py"
    if not rules_path.exists():
        pytest.skip("interp/rules.py not yet synthesized")

    import interp.rules as rules_mod

    # 1. Rule count <= 20
    assert 1 <= len(rules_mod.RULES) <= 20, f"Expected 1..20 rules, got {len(rules_mod.RULES)}"

    # 2. Every rule function <= 15 lines of source body (excluding docstring & blank lines)
    #    AND <= 15 total lines in its `def ...` block!
    src = rules_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    # Ban torch / sklearn / neural nets in rules.py
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod_name = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
            assert mod_name not in ("torch", "sklearn", "onnxruntime", "xgboost", "lightgbm"), (
                f"Forbidden ML import {mod_name} in rules.py"
            )

    func_nodes = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name, fn in rules_mod.RULES.items():
        node = func_nodes[fn.__name__]
        raw_lines = src.splitlines()[node.lineno - 1 : node.end_lineno]
        # Count non-blank lines (strict <= 15 lines total including def & return!)
        non_blank = [ln for ln in raw_lines if ln.strip() and not ln.strip().startswith("#")]
        # Exclude docstring if present
        doc = inspect.getdoc(fn)
        total_span = len(raw_lines)
        code_lines = len(non_blank) - (len(doc.splitlines()) if doc else 0)
        assert total_span <= 15, f"Rule {name} ({fn.__name__}) has {total_span} total lines (> 15)"
        assert code_lines <= 15, f"Rule {name} ({fn.__name__}) has {code_lines} code lines (> 15)"

    # 3. Every rule function must be strictly D4-symmetric (coordinate-free proof!)
    bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv = _sample_afterstates()
    ctx0 = rules_mod.build_rule_context(bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv)
    r0 = {name: fn(ctx0) for name, fn in rules_mod.RULES.items()}
    for do_t in (False, True):
        for k in range(4):
            bt_s, cs_s, csc_s, anc_s, np_s = _apply_d4(bt, cs, csc, anc, npm, do_t, k)
            ctxs = rules_mod.build_rule_context(bt_s, cs_s, csc_s, anc_s, np_s, lv, un, lead, bag, mt, ms, tp, bg, klv)
            for name, fn in rules_mod.RULES.items():
                np.testing.assert_allclose(
                    fn(ctxs), r0[name], atol=1e-4, rtol=1e-4, err_msg=f"Rule {name} violated D4 ({do_t},{k})"
                )


def test_final_rules_d4_symmetry_late_game_and_exchanges():
    """Verify D4 dihedral symmetry specifically on active late-game (PEG/EG) and exchange states."""
    import interp.rules as rules_mod

    bt, cs, csc, anc, npm, lv, un, lead, bag, mt, ms, tp, bg, klv = _sample_afterstates(seed=2_999_456, n_envs=16, plies=18)
    n = bt.shape[0]
    assert n >= 16
    # Construct diverse active slices covering exchanges (r13), Q-late (r14), PEG bag-empty/stick-1 (r15-r17), and EG (r18)
    bag_mod = bag.copy()
    mt_mod = mt.copy()
    tp_mod = tp.copy()
    lead_mod = lead.copy()
    lv_mod = lv.copy()
    un_mod = un.copy()

    # Slice 0: explicit exchanges on mid/late bag (exercises r13)
    mt_mod[0:4] = 1
    bag_mod[0:4] = np.array([10.0, 18.0, 30.0, 8.0], dtype=np.float32)
    tp_mod[0:4] = 4.0
    lead_mod[0:4] = np.array([-40.0, 25.0, -15.0, 50.0], dtype=np.float32)

    # Slice 1: PEG bag 1..7 emptying bag and sticking 1 (exercises r15, r16, r17, r03_peg)
    mt_mod[4:10] = 0
    bag_mod[4:10] = np.array([3.0, 4.0, 5.0, 2.0, 6.0, 7.0], dtype=np.float32)
    tp_mod[4:10] = np.array([3.0, 3.0, 5.0, 1.0, 5.0, 7.0], dtype=np.float32)
    lead_mod[4:10] = np.array([30.0, -25.0, 45.0, 20.0, -35.0, 15.0], dtype=np.float32)
    lv_mod[4:10, 17] = 1  # Q in leave to exercise r14/r15 scarcity
    un_mod[4:10, 21] = 0  # no unseen U

    # Slice 2: Exact endgame bag == 0 (exercises r18)
    mt_mod[10:16] = 0
    bag_mod[10:16] = 0.0
    lv_mod[10:12, :] = 0  # go-out moves
    un_mod[10:16, 17] = 1  # unseen Q in opponent rack for stranding

    ctx0 = rules_mod.build_rule_context(bt, cs, csc, anc, npm, lv_mod, un_mod, lead_mod, bag_mod, mt_mod, ms, tp_mod, bg, klv)
    r0 = {name: fn(ctx0) for name, fn in rules_mod.RULES.items()}

    # Confirm the late/exchange rules are genuinely non-zero on this test batch
    for must_fire in ("r13_exchange", "r14_q_scarcity", "r15_peg_empty", "r16_peg_stick1", "r17_peg_tempo", "r18_eg_stranding"):
        assert np.any(np.abs(r0[must_fire]) > 1e-4), f"Expected {must_fire} to be non-zero on late/exchange batch"

    for do_t in (False, True):
        for k in range(4):
            bt_s, cs_s, csc_s, anc_s, np_s = _apply_d4(bt, cs, csc, anc, npm, do_t, k)
            ctxs = rules_mod.build_rule_context(bt_s, cs_s, csc_s, anc_s, np_s, lv_mod, un_mod, lead_mod, bag_mod, mt_mod, ms, tp_mod, bg, klv)
            for name, fn in rules_mod.RULES.items():
                np.testing.assert_allclose(
                    fn(ctxs), r0[name], atol=1e-4, rtol=1e-4, err_msg=f"Late/exch rule {name} violated D4 ({do_t},{k})"
                )
