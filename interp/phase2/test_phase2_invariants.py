"""Unit tests for Phase 2 compact rules (a02, a01b, r19, r20):
  1. Exact 8-way D_4 dihedral board symmetry (rotations + reflections)
  2. Strict <= 15 source-line budget per rule (matching Phase 1 discipline)
  3. Zero-leak / exact algebraic behavior of r19_excess_duplicate_risk & r20_blank_saturation
"""

from __future__ import annotations

import inspect

import numpy as np

from zeroberry._lib import ALPHABET_SIZE, BOARD_DIM
from zeroberry.env import GameContext
from zeroberry.models.qnet import encode_bonus_types
from interp.phase2.stage2_alien_rules import build_alien_context
from interp.phase2.stage3d_cyborg19_20 import PHASE2_RULES, TILE_DIST_NORM


def _d4_transform(arr2d: np.ndarray, k: int) -> np.ndarray:
    out = np.rot90(arr2d, k % 4)
    if k >= 4:
        out = np.fliplr(out)
    return out


def test_phase2_rule_line_counts():
    for name, fn in PHASE2_RULES.items():
        n_lines = len(inspect.getsource(fn).splitlines())
        assert n_lines <= 15, f"{name} exceeds 15 lines ({n_lines})"


def test_phase2_rules_exact_d4_symmetry():
    rng = np.random.default_rng(12345)
    n = 12
    with GameContext() as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    bt = rng.integers(0, ALPHABET_SIZE, size=(n, BOARD_DIM, BOARD_DIM), dtype=np.uint8)
    bt[rng.random(bt.shape) < 0.72] = 0
    cs = rng.integers(0, 1 << 27, size=(n, BOARD_DIM, BOARD_DIM, 2), dtype=np.uint32)
    csc = rng.integers(0, 40, size=(n, BOARD_DIM, BOARD_DIM, 2), dtype=np.int16)
    anc = (rng.random((n, BOARD_DIM, BOARD_DIM, 2)) < 0.15).astype(np.uint8)
    npm = (rng.random((n, BOARD_DIM, BOARD_DIM)) < 0.03).astype(np.uint8)
    lv = np.zeros((n, ALPHABET_SIZE), dtype=np.uint8)
    for i in range(n):
        for l in rng.integers(0, ALPHABET_SIZE, size=4):
            lv[i, l] += 1
    un = rng.integers(0, 6, size=(n, ALPHABET_SIZE), dtype=np.uint8)
    lead = rng.uniform(-60, 60, size=n).astype(np.float32)
    bag = np.array([0, 3, 6, 8, 10, 12, 15, 20, 30, 45, 60, 75], dtype=np.float32)
    mt = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.uint8)
    sc = rng.integers(0, 80, size=n).astype(np.float32)
    tp = np.array([4, 3, 2, 5, 6, 3, 4, 3, 7, 4, 2, 5], dtype=np.float32)
    bg = (tp == 7).astype(np.uint8)
    klv = rng.uniform(-15, 25, size=n).astype(np.float32)

    def _eval_k(k: int):
        bt_k = np.stack([_d4_transform(bt[i], k) for i in range(n)]).reshape(n, -1)
        npm_k = np.stack([_d4_transform(npm[i], k) for i in range(n)]).reshape(n, -1)
        swap_dir = (k % 2 == 1)
        cs_k = np.zeros_like(cs)
        csc_k = np.zeros_like(csc)
        anc_k = np.zeros_like(anc)
        for i in range(n):
            for d in (0, 1):
                dst_d = (1 - d) if swap_dir else d
                cs_k[i, :, :, dst_d] = _d4_transform(cs[i, :, :, d], k)
                csc_k[i, :, :, dst_d] = _d4_transform(csc[i, :, :, d], k)
                anc_k[i, :, :, dst_d] = _d4_transform(anc[i, :, :, d], k)
        actx = build_alien_context(
            bt_k, cs_k.reshape(n, 225, 2), csc_k.reshape(n, 225, 2),
            anc_k.reshape(n, 225, 2), npm_k, lv, un, lead, bag, mt, sc, tp, bg,
            klv2_leave=klv, bonus_types=bonus_types,
        )
        return {rn: fn(actx) for rn, fn in PHASE2_RULES.items()}

    ref = _eval_k(0)
    for k in range(1, 8):
        cur = _eval_k(k)
        for rn in PHASE2_RULES:
            assert np.allclose(ref[rn], cur[rn], atol=1e-4), f"D_4 symmetry failed for {rn} at k={k}"


def test_r19_and_r20_algebraic_identities():
    """Verify r19 is identically 0 at exact normal tile distribution, positive when unseen dupes
    are over-represented, and negative when exhausted (before multiplying by w19 ~ -7.0)."""
    with GameContext() as ctx:
        bonus_types = encode_bonus_types(ctx.letter_mult, ctx.word_mult)
    # 3 states: [normal 100-tile pool, I-rich pool (4/20=20% I), I-exhausted pool (0/20 I)]
    n = 3
    bt = np.zeros((n, 225), dtype=np.uint8)
    cs = np.zeros((n, 225, 2), dtype=np.uint32)
    csc = np.zeros((n, 225, 2), dtype=np.int16)
    anc = np.zeros((n, 225, 2), dtype=np.uint8)
    npm = np.zeros((n, 225), dtype=np.uint8)
    lv = np.zeros((n, ALPHABET_SIZE), dtype=np.uint8)
    lv[:, 9] = 1  # keep 1 'I'
    lv[2, 0] = 1  # also hold a blank in state 2
    un = np.zeros((n, ALPHABET_SIZE), dtype=np.uint8)
    un[0] = (TILE_DIST_NORM * 100.0).astype(np.uint8)
    un[1, 9] = 4; un[1, 1] = 16  # 20 total, p(I)=0.20 vs normal 0.09
    un[2, 9] = 0; un[2, 0] = 1; un[2, 1] = 19  # 20 total, p(I)=0.00, p(?)=0.05

    actx = build_alien_context(
        bt, cs, csc, anc, npm, lv, un,
        np.zeros(n, dtype=np.float32),
        np.array([50.0, 20.0, 20.0], dtype=np.float32),
        np.zeros(n, dtype=np.uint8),
        np.zeros(n, dtype=np.float32),
        np.array([5.0, 5.0, 5.0], dtype=np.float32),
        np.zeros(n, dtype=np.uint8),
        klv2_leave=np.zeros(n, dtype=np.float32),
        bonus_types=bonus_types,
    )
    r19 = PHASE2_RULES["r19_excess_duplicate_risk"](actx)
    r20 = PHASE2_RULES["r20_blank_saturation"](actx)
    assert abs(r19[0]) < 1e-5, f"Expected 0 at normal dist, got {r19[0]}"
    assert abs(r19[1] - 5.0 * (0.20 - 0.09)) < 1e-4, f"Expected +0.55, got {r19[1]}"
    assert abs(r19[2] - 5.0 * (0.00 - 0.09)) < 1e-4, f"Expected -0.45, got {r19[2]}"
    assert r20[0] == 0.0 and r20[1] == 0.0 and abs(r20[2] - 5.0 * 0.05) < 1e-4
