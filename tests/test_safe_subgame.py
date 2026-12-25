"""Unit tests for Rung 18 Gift-Constrained Safe Subgame Solving primitives."""

from __future__ import annotations

import numpy as np

from zeroberry._lib import ALPHABET_SIZE
from zeroberry.safe_subgame import (
    bag1_worlds_to_leave_matrix,
    bag2_worlds_to_leave_matrix,
    eval_signed_gadget_score,
    local_safety_violation,
    log_rack_leave_jacobian,
    solve_maxmargin_lp,
    solve_safe_best_response_lp,
    solve_signed_gadget_lp,
)


def test_safe_lp_theorem_exact_and_mixed_recovery():
    """Verify LP satisfies every constraint, finds mixed strategy when pure fails, and duals bind."""
    # Two types L0 (rational fish, g=0.0) and L1 (non-fish blunder, g=0.20).
    # Blueprint m0 gets [0.50, 0.70]; counterplay m1 gets [0.80, 0.30] (loses 0.40 > g=0.20 on L1!).
    # Mixing 0.5*m0 + 0.5*m1 gets [0.65, 0.50], which satisfies 0.50 >= 0.70 - 0.20 = 0.50!
    M_bar = np.array([
        [0.50, 0.70],
        [0.80, 0.30],
    ], dtype=np.float64)
    x0 = np.array([1.0, 0.0])
    p_inf = np.array([0.90, 0.10])
    g = np.array([0.00, 0.20])

    res_mix = solve_safe_best_response_lp(M_bar, p_inf, x0, g, pure_only=False)
    assert res_mix.status == "ok"
    assert res_mix.is_mixed
    assert np.allclose(res_mix.x, [0.5, 0.5], atol=1e-6)
    assert res_mix.max_violation <= 1e-8
    assert res_mix.safe_exploit_capacity > 0.10
    # Constraint L1 binds, L0 does not
    assert res_mix.dual_lambda[1] > 0.0
    assert res_mix.dual_lambda[0] < 1e-8

    # Pure restriction cannot play m1 (violates L1 by 0.20), so stays at m0
    res_pure = solve_safe_best_response_lp(M_bar, p_inf, x0, g, pure_only=True)
    assert res_pure.status == "pure_ok"
    assert not res_pure.is_mixed
    assert np.allclose(res_pure.x, [1.0, 0.0], atol=1e-9)
    assert res_pure.max_violation <= 1e-9

    # Argmax of mixed strategy breaks safety if we pick m1!
    w_viol, max_viol = local_safety_violation(M_bar, np.array([0.0, 1.0]), x0, g, np.array([0.5, 0.5]))
    assert abs(max_viol - 0.20) < 1e-9 and w_viol > 0.09


def test_safe_lp_zero_gift_pareto_and_random_feasibility():
    """Random payoff matrices: blueprint is always feasible and LP never violates constraints."""
    rng = np.random.default_rng(1801)
    for _ in range(30):
        n_m = int(rng.integers(3, 18))
        n_u = int(rng.integers(4, 36))
        M_bar = rng.uniform(0.0, 1.0, size=(n_m, n_u))
        p_hg = rng.dirichlet(np.ones(n_u))
        p_inf = rng.dirichlet(np.full(n_u, 0.3))
        b0 = int(np.argmax(M_bar @ p_hg))
        x0 = np.zeros(n_m); x0[b0] = 1.0
        g = rng.exponential(0.08, size=n_u)
        g[rng.random(n_u) < 0.25] = 0.0

        res = solve_safe_best_response_lp(M_bar, p_inf, x0, g)
        assert res.status == "ok"
        assert res.max_violation <= 1e-7
        assert res.obj_wp >= res.blueprint_obj_wp - 1e-9

        # Zero-gift Pareto check
        res0 = solve_safe_best_response_lp(M_bar, p_inf, x0, np.zeros(n_u))
        assert res0.max_violation <= 1e-7
        assert np.all((res0.x @ M_bar) >= (x0 @ M_bar) - 1e-7)

        # Maxmargin control
        x_mm, t_mm = solve_maxmargin_lp(M_bar, x0, g)
        assert t_mm >= float(np.min(g)) - 1e-7
        assert np.all((x_mm @ M_bar) - (x0 @ M_bar) + g >= t_mm - 1e-7)


def test_bag1_leave_averaging_exact_identity():
    """Verify exact physical multiplicity identity: sum_L p_hg(L) Pr(bag=t | L) == u_t / 8."""
    unseen = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
    unseen[1] = 2  # A x2
    unseen[5] = 3  # E x3
    unseen[19] = 2  # S x2
    unseen[0] = 1  # ? x1 (sum = 8)
    u_letters = np.flatnonzero(unseen > 0).astype(np.uint8)
    p_bag_unif = unseen[u_letters].astype(np.float64) / 8.0

    rng = np.random.default_rng(1802)
    M_bag1 = rng.uniform(0.0, 1.0, size=(12, u_letters.size))
    for k_keep in (1, 2, 4, 6):
        uniq_lvs, M_bar, p_hg, W = bag1_worlds_to_leave_matrix(M_bag1, u_letters, unseen, k_keep)
        assert np.allclose(W.sum(axis=0), 1.0, atol=1e-12)
        assert np.allclose(W @ p_hg, p_bag_unif, atol=1e-12)
        assert np.allclose(M_bar @ p_hg, M_bag1 @ p_bag_unif, atol=1e-12)


def test_bag2_leave_averaging_exact_identity():
    """Verify exact physical multiplicity identity for bag == 2 (9 unseen tiles)."""
    unseen = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
    unseen[1] = 3  # A x3
    unseen[5] = 2  # E x2
    unseen[18] = 2  # R x2
    unseen[19] = 2  # S x2 (sum = 9)
    nz = np.flatnonzero(unseen > 0)
    t0s, t1s, ps = [], [], []
    for i, a in enumerate(nz):
        if unseen[a] >= 2:
            t0s.append(int(a)); t1s.append(int(a))
            ps.append(unseen[a] * (unseen[a] - 1) / 2.0 / 36.0)
        for b in nz[i + 1 :]:
            t0s.append(int(a)); t1s.append(int(b))
            ps.append(unseen[a] * unseen[b] / 36.0)
    t0 = np.array(t0s, dtype=np.uint8)
    t1 = np.array(t1s, dtype=np.uint8)
    p_pair_unif = np.array(ps, dtype=np.float64)
    assert abs(p_pair_unif.sum() - 1.0) < 1e-12

    rng = np.random.default_rng(1803)
    M_bag2 = rng.uniform(0.0, 1.0, size=(10, t0.size))
    for k_keep in (2, 5, 6):
        _, M_bar, p_hg, W = bag2_worlds_to_leave_matrix(M_bag2, t0, t1, unseen, k_keep)
        assert np.allclose(W.sum(axis=0), 1.0, atol=1e-12)
        assert np.allclose(W @ p_hg, p_pair_unif, atol=1e-12)
        assert np.allclose(M_bar @ p_hg, M_bag2 @ p_pair_unif, atol=1e-12)


def test_rack_leave_jacobian_exact():
    """Verify exact rack-space prior ratio on {2 E, 7 A}, placed=E, k=6."""
    unseen_after = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
    unseen_after[5] = 1
    unseen_after[1] = 7
    placed = np.zeros(ALPHABET_SIZE, dtype=np.uint8)
    placed[5] = 1
    lvs = np.zeros((2, ALPHABET_SIZE), dtype=np.uint8)
    lvs[0, 1] = 6  # AAAAAA -> rack EAAAAAA (C(2,1)C(7,6)=14)
    lvs[1, 1] = 5; lvs[1, 5] = 1  # EAAAAA -> rack EEAAAAA (C(2,2)C(7,5)=21)
    from zeroberry.rack_infer import log_hypergeom_leaves
    lp = log_hypergeom_leaves(lvs, unseen_after, 6) + log_rack_leave_jacobian(lvs, placed)
    p = np.exp(lp - lp.max()); p /= p.sum()
    assert abs(p[1] / p[0] - 1.5) < 1e-12


def test_signed_gadget_credit_funds_safe_exploitation():
    """Rational racks (s > 0) provide credits that legitimately fund safe exploitation where clipped LP fails."""
    # L0 (p=0.5): move a was strictly optimal by s=+0.15! Counterplay m1 gains +0.20 on L0 (credit = min(0.20, 0.15) = +0.15).
    # L1 (p=0.5): move a was a small gift s=-0.05 (g=0.05). Counterplay m1 loses -0.15 on L1 (debit = 0.15 - 0.05 = 0.10).
    # Net S(m1) = 0.5*(+0.15) + 0.5*(-0.10) = +0.025 > 0!
    # Clipped pointwise LP blocks pure m1 (loses 0.15 > 0.05 on L1), whereas Signed Gadget allows 100% pure m1!
    M_bar = np.array([
        [0.50, 0.70],
        [0.70, 0.55],
    ], dtype=np.float64)
    x0 = np.array([1.0, 0.0])
    p_hg = np.array([0.5, 0.5])
    p_inf = np.array([0.85, 0.15])
    s = np.array([+0.15, -0.05])

    # Clipped pointwise LP cannot play pure m1
    res_clip = solve_safe_best_response_lp(M_bar, p_inf, x0, np.maximum(-s, 0.0), pure_only=True)
    assert np.allclose(res_clip.x, [1.0, 0.0])

    # Signed gadget Policy A (Pure Maximin, NO belief net!) finds the optimal mix [0.25, 0.75]:
    # D = [+0.15, -0.1125] hits full +0.15 credit cap on L0 while cutting L1 debit to 0.0625 -> S = +0.04375!
    res_a = solve_signed_gadget_lp(M_bar, x0, s, p_hg, mode="maximin")
    assert res_a.status == "ok"
    assert np.allclose(res_a.x, [0.25, 0.75], atol=1e-6)
    assert abs(res_a.gadget_score - 0.04375) < 1e-8
    assert abs(res_a.credit_sum - 0.075) < 1e-8
    assert abs(res_a.debit_sum - 0.03125) < 1e-8

    # Signed gadget Policy B (Safe Exploit, both mixed & pure!) allows 100% pure m1 (S = +0.025 >= 0)!
    res_b_mix = solve_signed_gadget_lp(M_bar, x0, s, p_hg, p_inf=p_inf, mode="safe_exploit", pure_only=False)
    assert np.allclose(res_b_mix.x, [0.0, 1.0], atol=1e-6)
    assert abs(res_b_mix.gadget_score - 0.025) < 1e-8
    res_b = solve_signed_gadget_lp(M_bar, x0, s, p_hg, p_inf=p_inf, mode="safe_exploit", pure_only=True)
    assert np.allclose(res_b.x, [0.0, 1.0], atol=1e-9)
    assert abs(res_b.gadget_score - 0.025) < 1e-8


def test_signed_gadget_all_gifted_reduces_to_pointwise():
    """When all s <= 0 (all-gifted), S(x) >= 0 holds iff D >= -g on every leaf with p_hg > 0."""
    rng = np.random.default_rng(1804)
    M_bar = rng.uniform(0.0, 1.0, size=(8, 12))
    p_hg = rng.dirichlet(np.ones(12))
    p_inf = rng.dirichlet(np.full(12, 0.4))
    b0 = int(np.argmax(M_bar @ p_hg))
    x0 = np.zeros(8); x0[b0] = 1.0
    g = rng.exponential(0.06, size=12)
    s = -g  # all <= 0

    res_pw = solve_safe_best_response_lp(M_bar, p_inf, x0, g)
    res_sg = solve_signed_gadget_lp(M_bar, x0, s, p_hg, p_inf=p_inf, mode="safe_exploit")
    assert abs(res_pw.obj_wp - res_sg.obj_wp) < 1e-6
    assert res_sg.gadget_score >= -1e-7
