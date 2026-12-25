"""Zero-prior Gift-Constrained Safe Subgame Solving primitives (Rung 18).

Implements Candidate 1 (Safe Best Response / Safe Opponent-Exploitation Subgame Refinement):

    max_{x in Delta(M)}  sum_L p_inf(L) * M_bar[x, L]
    subject to           M_bar[x, L] >= M_bar[x0, L] - g(L)   for all L

where:
  - `M_bar[m, L]` is our expected win probability playing candidate `m` when the opponent's
    pre-move kept leave (information-set type) is `L` (integrating over post-move tile draws).
  - `x0` is the reference/blueprint continuation (guaranteed feasible whenever `g(L) >= 0`).
  - `g(L) >= 0` is a (lower bound on) the opponent's WP gift on the previous turn for type `L`.
  - `p_inf(L)` is a strictly zero-prior informed posterior (e.g., self-play `Belief v5`),
    used ONLY as the exploitation objective inside the safety constraints.

Zero mixing constants, zero beta grids, zero lapse simulators, zero human data.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linprog

from zeroberry._lib import ALPHABET_SIZE
from zeroberry.rack_infer import enumerate_multiset_leaves, log_hypergeom_leaves


@dataclass(frozen=True)
class SafeLPResult:
    """Result of solving a Gift-Constrained Safe Subgame LP."""

    x: np.ndarray                 # [M] float64 mixed (or one-hot) strategy over candidates
    obj_wp: float                 # E_{L ~ p_inf}[M_bar[x, L]]
    blueprint_obj_wp: float       # E_{L ~ p_inf}[M_bar[x0, L]]
    safe_exploit_capacity: float  # obj_wp - blueprint_obj_wp (>= 0 when feasible)
    dual_lambda: np.ndarray       # [U] float64 >= 0 dual shadow prices on binding constraints
    is_mixed: bool                # True if max(x) < 1 - 1e-6
    entropy_nats: float           # -sum x log x
    max_violation: float          # max_L [(M_bar[x0, L] - g(L)) - M_bar[x, L]]_+
    status: str                   # "ok" | "pure_ok" | "fallback_blueprint"


def _strategy_entropy(x: np.ndarray) -> float:
    p = x[x > 1e-12]
    if p.size <= 1:
        return 0.0
    return float(-np.sum(p * np.log(p)))


def _normalize_prob(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    a = np.maximum(a, 0.0)
    s = float(a.sum())
    if s <= 0.0 or not math.isfinite(s):
        return np.full(a.shape, 1.0 / max(1, a.size), dtype=np.float64)
    return a / s


def solve_safe_best_response_lp(
    M_bar: np.ndarray,
    p_inf: np.ndarray,
    x0: np.ndarray,
    g_vec: np.ndarray,
    *,
    pure_only: bool = False,
    tol: float = 1e-9,
) -> SafeLPResult:
    """Solve Candidate 1: max_{x in Delta(M)} p_inf^T M_bar[x] s.t. M_bar[x] >= M_bar[x0] - g.

    Args:
      M_bar: [M, U] float64 payoff matrix (our WP in [0, 1]).
      p_inf: [U] float64 informed posterior over opponent types L (sums to 1).
      x0: [M] float64 blueprint strategy (sums to 1); always feasible since g_vec >= 0.
      g_vec: [U] float64 non-negative gift vector (clipped at >= 0).
      pure_only: if True, restrict to pure moves satisfying the safety constraints.
      tol: feasibility tolerance for pure filtering / LP numerical noise.
    """
    M_mat = np.asarray(M_bar, dtype=np.float64)
    if M_mat.ndim != 2:
        raise ValueError(f"M_bar must be 2D [M, U], got shape {M_mat.shape}")
    n_m, n_u = M_mat.shape
    p = _normalize_prob(p_inf)
    if p.shape != (n_u,):
        raise ValueError(f"p_inf shape {p.shape} != ({n_u},)")
    x0_p = _normalize_prob(x0)
    if x0_p.shape != (n_m,):
        raise ValueError(f"x0 shape {x0_p.shape} != ({n_m},)")
    g = np.maximum(np.asarray(g_vec, dtype=np.float64).reshape(-1), 0.0)
    if g.shape != (n_u,):
        raise ValueError(f"g_vec shape {g.shape} != ({n_u},)")

    cand_ev = M_mat @ p                  # [M]
    m0_vals = x0_p @ M_mat               # [U]
    rhs_floor = m0_vals - g              # [U]
    bp_ev = float(x0_p @ cand_ev)

    if n_m <= 1:
        x_one = np.ones((n_m,), dtype=np.float64)
        return SafeLPResult(
            x=x_one,
            obj_wp=bp_ev,
            blueprint_obj_wp=bp_ev,
            safe_exploit_capacity=0.0,
            dual_lambda=np.zeros((n_u,), dtype=np.float64),
            is_mixed=False,
            entropy_nats=0.0,
            max_violation=0.0,
            status="ok",
        )

    if pure_only:
        # Minimum margin per candidate across all types L
        min_margins = np.min(M_mat - rhs_floor[None, :], axis=1)  # [M]
        safe_mask = min_margins >= -tol
        if not np.any(safe_mask):
            x_star = x0_p.copy()
            status = "fallback_blueprint"
        else:
            safe_idx = np.flatnonzero(safe_mask)
            best_i = int(safe_idx[int(np.argmax(cand_ev[safe_idx]))])
            if float(cand_ev[best_i]) + 1e-12 < bp_ev and float(np.max(x0_p)) > 1.0 - 1e-9:
                x_star = x0_p.copy()
            else:
                x_star = np.zeros((n_m,), dtype=np.float64)
                x_star[best_i] = 1.0
            status = "pure_ok"
        mx = x_star @ M_mat
        max_viol = float(np.max(np.maximum(rhs_floor - mx, 0.0)))
        ev = float(x_star @ cand_ev)
        return SafeLPResult(
            x=x_star,
            obj_wp=ev,
            blueprint_obj_wp=bp_ev,
            safe_exploit_capacity=max(0.0, ev - bp_ev),
            dual_lambda=np.zeros((n_u,), dtype=np.float64),
            is_mixed=bool(np.max(x_star) < 1.0 - 1e-6),
            entropy_nats=_strategy_entropy(x_star),
            max_violation=max_viol,
            status=status,
        )

    # Standard LP: min (-cand_ev)^T x  s.t.  (-M_mat^T) x <= -rhs_floor, sum(x) = 1, x >= 0
    A_ub = -M_mat.T
    b_ub = -rhs_floor
    A_eq = np.ones((1, n_m), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)
    res = linprog(
        c=-cand_ev,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )

    if (not res.success) or res.x is None:
        return SafeLPResult(
            x=x0_p.copy(),
            obj_wp=bp_ev,
            blueprint_obj_wp=bp_ev,
            safe_exploit_capacity=0.0,
            dual_lambda=np.zeros((n_u,), dtype=np.float64),
            is_mixed=bool(np.max(x0_p) < 1.0 - 1e-6),
            entropy_nats=_strategy_entropy(x0_p),
            max_violation=0.0,
            status="fallback_blueprint",
        )

    x_star = _normalize_prob(res.x)
    # Clean numerical dust (< 1e-10) if doing so does not increase violation beyond 1e-8
    if np.any((x_star > 0.0) & (x_star < 1e-10)):
        x_clean = _normalize_prob(np.where(x_star < 1e-10, 0.0, x_star))
        viol_clean = float(np.max(np.maximum(rhs_floor - (x_clean @ M_mat), 0.0)))
        if viol_clean <= 1e-8:
            x_star = x_clean

    mx = x_star @ M_mat
    max_viol = float(np.max(np.maximum(rhs_floor - mx, 0.0)))
    ev = float(x_star @ cand_ev)
    # Guard against degenerate numerical degradation below blueprint
    if ev + 1e-9 < bp_ev or max_viol > 1e-5:
        return SafeLPResult(
            x=x0_p.copy(),
            obj_wp=bp_ev,
            blueprint_obj_wp=bp_ev,
            safe_exploit_capacity=0.0,
            dual_lambda=np.zeros((n_u,), dtype=np.float64),
            is_mixed=bool(np.max(x0_p) < 1.0 - 1e-6),
            entropy_nats=_strategy_entropy(x0_p),
            max_violation=0.0,
            status="fallback_blueprint",
        )

    # For min c^T x s.t. A_ub x <= b_ub, HiGHS ineqlin.marginals <= 0; negate for lambda >= 0.
    if res.ineqlin is not None and res.ineqlin.marginals is not None:
        dual_lam = np.maximum(-np.asarray(res.ineqlin.marginals, dtype=np.float64), 0.0)
    else:
        dual_lam = np.zeros((n_u,), dtype=np.float64)

    return SafeLPResult(
        x=x_star,
        obj_wp=ev,
        blueprint_obj_wp=bp_ev,
        safe_exploit_capacity=max(0.0, ev - bp_ev),
        dual_lambda=dual_lam,
        is_mixed=bool(np.max(x_star) < 1.0 - 1e-6),
        entropy_nats=_strategy_entropy(x_star),
        max_violation=max_viol,
        status="ok",
    )


def solve_maxmargin_lp(
    M_bar: np.ndarray,
    x0: np.ndarray,
    g_vec: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Brown & Sandholm Maxmargin control: max_{x, t} t  s.t.  M_bar[x, L] - t >= M_bar[x0, L] - g(L)."""
    M_mat = np.asarray(M_bar, dtype=np.float64)
    n_m, n_u = M_mat.shape
    x0_p = _normalize_prob(x0)
    g = np.maximum(np.asarray(g_vec, dtype=np.float64).reshape(-1), 0.0)
    rhs_floor = (x0_p @ M_mat) - g

    # Variables z = [x_0, ..., x_{M-1}, t]
    c = np.zeros((n_m + 1,), dtype=np.float64)
    c[-1] = -1.0
    # -M_mat^T x + 1 * t <= -rhs_floor
    A_ub = np.empty((n_u, n_m + 1), dtype=np.float64)
    A_ub[:, :n_m] = -M_mat.T
    A_ub[:, -1] = 1.0
    b_ub = -rhs_floor
    A_eq = np.zeros((1, n_m + 1), dtype=np.float64)
    A_eq[0, :n_m] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * n_m + [(-2.0, 2.0)]
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if (not res.success) or res.x is None:
        return x0_p.copy(), float(np.min(g))
    return _normalize_prob(res.x[:n_m]), float(res.x[-1])


def sample_move_from_strategy(x: np.ndarray, rng: np.random.Generator) -> int:
    """Sample candidate index strictly according to mixed strategy `x` (preserving formal safety)."""
    p = _normalize_prob(x)
    if float(np.max(p)) >= 1.0 - 1e-9:
        return int(np.argmax(p))
    return int(rng.choice(p.size, p=p))


def log_rack_leave_jacobian(leaves: np.ndarray, placed_counts: np.ndarray) -> np.ndarray:
    """Log-Jacobian `sum_c log(l_c! / (l_c + p_c)!)` converting leave-space to rack-space hypergeom.

    Differs from `-sum_c log C(l_c + p_c, p_c)` by the leave-independent constant `-sum_c log(p_c!)`,
    which cancels identically upon normalization across candidate leaves `L`.
    """
    lv = np.asarray(leaves, dtype=np.int64)
    pc = np.asarray(placed_counts, dtype=np.int64).reshape(ALPHABET_SIZE)
    out = np.zeros((lv.shape[0],), dtype=np.float64)
    nz = np.flatnonzero(pc > 0)
    for c in nz:
        p_c = int(pc[c])
        l_c = lv[:, c]
        for k in range(1, p_c + 1):
            out -= np.log(l_c + k)
    return out


def bag1_worlds_to_leave_matrix(
    M_bag1: np.ndarray,
    u_letters: np.ndarray,
    unseen_after: np.ndarray,
    k_keep: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact physical-multiplicity leave-averaging map for `bag_after == 1` (`sum(unseen_after) == 8`).

    Returns:
      - `uniq_leaves`: `[U, 27]` uint8 all distinct kept leaves of size `k_keep`
      - `M_bar`: `[M, U]` float64 exact expected WP per `(candidate, kept_leave)`
      - `p_hg`: `[U]` float64 exact leave-space hypergeometric prior over `uniq_leaves`
      - `W_bag_given_leave`: `[n_u_letters, U]` float64 exact `Pr(bag_tile = u_letters[j] | L)`
    """
    u = np.asarray(unseen_after, dtype=np.int64).reshape(ALPHABET_SIZE)
    tot_u = int(u.sum())
    if tot_u <= k_keep or k_keep <= 0:
        raise ValueError(f"Invalid bag1 leave enumeration: sum(unseen)={tot_u}, k_keep={k_keep}")
    uniq_lvs = enumerate_multiset_leaves(u.astype(np.uint8), int(k_keep))
    log_p = log_hypergeom_leaves(uniq_lvs, u.astype(np.uint8), int(k_keep))
    p_hg = np.exp(log_p - float(np.max(log_p)))
    p_hg /= float(p_hg.sum())

    rem = u[None, :] - uniq_lvs.astype(np.int64)  # [U, 27]
    m_rem = float(tot_u - int(k_keep))
    ul = np.asarray(u_letters, dtype=np.int64).reshape(-1)
    W = rem[:, ul].T.astype(np.float64) / m_rem   # [n_u_letters, U]
    # Sanity: each column of W sums to 1.0
    M_mat = np.asarray(M_bag1, dtype=np.float64)
    M_bar = M_mat @ W                             # [M, U]
    return uniq_lvs, M_bar, p_hg, W


def bag2_worlds_to_leave_matrix(
    M_bag2_unord: np.ndarray,
    unord_t0: np.ndarray,
    unord_t1: np.ndarray,
    unseen_after: np.ndarray,
    k_keep: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact physical-multiplicity leave-averaging map for `bag_after == 2` (`sum(unseen_after) == 9`).

    `M_bag2_unord[m, j]` must be our expected WP for unordered bag pair `{unord_t0[j], unord_t1[j]}`
    (averaging the two draw orders `(t0, t1)` and `(t1, t0)` with equal weight 0.5 when `t0 != t1`).
    """
    u = np.asarray(unseen_after, dtype=np.int64).reshape(ALPHABET_SIZE)
    tot_u = int(u.sum())
    m_rem = tot_u - int(k_keep)
    if m_rem < 2 or k_keep <= 0:
        raise ValueError(f"Invalid bag2 leave enumeration: sum(unseen)={tot_u}, k_keep={k_keep}")
    uniq_lvs = enumerate_multiset_leaves(u.astype(np.uint8), int(k_keep))
    log_p = log_hypergeom_leaves(uniq_lvs, u.astype(np.uint8), int(k_keep))
    p_hg = np.exp(log_p - float(np.max(log_p)))
    p_hg /= float(p_hg.sum())

    rem = u[None, :] - uniq_lvs.astype(np.int64)  # [U, 27]
    t0 = np.asarray(unord_t0, dtype=np.int64).reshape(-1)
    t1 = np.asarray(unord_t1, dtype=np.int64).reshape(-1)
    denom = float(m_rem * (m_rem - 1)) / 2.0
    n_pairs = t0.size
    U = uniq_lvs.shape[0]
    W = np.zeros((n_pairs, U), dtype=np.float64)
    for j in range(n_pairs):
        a, b = int(t0[j]), int(t1[j])
        if a == b:
            c = rem[:, a]
            W[j] = (c * np.maximum(c - 1, 0)) / (2.0 * denom)
        else:
            W[j] = (rem[:, a] * rem[:, b]) / denom
    M_bar = np.asarray(M_bag2_unord, dtype=np.float64) @ W
    return uniq_lvs, M_bar, p_hg, W


def local_safety_violation(
    M_bar: np.ndarray,
    x: np.ndarray,
    x0: np.ndarray,
    g_vec: np.ndarray,
    p_prior: np.ndarray,
) -> tuple[float, float]:
    """Compute `(p_prior_weighted_violation, max_type_violation)` relative to `M_bar[x0] - g`."""
    M_mat = np.asarray(M_bar, dtype=np.float64)
    mx = _normalize_prob(x) @ M_mat
    m0 = _normalize_prob(x0) @ M_mat
    g = np.maximum(np.asarray(g_vec, dtype=np.float64).reshape(-1), 0.0)
    viol = np.maximum((m0 - g) - mx, 0.0)
    p = _normalize_prob(p_prior)
    return float(p @ viol), float(np.max(viol))


@dataclass(frozen=True)
class SignedGadgetResult:
    """Result of the zero-constant Signed-Margin Resolve Gadget LP."""

    x: np.ndarray               # [M] float64 mixed (or pure) strategy
    gadget_score: float         # S(x) = sum_L p_hg(L) * [min(D(x,L), s(L)) - min(0, s(L))]
    credit_sum: float           # sum_{s>0} p_hg(L) * max(0, min(D(x,L), s(L)))
    debit_sum: float            # sum_L p_hg(L) * max(0, min(0, s(L)) - min(D(x,L), s(L)))
    obj_wp: float               # E_{L ~ p_inf}[M_bar[x, L]] (or E_{p_hg} for pure maximin)
    blueprint_obj_wp: float     # E_{L ~ p_inf}[M_bar[x0, L]]
    safe_exploit_capacity: float
    is_mixed: bool
    entropy_nats: float
    status: str


def eval_signed_gadget_score(
    M_bar: np.ndarray,
    x: np.ndarray,
    x0: np.ndarray,
    signed_margin: np.ndarray,
    p_hg: np.ndarray,
) -> tuple[float, float, float]:
    """Evaluate exact `(S(x), credit_sum, debit_sum)` of the Resolve gadget game.

    `signed_margin[L] = Q_opp(L, a) - max_{a' != a} Q_opp(L, a')`:
      - `s > 0`: `a` was strictly optimal for `L` by margin `s` (provides credit up to `s`)
      - `s < 0`: `a` was a gift of `-s > 0` (debited only for losses beyond `-s`)
    """
    M_mat = np.asarray(M_bar, dtype=np.float64)
    p = _normalize_prob(p_hg)
    s = np.asarray(signed_margin, dtype=np.float64).reshape(-1)
    D = (_normalize_prob(x) - _normalize_prob(x0)) @ M_mat
    term = np.minimum(D, s) - np.minimum(0.0, s)
    score = float(p @ term)
    credit = float(p @ np.maximum(term, 0.0))
    debit = float(p @ np.maximum(-term, 0.0))
    return score, credit, debit


def solve_signed_gadget_lp(
    M_bar: np.ndarray,
    x0: np.ndarray,
    signed_margin: np.ndarray,
    p_hg: np.ndarray,
    *,
    p_inf: np.ndarray | None = None,
    mode: str = "safe_exploit",
    pure_only: bool = False,
    tol: float = 1e-9,
) -> SignedGadgetResult:
    """Solve the zero-constant Signed-Margin Resolve Gadget LP.

    Modes:
      - `"maximin"` (Policy A, ZERO belief net!): `argmax_{x in Delta(M)} S(x)`
      - `"safe_exploit"` (Policy B): `argmax_{x in Delta(M)} E_{p_inf}[M_bar[x]]  s.t.  S(x) >= 0`
    """
    M_mat = np.asarray(M_bar, dtype=np.float64)
    n_m, n_u = M_mat.shape
    x0_p = _normalize_prob(x0)
    p0 = _normalize_prob(p_hg)
    s = np.asarray(signed_margin, dtype=np.float64).reshape(-1)
    p_obj = p0 if p_inf is None else _normalize_prob(p_inf)

    m0_vals = x0_p @ M_mat            # [U]
    cand_ev = M_mat @ p_obj           # [M]
    bp_ev = float(x0_p @ cand_ev)
    base_floor = float(p0 @ np.minimum(0.0, s))  # <= 0

    if n_m <= 1:
        x_one = np.ones((n_m,), dtype=np.float64)
        sc, cr, db = eval_signed_gadget_score(M_mat, x_one, x0_p, s, p0)
        return SignedGadgetResult(x_one, sc, cr, db, bp_ev, bp_ev, 0.0, False, 0.0, "ok")

    if pure_only:
        best_i = int(np.argmax(x0_p))
        best_val = -1e18
        for m in range(n_m):
            xm = np.zeros((n_m,), dtype=np.float64); xm[m] = 1.0
            sc, _, _ = eval_signed_gadget_score(M_mat, xm, x0_p, s, p0)
            if mode == "maximin":
                if sc > best_val + tol:
                    best_val = sc; best_i = m
            else:
                if sc >= -tol and float(cand_ev[m]) > best_val + 1e-12:
                    best_val = float(cand_ev[m]); best_i = m
        x_star = np.zeros((n_m,), dtype=np.float64); x_star[best_i] = 1.0
        sc, cr, db = eval_signed_gadget_score(M_mat, x_star, x0_p, s, p0)
        if mode == "safe_exploit" and (sc < -1e-6 or float(x_star @ cand_ev) + 1e-12 < bp_ev):
            x_star = x0_p.copy()
            sc, cr, db = eval_signed_gadget_score(M_mat, x_star, x0_p, s, p0)
        ev = float(x_star @ cand_ev)
        return SignedGadgetResult(
            x=x_star, gadget_score=sc, credit_sum=cr, debit_sum=db,
            obj_wp=ev, blueprint_obj_wp=bp_ev, safe_exploit_capacity=max(0.0, ev - bp_ev),
            is_mixed=bool(np.max(x_star) < 1.0 - 1e-6), entropy_nats=_strategy_entropy(x_star),
            status="pure_ok",
        )

    # Variables: z = [x_0..x_{M-1}, u_0..u_{U-1}] where u_L <= D(x, L) = (M_bar[x,L] - m0[L]) and u_L <= s[L].
    # Note: u_L is bounded above by min(1.0, s[L]) and below by -2.0.
    n_vars = n_m + n_u
    # Constraints: u_L - sum_m M_mat[m, L] x_m <= -m0_vals[L]   for each L = 0..U-1
    # Use sparse CSC/COO-friendly numpy matrix (small: U <= 2000, M <= 48)
    from scipy import sparse

    # Build sparse A_ub:
    # Rows 0..U-1: -M_mat^T x + I u <= -m0_vals
    rows_m = np.repeat(np.arange(n_u, dtype=np.int32), n_m)
    cols_m = np.tile(np.arange(n_m, dtype=np.int32), n_u)
    vals_m = (-M_mat.T).reshape(-1)
    rows_u = np.arange(n_u, dtype=np.int32)
    cols_u = n_m + rows_u
    vals_u = np.ones((n_u,), dtype=np.float64)

    if mode == "maximin":
        A_ub = sparse.csc_matrix(
            (np.concatenate([vals_m, vals_u]), (np.concatenate([rows_m, rows_u]), np.concatenate([cols_m, cols_u]))),
            shape=(n_u, n_vars),
        )
        b_ub = -m0_vals
        c = np.zeros((n_vars,), dtype=np.float64)
        c[n_m:] = -p0
    elif mode == "safe_exploit":
        # Extra row U: -sum_L p0[L] u_L <= -base_floor  <=>  sum_L p0[L] u_L >= base_floor  <=>  S(x) >= 0
        rows_s = np.full((n_u,), n_u, dtype=np.int32)
        cols_s = n_m + np.arange(n_u, dtype=np.int32)
        vals_s = -p0
        A_ub = sparse.csc_matrix(
            (
                np.concatenate([vals_m, vals_u, vals_s]),
                (np.concatenate([rows_m, rows_u, rows_s]), np.concatenate([cols_m, cols_u, cols_s])),
            ),
            shape=(n_u + 1, n_vars),
        )
        b_ub = np.concatenate([-m0_vals, np.array([-base_floor], dtype=np.float64)])
        c = np.zeros((n_vars,), dtype=np.float64)
        c[:n_m] = -cand_ev
    else:
        raise ValueError(f"Unknown signed gadget mode: {mode}")

    A_eq = sparse.csc_matrix(
        (np.ones((n_m,), dtype=np.float64), (np.zeros((n_m,), dtype=np.int32), np.arange(n_m, dtype=np.int32))),
        shape=(1, n_vars),
    )
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * n_m + [(-2.0, float(min(1.0, float(s[l])))) for l in range(n_u)]

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if (not res.success) or res.x is None:
        sc, cr, db = eval_signed_gadget_score(M_mat, x0_p, x0_p, s, p0)
        return SignedGadgetResult(x0_p.copy(), sc, cr, db, bp_ev, bp_ev, 0.0, False, 0.0, "fallback_blueprint")

    x_star = _normalize_prob(res.x[:n_m])
    sc, cr, db = eval_signed_gadget_score(M_mat, x_star, x0_p, s, p0)
    ev = float(x_star @ cand_ev)
    if (mode == "safe_exploit" and (sc < -1e-5 or ev + 1e-9 < bp_ev)) or (mode == "maximin" and sc < -1e-7):
        x_star = x0_p.copy()
        sc, cr, db = eval_signed_gadget_score(M_mat, x_star, x0_p, s, p0)
        ev = bp_ev
        status = "fallback_blueprint"
    else:
        status = "ok"

    return SignedGadgetResult(
        x=x_star,
        gadget_score=sc,
        credit_sum=cr,
        debit_sum=db,
        obj_wp=ev,
        blueprint_obj_wp=bp_ev,
        safe_exploit_capacity=max(0.0, ev - bp_ev),
        is_mixed=bool(np.max(x_star) < 1.0 - 1e-6),
        entropy_nats=_strategy_entropy(x_star),
        status=status,
    )
