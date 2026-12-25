# r18-step1-exact-diag

- **Hypothesis:** Test whether single-rack safe subgame exploitation (`max_x p_inf^T M_bar[x]` s.t. `M_bar[x] >= M_bar[x0] - g(L)` for every opponent leave `L`) can exploit opponent moves safely without hand-picked lapse constants.
- **Result:**
  - Exact gift calibration (`n=48` natural `bag 2->1` VAL turns, ~1,200 pairs): exact mean gift `g_exact = 3.95%`; Fable's `g_split_q_as = 2.36%` (`bias -1.59%`, `MAE 3.27%`, `r=0.604`, `over>5% = 5.2%` — conservative).
  - Exact noise-free `bag == 1` safe exploitation capacity (`n=96` non-decided VAL turns; `10` contested): pointwise clipped gift LP retained **`0.0%` pure capacity** (`0/96` flips) and only **`10.8%` (`v5`) / `1.3%` (`v1.4`) mixed capacity**.
  - On `ALLETEN` (`U=1,201`, `R=16`), pointwise gift LP collapsed `100%` to `B6.ALLEE` due to `+50..69%` single-rack MC swings.
- **Diagnosed mechanism:** At a single realized rack $H$, binary `0/1` (`33–50%`) per-rack WP swings dwarf `2–5%` opponent gifts, collapsing pointwise single-rack safe LP back to `A_unif`.
