# r9-0c-position-bank-audit (Step 9.0 Frozen Position Bank & Search-Error Decomposition)

- **Dataset:** `1,152` stratified positions (`288` each in `bag >= 35`, `15..34`, `8..14`, `3..7`; `288` distinct games/bucket; fresh disjoint `VAL_SEED=100_000`, `seed_offset=20000`) collected via `scripts/r9_position_bank_audit.py` on 8× H100 (`48` compiled workers, `57.5 min`).
- **Instrument:** Exact `Z4a` Stage 1/2/3 split-half traces on **two strictly independent** `Belief v2` `1,024`-particle pools, exact C-dealt `(opp_rack, my_rack_after)` capture for `CachedVLeaf-10L` per-world CV, paired single-swap controls (`AS10-10L` leaf, `Belief OFF`, `Belief v2 @ 0.92`), and `128w` (`64+64` split A/B) true-rack 4-ply/EG reference.
- **Rung 9A (`mu_b` Anchor) — KILLED by pre-registered offline kill-gate:**
  - `fresh_vleaf_shift` slope = `0.512 [0.286, 0.715]`, `r = 0.202`, `std = 0.0061` → unit coefficient `1.0` overshoots `2×` and **increases** $\tau^2$ (`bag >= 35`: `0.0085 → 0.0087`; `bag 15..34`: `0.0158 → 0.0158`; Stage 3: `0.0084 → 0.0087`, `0.0150 → 0.0154`), hurting `bag 15..34` regret `-0.056 [-0.121, -0.006] pp`. Even oracle $\gamma = 0.50$ trims midgame $\tau^2$ by only `3.7%`.
  - Per-world `CachedVLeaf-10L` CV on exact C-dealt Stage-2 worlds: `mean r = 0.309` (`median = 0.337`, `R² = 0.126` → `~1.14×` effective worlds, flat decision regret `+0.083 [-0.083, +0.311] pp`).
- **Belief-ON Split-Half $\tau(b)$ & Fine Curve (proves early-game floor!):**
  - Stage 2: `(0.0085, 0.0158, 0.0371, 0.0733)` vs shipped `v1.0` `(0.0098, 0.0176, 0.0341, 0.0861)`.
  - Fine per-bag curve: `3..4: 0.0977`, `5..7: 0.0655`, `8..10: 0.0359`, `11..14: 0.0375`, `15..21: 0.0194`, `22..34: 0.0149`, `51..65: 0.0087`, `66..86: 0.0086` — proves flat floor `~0.0086` for `bag >= 50`!
  - Offline $\kappa$ (4-ply cross-mode / 2-ply split-half): `0.72..1.05` (S2), `1.02..1.50` (S3) → zero systematic 2-ply bias inflation. `0.01/R` floor binds `24.0%` of pairs with `0.000 pp` decision-regret impact.
- **Rung 9B Hygiene Checks:**
  - `Belief v2 @ 0.92` vs `1.00`: marginal L2 `+0.0024 [-0.0023, +0.0070]`, Stage-2 regret `-0.075 [-0.394, +0.225] pp` → retain `scale = 1.00`.
  - Non-circular linear public-history probe (`H0..H3`) on true-rack residual: `H1/H2/H3` all overfit `H0` (`+5.9..+13.2 ×1e-4` CV MSE).
- **Search-Error Decomposition (`128w` true-rack Ref A+B, game-clustered 95% CIs):**
  - `Q11-S` top-24 recall loss: `0.007 pp` (zero). Stage-1 pruning loss (`Best_in_S2_surv`): `0.428 pp` overall.
  - `Z4a_full` vs `AS12_ens3TTA`: `+0.591 [-0.069, +1.285] pp` overall; **`bag 8..14`: `+1.790 [+0.946, +2.772] pp`** (`Stage 3` `320w` vs `Stage 2` `160w`: **`+0.688 [+0.131, +1.293] pp`**; `S3 NO-POOL vs POOL`: **`-0.464 [-0.878, -0.110] pp`**!).
  - Single-pass `AS12_ens3TTA` vs `AS10_single` (midgame): `+0.209 [+0.008, +0.465] pp` (`+0.442 pp` in `bag 15..34`), whereas Stage-2 leaf-only swap `AS12-a` vs `AS10-10L` (fixed `AS12` root) was `-0.017 [-0.105, +0.057] pp`.
