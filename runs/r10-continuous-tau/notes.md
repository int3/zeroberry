# Rung 10 Pillar 2: Continuous $\tau(b)$ 5-Fold CV & Independent `VAL` Decision-Regret Bank

- **Hypothesis:** Replacing the 4 self-play $\tau(b)$ buckets (`M2_frozen`: `[0.0098, 0.0176, 0.0341, 0.0861]`) with a principled continuous $\tau(b)$ or $p_0$-scaled $\tau(b, p_0)$ calibrated under deterministic `MovegenBudget` + Belief ON improves held-out shrinkage accuracy and move decisions.
- **Result (`16,363` split-half rows across `632` `TRAIN` games; `200`-game / `3,396`-turn `VAL` decision bank):**
  - Pure 1D continuous models (`M3_3reg_pl`, `M4_3reg_spline`, `M5_3reg_iso`, `M6_3reg_eb`) failed to beat `M2_4buckets` on 5-fold game-grouped CV (`+0.017` to `+0.233 × 1e-4`) or `M2_frozen` on the `VAL` decision bank (`-0.55*` to `+0.03 bps/turn`).
  - Bernoulli $p_0$-scaling (`M7_sqrtp0x_M5_3reg_iso`) won squared split-half CV (`-0.370 [-0.643, -0.110]* × 1e-4`) but trended negative on real move flips (`-0.78 [-2.00, +0.31] bps/turn`).
  - Stage 2 vs. Stage 3 $\tau$ matched to 4 decimals (`0.0175 vs 0.0175`, `0.0089 vs 0.0089`); Belief ON raised $\tau$ ~`+10%` on `bag 3..7` and `35..86`, but refitting (`M2_4buckets`) changed only `0.71%` of moves (`-0.35 bps/turn`).
- **Diagnosed cause:** `bag 7|8` (`late_peg_all_legal`, `4.8×` $\tau^2$ jump) and `bag 14|15` (`terminal+EG` vs `2-ply`) are discrete regime jumps; `M7_sqrtp0x` under-shrunk biased 2-ply rollouts at `p0 ≈ 0.50` (`-0.58%/flip`) and over-shrunk rescue plays at extreme `p0` (`-0.26%/flip`). Keep `M2_frozen`.
