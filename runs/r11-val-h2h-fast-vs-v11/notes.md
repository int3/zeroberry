# r11-val-h2h-fast-vs-v11

**Hypothesis:** Confirm non-inferiority and realized speedup of our frozen Pareto-optimal **`R11-Fast`** preset (`A0` exact deterministic sparse `Q` + CUDA EG/GPU overlap + `A2` frozen-trunk `CoarseQHead ce_top1_nlv8 K=64` + `C1` midgame EB EOC `2.0 bps` + `B1` `opp_as_k=2, late_rollout_as_k=4`) vs. TEST-anchored `v1.1 + R10` across `512` full-game pairs (`1,024` full games, `peg_prefix=0`, fresh unused `VAL offset = 20000`, zero peeking).

**Result (`runs/r11-val-h2h-fast-vs-v11/eval.json`, `5,079.2 s` on 8×H100, 32 workers):**
- **Win Rate:** **`49.85% ± 1.43%`** (`z = -0.20`) — exact statistical parity!
- **Spread:** **`+0.80 ± 2.35 pts`** (`z = +0.67`), **Bag-0 Mean Lead:** **`+0.89 pts`** (`50.29%` lead frac).
- **H100 Move Latency (32w load, vs. `B` which already has `A0 + CUDA overlap`):**
  - `p50`: **`1,840 ms → 1,108 ms`** (**`1.66×` incremental p50 speedup** on top of `A0 + CUDA overlap`; **`2.01×` steady-state p50 / `2.15×` midgame / `1.82×` overall mean** in 6-game isolated profile).
  - `mean`: `5,941 ms → 5,315 ms`.

**Decision:** **ACCEPTED.** Promotes `R11-Fast` as the new speed-optimized zero-regression Rung 11 baseline ahead of Rung 12 strength work.
