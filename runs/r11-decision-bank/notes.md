# r11-decision-bank

**Hypothesis:** Use a high-precision CRN root-decision bank (`128` independent `VAL` games, `seed 130_000..130_127`, `227` independent roots: `121` midgame `bag 15..75`, `106` late `bag 3..14`, identical `det_seed` & `Belief v2` posterior, fresh unbiased CRN adjudication on all flips) to isolate and combine Rung 11 speed levers (`A2`, `C1`, `B1`) at `~1 bps` midgame SE.

**Result (`runs/r11-decision-bank/bank.json`):**
- **Midgame (`n=121`):**
  - `a2_k32 / k48 / k64`: `0/121` flips (`0.0%`, `+0.00 ± 0.00 bps`).
  - `c1_1bps`: `1/121` flip (`+0.15 ± 0.30 bps`); `c1_2bps`: `2/121` flips (`+0.07 ± 0.34 bps`).
  - `b1b_ok2` (`opp_as_k=2`): `3/121` flips (`-0.27 ± 0.78 bps`).
  - `combo_safe` / `combo_fast`: `5/121` flips (`-0.20 ± 0.85 bps`).
- **Late (`n=106`):**
  - `a2_k64` dominated `k32/k48`: `3/106` flips (`-0.66 ± 7.09 bps`) vs `5/106` (`-3.12`) and `9/106` (`-0.90`).
  - `b1a_lk4` (`late_rollout_as_k=4`): `9/106` flips (`+3.50 ± 14.72 bps`).
  - `combo_fast`: `14/106` flips (`+15.29 ± 15.52 bps`).
- **Note on timing:** `base` ran first per root (warmup-biased); steady-state speedups measured separately on 6 full games (`p50: 1.67s -> 0.83s [2.01×]`, `mid: 2.02s -> 0.94s [2.15×]`, `late: 25.72s -> 16.08s [1.60×]`, `mean: 8.70s -> 4.78s [1.82×]`).

**Decision:** Freeze `R11-Fast` (`A0 + CUDA overlap + A2 K=64 + C1 EOC 2.0 bps + B1 opp_as_k=2 + B1 late_rollout_as_k=4`) and confirm via pre-registered 512-pair full-game `VAL` H2H against TEST-anchored `v1.1 + R10`.
