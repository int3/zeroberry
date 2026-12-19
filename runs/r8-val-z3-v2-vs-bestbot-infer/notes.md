# r8-val-z3-v2-vs-bestbot-infer

- **Config:** `R8-Z3` (`Z3_ro4L_minbag3_k4_lk8`: 100% frozen `v1.0` `M=18/6/3`, `R=128/256/384`, `Q11-S`, `AS12-10L` leaves (`leaf_fast_single=True`), `adaptive_halve_z=2.0`, `rollout_as=4L160` (`min_bag=3`, `opp_as_k=4`, `late_rollout_as_k=8`), exact `bag 1/2`, `Belief v2`).
- **M4 Mini Latency (32g profile):** `mean = 27.22 s [25.06, 29.70]`, `p50 = 28.02 s [25.12, 30.57]`, `p90 = 56.06 s` (`3.2×` faster p50, `2.56×` faster mean than `v1.0`).
- **Result (`VAL_SEED=100000`, `offset=0`, `1,024` pairs = `2,048` games vs. uncapped `MacondoZig v1.0.2 bestbot-infer`, `trunc = 0 / 17,062`):**
  - **Win Rate:** `51.44% ± 1.70% (+1.66σ)`
  - **Spread:** `+1.82 ± 2.95 pts (+1.21σ)` (`median = +4.0 pts`)
  - **Endgame / late:** `close(<=10) = 55.1% (175g)`, `bag0_lead = 50.9% (+3.5 pts)`
  - **H100 latency (`64w`):** `8.74 s` mean / `3.65 s` p50 vs. Macondo `13.94 s` / `12.70 s`.
- **Verdict:** Cleared the `>= 51.0%` VAL gate cleanly — matches `v1.0`'s `+1.6 pp / +1.7 pts` edge over uncapped `bestbot-infer` at `< 30 s` M4 compute. Next: paired `1,024`-pair VAL run with `Belief v4 (s=0.92)` on identical `offset=0`.
