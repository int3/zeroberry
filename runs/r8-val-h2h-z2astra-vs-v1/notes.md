# r8-val-h2h-z2astra-vs-v1

- **Hypothesis:** Using 100% frozen `v1.0` weights (`Q11-S`, `AS12-10L-{a,b,c}`, `Belief v2`, `calibrated_tau`) with zero-loss search optimizations (`leaf_fast_single=True`, `adaptive_halve_z=2.0`, midgame `M=10/4/2, R=64/128/256, k=4`, and unmodified `v1.0` `bag <= 14`) can cut Apple M4 p50 latency `6.9×` (`89.72 s → 13.05 s`, mean `69.57 s → 15.75 s`) with zero strength loss vs. frozen `v1.0`.
- **Result (`512` pairs = `1,024` games, `VAL_SEED=100000`, `offset=0`):**
  - `WR = 49.95% ± 2.14% (z = -0.04)`
  - `Spread = +0.70 ± 3.60 pts (z = +0.38)`
  - `bag0_mean_lead = +1.20 pts` (`50.59%` lead rate entering `bag == 0`)
  - Close games (`|sp| < 15`, `n=109`): `56.42% WR (+0.60 pts)`; `|sp| >= 40` (`n=703`): `50.78% WR (+1.86 pts)`
  - Same-run H100 latency: `2.33 s` p50 / `6.70 s` mean vs. `v1.0`'s `10.57 s` p50 / `13.82 s` mean (`4.55×` faster p50, `2.06×` faster mean).
- **Next:** Cleared the `>= 49.5%` screen cleanly — extending by `1,536` disjoint VAL pairs (`offset=512`, `2,048` total pairs = `4,096` games) to confirm non-inferiority (`±1.07%` CI) before testing isolated `+Belief v4` and `bestbot-infer`.
