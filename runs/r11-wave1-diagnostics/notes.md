# r11-wave1-diagnostics

**Hypothesis:** Quantify headroom across four candidate Rung 12 levers on fresh `TRAIN` games before spending training compute: `#1` AIVAT draw-luck variance reduction (`CachedVLeaf-10L`), `#2A` POV calibration drift, `#2B` `ZeroBerry-Q` top-24 blind spots (split-world unbiased adjudication), and `#3` sim-residual covariance.

**Result (`256` TRAIN games, `6,345` turns, `sanity=5301/5301`):**
- `#1` AIVAT: exact zero-mean (`WP mean=-0.00020 se=0.00084`, `SP mean=-0.179 se=0.171`). `m=16` matches `m=128`: `R²(SP)=32.5%` (`1.48×`), `R²(WP)=28.4%` (`1.40×`), `beta*≈1.02..1.09`, `out01=24.9%` on WP.
- `#2A` POV Calibration: all `AS-10L` models show `+2.6..+3.0% WP / +5.5..+6.5 pts` mover optimism in midgame (`bag>=15`), verified to persist at `+3.15% WP / +6.6 pts` even under an independent `Q-only` selector (`sym p_t+p_{t+1}-1 = +6.4%`) and `+1.89%` under random top-8 Q moves; `CachedVLeaf-10L` is much tighter (`+1.2%`, `-1.1%` on random top-8).
- `#2B` `Q` top-24 blind spots (`128` games): `AS#1` outside top-24 is only `0.1%` (`bag>=35`), `1.1%` (`15..34`), `1.8%` (`8..14`), with unbiased missed WP `<= 0.5 bps/turn` (negative on `bag>=35` and `8..14`). **Killed.**
- `#3` Residual covariance (existing R10 `16,363`-row corpus): off-diagonal/diagonal ratio `0.47..0.63` matches independent candidate-0 differencing (`0.50`). **Killed.**

**Diagnosed cause:** `AS-10L` mover optimism comes from 2-ply CRN distillation targets vs weaker inner replies; `Q` top-24 is not a candidate-generation bottleneck; AIVAT gives clean `~1.4–1.5×` variance reduction on outcome targets.
