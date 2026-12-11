# Rung 1 Gen 2 (Warm-Start) — Clean `eps=0.05` Gen 1 Self-Play

- **Hypothesis:** Warm-starting from Gen 1 on 600k positions from 300k clean Gen 1 self-play games (`temp=0.0`, `eps=0.05`, `exch_boost=0.25`, `open=1`, `mean_score=415.8`, `bingo=12.98%`, `exch=4.53%`) should eliminate `gen2a`'s tail-entropy regression and improve over Gen 1 (`47.33%` vs HastyBot).
- **Result (Validation Screen, `VAL_SEED=100_000`, 2,000 pairs = 4,000 games):**
  - **vs. HastyBot:** `47.36% ± 1.25%` (`-6.16 ± 2.15` spread) — statistically flat vs Gen 1 (`47.33%`, `-7.28 ± 0.98`; CIs overlap heavily).
  - **vs. Greedy:** `64.44% ± 1.29%` (`+33.40 ± 2.30` spread).
  - **vs. Gen 1 (`vs_prev`):** `50.18% ± 1.19%` (`+0.34 ± 2.00` spread) — fixed point.
  - **Behavior vs. HastyBot:** `exch=1.99%` (up from `0.84%`), `bingo=15.62%`, `avg_tiles=4.43`.
- **Diagnosed Cause of Plateau (Hypotheses):**
  - Clean `eps=0.05` self-play avoided `gen2a`'s `-4 pt` spread drop, but 95% deterministic Gen 1 argmax + 5% uniform random moves on only 600k samples provided little new counterfactual signal on Gen 1's close top-K alternatives, and `spread_weight=0.25` with `beta=0.5` left `g_spread` 16× smaller than `g_wdl` (`0.006` vs `0.097`).
