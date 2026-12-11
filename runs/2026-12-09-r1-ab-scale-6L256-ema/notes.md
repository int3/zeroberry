# Rung 1 Exp A2 (Ablation) — Capacity Scaling (`6L, d=256, 4.29M` params + EMA)

- **Hypothesis:** Scaling trunk capacity 2.4× (`4L d=192 -> 6L d=256`, `1.78M -> 4.29M` params) with `EMA(0.998)` for 4 epochs (`12,500` steps, `lr=4e-4 -> 1e-5`) on the same `3.2M` shards might extract more from the board/rack representation than Exp A1 (`48.66%`).
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games):**
  - **vs. Classic HastyBot:** `47.68% ± 0.56%` (`-7.00 ± 0.97` spread) — `-0.98 pp / -2.90 pts` behind Exp A1 (`48.66% / -4.10`).
  - **vs. Greedy:** `64.83% ± 0.56%` (`+34.56 ± 1.01` spread).
  - **vs. Exp A1 (`vs_prev`, matched `hybrid` mode):** `49.04% ± 0.54%`, `-2.64 ± 0.90` spread (`z = -5.75σ`).
  - **Behavior vs. HastyBot:** `exch=1.16%`, `bingo=15.21%`, `score/turn=37.06`.
- **Conclusion:** At `3.2M` noisy Monte Carlo outcome samples, `4.29M` params is slower (`1.9` vs `3.9 steps/s`) and generalizes worse than the compact `1.78M` (`4L, d=192`) model trained for more epochs with EMA. Keeping `1.78M + EMA(0.998)` as the winning architecture for Phase B (`750k` Top-K self-play → Gen 4).
