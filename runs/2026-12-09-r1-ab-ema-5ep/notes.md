# Rung 1 Exp A1 (Promoted) — 5 Epochs + EMA(0.998) on 3.2M Shards (`1.78M` params)

- **Hypothesis:** Under noisy Monte Carlo terminal outcomes (`±100` pt draw variance), `gen3-full-slide` (3 epochs, no EMA, `47.23%`) was both under-trained and noisy in weight space. Extending to 5 epochs (`15,625` steps) with Polyak EMA (`decay=0.998`) on the exact same `3.2M` shards (`gen0 + gen1_clean + gen2_topk`) should reduce variance and lift strength.
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games):**
  - **vs. Classic HastyBot:** **48.66% ± 0.55%** (`[48.11%, 49.21%]`), spread **-4.10 ± 0.96** (`429.58` vs `433.69`) — **+1.43 pp / +2.89 pts** over `gen3-full-slide` (`47.23%, -6.99`) on the exact same data, and **+1.06 pp / +2.17 pts** over prior best `gen2-res-slide` (`47.60%, -6.27`).
  - **vs. Greedy:** **65.60% ± 0.56%**, spread **+36.97 ± 1.00** (`437.30` vs `400.33`).
  - **vs. Prior Best (`gen2-res-slide`, matched `hybrid` mode):** **50.70% ± 0.53%**, **`+2.21 ± 0.89` spread (`z = 4.86σ`)**.
  - **Behavior vs. HastyBot:** `exch=1.18%`, `bingo=15.57%` (highest yet), `avg_tiles=4.34`, `score/turn=37.14`.
- **Per-Epoch Validation Curve (500 pairs, `VAL_SEED`):** Monotonic gain every epoch (`ep 1: 46.05% -> ep 2: 46.65% -> ep 3: 49.30% -> ep 4: 49.70% -> ep 5: 50.55%`; bingo `15.04% -> 15.91%`), proving Rung 1 was NOT saturated at 3 epochs.
