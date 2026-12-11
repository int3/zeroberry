# 2026-12-10-r3-02-perim-crn-distill (Exp 3: Perimeter-Square Move Head A/B — REJECTED)

## Hypothesis
Adding explicit move-perimeter pooling (`use_move_perimeter=True`: pooling `sq_perim` + placed-tile embeddings over up to 32 empty side-neighbors & word end-caps around each placement) via step-0 zero-init warm-start from Rung 2b should help capture the `-4.8 pt` defensive gap between 1-ply `r3-01` and 2-ply CRN.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games)
- **vs. Classic HastyBot:** `52.51% ± 0.56%` (`+3.82 ± 0.96` pts, `432.90` vs `429.08`) vs. `r3-01`'s `52.45% ± 0.56%` (`+4.25 ± 0.95` pts) — statistically tied.
- **vs. `r3-01` (10k head-to-head):** `50.30% ± 0.43%` (`+0.26 ± 0.66` pts) — within noise (`< 1σ`).
- **vs. Greedy:** `69.63% ± 0.55%` (`+45.77 ± 1.01` pts) vs. `r3-01`'s `70.00%` (`+46.61`).
- **Inference throughput:** Dropped **`145.8 -> 78.8 games/s` (`1.85×` slower!)** due to memory-bandwidth cost of `[T, 32, 64]` perimeter gathers across all legal moves.

## Mechanism & Verdict
**Reject for 8×H100 scaling.** Global self-attention in the 4L Transformer trunk (plus the 4 spatial aux heads) already encodes neighboring square openness into the placed square tokens `sq_q`. Explicit perimeter gathering adds ~1.85× inference latency for zero significant Elo gain.
