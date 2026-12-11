# 2026-12-10-r3-04-recipe-lowrep-crn-distill (Exp 5: Distillation Recipe Ablation)

## Hypothesis
Lowering real-game MC `replay_weight` (`0.50 -> 0.15`) and increasing within-state pairwise CRN weight (`10.0 -> 15.0`) on the exact same `100k` Gen-1 CRN shards (`sim_distill_gen1`) might squeeze extra fidelity out of the cleaner CRN signal.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games)
- **vs. Classic HastyBot:** `52.43% ± 0.56%` (`+4.17 ± 0.95` pts, `433.46` vs `429.29`) vs. `r3-01`'s `52.45% ± 0.56%` (`+4.25 ± 0.95` pts) — statistically identical.
- **vs. `r3-01` (10k head-to-head):** `49.58% ± 0.46%` (`-0.31 ± 0.70` pts) — tied (`< 1σ`).
- **vs. Greedy:** `69.09% ± 0.56%` (`+45.35 ± 1.01` pts) — `-0.91 pp / -1.26 pts` softer than `r3-01`'s `70.00% (+46.61)`!

## Verdict
**Keep `replay_weight=0.50, pair_weight=10.0` (`r3-01` default).** Cutting `replay_weight` to `0.15` did not improve vs. HastyBot while mildly weakening off-policy strength vs. Greedy (`-1.26 pts`). Across all 4 runs on `sim_distill_gen1`, performance tightly plateaus around `52.45% / +4.25` VAL — confirming the current bottleneck is **CRN target data quality & volume**, not loss hyperparameters!
