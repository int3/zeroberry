# Rung 1 Gen 3a (Ablation) — Pure Neural Sliding Window (`gen1_clean + gen2_topk`, 1.2M)

- **Hypothesis:** Dropping Gen 0 Greedy data completely and training from fresh init on 1.2M pure neural self-play positions (`600k gen1_clean + 600k gen2_topk`) might shift Q-targets closer to strong on-policy play.
- **Result (Validation Screen, `VAL_SEED=100_000`, 2,000 pairs = 4,000 games):**
  - **vs. HastyBot:** `46.59% ± 1.22%` (`-9.94 ± 2.18` spread).
  - **vs. Greedy:** `62.24% ± 1.25%` (`+29.70 ± 2.21` spread) — clear drop vs Gen 2 (`65.35%`).
  - **vs. Gen 2 (`vs_prev`):** `48.60% ± 1.24%` (`-2.86 ± 2.07` spread; CI excludes 50%).
- **Working Hypotheses (Unverified Directly):**
  - Halving the dataset (`1.2M` vs `2.6M`) under high-variance terminal outcomes likely increased estimation variance, and dropping Gen 0 removed broad negative coverage of high-score / bad-leave Greedy plays (potential OOD Q-overestimation).
- **Next:** Retain the full diverse replay buffer (`gen0 + gen1_clean + gen2_topk = 3.2M` samples) for `2026-12-09-r1-gen3-full-slide`.
