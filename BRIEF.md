# Zeroberry Active Brief — Rung 7 (`v1.0`) Complete

> **Status:** Rung 7 (`v1.0` public release) is **COMPLETE**! On strictly held-out, pre-registered `TEST_SEED = 42` (`pair_offset = 20000`, `4,096` pairs = `8,192` games, strictly zero-prior, zero KLV2, zero hand-tuned shrinkage scalars), **Zeroberry `v1.0`** (`R7-Champ-BitterLesson`) decisively beats **`MacondoZig v1.0.2 bestbot-infer`** with no binding wall-clock cap (`inferbudget=200`, `0/68,486` inference truncations, `600s`/move ceiling) by **`51.61% ± 0.83%` (`z = +3.78σ`, `p = 0.000154`, `+11.2 [+5.4, +17.0]` Elo)** and **`+1.65 ± 1.42 pts` (`+2.28σ`)** at **`2.4×` lower mean / `5.1×` lower p50 latency** (`16.9s / 8.2s` vs `40.9s / 41.6s`, 8×H100 GPU vs 1 CPU thread).
>
> Single-pass zero-search `v1.0` beats `macondo-tf` (matched zero-EG, `4,000p = 8,000g`) by **`51.69% ± 0.83% (+3.98σ), +3.87 ± 1.46 pts`** (`54.6 ms` vs `77.8 ms`) and Classic `HastyBot` (`10,000p = 20,000g`, primary `AS-a + TTA`) by **`58.27% ± 0.55% (+13.48 ± 0.96 pts)`** (`73.37%` vs `Greedy`).
>
> **Public Weights (`v1.0` / `NWL23`, MIT):** [huggingface.co/int3/zeroberry](https://huggingface.co/int3/zeroberry)  
> **Rung 7 Report:** [notes/rung7-report.md](notes/rung7-report.md) | **Rung 8+ Roadmap:** [notes/future-improvements-audit.md](notes/future-improvements-audit.md) | **Chronological Index:** [notes/README.md](notes/README.md)

---

## Next Frontier (Rung 8+ — Deferred Until After `v1.0` Release)

Prioritized from the joint Fable + Astra 6.3 post-`v1.0` audit ([notes/future-improvements-audit.md](notes/future-improvements-audit.md)):

1. **Search-Error Decomposition & Upgraded Regret Instrument:** Separate candidate omission, ranking error, and rollout bias by phase; run isolated `none / v2 / v4` belief ablation.
2. **Search-Policy Distillation & Frozen-Trunk `V_leaf` v2:** Distill full-search pairwise move differences into `AS`/`Q` and train a frozen-trunk `opp_rack` logit residual for simulated leaves.
3. **Population-Trained `Belief v4`:** Train across diverse Zeroberry generations/search budgets/temperatures with latent opponent adaptation and soft likelihood floors.
4. **Consumer Hardware & Browser WebGPU (`v1.0` Web App + Compact Distillation):** Distill `ens3+TTA` + search into a compact `Q + single AS` student, prune the `bag <= 14` latency tail, export ONNX/WebGPU weights alongside browser tests, and benchmark natively on Apple Silicon.
5. **Longitudinal Concept-Emergence Study (Rung 1 → Rung 7):** Extend linear probes + counterfactual board-edit analyses across all 7 rungs to understand what Zeroberry learned beyond static KLV2 leaves.
