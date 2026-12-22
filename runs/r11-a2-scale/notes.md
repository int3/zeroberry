# r11-a2-scale (Frozen-Trunk CoarseQHead Pareto Study)

**Hypothesis:** A tiny frozen-trunk `CoarseQHead` (~13K params) consuming `Q11-S`'s already-encoded `(cls_h, sq_q, tile_ctx)` can filter ~1,180 CSR moves down to top-`K` before running exact frozen `Q11-S` on survivors, cutting fine-head FLOPs by `18–37×` on consumer hardware (Apple M4 MPS) and speeding up eager CUDA with near-zero regret.

**Result (`32,482` train boards / `4,121` strictly disjoint val boards from `1,536/192` TRAIN games; 6 controls across `{ce_top1, prefix_wp, prefix_wp_norm} × n_lv ∈ {4, 8}`, `r_sq=16`, `d_h=32`, `13,383` params):**
- **`ce_top1_nlv8`** (zero-hyperparam hard-argmax CE, `n_lv=8`) dominated all other controls, especially on exchange-preferred boards (`n=112`):
  - `K=32`: `top1_miss=0.41%`, `top4_rec=98.93%`, `L_Q_wp=0.26 bps`, `exch_miss=0.00% (112/112)`.
  - `K=48`: `top1_miss=0.22%`, `top4_rec=99.45%`, `L_Q_wp=0.07 bps`, `exch_miss=0.00% (112/112)`.
  - **`K=64`**: `top1_miss=0.07%` (99.93% exact `Q11-S` #1 hit), `top4_rec=99.67%`, `top8_rec=99.21%`, `L_Q_wp=0.04 bps`, `as4_k4_miss=0.08%`, `as4_k8_miss=0.54%`, `exch_miss=0.00% (112/112)`.
- Wired strictly opt-in (`use_coarse_filter=True` only in inner rollouts, `bag >= 1`, pass force-retained, parent `q_trunk_sha256` verified on load).
