# H100 Track 2 Held-Out Milestone — 2-Stage `ZeroBerry-AS` (`TEST_SEED=42`)

- **Checkpoints:**
  - Proposal: `artifacts/checkpoints/h100-r4-gen4-1.78M-asdistill/ckpt_best.pt` (`1.78M` single-pass `ZeroBerry-Q`, top-12 legal moves).
  - After-State Reranker: `artifacts/checkpoints/h100-r4-gen5-as-6L256/ckpt_best.pt` (`4.50M` `6L d=256` post-move Transformer over exact C-computed post-move board, cross-sets, cross-scores, anchors, newly-placed mask, retained leave, and public unseen pool; zero search, strictly zero-prior).
- **Selected strictly on `VAL_SEED=100,000` (`57.12% ± 0.56%`, `+11.32 ± 0.96` pts vs HastyBot).**
- **Held-out `TEST_SEED=42` (10,000 paired seeds = 20,000 games per opponent):**
  - **vs Classic HastyBot:** **`57.16% ± 0.55%`** (`[56.61%, 57.72%]`, `+25.3σ`), **`+11.35 ± 0.95` pts** (`437.80` vs `426.46`), `113.2 games/s`, `exch=2.05%`, `bingo=17.27%`.
  - **vs Greedy:** **`72.25% ± 0.54%`** (`+51.05 ± 1.02` pts, `444.92` vs `393.87`).
  - **Direct H2H vs Track 1 Single-Pass Champion (`h100-r4-gen5-1.78M-asdistill`, `55.43%` TEST):** **`51.20% ± 0.54%`** (`+4.4σ` WR), `+0.86 ± 0.86` pts (`+1.95σ` spread, borderline).
- **Mechanism:** Unlike pre-move `ZeroBerryQNet` (where scaling `1.78M -> 4.30M` was flat: `-0.14 pp` vs HastyBot and `50.27% / -0.28 pts` H2H even on `2M` CRN states), feeding exact post-move rules geometry into `ZeroBerry-AS` unlocked capacity scaling (`+1.15 pp / +2.77 pts` from `4L192 -> 6L256`) and reached **`57.16% ± 0.55%` (`+11.35 pts`)** on held-out `TEST_SEED=42` — **`+4.00 pp / +4.79 pts`** above Spark Gen-2 (`53.16% / +6.56`) with zero KLV/static-equity priors and zero search.
