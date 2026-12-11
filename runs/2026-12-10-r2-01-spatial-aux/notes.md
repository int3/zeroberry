# Rung 2a (Promoted) — 1-Variable A/B: +4 Per-Square Spatial Auxiliary Heads vs. Gen 4

- **Hypothesis:** Adding 4 per-square binary spatial auxiliary heads (`my_placed`, `opp_reply`, `my_placed|win`, `opp_reply|opp_win`; `+772` params on pre-move trunk's 225 square tokens) with automatic per-head gradient-norm balancing (`~15%` target pull vs. primary loss) to the Gen 4 setup (`3.2M` identical shards, `seed=4001`, `1.78M` trunk, `5.0 epochs` = `15,625` steps, `EMA 0.998`, `hybrid`) should improve board representation and beat Gen 4 (`48.21% / -5.95`).
- **Result (Validation Confirm, `VAL_SEED=100_000`, 10,000 pairs = 20,000 games; n=1 training seed per arm):**
  - **vs. Classic HastyBot:** **49.18% ± 0.56%** (`[48.62%, 49.73%]`), spread **-2.40 ± 0.96** (`428.44` vs `430.84`) — vs. Gen 4 (`48.21% / -5.95`): **+0.97 pp WR (~2.4σ unpaired)** and **+3.55 pts spread (~5.1σ unpaired)**. vs. Rung 1 peak Exp A1 (`48.66% / -4.10`): `+0.52 pp` WR (~1.3σ, tie on WR), `+1.70 pts` spread.
  - **vs. Greedy:** **66.21% ± 0.56%**, spread **+38.59 ± 1.01** (`436.06` vs `397.48`) — `+0.66 pp / +2.20 pts` over Gen 4.
  - **vs. Gen 4 (`vs_prev`, matched `hybrid` mode):** **50.65% ± 0.55%** (~2.3σ WR), **`+2.16 ± 0.90` spread (~4.7σ)**.
  - **Behavior vs. HastyBot:** `exch=1.53%` (up from `1.15%`), `bingo=15.25%`, `avg_tiles=4.28`, `score/turn=36.46`.
- **Diagnostics & Caveats:**
  - Self score stayed flat (`428.44` vs Gen 4 `429.09`), while HastyBot's mean score dropped `-4.19 pts` (`435.03 -> 430.84`) and Greedy's dropped `-4.01 pts` (`401.49 -> 397.48`). Working hypothesis: spatial aux supervision improved defensive board play (direct mechanism—e.g. open TW/DW lanes post-move—still to be measured).
  - Caveats: single training seed per arm (training variance unmeasured; multi-seed replicate recommended), and `clip_frac (step >= 500)` rose from `0.99%` (Gen 4) to `3.29%` (Rung 2a; `median_gnorm 0.243` vs `0.212`). Per-head aux grad ratios tracked `0.18–0.22` (`aux_w ≈ 0.80–1.48`).
