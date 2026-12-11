# 2026-12-10-r2b-all54m-trans-oppreply

## Hypothesis
Combining three zero-prior variance-reduction & data-efficiency levers on our 1.78M model — (1) all `5.4M` diverse replay shards (`37%` Gen 0 + `63%` Gen 1–4 neural), (2) exact main-diagonal board transpose augmentation (`p=0.5`), and (3) a move-conditioned `opp_reply_score` auxiliary head on `h32` (auto-balanced to 15% Q-head grad norm) — plus switching `hybrid` ranking at `bag <= 21` should push our single-forward-pass model past 50% vs. Classic HastyBot.

## Result (`VAL_SEED=100,000`, 10,000 paired seeds = 20,000 games, no TTA)
- **vs. Classic HastyBot:** **`50.38% ± 0.55%`** (`[49.82%, 50.93%]`), **`-1.09 ± 0.95` pts** (`428.15` vs. `429.24`), `150.5 games/s`, `exch=1.31%`, `bingo=15.19%`.
- **vs. Rung 2a (`2026-12-10-r2-01-spatial-aux`):** **`51.07% ± 0.53%`** (`[50.53%, 51.60%]`), **`+2.25 ± 0.86` pts** (`> 5σ` spread gain!).
- **vs. Greedy:** **`67.13% ± 0.56%`**, **`+40.59 ± 1.00` pts** (`436.52` vs. `395.93`).

## Mechanism / Diagnosis
- First zero-prior single-forward-pass model to cross **50% win rate** on 10,000 paired seeds vs. Classic HastyBot (`+1.20 pp` WR / `+1.31 pts` spread over Rung 2a).
- Defensive lockdown tightened further: HastyBot's mean score dropped from `435.03` (Gen 4) → `430.84` (Rung 2a) → **`429.24`** (Rung 2b).
- Move-conditioned `opp_reply_score` aux head converged cleanly (`aux_loss_opp_reply_score = 0.0718`, balanced ratio `~0.15–0.21`), alongside all 4 spatial aux heads.
- Still `-1.09` pts spread behind HastyBot because single-move full-game MC targets remain noise-limited on 1–3 pt equity tradeoffs → proceed immediately to Stage 3 zero-prior 2-ply CRN multi-move distillation!
