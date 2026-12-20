# r9-vleaf-neutral-ablation

## Hypothesis
Isolate each of the three bundled non-neutral hyperparameters from Rung 8 `r8-cached-vleaf-10L` (`p2_blend=0.40, dropout=0.05, opp_weight=0.5`) against a strictly neutral control (`V000: 0.0, 0.0, 0.0`) on identical `1.28M` exact-EG train / `32k` pure-terminal VAL shards (`2,500` steps, single seed `8101`).

## Results (`32,000` VAL, `base_wdl_ce = 0.41551`, `base_sp_rmse = 63.23`)
- `r8-cached-vleaf-10L` (`0.40, 0.05, 0.5`): `CE = 0.38562`, `spRMSE = 59.88`
- `r9-vleaf-V000-neutral` (`0.0, 0.0, 0.0`): `CE = 0.38480` (`-0.00082` vs R8), `spRMSE = 59.92`
- `r9-vleaf-V100-p2blend` (`0.40, 0.0, 0.0`): `CE = 0.38545` (`+0.00065` worse than `V000`), `spRMSE = 59.93`
- `r9-vleaf-V010-dropout` (`0.0, 0.05, 0.0`): `CE = 0.38474` (flat `-0.00006`), `spRMSE = 59.94`
- `r9-vleaf-V001-opp1` (`0.0, 0.0, 1.0`, pure neutral unit weight): `CE = 0.38404` (`-0.00158` vs R8), `spRMSE = 59.85`
- `r9-vleaf-V001h-opp05` (`0.0, 0.0, 0.5`): `CE = 0.38388` (`-0.00174` vs R8), `spRMSE = 59.85`

## Takeaway
Updated `scripts/train_cached_vleaf.py` defaults to pure-neutral `(0.0, 0.0, 1.0)`. Single-seed offline VAL improvement only; `V001-opp1` has not yet been tested head-to-head against `r8-cached-vleaf-10L` in full games (must be evaluated under a new name before replacing R8's pinned checkpoint).
