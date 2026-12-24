# r16-crab3a-bag3-exact-ref

## Hypothesis
Quantify the exact Monte Carlo sampling regret ceiling on `bag == 3` bag-emptying (`>= 3`-tile) moves by enumerating 100% of unique unordered 3-tile draws (`<= C(10,3) = 120`) weighted by exact multiplicity × `lagged_v5_x_qfull` Bayesian posterior and solving each resulting `bag == 0` endgame (`first_win=True`, `64k` movegen budget, zero strategy fusion).

## Result
- Across `512` fresh VAL games (`artifacts/r13/phase1a_traces.jsonl`), `16` non-decided `bag == 3` turns (`3.1%` of games) had live `v1.3` pick a bag-emptying move with `>= 2` searched bag-emptying candidates.
- `mean_u3 = 86.6` unique 3-tile draws, `mean_cands = 10.8`, `mean_exact_pct = 49.3%` at `64k` budget (50.7% budget-censored, so regret blends MC sampling error and `64k vs 8k` budget).
- `flip_rate = 43.75%` (`7/16`), `mean_regret = 122.05 bps [37.33, 224.55]`, `max = 493.81 bps` (`4.94%` WP). Unconditional ceiling across all 512 games: `~3.8 bps/game`.
- Latency: `37.6s` exhaustive (without BnB, at `8×` higher `64k` budget) vs `59.4s` live sampled CRN.

## Verdict
**Modest ceiling (`~3.8 bps/game` across full games because only `~3%` of games hit non-decided bag-emptying `bag == 3` turns), but genuine per-turn headroom (`+122 bps/turn`) and potentially *faster* than sampled CRN with BnB deduplication.** Defer live C-adapter `bag == 3` exact solver behind higher-leverage belief improvements unless we want a dedicated late-PEG speed/exactness sprint.
