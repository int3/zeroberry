# r16-crab3b-bag12-proof-exit

## Hypothesis
Measure exact parity, regret saved, and latency cost of removing the hand-picked `<= 1% / >= 99%` early-exit shortcuts at `bag 1–2` (`bag12_no_decided_skip=True` + `cand0_first=True` proof-only exit on `>= 0.99`) across 512 fresh VAL games (`artifacts/r13/phase1a_traces.jsonl`, `250` total `bag 1–2` turns) under frozen `v1.3` (`lagged_v5_x_qfull`).

## Result
- **Exact decision parity vs exhaustive (`bnb=False`): `138 / 138` (`0` parity violations, `100.00%` exact!)**.
- **`high99` (`c_wp[0] >= 0.99`, `83` turns = `33.2%` of `bag 1–2`):**
  - `reg > 0`: `0 / 83` (`0.0 bps`, max `0.0 bps`). `cand0_first` evaluates only `16.5%` of worlds (`2.29s` vs `8.70s` exhaustive, `+240 ms/game` over old shortcut).
- **`low01` (`c_wp[0] <= 0.01`, `55` turns = `22.0%` of `bag 1–2`):**
  - `reg > 0`: **`2 / 55` turns**, mean **`24.9 bps`**, **max `951 bps` (`+9.51%` WP saved on a single position!)**, unconditional **`+2.67 bps/game`**!
  - Cost: `3.22s` mean (`100%` worlds because no `1.0` anchor exists when losing), **`+266 ms/game`** (`~20 ms/move`).
- **`ALL_shortcut` (`138` turns = `55.2%` of `bag 1–2`):**
  - `0` parity violations, `mean = 9.9 bps` (`+2.67 bps/game`), `34.7%` of worlds evaluated, `+506 ms/game` (`~38 ms/move`).

## Verdict
**CLEAN WIN (`0` parity violations, catches up to `+9.51%` WP blunders on `<= 1%` positions for only `+0.27s–0.51s/game`).** Keep `bag12_no_decided_skip=True` ready for both certified analysis mode and optional `v1.4` production (especially removing the `<= 1%` skip, which costs `+0.27s/game` for all `+2.67 bps/game` of the gain!).
