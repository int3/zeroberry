# r16-crab3b-bag12-proof-exit-m0

## Hypothesis
Corrected rerun of Crab #3b at exact production `eg_margin = 0` (fixing the accidental default `eg_margin = 100` in the first run, which bypassed blowouts `|lead| > 100`). Measures exact parity vs exhaustive, regret saved, and H100 mean/p95 latency across 512 fresh VAL games (`250` `bag 1–2` turns).

## Result
- **Exact decision parity vs exhaustive (`bnb=False`): `138 / 138` (`0` violations, `100.00%` exact!)**.
- **`high99` (`c_wp[0] >= 0.99`, `83` turns = `33.2%` of `bag 1–2`):**
  - `reg > 0`: `0 / 83` (`0.0 bps`, max `0.0 bps`). `cand0_first` evaluates `23.1%` of worlds (`6.10s` mean, `p95 = 20.25s`, vs `18.03s` exhaustive, `+860 ms/game`).
- **`low01` (`c_wp[0] <= 0.01`, `55` turns = `22.0%` of `bag 1–2`):**
  - `reg > 0`: **`3 / 55` turns**, mean **`32.4 bps`**, max **`951 bps` (`+9.51%` WP)**, unconditional **`+3.48 bps/game`**.
  - Cost: `16.14s` mean, **`p95 = 62.71s` on H100** (`100%` worlds evaluated because no `1.0` anchor exists when losing; `+1,655 ms/game`).
- **`ALL_shortcut` (`138` turns = `55.2%` of `bag 1–2`):**
  - `0` parity violations, `12.9 bps` mean (`+3.48 bps/game`), `51.0%` of worlds, `10.10s` mean (`p95 = 37.87s`, `+2,516 ms/game`).

## Verdict
- **Certified Analysis / Web UI:** **KEEP (`bag12_no_decided_skip=True` opt-in)** — `0/138` parity violations and catches real miracle saves up to `+9.51%` WP on `<= 1%` positions.
- **Fast Online Play (`v1.4` default):** **DO NOT enable by default** — `high99` saves `0.0 bps` for `+0.86s/game`, and `low01` has a `62.7s` H100 `p95` spike on lost blowouts for `+3.48 bps/game`.
