# r16-spread-bma-n2048 — Unbiased N=2048 Split-Half Jackknife Validation of `C1_proper`

## Hypothesis
Following Opus's upper-beta check and Fable + Astra 6.3's audit, refitting `C1_linear_sp` strictly on the 8 cached zero-prior self-play families (768 games) using Fable's strictly proper `(N+1)`-way likelihood ratio `r_proper = (N+1)*r / (N+r)` eliminates `N=128` MC denominator Jensen bias without magic constants. Compare `C1_proper` against `v1.3`, 0-param `sp_bma_0param`, and `joint16_bma` at `N=2048` with exact split-half jackknife (`2*S_2048 - 0.5*(S_1024_A + S_1024_B)`).

## Results (`runs/r16-spread-bma-n2048/report.json`)
- **256 brand-new Macondo `[768:1024]` (2,111 turns, N=2048 JK):**
  - `C1_proper`: **`+1.3273`** vs `v1.3 +1.2449` = **`+0.0824 ± 0.0160 [+0.0527, +0.1142]` (`+5.15σ`)**, **`+0.095b` safer `CVaR5` (`-1.101` vs `-1.196`)**, `0.00%` misses `< -2b`.
  - `bag <= 14`: `+0.6704` vs `+0.5961` (`+0.0743b`, safer `CVaR5 -1.465` vs `-1.487`).
  - `bag >= 15`: `+1.5073` vs `+1.4227` (`+0.0846 ± 0.0150`, `+5.64σ`, safer `CVaR5 -0.819` vs `-0.932`).
- **70 repaired `human_dev` games (917 turns, production GCG redactor, N=2048 JK; 69 sealed untouched):**
  - `C1_proper`: **`+0.9766`** vs `v1.3 +0.8756` = **`+0.1011 ± 0.0276 [+0.0474, +0.1560]` (`+3.66σ`)**, **`+0.163b` safer `CVaR5` (`-1.490` vs `-1.653`)**.
  - Beats `sp_bma_0param` (`+0.8799`) and `joint16_bma` (`+0.9020`) cleanly across both phases (`bag <= 14`: `+0.0839b`, `+0.188b` safer `CVaR5`; `bag >= 15`: `+0.1055 ± 0.0213b`, `+4.95σ`).
- **`ALLETEN` Ply 22 (`U = 1,201`, `R = 2,048` exact `bag == 0`):**
  - `EIRSTU = 2.34% (+3.135b)` (`2.5×` `v1.3` `0.95% / +1.838b`); all 4 exchanges (`#1 ex.ELLT 81.03% .. #4 ex.AEELLNT 78.56%`) beat `#5 B6.ALLEE (78.37%, z=-2.27)`.

## Diagnosed Cause & Verdict
Fable's `(N+1)`-way proper ratio shifts mass off the Jensen-biased `beta=1.0` boundary onto `beta=0.5 / pt` (`w0[0.5]=0.443`, `w1[0.25..0.5]=0.327`), winning simultaneously on zero-prior LOFO, Macondo, human_dev, and `ALLETEN`. Locked as `DEFAULT_STACK_SPREAD_W0/W1` in `zeroberry/rack_infer.py`.
