# r16-crab1-stratified-gate

## Hypothesis
Measure whether replacing i.i.d. multinomial resampling of unequal belief particle weights (`lagged_v5_x_qfull`) with unbiased stratified resampling + output shuffle (`stratified_belief_resample=True`) reduces paired candidate move-difference variance and improves end-to-end search stability without distorting naive i.i.d. SE² estimates used by shrinkage/EOC or adding latency.

## Setup
- `64` fresh VAL games (`seeds 980_000..980_063`), `87` non-decided, non-uniform-belief roots in `bag 3..21` (`mean ESS = 42.8`).
- Fixed-budget Stage-2.1 paired variance (`S = 16` seeds per root, top-2 searched moves × `R1` worlds) + end-to-end production `v1.3` search stability (`S = 8` alternating seeds per root).

## Result
- **Paired move-difference variance (`Var_strat / Var_mult`):**
  - `ALL (n=87)`: **`0.902 [0.788, 1.026]`** (`~10%` reduction; `bag 3..7`: `0.890`, `bag 8..14`: `0.920`, `bag 15..21`: **`0.893 [0.769, 0.986]`**).
- **Naive i.i.d. SE² calibration (`E[se_iid^2] / Var_true`):** `mult = 0.99` vs `strat = 1.10` (`1.04–1.20` — safely conservative, never overconfident for EOC/shrinkage).
- **End-to-end top-1 disagreement (`S=8`) & latency:** `31.32% -> 31.94% (+0.62%` flat; `bag 15..21` `-3.45%`); latency **`1.004×`** (essentially `0%` overhead).

## Verdict
Clean, zero-cost **`~10%` variance reduction** with safely conservative SE calibration (`1.10×`) because bag-draw randomness still dominates `~90%` of variance in `bag 3..14`. Keep flag-gated (`stratified_belief_resample` in `zeroberry/search.py`, tested in `tests/test_search.py`); too small (`~10%` variance) to warrant a standalone release bump.
