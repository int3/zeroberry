# r18-step5a-nigel-certified

- **Purpose:** Strictly one-shot read-only external diagnostic on `ALLETEN` Ply 22 and `TRIGO` Ply 22 (`R = 4,096`, `100.0%` exact `bag == 0` solves) run AFTER locking `A7_nml2_0p` (`r18_nml2_0p`) purely from zero-prior self-play.
- **Result (`ALLETEN` Ply 22, `U = 1,201`, `NML2 Z = 1.4617`, `R = 4,096`, `100.0%` exact):**
  - Exact marginals: `r18_nml2_0p` lifts `P(ERS)` `2.8×` (`9.5% → 26.5%`), `P(S)` `42.9% → 60.5%`, `EIRSTU` `4.2×` (`0.266% → 1.118%`, `+2.070b`) with zero fitted parameters.
  - Rankings: `uniform` has `B6.ALLEE` `+3.52%` ahead of `ex.EELLNT` (`z=+5.08`); `r18_nml2_0p` collapses the gap `10×` to a **`0.35%` statistical dead heat** (`#1 B6.ALLEE 83.28%` vs `#2 ex.EELLNT 82.92%`, `z=-0.47`), ranking all 4 exchanges (`ex.EELLNT`, `ex.EELLT`, `ex.AEELLNT`, `ex.ELLT`) clearly above `B6.ANELE` (`76.98%`, `z=-8.94`). (`v1.4` had `#1 ex.EELLNT 80.92%` vs `#2 B6.ALLEE 79.80%`, `z=-1.38`.)
- **Result (`TRIGO` Ply 22, `NML2 Z = 1.5453`, `R = 4,096`, `100.0%` exact):**
  - `r18_nml2_0p` ranks Nigel's **`#1 15B.TRIGO` (`43.01% ± 1.51%`)** ahead of `#2 D4.GROT` (`41.91%`, `-1.10%`, `z=-1.24`) and `#3 C1.I(N)GOT` (`38.43%`, `-4.58%`, `z=-5.47`), with wider margin for `15B.TRIGO` than `v1.4` (`+0.56%`).
