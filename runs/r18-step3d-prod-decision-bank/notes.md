# r18-step3d-prod-decision-bank

- **Hypothesis:** Evaluate real production `OnlineASSearchPolicy` decision WP (zero winner's curse: `R_eval=256` disjoint true-leave CRN worlds, neutral `unif` trajectory, R17 speed profile) across `240` fresh `VAL` games (`2,165` turns; `128 strong_as10 + 48 greedy + 64 AS10L_miss_top1`, ZERO hand-picked lapse constants, ZERO human data) to lock the Rung 18 winner.
- **Result (`ALL_240g` / `bag<=14` / `bag 3..7` vs `unif`, game-clustered 95% CI):**
  - `A3_spbma_0p` (unprotected `eps=0`): `-4.3 ± 47.9` / `+7.7` / — (`-42.9 ± 33.5 bps/g` vs `REF_v14`, **`z=-2.51`**, `cvar5=-990.5` — fails!).
  - **`A7_nml2_0p` (0 new params, `NML(HG, A3)`, `v5_eps=0`):** **`+25.4 ± 45.5`** (`z=+1.09`) / **`+32.8 ± 37.9`** (`z=+1.70`, #1 of all arms!) / **`+26.9`** (#1 of all arms, beats `REF_v14` on all 3 populations: `+33.1` strong, `+7.7` greedy, `+27.2` miss1!). vs `REF_v14`: `-13.2 ± 37.5` (`z=-0.69`), `bag<=14`: `+7.2 ± 30.2`. Beats `REF_v14` on `AS10L_miss_top1` (`+78.8` vs `+69.6`, `bag<=14`: `+102.5` vs `+74.8`).
  - `A8_nml3_0p` (0 new params, `NML(HG, A2, A3)`): `+23.4 ± 44.2` (`cvar5=-626.3`, best overall tail) / `+30.4 ± 37.0` / `+22.6`.
  - `A4_eq50_A3` (0p neutral `0.5*HG + 0.5*A3`): `+18.6 ± 44.9` (`cvar5=-785.2`) / `+32.5` / `+13.2`. Both NML2 and NML3 beat the neutral 50/50 linear mix on mean WP, `bag 3..7`, and `cvar5`.
  - `C_eps25_A3` (1p `eps=0.25`): `+16.2 ± 48.3`, collapses on `AS10L_miss_top1` (`-21.0`, `cvar5=-1334.7`).
  - `REF_v14` (19 tainted params): `+38.5 ± 43.5` / `+25.6` / `+0.5`.
- **Decision:** Locked **`A7_nml2_0p`** (`belief_bma_agg_mode='nml2'`, `belief_eps=0.0`, `belief_bma_eps=0.0`, zero stacking weights) strictly from zero-prior Step 3a + Step 3d — simplest, exact `-1.000b` floor, `#1` zero-prior arm overall and `#1` of all arms in `bag <= 14` & `bag 3..7`.
