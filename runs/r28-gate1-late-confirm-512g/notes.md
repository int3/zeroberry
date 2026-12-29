# R28.1 — Pre-Registered 512-Game Fresh Confirmation of Late-Game Config Levers

- **Hypothesis:** Decompose `R28.0`'s exploratory `Tau_0` (`T`, `E`, `P`, `EP`, `TEP`) and confirm `Budget_2x_eoc` + `Stack_TEP_B2x` on a fresh disjoint 512-game bank (`VAL_SEED=100_000, pair_offset=700_000`, `1,647` unselected `bag 3..14` roots).
- **Result:** `Tau_0` (`TEP`) was a 144-game false positive and **significantly regressed on BOTH judges**: `J_strong = -19.09 ± 16.38 bps/pg (z=-2.28, p1=0.9878, 56/82, LOGO [-21.0,-16.6])`, `J_alt = -17.22 ± 15.43 (z=-2.19)`. Pure `T_pure` also regressed (`-12.23 / -8.32`); `E_only`/`P_only`/`EP_only` were dead (`~0 bps/pg`). `Budget_2x_eoc` (`+11.7s/g`) was dead zero on independent `J_strong` (`-0.12 ± 18.47, z=-0.01`, positive only on same-family `J_alt` `+17.40`).
- **Decision:** Killed all candidate late-game config tweaks; retained frozen `v1.6` search config unchanged.
