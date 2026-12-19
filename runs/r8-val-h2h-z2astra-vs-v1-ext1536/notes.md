# r8-val-h2h-z2astra-vs-v1-ext1536 (REJECTED AS ZERO-LOSS FLAGSHIP)

- **Hypothesis:** Confirm whether `Z2_astra` (`M=10/4/2, R=64/128/256, k=4`, `leaf_fast_single=True`, `adaptive_halve_z=2.0`, `13.05s` M4 p50) holds zero-loss parity vs. frozen `v1.0` across `2,048` total VAL pairs (`4,096` games).
- **Result:**
  - Extension (`1,536p = 3,072g`, `offset 512..2047`): `WR = 48.62% ± 1.22% (z = -2.22)`, `Spread = -2.43 ± 2.00 (z = -2.38)`, `bag0_lead = -1.52`.
  - **Combined (`2,048p = 4,096g`, `offset 0..2047`):** **`WR = 48.95% ± 1.06% (z = -1.94)`**, **`Spread = -1.64 ± 1.75 (z = -1.84)`**.
- **Diagnosed Cause (Fable + Astra 6.3):** Simultaneous candidate/world cuts (`M=18/6/3 → 10/4/2`, `R=128/256/384 → 64/128/256`) caused irreversible candidate elimination in midgame AND inadvertently shrank `bag 8..14` (`halve_m2=4, R2=128, halve_m3=2`), interacting with `adaptive_halve_z=2.0` at low `R1=64`.
- **Action:** Keep `Z2_astra` strictly as a Fast Consumer preset (~13s p50, ~1pp below `v1.0`). Pivot flagship `<30s` candidate to **`Z3`**: preserve FULL `v1.0` `M=18/6/3, R=128/256/384`, `Q11-S`, `AS12-10L` leaves, and attack Stage-3's `92%` rollout-selection overhead (`rollout_as_policy` = `6L192` / `4L160`) + audited late-bag rollout selection.
