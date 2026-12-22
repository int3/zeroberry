# r11-wave1-shadow-racing

**Hypothesis:** Test whether principled within-stage racing (finite-population SWOR Empirical-Bernstein vs Fable's single-parameter EB Expected-Opportunity-Cost whole-stage exit) saves Stage-2/3 worlds at `< 0.5 bps` regret on `160` fresh `TRAIN` games (`1,452` searched turns, strict 50/50 tune/confirm split).

**Result (confirm split, `738` turns):**
- SWOR Empirical-Bernstein (`s2_mid`): saves only `0.1% / 1.4% / 3.6%` at `alpha = 1e-3 / 1e-2 / 5e-2` (worst-case `[0,1]` range bound is `~10×` looser than CRN paired differences). **Rejected.**
- EB EOC (`s2_mid`, looks `[96, 192, 288, 384]`): `eps=0.5 bps` saves `33.4%` (`0.02 bps` regret), `eps=1.0 bps` saves `36.7%` (`0.05 bps`), **`eps=2.0 bps` saves `40.9%` (`0.08 bps` regret, `0.92%` flips)**.
- EB EOC (`s3_mid`, looks `[96, 192, 288, 384]`): `eps=1.0 bps` saves `20.7%` (`0.03 bps`), **`eps=2.0 bps` saves `25.3%` (`0.35 bps` regret)**.
- EB EOC (`s2_late`, `bag 3..14`, looks `[64, 128, 192, 256]`): `1.10..4.03 bps` regret even at `eps=0.5 bps`. **Rejected for late game** due to discrete binary `{0,1}` endgame tails.

**Decision:** Adopt midgame-only (`bag >= 15`, WP-scale) EB EOC (`eoc_chunk_worlds=96`) and test `1.0 bps` vs `2.0 bps` on the CRN root-decision bank.
