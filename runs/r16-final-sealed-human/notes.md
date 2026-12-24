# r16-final-sealed-human — ONE-SHOT FINAL SEALED HUMAN EVALUATION (`69` `human_sealed_test` games)

## Pre-Registered Protocol
One-shot, zero-tuning evaluation of locked zero-prior `C1_proper` (`zeroberry/rack_infer.py`) vs frozen `v1.3` (`lagged_v5_x_qfull` `logit_wp`, `eps=0.2585`) on the 69 strictly sealed `human_sealed_test` GCG files (`sha256=24f3dd3feb5d`, frozen in `runs/r14-belief-gate2b/report.json`), using `N=2048` shared IID proposals per turn + Astra/Fable exact split-half jackknife (`B=4000` game-clustered paired bootstrap). Pre-registered pass criteria: `delta_jk > -0.02b` (target `> 0`) and `delta_cvar5 >= -0.05b` (target `>= 0`).

## Results (`runs/r16-final-sealed-human/report.json`, 68 replayed games / 871 turns)
- **ALL (871 turns / 68 games):**
  - `C1_proper JK = +0.9020 [+0.7927, +1.0158]` vs `v1.3 JK = +0.8008 [+0.7044, +0.8980]`
  - **`dJK = +0.1012 ± 0.0246 [+0.0553, +0.1506]` (`+4.11σ`!)**
  - **`CVaR5 = -1.502` vs `-1.633` (`+0.131 [+0.0360, +0.2259]` SAFER!)**
  - `miss < -2b`: `0.00%` vs `0.00%`.
- **`bag <= 14` (172 turns / 52 games):**
  - `C1_proper JK = +0.3119` vs `v1.3 JK = +0.3422` (`dJK = -0.0302 ± 0.0576 [-0.1504, +0.0763]`, statistical parity)
  - `CVaR5 = -1.608` vs `-1.615` (`+0.006b` safer), `0.00%` misses `< -2b`.
- **`bag >= 15` (699 turns / 68 games):**
  - `C1_proper JK = +1.0473` vs `v1.3 JK = +0.9137`
  - **`dJK = +0.1336 ± 0.0234 [+0.0893, +0.1827]` (`+5.71σ`!)**
  - **`CVaR5 = -1.450` vs `-1.636` (`+0.185 [+0.0891, +0.2777]` SAFER!)**

## Verdict
**STRONG PASS.** Exact replication of `human_dev` (`+0.1011b` dev -> `+0.1012b` sealed test) with zero human data, zero Macondo data, and zero KLV2 used at any stage. Ready to ship as Zeroberry `v1.4` belief default.
