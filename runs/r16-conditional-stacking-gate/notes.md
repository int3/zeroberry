# r16-conditional-stacking-gate

## Hypothesis
Astra 6.3 + Fable first-principles Gate A: compare shipped action-evidence BMA (`v1.3`, `eps=0.2585`) against **Conditional Predictive Stacking** (`B_w(R|a) = w_0 U(R) + sum_k w_k B_k(R|a)`, convexly fit for true-rack conditional log-score on strictly zero-prior `seed >= 7.8M` self-play with leak-free LOO `Belief v5`), fixed-`beta` controls (`A2/A3`), equal-weight normalized posteriors (`A4`, zero fitting), and per-game pooled-`beta` (`A8`). Evaluates on 6 zero-prior families + 128 fresh unseen Macondo games + 58g/531t `human_dev_repaired` (69 `human_sealed_test` UNTOUCHED) + `ALLETEN` Ply 22 marginals.

## Result (`595.7s` on 4×H100)
1. **Fable's pre-registered mechanism prediction CONFIRMED:**
   - On `macondo_fresh_dev`, `A6_stack9_strong` gained **`+0.2609b [+0.155, +0.376]`** over `v1.3` (`+1.489` vs `+1.228`), concentrated entirely on **high-informativeness (`HIGH_info_KL`) turns (`+0.302b` vs `A1_bma_raw`, `+0.447b` vs `v1.3`)** while flat (`-0.025b`) on `low_info_KL` turns! Identical pattern on `sp_late_search` (`+0.269b` high-KL vs `-0.042b` low-KL).
   - Also exposed why static `A6_stack9_strong` (`w_64=48.6%`) regressed on `human_dev` (`-0.123b`): it over-weighted `beta=64` in `bag <= 14` (`-0.217b` Macondo, `-0.475b` human, `-0.356b` `sp_partial_dict`) while gaining strongly in `bag >= 15` (`+0.387b` Macondo).
2. **Standout zero-prior conditional stacking models (ZERO human/Macondo data, ZERO tuning on ALLETEN!):**
   - **`A6_stack9_strong_mm`** (minimax over 5 strong zero-prior families: `[w_u=0.153, b2=0.028, b4=0.379, b8=0.127, b16=0.127, b64=0.186]`):
     - `human_dev_repaired`: `+0.746` vs `+0.756` (`-0.011 [-0.091, +0.077]`), **SAFER `CVaR5` (`-1.649` vs `-1.673`), identical `9` (`1.69%`) severe misses!**
     - `macondo_fresh_dev`: **`+1.299` (`+0.071b`)**, `CVaR5 -1.409`, `0.65%` miss.
     - `sp_partial_dict`: **`+0.817` (`+0.184b [+0.042, +0.396]`)**; `sp_as10`: **`+0.092b`** (safer `CVaR5`); `sp_greedy`: **`+0.020b`**.
     - `ALLETEN` Ply 22: **`P(S)=84.9%, P(E)=90.4%, P(ERS)=50.2%`, `EIRSTU=1.46% (+2.459b)`** (highest true-leave score of all 11 models, `+0.62b` above `v1.3`!).
   - **`A7_stack9_imp_vis`** (fit on `{sp_vocab, sp_partial_dict}`: `[w_u=0.087, b2=0.067, b4=0.265, b8=0.149, b16=0.155, b64=0.278]`):
     - `human_dev_repaired`: **`+0.754` (`-0.003 [-0.103, +0.108]`)**, `CVaR5 -2.065`, `22` misses.
     - `macondo_fresh_dev`: **`+1.401` (`+0.174b [+0.079, +0.280]`)**; `sp_as10`: **`+0.249b`**; `sp_partial_dict`: **`+0.160b`**.
     - `ALLETEN` Ply 22: **`P(S)=89.0%, P(E)=92.8%, P(ERS)=58.3%`, `EIRSTU=1.45% (+2.446b)`**!
   - **`A4_eq8_e05`** (ZERO fitting! `0.05*U + 0.95*(1/8) sum B_k`):
     - `human_dev_repaired`: `+0.741` (`-0.015`), **SAFER `CVaR5` (`-1.613 vs -1.673`), FEWER misses (`7` vs `9`)**, `+0.049b` Macondo, `+0.115b` `sp_partial_dict`, `+0.074b` `sp_greedy`, `ALLETEN` `P(S)=86.3%, P(ERS)=48.7%, EIRSTU=+2.259b`!
   - **Per-game pooled `beta` (`A8`):** KILLED (`-0.12` to `-0.55b` on humans, `CVaR5 -4.1..-9.2`, `14–17%` misses — confirming Astra's diagnosis that pooling a misspecified scalar `beta` causes overconfidence blowups).

## Verdict
Conditional predictive stacking cleanly resolves single-turn BMA's high-informativeness collapse! `A6_stack9_strong_mm` & `A4_eq8_e05` preserve/improve human tail safety while gaining `+0.05..+0.07b` on Macondo, `+0.11..+0.18b` on partial-dict, and doubling `ALLETEN` `P(ERS)` (`24.6% -> 50%`) + `+0.62b` on `EIRSTU`. Separating `bag >= 15` vs `bag <= 14` stacking weights is the obvious next zero-training refinement (fixing the late-bag `w_64` over-sharpness). `human_sealed_test` (69g) remains untouched.
