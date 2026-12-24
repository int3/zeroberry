# r16-gate-c-valuation-diversity

## Hypothesis
Astra 6.3 + Fable strictly zero-prior Gate C: add 3 pre-screened, 100% parameter-free zero-prior valuation-diversity families (`sp_greedy`, `sp_coarse_nlv1`, `sp_full_search`, 96g each at `seed >= 9.0M`) to Gate B's 5 families (`768` total zero-prior games across 8 diverse families) and re-run the **exact same** Rockafellar-Uryasev convex `CVaR5`-safe minimax regret solver. Test whether structured valuation diversity organically induces intermediate-temperature mass (`T = 4..32` pts) and improves out-of-family transfer.

## Result (`427.3s` on 8×H100)
1. **Astra pre-inclusion check confirmed missing regret axis:**
   - `sp_greedy`: `0: 39.2% | (0,2]: 12.4% | (2,5]: 15.0% | (5,10]: 16.8% | >10: 16.6%`
   - `sp_coarse_nlv1`: `0: 58.5% | (0,2]: 15.1% | (2,5]: 15.8% | (5,10]: 8.3% | >10: 2.3%`
   - `sp_full_search`: `0: 65.8% | (0,2]: 17.6% | (2,5]: 10.1% | (5,10]: 3.2% | >10: 3.3%`
2. **Exact scientific prediction CONFIRMED — organic mid-temperature emergence + lower `w_u`:**
   - Locked full-96g/fam `C1_linear_sp` weights (`[U, T=128, 64, 32, 16, 8, 4, 2, 1]`):
     - `w0` (`bag=0`):  `[0.2011, 0, 0, 0, 0.1504, 0.0346, 0.1316, 0.1752, 0.3071]` (`w_u` dropped `0.293 -> 0.201`!)
     - `w1` (`bag=86`): `[0.2546, 0, 0, 0.0795, 0.0729, 0.0123, 0, 0, 0.5807]` (`w_u` dropped `0.354 -> 0.255`; `16.5%` mid-temp mass emerged from `0.8%`!)
3. **Held-out 8-family VAL (`384g`) & 8-fold LOFO:**
   - `C1_linear_sp` beat `v1.3` (`WstEnvRg -0.3150 vs -0.5596`, `le14_Wst +0.5057 vs +0.1107`, **safer `CVaR5` on ALL 8/8 families!**), beat `GateB_B1_sp` (`WstEnvRg -0.3150 vs -0.4446`, `+0.130b` `sp_greedy`, `+0.062b` `sp_partial_dict`), and beat both `C0_static_sp` (`le14_Wst +0.577 vs +0.472` LOFO) and `C3_linear_sp_lv` (simpler & better on `WstEnvRg`, `le14_Wst`, `WstCVaR5`).

## Verdict
Lock **`C1_linear_sp`** as the single Gate C zero-prior winner; proceed to one-shot confirmation on brand-new Macondo block (`768..1024`), `ALLETEN` Ply 22 exact `bag==0`, and paired pre-endgame decision bank before unsealing `69` `human_sealed_test` games once.
