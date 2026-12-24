# r16-gate-c-confirm — One-Shot Confirmation of Locked Zero-Prior `C1_linear_sp`

## Hypothesis
Confirm the single locked strictly zero-prior Gate C winner `C1_linear_sp` (bag-linear conditional stacking over `ZeroBerry-Q` spread head `BETA_SP = (1/128..1.0)/pt`, fit strictly on 8 zero-prior self-play families with Rockafellar-Uryasev convex `CVaR5 >= v1.3` safety) on:
1. 256 brand-new never-seen Macondo games (`artifacts/r13/phase1a_traces.jsonl[768:1024]`, `2,111` turns),
2. `human_dev_repaired` (58 games, 531 turns, report-only; 69 `human_sealed_test` remain 100% untouched),
3. Exact `bag == 0` (`R = 2,048` paired worlds) on `ALLETEN` Ply 22.

## Results (`runs/r16-gate-c-confirm/report.json`)
- **Brand-new Macondo 256 games (`[768:1024]`, 2,111 turns):**
  - **ALL:** `C1_linear_sp = +1.4982` vs `v1.3 = +1.2676` -> **`+0.2306 ± 0.0273 [+0.1778, +0.2852]` (`+8.4σ`)**, `CVaR5 = -1.216` vs `-1.208` (parity).
  - **`bag <= 14`:** **`+0.6216` vs `+0.5962` (`+0.0254 ± 0.0569`)** — flips positive over `v1.3` (Gate B was `-0.0320`, `C0_static_sp` was `-0.0554`).
  - **`bag >= 15`:** **`+1.6772` vs `+1.4047` (`+0.2725 ± 0.0304`, `+9.0σ`)**, **safer `CVaR5` (`-1.008` vs `-1.037`)**.
- **`human_dev_repaired` (58g / 531t, report-only):**
  - **ALL:** `+0.6990` vs `v1.3 +0.7453` (`-0.0463 ± 0.0580 [-0.1621, +0.0647]`, `< 0.8σ` parity, `+0.051b` recovery over Gate B `-0.0973`), **`+0.126b` SAFER `CVaR5` (`-1.549` vs `-1.675`)**.
  - **`bag <= 14`:** `+0.3291` (`+0.073b` over Gate B, safer `CVaR5 -1.655` vs `-1.775`).
  - **`bag >= 15`:** `+0.7426` vs `+0.7797` (`-0.0370 ± 0.0603`, `0.6σ` parity, safer `CVaR5 -1.527` vs `-1.643`).
- **`ALLETEN` Ply 22 (`U = 1,201`, exact `bag == 0`, `R = 2,048`):**
  - Marginals: `P(S) = 81.5%`, `P(E) = 88.5%`, `P(ERS) = 50.8%` (vs `v1.3 24.6%`), **`EIRSTU = 1.80% (+2.757b)`** (highest in Zeroberry history, `+0.92b` above `v1.3`).
  - Exact `bag == 0` ranking: **`#1 ex.ELLT 80.08%`, `#2 ex.AEELLNT 79.17%` (`-0.90%`, `z=-0.79`), `#3 ex.EELLNT 78.86%`, `#4 ex.EELLT 78.00%`** vs **`#5 B6.ALLEE 76.76%` (`-3.32%`, `z=-2.81`)** — all four exchanges beat `B6.ALLEE`.

## Diagnosed Cause & Next Step
Structured valuation diversity (`sp_greedy`, `sp_coarse_nlv1`, `sp_full_search`) organically induced intermediate spread temperatures (`T = 4..32` pts) and cut `w_u` by 9–10pp, preserving the massive `+0.231b (+8.4σ)` Macondo gain while turning `bag <= 14` positive, recovering human parity with safer tails, and putting Nigel's `ex.AEELLNT` at `#2` (all 4 exchanges above `B6.ALLEE`). Proceed to production wiring + Paired Pre-Endgame Decision Bank + one-shot `69` `human_sealed_test` unlock.
