# r16-gate-b-zeroprior

## Hypothesis
Astra 6.3 + Fable strictly zero-prior Gate B (`480` fresh disjoint zero-prior self-play games at `seed >= 8.5M`, `96g × 5` strong families `{sp_as10, sp_as4, sp_late_search, sp_vocab, sp_partial_dict}`, interleaved 50/50 FIT/VAL + 5-fold LOFO; ZERO human/Macondo/ALLETEN data):
1. Diagnose why static `logit_wp` stacking over-sharpened `bag <= 14` by measuring MLE `beta_hat(b)` and `d(logit_WP)/d(spread)` across **logit-WP, raw WP, and spread (points)** from the exact same `ZeroBerry-Q` pass (0 extra GPU calls).
2. Test Astra's continuous convex Bernstein bag-linear stacking (`w(b) = (1-x)w0 + x*w1`, `x=b/86`, zero magic cutoffs) and kept-leave `lv_S_only` under **minimax regret** (and Rockafellar-Uryasev convex `CVaR5 >= v1.3` tail safety, zero magic constants).

## Result (`450.7s` on 8×H100)
1. **Fundamental unit discovery (Fable Diagnostic 1 & 2):**
   - Local slope `d(logit_WP)/d(spread)` steepens **`3.2×`** from `bag 46..86` (`0.020/pt`) to `bag 1..7` (`0.063/pt`), causing `logit_wp` to blow up late (`sp_partial_dict` `bag 1..7`: `logit_wp -0.210b` vs `spread +0.479b`, `+0.69b`!).
   - Switching to `ZeroBerry-Q`'s own `spread` head (`q_sp`, 0 extra params, 0ms extra GPU cost) wins **BOTH bulk and tail** in `bag <= 14` (`sp_as10` tail `-1.79 -> -0.57b`, bulk `+0.97 -> +1.28b`; `sp_partial_dict` bulk `+0.73 -> +1.17b`) and jumps 5-fold LOFO `le14_Wst` from `-0.665` to `+0.287` (`+0.95b`!).
2. **Tail-safety diagnosis & exact convex resolution:**
   - Unconstrained minimax regret allowed `w_u -> 0.004..0.03` (`WstCVaR5 = -2.9..-3.3` vs `v1.3`'s `-1.71`), whereas `raw_mm` put `1.00` dual weight on `sp_partial_dict`.
   - Enforcing Rockafellar-Uryasev convex `CVaR5(f, w) >= CVaR5(f, v1.3)` on FIT (zero magic constants!) yielded clean spike-and-slab stacking that beats `v1.3` across ALL 5 held-out VAL families (`+0.10..+0.31b`) with **safer `CVaR5`** on every family!
3. **Strict 5-fold LOFO (`CVaR5`-safe minimax regret) + Fable 1-SE selection:**
   - `v13_ctrl`: `LOFO_WstRg = -0.5315`, `MeanBits = +1.183`, `le14_Wst = +0.045`, `WstCVaR5 = -1.712`
   - `B0_static_lgt`: `LOFO_WstRg = -0.3733`, `MeanBits = +1.339`, `le14_Wst = -0.105`, `WstCVaR5 = -1.355`
   - `B0_static_sp`: `LOFO_WstRg = -0.2733`, `MeanBits = +1.390`, `le14_Wst = +0.463`, `WstCVaR5 = -1.647`
   - **`B1_linear_sp`**: **`LOFO_WstRg = -0.2641`, `MeanBits = +1.394`, `le14_Wst = +0.500`, `WstCVaR5 = -1.632`** (beats `B0_static_sp` by `3.6–5.6σ` on VAL!)
   - `B3_linear_sp_lv`: `LOFO_WstRg = -0.2532`, `MeanBits = +1.397`, `le14_Wst = +0.503`, `WstCVaR5 = -1.617` (within 1 SE of `B1_linear_sp` on `sp_vocab` & `sp_partial_dict`: `-0.0001±0.0014`, `+0.0037±0.0040`).

## Verdict
Under Fable's pre-registered 1-SE simplicity rule, **`B1_linear_sp` (CVaR5-safe minimax regret on `spread` utility)** is the single locked zero-prior winner (`w0 = [0.2933, 0, 0, 0, 0.0337, 0.0543, 0.0674, 0.1612, 0.3901]`, `w1 = [0.3539, 0, 0, 0, 0.0077, 0, 0, 0, 0.6384]`), advancing to one-shot confirmation on 256 brand-new Macondo games + `human_dev`.
