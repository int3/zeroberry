# r18-step2-signed-gadget

- **Hypothesis:** Test Fable's Signed-Margin Resolve Gadget (`S(x) = sum_L p_hg(L) [min(D(x,L), s(L)) - min(0, s(L))] >= 0` using unclipped signed opponent margin `s(L)`) across all 4 bag phases (`bag 1`, `3..7`, `8..14`, `15..45`; `n=231` VAL turns, split-half OOS validation).
- **Result:**
  - Even with `P(s > 0) = 43.6%` rational mass and `E[s | s > 0] = +2.66%` positive credits, single-rack `S_H(x) >= 0` retained **`0.0%` pure capacity** and only **`10.1–14.6%` mixed capacity** overall (`bag 3..7`: `2.8–5.3%`, `bag 8..14`: `27–31%`, `bag 15..45`: `12–17%`).
  - Policy A (Pure Maximin) achieved `S_in = +0.76 bp`, `S_oos = -2.71 bp`, `dWP = -5.44 ± 4.27 bp`.
- **Diagnosed mechanism:** Same single-rack bottleneck as Step 1 — enforcing safety pointwise at a single realized rack $H$ fails to average over our own hidden rack $H \mid T$, making the LP overly pessimistic. Also confirmed never to importance-reweight a small `64`-leaf uniform sample to score sharp posteriors (ESS collapses to ~5).
