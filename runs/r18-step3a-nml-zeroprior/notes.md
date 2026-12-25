# r18-step3a-nml-zeroprior

- **Hypothesis:** Replace R16's 19-parameter tainted `C1_proper` stacking weights + `0.1102`/`0.2585` floors (fit using hand-picked `sp_partial_dict`/`sp_vocab` simulators) with strictly 0-new-parameter Shtarkov Posterior NML (`NML2 = max(HG, A3)`, exact `-1.000b` floor; `NML3 = max(HG, A2, A3)`, exact `-1.585b` floor) benchmarked solely on 5 parameter-free zero-prior self-play families (`AS-10L`, `AS-4L160`, `ZeroBerry-Q`, `greedy`, `AS10L_miss_top1`; `320` games, `2,656` turns, `N=1024` JK, ZERO human data).
- **Result:**
  - `A3_lagv5_spbma` (0p unprotected): `macro5=+1.2286b`, `strong3=+1.6396b`, `robust2=+0.6120b`, **`worst_CVaR5=-3.922b`, `worst_min=-6.039b`** (catastrophic misses on missed moves).
  - `A7_NML2_A3` (0 new params, `lag_v5(eps=0)`, exact `-1.000b` floor): `macro5=+0.9173b`, `strong3=+1.1903b`, `robust2=+0.5079b`, **`worst_CVaR5=-0.735b`, `worst_min=-0.875b`** (`>2×` safer than `REF_v14`'s `-1.492b` / `-2.050b`).
  - `A8_NML3_full` (0 new params, exact `-1.585b` floor): `macro5=+0.9157b`, `strong3=+1.2049b`, `robust2=+0.4818b`, `worst_CVaR5=-0.859b`, `worst_min=-1.082b`.
  - `A4_eq50_A3` (0p neutral `0.5*HG + 0.5*A3`): `macro5=+0.9307b`, `worst_CVaR5=-0.891b`, `worst_min=-0.978b`.
- **Diagnosed mechanism:** Shtarkov NML achieves a deterministic worst-case floor `-log2(Z) >= -1.000b` (`NML2`) on every single candidate leave with zero fitted parameters, outperforming `A4_eq50_A3` on `strong3` (`+1.1903b` vs `+1.1745b`) and tail safety (`-0.735b` vs `-0.891b`) while eliminating all 19 tainted parameters from `v1.4`.
