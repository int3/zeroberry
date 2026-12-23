# Rung 15 — Kill-Gate G0: Zero-Training Headroom for Belief-Conditioned AS-10L

## Hypothesis
Before investing GPU-hours training a belief-conditioned `ZeroBerry-AS-10L` (`+ Delta[27]` zero-init), measure zero-training headroom on 96 fresh `VAL` games (`pair_offset=94000`, `551` turns, `96` CRN worlds/cand, `lagged_v5_x_qfull` belief, `W1-exact` `eg_budget=16000`):
1. Candidate recall (Channel a): how often does blind `AS-10L` omit the true-leave optimal move outside its top-18 shortlist?
2. Reordering leverage (Channel b): how much does belief-weighted rollout (`B`) beat uniform (`U`) within top-18?

## Result (`runs/r15-belief-as-g0-gate/report.json`, 3,545s)
- **ALL (`n=551`, `5.74/g`)**: `top18_reg = 11.2 bps` (`>0` on only `3.3%` of turns, `p90 = 0.0 bps`), `top24 = 10.2 bps`; `reg(U->T) = 121.3 bps`, `reg(B->T) = 109.2 bps` -> `reg(U) - reg(B) = +12.1 ± 24.0 bps` (`z = +0.99`, game-clustered `+70 ± 76 bps/game`).
- **By bag:**
  - `bag 35..75` (`n=335`): `top18_reg = 0.6 bps` (`>0`: `1.8%`), `reg(U)-reg(B) = +7.2 ± 12.8 bps`.
  - `bag 15..34` (`n=139`): `top18_reg = 6.0 bps` (`>0`: `2.2%`), `reg(U)-reg(B) = +19.9 ± 32.2 bps`.
  - `bag 8..14` (`n=44`): `top18_reg = 16.6 bps` (`>0`: `9.1%`), `reg(U)-reg(B) = +143.2 ± 191.4 bps`.
  - `bag 3..7` (`n=33`): `top18_reg = 132.6 bps` (`47%` of all `top18_reg` came from 1 single `bag=4` turn `game_seed=194052` where `reg_u_vs_t18 = 0.0`, and production `late_peg_all_legal=True` already evaluates all legal moves at `bag <= 7`).
- **By `bag >= 22` vs `bag <= 21` (Fable check):** `bag >= 22` (`n=431`): `reg(U)-reg(B) = +15.0 ± 6.1 SE bps/turn (z = +2.45)`; `bag <= 21` (`n=120`): `+1.7 ± 51.9 SE bps/turn`.

## Diagnosed Cause & Verdict (Unanimous Fable + Astra 6.3 Review)
- **KILL Belief-conditioned `AS-10L` for R15/v1.3 (and defer blind `AS-10L` refresh).**
- Top-18 candidate recall is already near-saturated (`11.2 bps` biased upward by max-of-48 winner's curse on 96 worlds; `5.9 bps` excluding the 1 outlier; `top24` only recovers `1.0 bps`).
- `std_w(B-U)` (`173.7` top KL vs `168.8` bottom KL) was dominated by independent-rack 96-world MC noise (~150 bps floor), and `KL` was computed against lag-tilted `prior_weights` rather than uniform.
- Retraining `AS-10L` would also void v1.2 weight parity across certified Nigel/VAL runs without clear full-search headroom. Focus R15 compute on profiling/optimizing `lagged_v5_x_qfull`, a paired belief decision bank (`uniform` vs `v2` vs `v5` vs `lagged_bma` under disjoint true-leave worlds), higher-N Nigel endgame verification, and `v1.3` confirmation + `bestbot-infer` benchmark.
