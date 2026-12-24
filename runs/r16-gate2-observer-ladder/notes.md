# r16-gate2-observer-ladder

## Hypothesis
1. **Part A (True-Rack Observer Ladder):** Test whether replacing `ZeroBerry-Q` (`1.8M`) with `AS-4L` (`1.3M`) or `AS-10L` (`7.2M`) as the action-likelihood observer inside inverse-planning belief improves 5-fold game-grouped CV action prediction NLL across `bestbot_infer` (`128g`), `zb_search` (`128g`), and `human_dev` (`59g`; `69` `human_sealed_test` untouched), especially in late pre-endgame (`bag <= 14`).
2. **Part B (`Belief v5` Architecture Bottleneck Check):** Measure `Belief v5` vs `qfull` in-distribution on `sp_as10_eval` (`64g`) split by `bag <= 14` vs `bag >= 15` to see where amortized `Belief v5` actually leaves information on the table.

## Result
- **Part A — `Q` CRUSHES standalone `AS-4L` and `AS-10L` in `bag <= 14` across ALL 3 populations (both all-legal AND restricted to Q's top-48 moves!):**
  - `bestbot_infer` `bag <= 14` (`n=262`): `Q = 5.241b (top1 32.8%)`, `AS-4L = -0.473b [-0.791, -0.194]`, `AS-10L = -0.334b [-0.647, -0.037]`; even on `le14_q48` (`n=217`): `AS-4L = -0.367b`, `AS-10L = -0.257b`, `Q+AS10 = +0.062b [-0.030, +0.144]`.
  - `zb_search` `bag <= 14` (`n=274`): `AS-4L = -0.720b`, `AS-10L = -0.474b`; on `le14_q48` (`n=245`): `AS-4L = -0.651b`, `AS-10L = -0.321b`.
  - `human_dev` `bag <= 14` (`n=94`): `Q = 5.260b (top1 34.0%)`, `AS-4L = -0.567b`, `AS-10L = -0.522b`; on `le14_q48` (`n=77`): `AS-4L = -0.484b`, `AS-10L = -0.291b`, `Q+AS10 = +0.061b [-0.069, +0.195]`.
  - Meanwhile in **midgame (`bag >= 15`, top-48 Q)**: `AS-10L` beats `Q` on bots (`bestbot_infer +0.144b`, `Q+AS10 +0.233b`, top1 `64.3 -> 70.6%`; `zb_search +0.265b`, `Q+AS10 +0.383b`, top1 `70.9 -> 77.3%`) and ties `Q` on humans (`-0.020b`, `Q+AS10 +0.025b`).
- **Part B (`sp_as10_eval` in-dist, `531` turns) — RETRACTED (Fable audit caught selection artifact):**
  - `v5_bits` across all 531 turns is unbiased (`+0.955b` `bag >= 15`, `+0.947b` `bag <= 14`), **but** `qfull_bits_on_matched` conditioned on `true_leave` landing inside 256 sampled particles (`136/414` midgame, `80/117` late), inflating midgame `qfull` by outcome selection bias! Unbiased explicit-true-leave scoring in `r16-crab2-prior-lik-diag` (`521` turns, zero conditioning) gives `qfull_only = +1.509b` (`bag >= 35`), `+1.195b` (`15..34`), `+1.048b` (`8..14`), `+0.959b` (`3..7`), `+0.620b` (`1..2`).

## Verdict
**KILL replacing `Q` with `AS-4L`/`AS-10L` in late-game (`bag <= 14`) rack inference!** Static `AS` is sharper/miscalibrated on extreme late-game WP logits where search/humans play non-obvious pre-endgame moves, whereas `Q` is better calibrated across all 3 populations. Midgame (`bag >= 15`) shows a modest bot-only `Q+AS10` gain (`+0.233b` Macondo, `+0.025b` human), and `v1.3` already uses `qfull` across `bag 1..86`.
