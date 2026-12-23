# r14-belief-gate2c — Exact Non-Circular `bag 1–2` Decision Leverage (`202` Macondo Turns)

**Script:** `scripts/r14_belief_gate2c_decision_leverage.py` (`794.5s` on 2×H100, `512` Macondo `VAL offset 80000` games → `202` non-decided `bag 1–2` turns across `202` distinct games)
**Evaluation (100% non-circular):** Every candidate belief (`uniform`, `v2_prod`, `q_full_logit_bma`, `lagged_v2_x_qfull`, `oracle_true_rack`) picks its `argmax` move over exact `bag 1–2` worlds (`128k` MovegenBudget `bag == 0` alpha-beta), and the chosen move is scored against the **exact `128k` `bag == 0` solver under the TRUE hidden opponent rack `R_true`**!

## Results (`ALL`: `202` turns; `bag == 1`: `119` turns; `bag == 2`: `83` turns)

| Belief | `ALL` WP (`n=202`) | `Δ vs uniform` (bps, 95% CI) | `Δ vs v2_prod` (bps, 95% CI) | `bag == 1` (`Δ vs unif / v2`) | `bag == 2` (`Δ vs unif / v2`) | `ALL` Bits (`CVaR5 / min`) |
|---|---|---|---|---|---|---|
| `uniform` | `53.465%` | `0.0` | `0.0 [-198, +198]` | `48.74%` (`0 / -84`) | `60.24%` (`0 / +121`) | — |
| `v2_prod` | `53.465%` | `0.0 [-198, +198]` | `0.0` | `49.58%` (`+84 / 0`) | `59.04%` (`-121 / 0`) | `+0.206` (`-2.36 / -2.71`) |
| **`q_full_logit_bma`** | **`54.950%`** | **`+148.5 [0.0, +346.5]`** | **`+148.5 [0.0, +346.5]`** | **`51.26%` (`+252 / +168`)** | **`60.24%` (`0 / +121`)** | `+0.128` (`-4.17 / -7.66`) |
| **`lagged_v2_x_qfull`** | **`54.703%`** | `+123.8 [-24.8, +321.8]` | `+123.8 [-24.8, +321.8]` | `50.84%` (`+210 / +126`) | `60.24%` (`0 / +121`) | **`+0.312`** (`-4.20 / -7.89`) |
| `oracle_true_rack` | `58.911%` | `+544.6 [+272, +842]` | `+544.6 [+272, +866]` | `53.36%` (`+462 / +378`) | `66.87%` (`+663 / +783`) | — |

## Key Findings
1. **`q_full_logit_bma` beats BOTH `uniform` and `v2_prod` by `+148.5 bps` (`[0.0, +346.5]`) with ZERO regressions across all `202` turns (`min = 0.0`, `cvar5 = 0.0`)!** On `bag == 1`, it gains `+252.1 bps` over `uniform` (`+168.1 bps` over `v2_prod`), capturing **`54.5%`** of the entire Oracle true-rack ceiling (`+462.2 bps`)!
2. **`lagged_v2_x_qfull` achieves the highest `bag 1–2` log-score (`+0.312` bits vs `v2_prod` `+0.206`)** and `+123.8 bps` decision WP.
3. **Tail protection confirmed needed:** Unmixed `q_full_logit_bma` had `min = -7.66` bits (`cvar5 = -4.17`) on `bag 1–2` due to the `-log(mean_n_legal)` tier-0 penalty, directly confirming Fable + Astra 6.3's recommendation to separate proper all-action BMA from a calibrated defensive posterior mixture `(1 - eps) P_bma + eps P_unif`.
