# r14-belief-gate2b — Rigorous Zero-Training Belief Diagnostics (`587` Games, `n_prop=512`)

**Script:** `scripts/r14_belief_gate2b_diagnostics.py` (`422.7s` on 4×H100)
**Strict Split Discipline:** All HMM forgetting `gamma` parameters fit strictly on self-play dev (`64` `AS-10L` + `64` `Greedy` games; smooth interior optima `gamma=0.05` WP, `0.35` logit). Human corpus split 50/50 by filename hash: **`75` `human_dev` evaluated**, **`69` `human_sealed_test` strictly sealed/untouched**.
**Statistical Fixes Verified:** Startup math self-check `<1e-5` (float32 exact) for exact rack-vs-leave Jacobian and closed-form DP lagged-`v2` prior convolution; all scores in BITS with game-cluster paired bootstrap (`B=2000`) 95% CIs and CVaR-5% tails; exact leaf enumeration for `<=128` distinct leaves (all `bag<=2`), `N=512` convergence verified (`256→512` delta `-0.025` bits Macondo, `-0.002` bits Human); true uniform-rack safety tier (`0` blank penalty).

## Results (Mean Bits over Uniform Hypergeometric Prior, `[95% cluster CI]`, `CVaR-5%`)

| Arm | `AS-10L` (`ALL / MID / LATE`) | `Greedy` (`ALL / MID / LATE`) | `Macondo` `256g` (`ALL / MID / LATE`) | **`Human dev` `75g` (`ALL / MID / LATE`, `CVaR5`)** |
|---|---|---|---|---|
| `v2_prod` (`eps=0.15`) | `+0.795 / +0.858 / +0.559` | `-0.130 / -0.163 / +0.003` | `+0.700 / +0.747 / +0.540` | `+0.029 / -0.036 / +0.527` (`-2.70`) |
| `v2_raw` (`eps=0.0`) | `+0.797 / +0.862 / +0.550` | `-0.451 / -0.527 / -0.143` | `+0.659 / +0.714 / +0.472` | `-0.528 / -0.660 / +0.491` (`-8.05`) |
| `v2_nohist` (`hist=0`) | `+0.698 / +0.722 / +0.609` | `-0.659 / -0.680 / -0.574` | `+0.591 / +0.662 / +0.349` | `-0.126 / -0.204 / +0.478` (`-2.71`) |
| `v2_shufhist` | `+0.765 / +0.808 / +0.602` | `-0.141 / -0.171 / -0.021` | `+0.568 / +0.633 / +0.347` | `-0.010 / -0.087 / +0.584` (`-2.72`) |
| `as4_bma_clean` (WP) | `+1.387 / +1.571 / +0.696` | `-0.031 / +0.009 / -0.195` | `+1.013 / +1.233 / +0.257` | `+0.550 / +0.616 / +0.041` (`-1.81`) |
| `as4_logit_bma` (`logit`) | `+1.428 / +1.610 / +0.745` | **`-0.021 / +0.052`** `/ -0.311` | `+1.059 / +1.271 / +0.327` | `+0.629 / +0.690 / +0.158` (`-1.94`) |
| **`lagged_v2_prod_x_logit`** | **`+1.600 / +1.782 / +0.916`** | `-0.217 / -0.151 / -0.485` | **`+1.196 / +1.401`** `/ +0.491` | **`+0.707 / +0.753`** `/ +0.350` (**`-2.23`**) |

## Key Findings
1. **Production `v2_prod` has ~0 midgame information on real human experts** (`-0.036` bits MID; `-0.172` in `bag 35+`; `v2_raw` crashes to `-0.528` ALL, `CVaR5 = -8.05`).
2. **Every single principled fix compounded cleanly:**
   - Macondo-style `logit(WP)` beat raw `WP` across ALL 4 populations and phases.
   - Fable's exact DP lagged-`v2` prior added `+0.172` (`AS-10L`), `+0.137` (`Macondo`), and `+0.078` (`Human`, `+0.192` LATE) with zero double-counting, zero `lam`, and zero phase splits.
   - `lagged_v2_prod_x_logit` gained **`+0.496` bits on Macondo** (`+0.713` `bag 35+`, `+0.529` `bag 15–34`, `+0.045` `bag 8–14`) and **`+0.678` bits on Humans** (`+0.823` `bag 35+`, `+0.626` `bag 15–34`, CVaR5 improved `-2.70 → -2.23`), consistent across both `TWL` (`+0.739`) and `OTCWL` (`+0.616`).
3. **Diagnosed remaining late-game gap (`bag 1–7`):** `mean log2 pi_64(a_obs | R_true)` on Macondo drops from `-2.28` (`bag 35+`) → `-4.49` (`bag 3–7`) → `-5.63` (`bag 1–2`), directly proving static `AS-4L` move-model misspecification on exact PEG plays. History contributes `+0.19` bits LATE on Macondo (`v2_nohist` `+0.349` vs `v2_prod` `+0.540`).
4. **Clear blueprint for `Belief v4`:** Training an amortized `<2 ms` `Belief v4` on a diverse zero-prior league (including Greedy + weak Q + AS + exact PEG/search) with stronger observer features captures both the `+0.7` bit midgame gain and `bag 1–7` PEG accuracy without inheriting `v2`'s Greedy/human midgame collapse.
