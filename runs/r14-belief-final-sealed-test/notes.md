# r14-belief-final-sealed-test — One-Shot Final Sealed Belief Evaluation

**Script:** `scripts/r14_belief_final_sealed_eval.py` (`153s` on 4×H100, `n_prop=512`, exact enumeration `<=128` leaves, exact rack-vs-leave Jacobian, exact closed-form DP lagged prior convolution, game-cluster paired bootstrap `B=2000` CIs).
**Strict Holdout Discipline:** ALL checkpoints & scalars (`v5_eps11`: `eps=0.1102` from rotated LOO minimax; `q_logit_bma_def`: `eps=0.2585` from self-play dev) were **100% locked BEFORE running this script ONCE** on:
- **`macondo_fresh_256g`:** `256` fresh disjoint Macondo `bestbot-infer` games (`pair_idx 256..511`)
- **`human_sealed_test`:** strictly sealed `69`-file Nigel & World Top-10 human split (`49` NWL23-legal games — never touched during dev/ablation!).

## Results (Exact BITS over Uniform Hypergeometric `P_0`, `[95% cluster CI]`, `CVaR-5%`, `min`, `Δ vs v2_prod [95% CI]`)

### Fresh Disjoint `Macondo bestbot-infer` (`256` games)
| Model | `ALL` Bits (`95% CI`) | `MID` | `LATE` | `CVaR-5%` | `min` | `Δ vs v2_prod` (`95% CI`) |
|---|---:|---:|---:|---:|---:|---:|
| `v2_prod` (`v1.2`, `<2ms`) | `+0.722 [+0.638, +0.809]` | `+0.784` | `+0.497` | `-1.99` | `-2.73` | — |
| `v5_raw` (`eps=0.0`, `<2ms`) | `+0.845 [+0.758, +0.932]` | `+0.945` | `+0.477` | `-2.42` | `-6.45` | `+0.122 [+0.068, +0.172]` |
| **`v5_eps11`** (`eps=0.1102`, `<2ms`) | **`+0.828 [+0.748, +0.908]`** | `+0.916` | `+0.504` | **`-1.78`** | `-3.05` | **`+0.105 [+0.054, +0.154]`** |
| `v5_loo_cal` (`scale=0.46, eps=0.11`) | `+0.630 [+0.582, +0.679]` | `+0.684` | `+0.431` | `-0.77` | `-2.61` | `-0.093 [-0.147, -0.040]` |
| **`q_logit_bma_def`** (stateless, `~12ms`) | **`+1.064 [+1.003, +1.124]`** | `+1.249` | `+0.384` | **`-1.22`** | **`-1.78`** | **`+0.341 [+0.273, +0.409]`** |
| **`lagged_v5_x_qfull`** (DP × BMA) | **`+1.212 [+1.130, +1.295]`** | **`+1.399`** | **`+0.528`** | **`-1.26`** | **`-1.82`** | **`+0.490 [+0.431, +0.549]`** |

### Strictly Sealed `human_sealed_test` (`49` NWL23-legal Nigel/Top-10 games)
| Model | `ALL` Bits (`95% CI`) | `MID` | `LATE` | `CVaR-5%` | `min` | `Δ vs v2_prod` (`95% CI`) |
|---|---:|---:|---:|---:|---:|---:|
| `v2_prod` (`v1.2`, `<2ms`) | `+0.307 [-0.009, +0.587]` | `+0.302` | `+0.344` | `-2.72` | `-2.74` | — |
| `v5_raw` (`eps=0.0`, `<2ms`) | `+0.531 [+0.225, +0.789]` | `+0.561` | `+0.341` | `-2.97` | `-4.58` | `+0.224 [+0.091, +0.385]` |
| **`v5_eps11`** (`eps=0.1102`, `<2ms`) | **`+0.553 [+0.290, +0.778]`** | `+0.586` | `+0.343` | **`-2.09`** | `-2.76` | **`+0.246 [+0.115, +0.410]`** |
| `v5_loo_cal` (`scale=0.46, eps=0.11`) | `+0.459 [+0.312, +0.589]` | `+0.483` | `+0.304` | `-1.07` | `-1.80` | `+0.152 [-0.030, +0.358]` |
| **`q_logit_bma_def`** (stateless, `~12ms`) | **`+0.742 [+0.571, +0.901]`** | `+0.800` | `+0.365` | **`-1.40`** | **`-1.85`** | **`+0.435 [+0.211, +0.676]`** |
| **`lagged_v5_x_qfull`** (DP × BMA) | **`+0.844 [+0.643, +1.032]`** | **`+0.894`** | **`+0.514`** | **`-1.44`** | **`-1.85`** | **`+0.537 [+0.329, +0.766]`** |

## Takeaways
1. **Amortized `<2 ms` drop-in replacement (`Belief v5` `v5_eps11`)** significantly beats `v2_prod` on BOTH fresh Macondo (`+0.105 [+0.054, +0.154]` bits) AND sealed human games (`+0.246 [+0.115, +0.410]` bits, `1.8×` higher) with tighter worst-5% tails on BOTH (`-1.78` vs `-1.99`; `-2.09` vs `-2.72`) — at identical 3.8M size and identical 960k sample budget!
2. **Stateless zero-truncation `ZeroPriorLogitBMAInferrer` (`q_logit_bma_def`)** delivers a massive **`+0.341`** bits on Macondo (`+1.064`) and **`+0.435`** bits on sealed human games (`+0.742`, `2.4×` `v2_prod`) with `CVaR5 = -1.22 / -1.40` (`min = -1.78 / -1.85`)!
3. **Combining lagged `Belief v5` prior × `q_logit_bma_def` (`lagged_v5_x_qfull`)** reaches **`+1.212` bits on Macondo** (`+0.490` over `v2_prod`, `MID +1.399 / LATE +0.528`) and **`+0.844` bits on sealed human games** (`+0.537` over `v2_prod`, `MID +0.894 / LATE +0.514`, **`2.75×`** `v2_prod`)!
