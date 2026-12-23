# Rung 14 Report — Endgame Exactness, GCG Play-Through Fix, Principled Belief Redesign (`Belief v5` + `ZeroPriorLogitBMAInferrer`), & Iconic Nigel Verification

## Executive Summary

Rung 14 resolved four structural defects discovered during the Rung 13 autopsy & Nigel position analyses and delivered two cleanly verified upgrades ready for `v1.3`:

1. **Workstream 1 — Endgame & Pre-Endgame Exactness Suite (LOCKED for `v1.3`):**
   - Verified phase split: `late_eg_retry=True` (fixes permanent `tried_eg` endgame lockout), `late_eg_no_trunc_fw=True` at `bag 3..14` (`8k`: `-57.1%` world flips vs `v1.2`, `-31.4%` vs `retry_only`, `p < 0.005`, `1.36×` faster than `v1.2`), `bag12_eg_no_trunc_fw=False` at `bag 1–2` (`32k`: `0.00 bps` proven-ref regret on all `109` turns, `83.5 bps` ALL), and `eg_close_fw_exact_only=True` at `bag == 0`.
   - **Certified Interval BnB (`runs/r14-interval-bnb-banka`):** `0` soundness violations across `109` proven-ref turns and `0` contradictions across `210` turns across all 5 arms. Rejected `bag12_minimax_select=True` for online `32k` play (`+408–436 bps` regression from pessimistic `argmax L_m` when `~80%` of turns don't certify at `32k`); retained strictly as an opt-in high-budget (`256k–2M`) proof-certificate analysis engine.
   - **Full-game `512`-pair (`1,024`-game) fresh `VAL` H2H (`runs/r14-val-h2h-w1-exact-vs-v12`, `offset 92000`, `peg_prefix=0`):** **`WR = 50.59% ± 0.93%` (`z = +1.24`, `15 vs 10` discordant WR pairs)**, `Spread = +0.15 ± 1.11` (`90 vs 73` discordant spread pairs), `bag0_lead = +0.40` pts, identical `p50` latency (`1,075 ms` vs `1,075 ms`).

2. **Critical Production Bug Fix — `zeroberry/gcg_redactor.py` Play-Through Marker (`0` vs Board Letter):**
   - `reconstruct_public_state()` was populating `PublicOppMove.tiles[k]` with the existing board letter on played-through squares (`.`), whereas MAGPIE CSR encodes played-through squares as `0` (`PLAYED_THROUGH_MARKER`). This silently caused `_match_placement_in_csr` to fail and zero out `Belief v2`'s 27-tile counterfactuals on `~60%` of turns in `CUSTOM_BOT`, web-app GCG replay, and `ALLETEN` Ply 22 (`J11 (WO)E +6`).
   - Fixed + regression-tested in `tests/test_gcg_redactor.py`. On `ALLETEN` Ply 22, `Belief v2` immediately jumped to `P(S) = 79.9%` (vs `42.9%` uniform) and `P(E) = 90.2%` (vs `69.2%` uniform).

3. **Workstream 2 — Principled Belief Redesign (One-Shot Strictly Sealed Test Verified!):**
   - **Mechanism discovery (`runs/r14-belief-mechanism-ab`):** Scoring 100% of ALL legal moves with `1.8M ZeroBerry-Q` (ZERO top-K truncation!) beat `AS-4L` top-32 BMA on every population (`+1.626` AS-10L, `+1.195` Macondo, `+0.682` Human dev); additive per-tile surrogates collapsed (`-0.34` to `-1.17` bits), killing `V2` (27 single-tile `AS-4L` counterfactuals).
   - **Exact non-circular `bag 1–2` decision leverage (`runs/r14-belief-gate2c`, `202` Macondo turns, `128k` exact `bag == 0` under true hidden rack):** `q_full_logit_bma` hit **`54.95%` (`+148.5 [0.0, +346.5]` bps** over BOTH `uniform` and `v2_prod`, `0` regressions across all `202` turns; **`+252.1` bps on `bag == 1`** = `54.5%` of the entire Oracle true-rack ceiling!).
   - **Principled `q_full_logit_bma` ablations (`runs/r14-qfull-bma-ablations`):** Separating proper all-action 8-tier dyadic `logit(Q)` BMA `{0.5..64}` from a calibrated defensive posterior mixture `(1 - eps) P_bma + eps P_0` (`eps = 0.2585` fit strictly on self-play dev including zero-prior OOD `vocab_gap_lapse`) eliminated the `-log(mean_n_legal)` hidden `c0` knob and proved HMM state unnecessary (`gamma → 1.000`). Implemented as stateless `ZeroPriorLogitBMAInferrer` and combined multi-turn `ZeroPriorLaggedBMAPolicy` (`zeroberry/rack_infer.py`).
   - **Amortized `<2 ms` `Belief v5` (`r14-belief-v5-ep4-s1/s2`, `r14-belief-v5-loo-cal`):** Identical 3.8M architecture & `960k` sample budget across 6 equal-turn zero-prior families (`greedy`, `q_2l128`, `q_3l160`, `q_18m`, `as_4l160`, `as_10l` at `top_k=48`), true unweighted joint per-sample NLL (`--exch-per-sample-norm`, `dropout=0`, `aux_pres=0`, 4-epoch cosine schedule, final EMA), calibrated via 6-fold rotated LOO + OOD `vocab_gap_lapse` (`eps = 0.1102`).
   - **One-Shot Strictly Sealed Test (`runs/r14-belief-final-sealed-test`, zero peeking — `256` fresh Macondo games + `49` NWL23-legal sealed human games):**

| Model | Fresh Macondo `256g` (`ALL [95% CI]`, `CVaR5`, `Δ vs v2`) | Sealed Human `49g` (`ALL [95% CI]`, `CVaR5`, `Δ vs v2`) |
|---|---|---|
| `v2_prod` (`v1.2`, `<2 ms`) | `+0.722 [+0.638, +0.809]`, `-1.99` | `+0.307 [-0.009, +0.587]`, `-2.72` |
| **`v5_eps11`** (`<2 ms`) | **`+0.828 [+0.748, +0.908]`**, `-1.78`, **`+0.105 [+0.054, +0.154]`** | **`+0.553 [+0.290, +0.778]`**, `-2.09`, **`+0.246 [+0.115, +0.410]`** |
| **`q_logit_bma_def`** (stateless) | **`+1.064 [+1.003, +1.124]`**, `-1.22`, **`+0.341 [+0.273, +0.409]`** | **`+0.742 [+0.571, +0.901]`**, `-1.40`, **`+0.435 [+0.211, +0.676]`** |
| **`lagged_v5_x_qfull`** (DP × BMA) | **`+1.212 [+1.130, +1.295]`**, `-1.26`, **`+0.490 [+0.431, +0.549]`** | **`+0.844 [+0.643, +1.032]`**, `-1.44`, **`+0.537 [+0.329, +0.766]`** (`2.75×`) |

4. **Iconic Nigel Richards Benchmarks (`100%`-Exact `bag == 0`):**
   - **`elbbarcs.com` (`runs/r13-nigel-elbbarcs`):** `9/9` (`100%`) optimal on North American `bag == 1` pre-endgames and `293/294` (`99.66%`, `0/152` win blunders; **`155/155` `100.00%` on Nigel's turns**) on `bag == 0` endgames.
   - **`ALLETEN` Ply 22 (`runs/r14-iconic-nigel-qfull`, `R = 4,096`, `100.00%` exact):** Post-redactor fix, `belief_v5_cal` (`75.35%`) and `belief_v2_fixed` (`76.48%`) statistically tie `B6.ALLEE` with Nigel's exchange family (`ex.EELLNT 74.49%`, `ex.EELLT 75.63%`, `z = -0.99/-1.00`), while crushing Macondo 15-ply's `#1 8K.(YE)NTE` (`62.5–67.0%`, `#13/15` — exposed because Macondo's 1-ply KLV2 rollout played `5C (D)U(a)D` 100% and missed Mike's killer `11E (r)UDE`) and settling `D11.ALLEE` (`48–68%`).
   - **`TRIGO` Ply 22 (`runs/r14-iconic-nigel-qfull`, `R = 4,096`, `100.00%` exact):** Zero-search Stage-1 `AS` ranks `15B.TRIGO (+9)` `#8 / 4,962`; exact `bag == 0` playout proves `15B.TRIGO` `#1` under Uniform (`52.62% ± 1.53%`, `+5.08%` over `#2 D4.GROT`, `z = +5.66`) and in a dead heat for `#1` under `q_logit_bma_def` (`38.48%` vs `38.51%`, `z = -0.04`) and `belief_v5_cal` (`36.98%` vs `37.89%`, `z = -1.05`).
