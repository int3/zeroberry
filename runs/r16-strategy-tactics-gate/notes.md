# r16-strategy-tactics-gate

## Hypothesis
Fable + Astra 6.3 zero-training gate addressing Jez's motivation ("do not confuse tactical blunders with inability to play basic strategy") across 5 leak-free zero-prior self-play families (`sp_as10`, `sp_as4`, `sp_vocab`, `sp_late_search`, `sp_greedy` using held-out LOO `v5` checkpoints `f0`/`f4`/`f5`), 128 fresh unseen Macondo games, and repaired both-seat `human_dev_repaired` (58g, 531t; 69 `human_sealed_test` UNTOUCHED).

## Result (330.9s across 8×H100)
1. **Part 1 — Current-turn `Belief v5(t)` linear blend: KILLED.**
   - Floor-preserving blend (`floor_kept_blend`, `-1.95b` floor intact) fits `w = 0.0012` -> `+0.0001b` Macondo, `+0.0007b` human.
   - Replacing the `25.85%` uniform fallback (`fallback_v5cal`, `lam=1.0`) gains `+0.107b` Macondo / `+0.048b` human mean, **but fails Fable's mechanism kill-check**: on `v1.3`'s 10 human miss turns, `v5_cal` ALSO misses (`-0.839b`, raw `-1.423b`), worsening those turns `-1.81 -> -2.45b`, `CVaR5 -1.685 -> -2.568`, and tripling human severe misses (`1.88% -> 5.84%`). Minimax5 (`sp_greedy`-protected) shrinks to `lam = 0.094` (`+0.013b` human, `+0.015b` Macondo, `sev_miss 2.64%`).
2. **Part 2 — Two-Temperature Hierarchical Nested-Logit (`beta_S` vs `beta_T`, zero training, zero extra GPU calls):**
   - Tile-count classes (`tp`) regressed (`-0.05` to `-0.18b`) because 42.2% of human turns play a different tile count than `Q`'s #1 move.
   - **Kept-leave classes (`lv`) showed a clean, universal positive signal:**
     - `qfull_plus_lv_sge` (50% flat `qfull` + 50% kept-leave nested-logit $\beta_S \ge \beta_T$, same `-1.95b` floor): **`+0.0336b [+0.023, +0.045]`** `sp_as10`, **`+0.0313b [+0.019, +0.044]`** `sp_vocab`, **`+0.0318b [+0.023, +0.043]`** Macondo (128g, `miss=0.19%`), **`+0.0179b [+0.005, +0.030]`** `human_dev` (531t, `miss=1.88%` unchanged). Only `-0.017b` on `sp_greedy`.
     - Pure kept-leave `lv_S_only` (`-0.021b` human mean) **cut human severe misses by >2× (`1.88% -> 0.75%`)** and improved `CVaR5` by `+0.180b` (`-1.685 -> -1.505`).
3. **Part 3 — Fable's Two Diagnostics:**
   - **`n_legal(R)` tilt confirmed:** pure `1/n_legal` is negative everywhere (`-0.11b` to `-0.24b` raw) because good racks have more legal moves; within kept-leave classes (`1/|c_lv|`) the bias vanishes (`+0.04` to `+0.13b`).
   - **`human_dev` loss decomposition (531t):** `matched` 39.0% (`+1.58b`), `same_leave_diff_place` 3.8% (`v1.3 +1.30b` -> **`q+lv +1.68b`, `lvS +1.82b`**), `diff_word_same_tp` 13.9% (`+0.24b`), `diff_word_diff_tp` 42.2% (`+0.13b`, 8/10 severe misses!), `q_wanted_exchange` 1.1% (`-0.21b`).
4. **Part 4 — `ALLETEN` Ply 22 (`EIRSTU`, `bag=7`) fixture:** `v1.3` already scores **`+1.838b`** (`eff_beta=2.86`); `nested_lv_sge` reaches **`+1.957b`** (highest of all 12 models); `qfull_plus_lv_sge` **`+1.858b`**.

## Verdict
Current-turn `v5` blend is cleanly killed (correlated failures with `qfull`). Kept-leave nested-logit (`qfull_plus_lv_sge`) is a real, zero-training, zero-miss-regression improvement (`+0.018b` human, `+0.032b` Macondo), though small in absolute E2E Elo terms (~0.02–0.03b). `human_sealed_test` (69g) remains 100% untouched.
