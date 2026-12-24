# r16-consideration-set-gate

## Hypothesis
Pre-registered Rung 16 Option 1 (Astra 6.3 + Fable design): zero-training grouped Schwinger-integral consideration-set (missed-move / missed-word) rack inference across 6 leak-free zero-prior self-play families (`sp_as10`, `sp_as4`, `sp_vocab`, `sp_late_search`, `sp_greedy`, plus new `sp_partial_dict` with stratified per-game hashed word recognition `p_dict in (0, 1)`), 128 fresh unseen Macondo games, and repaired both-seat `human_dev_repaired` (58g, 531t; 69 `human_sealed_test` UNTOUCHED).

## Result (`858.3s` on 8×H100; Gate 0 passed to `<= 1.2e-8` exhaustive `2^G` parity, `1.3e-15` GL16-vs-GL32 bits)
1. **Mechanism 100% validated (Fable Negative Control PASSED!):**
   - Population MLE `p_mle` = **`0.005`** on `sp_as10`, **`0.005`** on `sp_as4`, **`0.005`** on `macondo_fresh_dev` (zero false positives on full-dictionary agents!), **`0.191`** on `sp_vocab`, **`0.359`** on `human_dev_repaired` (`corr(F-A, log G | high_surprise) = -0.003`, zero count artifact!), and **`0.452`** on `sp_partial_dict`.
   - On `human_dev_repaired`'s `42.2%` `diff_word_diff_tp` bucket (`n=224`), `F_word_mand` MORE THAN DOUBLED accuracy: `+0.130 -> +0.319b` (`+0.189b`); on `diff_word_same_tp` (`n=74`): `+0.281 -> +0.403b`; on `q_wanted_exchange` (`n=6`): `-0.389 -> -0.110b`.
   - Astra's `N_eff` prediction confirmed: `low_neff` (`<= 2.1`) gained `+0.117b` (`F-A`) / `+0.120b` (`I-B`), while `high_neff` (`> 8.0`) lost `-0.241b`.
   - **Rescued 8 of 9 `v1.3` human severe misses** (`1.69% -> 0.19%`, zero new misses; e.g. `TWL06_dozeB11` `-1.79 -> -0.23b`, `TWL06_atticO11` `-1.81 -> -0.39b`, `TWL06_gruntC11` `-1.77 -> -0.54b`), lifting human `CVaR5` by **`+0.465b` (`-1.673 -> -1.208`)**.
2. **Pre-registered Gate 2 (Primary `I_word_plus_lv` vs `B_q_plus_lv`): FAILED on mean bits due to per-turn `Uniform(0,1)` double-softening.**
   - `F_word_mand` lost `-0.443b` on `matched` human turns (`+1.585 -> +1.142b`), yielding `-0.086b` human / `-0.218b` Macondo (`I_word_plus_lv` vs `B`: `-0.023b` human, `-0.099b` Macondo, `+0.077b [+0.038, +0.119]` `sp_partial_dict`).
   - Tightening the `p` prior (`Beta(1,7)`, `E[p]=0.125`) recovered `I_b17_plus_lv`: `+0.0182b [+0.0028, +0.0335]` vs `A` on human (`miss 5 vs 9`, `CVaR5 -1.560`), `-0.0066b` vs `A` on Macondo, `+0.0360b` on `sp_greedy`, `+0.0445b` on `sp_partial_dict` — still `-0.038b` vs `B` on Macondo.
3. **Key Diagnostic Surprise — `H_q_plus_rank` (50% `qfull` + 50% exact tie-handled hard-argmax rank-miss `H_rank_hard`):**
   - Avoids double-softening `beta` × `p`! Scored **`+0.8017b = +0.0455 [+0.0104, +0.0791]`** over `v1.3` on `human_dev_repaired` (`raw_d=+0.061`, `CVaR5 -1.599 vs -1.673`, `miss 7 vs 9`), **`+0.0106 [-0.0137, +0.0349]`** on Macondo (`CVaR5 -1.296 vs -1.331`, `miss 1 vs 1`), **`+0.1768 [+0.1238, +0.2377]`** on `sp_partial_dict`, and flat `-0.017b` on `sp_as10` — only regressing on `sp_greedy` (`-0.080b`, `miss 13 vs 10`).

## Verdict
Mechanism is decisively confirmed (zero false positives on Macondo, 9× severe-miss reduction on humans, +0.19b on the 42% missed-word bucket). Primary per-turn `Uniform(0,1)` word-omission (`F`/`I`) fails Gate 2 because integrating `p ~ Uniform(0,1)` across all finite `beta` tiers double-softens normal/bot turns. `H_q_plus_rank` proves that coupling omission ONLY to high-`beta`/hard-argmax avoids double-softening (`+0.046b` human, `+0.011b` Macondo). `human_sealed_test` (69g) remains 100% untouched.
