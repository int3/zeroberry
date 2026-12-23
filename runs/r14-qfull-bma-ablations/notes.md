# r14-qfull-bma-ablations — Principled `q_full_logit_bma` Ablations (Fable + Astra 6.3 Audit)

**Script:** `scripts/r14_qfull_bma_ablations.py` (`341s` on 2×H100, `n_prop=512`, exact enumeration `<=128` leaves, exact rack-vs-leave Jacobian, game-cluster bootstrap `B=2000` CIs on BOTH mean bits AND CVaR-5%)
**Strict Split Discipline:** `eps` and `gamma` fit ONLY on strictly zero-prior self-play DEV (`sp_as10_dev`, `sp_greedy_dev`, `sp_vocab_dev` — `48` games each) by continuous 1D optimization of ONE pre-registered scalar (`minimax worst-family mean bits`). ZERO fitting on Macondo or Human; **`69` `human_sealed_test` games remain 100% SEALED and untouched**.

## 0. Audits
- **FP32 vs BF16 Precision (`n=25` Macondo turns):** `max_wp_diff = 0.00351`, `mean_logit_diff = 0.00497`, `max_logit_diff = 0.0947` — negligible.
- **Fable's `c0` Swap Diagnostic Confirmed:** Swapping `-log(32)` into `old_q_c0_nlegal` cut Human `CVaR5` from `-3.21` → `-2.34` (Macondo `-3.09` → `-2.42`), confirming the hidden `-log(mean_n_legal)` tier-0 penalty drove the tail gap.

## Results (BITS over Uniform Hypergeometric, `[95% cluster CI]`, `CVaR-5% [CI]`, `min`)

| Arm | `AS-10L` `64g` (`ALL / CVaR5`) | `Greedy` `64g` (`ALL / CVaR5`) | `Vocab-Gap` `64g` (`ALL / CVaR5`) | **`Macondo` `128g` (`ALL / MID / LATE / CVaR5`)** | **`Human dev` `75g` (`ALL / MID / LATE / CVaR5 / min`)** |
|---|---|---|---|---|---|
| `old_q_c0_nlegal` | `+1.550 / -1.84` | `+0.117 / -4.37` | `+0.126 / -3.07` | `+1.169 / +1.457 / +0.192 / -3.09` | `+0.694 / +0.733 / +0.397 / -3.21 / -5.67` |
| `old_q_c0_32_swap` | `+1.360 / -1.47` | `+0.159 / -3.31` | `+0.081 / -1.81` | `+0.969 / +1.195 / +0.198 / -2.42` | `+0.598 / +0.646 / +0.236 / -2.34 / -3.88` |
| `q_pure_static` (`eps=0`) | `+1.506 / -1.64` | `+0.185 / -3.36` | `+0.097 / -3.19` | `+1.124 / +1.393 / +0.211 / -2.64` | `+0.703 / +0.736 / +0.455 / -2.77 / -4.00` |
| **`q_pure_def` (`eps=0.2585`, STATELESS!)** | **`+1.323 / -0.96`** | **`+0.285 / -1.55`** | **`+0.173 / -1.48`** | **`+1.024 / +1.225 / +0.342 / -1.35`** | **`+0.682 [+0.489,+0.859] / +0.710 / +0.473 / -1.41 / -1.71`** |
| `q_sc_hier_def` (`eps=0.1062`) | `+1.107 / -1.28` | `+1.045 / -0.69` | `+0.115 / -2.24` | `+0.836 / +1.023 / +0.199 / -1.81` | `+0.613 / +0.647 / +0.357 / -1.60 / -2.44` |
| `q_pure_hmm_def` (`gamma=1.000`) | identical to `q_pure_def` | identical | identical | identical | identical |

## Key Findings & Locked Decision
1. **`q_pure_def` is the decisive, zero-magic-constant winner:** 100% proper all-action dyadic `logit(Q)` BMA `{0.5, 1, 2, 4, 8, 16, 32, 64}` + separate defensive posterior mixture `(1 - eps) P_bma + eps P_unif` (`eps = 0.2585` fit strictly on self-play dev). It is **completely stateless** (continuous opt drove HMM `gamma → 1.000`!), strictly positive across ALL 5 populations (`+1.323` AS-10L, `+1.024` Macondo, `+0.682` Human, `+0.285` Greedy, `+0.173` Vocab-Gap), and achieves an extraordinarily tight worst-5% tail (`CVaR5 = -1.41`, `min = -1.71` on Human — cutting `v2_prod`'s `-2.70` and `old_q_c0_nlegal`'s `-3.21` roughly in half!).
2. **Killed cleanly:** Score-greedy hierarchical BMA (`q_sc_hier_def` hurt AS-10L `-0.22b`, Macondo `-0.19b`, Human `-0.07b`, Vocab-Gap `-0.06b`) and cross-turn HMM state (`gamma → 1.0`).
