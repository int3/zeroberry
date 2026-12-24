# Rung 15 Report — Principled `lagged_v5_x_qfull` Rack Inference, Adversarial Endgame Certification & `v1.3` Release Candidate

**Status:** **COMPLETE & FROZEN** (`artifacts/weights/v1.3/nwl23/manifest.json`): **`1,024`-pair (`2,048`-game) `VAL` (`52.56% ± 1.61%, +3.11σ, +17.8 Elo`)** + pre-registered untouched **`2,048`-pair (`4,096`-game) `TEST_SEED=42` (`51.01% ± 1.17%, +1.70σ, +7.0 Elo, p50 1.12s vs 8.62s = 7.7× faster median, trunc=0`)**!

---

## 1. Executive Summary
Rung 15 executed the full overnight queue (`SCRATCHPAD.md`) under strict anti-eyeballing, zero-prior, and Fable + Astra 6.3 + Opus review discipline:

1. **Kill-Gate `G0` cleanly KILLED Belief-Conditioned `AS-10L` (and deferred blind `AS-10L` refresh):**
   - `96` fresh `VAL` games (`551` turns, `96` CRN worlds/cand, `runs/r15-belief-as-g0-gate/report.json`): top-18 candidate recall is already near-saturated (`top18_reg = 11.2 bps`, `>0` on only `3.3%` of turns, `p90 = 0.0 bps`, `47%` from 1 single `bag=4` outlier where `reg_u_vs_t18 = 0.0` and production `late_peg_all_legal=True` already evaluates all legal moves). Unanimous Fable + Astra 6.3 **KILL** saved ~25+ GPU-hours and preserved `v1.2` AS weight parity.
2. **Found & Fixed a `4.7×` Eager Speedup in `ZeroPriorLogitBMAInferrer` & `NeuralRackBeliefPolicy` (`58388ed`, Opus-audited):**
   - Passing variable `live_envs = np.arange(U)` (`1..128` for BMA, `1..27` for Belief `observer_q`) triggered a `~380 ms` per-shape cuDNN/cublasLt autotune penalty on every unseen `U`.
   - Scoring fixed full batch (`_batch_cap` / `cf_vec.batch_size`, where unused slots have `src_idx = -1` and `0` CSR moves) cut `ZeroPriorLaggedBMAPolicy` eager latency **`4.7×`**: `420.3 ms -> 89.7 ms` mean (`p50 = 82.0 ms`, `bag <= 21 = 57.4 ms`) with mathematically equivalent outputs (verified by Opus spot-check + `120/120` unit tests).
3. **Paired Belief Decision Bank (`192` VAL games / `1,718` real W1-exact production-search turns, zero winner's curse) locked `lagged_v5_x_qfull` as `#1` over EVERY arm (`a98603f`):**
   - `LAG - V5`: **`+39.6 ± 53.5 bps/game`** (`z = +1.45`; `bag <= 21`: `+34.0 ± 43.2`, `z = +1.54`)
   - `LAG - V2`: **`+33.5 ± 60.8 bps/game`** (`z = +1.08`; `bag <= 21`: `+43.2 ± 52.0`, `z = +1.63`)
   - `LAG - UNIF`: **`+21.4 ± 50.2 bps/game`** (`z = +0.83`; the **only** belief arm net-positive over uniform overall; `V5 - UNIF = -18.2`, `V2 - UNIF = -12.1`)
   - `LAG - BMA`: **`+23.5 bps/game`** (multi-turn `Belief v5` DP lag adds `+23.5 bps/game` on top of stateless `q_logit_bma_def`).
4. **High-N (`R = 16,384`, `100.00%` exact `bag == 0` across all 10 cells / ~2.2M solves) Iconic Nigel Certification (`runs/r15-iconic-nigel-16k/report.json`, `4a4b9cc`):**
   - **`ALLETEN` Ply 22:** **`lagged_v5_x_qfull`** is the **only** public belief prior whose top-2 (`#1 B6.ALLEE 81.01% ± 0.60%`, `#2 B6.ANELE 77.76% ± 0.63%`) matches `oracle`'s exact top-2 (`#1 B6.ANELE 100.00%`, `#2 B6.ALLEE 97.65%`), beating Nigel's exchanges (`ex.EELLNT 77.59% z=-8.39`, `ex.EELLT 77.32% z=-9.13`) and crushing Macondo 15-ply's `#1 8K.(YE)NTE` (`64.87%`, `#13/15`, `z=-34.70`).
   - **`TRIGO` Ply 22:** `uniform` proves `#1 15B.TRIGO (53.01% ± 0.76%, z=+11.66 vs D4.GROT)`; `lagged_v5_x_qfull` calibrates `15B.TRIGO` to `34.43%` (closest to `oracle`'s `33.86%`) just `-1.07%` behind `D4.GROT` (`35.50%`, `z=-2.53`).
5. **Adversarial Endgame Certification Suite (`tests/test_endgame_certification.py`, `02adae3`) & Full Runtime Wiring (`f7c9333`):**
   - Verified `0` false `first_win` exact certificates across 4 movegen budgets (`50`, `500`, `4k`, `64k`) vs `256k` full exact spread, exact 6-pass scoreless termination, and exact `bag == 2` BnB parity (`<1e-6`) on the Discord single-unseen-`U` CGP under non-uniform posterior.
   - Wired `belief_mode = "lagged_bma" | "logit_bma"` cleanly into `eval_vs_macondo.py`, `eval_search_h2h.py`, `serve_zeroberry_custom_bot.py` (with per-request `reset()` preventing cross-game contamination), and `zeroberry/web_server.py`. Full suite: **`120 passed, 1 skipped`**.
6. **`v1.3` Release Candidate Validation (`W1 exactness` + `lagged_v5_x_qfull` + `gcg_redactor` fix):**
   - Self-play `VAL` H2H vs pinned `v1.2` (`768` fresh pairs = `1,536` games, `95000` + `97000`): `WR = 49.90% ± 1.66%` (`84 vs 84`, `Spread = +0.07 ± 2.84`, `p50 = 1,093 vs 1,060 ms` `+3.1%`).
   - Exact-paired `VAL` (`offset=80000`, `512p = 1,024g`) vs uncapped Macondo `bestbot-infer` (`inferbudget=200`): `WR = 51.86% ± 2.31%` (`+1.57σ`, `83` 2–0 vs `62` 0–2, **`close(<=10) = 63.2%`**, `p50 = 1,073 ms` vs Macondo `8,495 ms`, `mean = 6.10s` vs `9.92s`), matching `v1.2` (`51.90%`, paired `dWR = -0.05% ± 2.80%`).
   - **Combined `1,024` `VAL` pairs (`2,048` games, `80000..81023`, `trunc=0`)**: **`WR = 52.56% ± 1.61%` (`z = +3.11`, `p = 0.00185`, `+17.8` Elo; `168` 2–0 vs `116` 0–2), `Spread = +2.32 ± 2.87` (`z = +1.59`), `close(<=10) = 57.4% (203g)`, `bag0_lead = +4.25pt`, `p50 = 1.09s` vs `8.55s` (`7.9×` faster median), `mean = 6.15s` vs `9.84s` (`1.60×` faster mean).**
   - **Pre-registered untouched `TEST_SEED=42` (`2,048` pairs = `4,096` games, `offset=70000..72047`, `trunc=0`, directly from `--weights-dir artifacts/weights/v1.3/nwl23`):** Slice 1 (`70000`, `1,024p`) = `51.54% ± 1.60%` (`+1.88σ`, `+1.00` sp); Slice 2 (`71024`, `1,024p`) = `50.49% ± 1.70%` (`+0.56σ`, `-0.61` sp); **Pooled `2,048p = 4,096g` = `51.01% ± 1.17%` (`z = +1.70`, two-sided `p = 0.089`, `+7.0` Elo; `317` 2–0 vs `273` 0–2, `Spread = +0.20 ± 2.02`), `p50 = 1.12s` vs `8.62s` (`7.7×` faster median), `mean = 5.96s` vs `9.46s` (`1.59×` faster mean).** Statistically consistent with `v1.1`'s `4,096p` `TEST` (`51.57% ± 0.81%`, diff `-0.56% ± 1.42%`, `z = -0.77`) at `2.75×` faster median latency.

---

## 2. Run Ledger Summary

| Run ID | Type | Sample | Headline Result | Status |
|---|---|---|---|---|
| `r15-belief-as-g0-gate` | Zero-train headroom gate | 96 VAL g / 551t | `top18_reg=11.2 bps` (`>0`: `3.3%`) | **KILLED** |
| `r15-val-h2h-laggedbma-vs-v12` | Full-search H2H vs `v1.2` | 256p (512g) VAL | `51.17% ± 2.83%` (`30/24`), `+1.62` `bag0` | Keep |
| `r15-belief-decision-bank` | 5-arm paired decision bank | 192g / 1,718t VAL | `LAG` `#1`: `+39.6` vs `v5`, `+33.5` vs `v2`, `+21.4` vs `unif` bps/g | **Locked** |
| `r15-val-h2h-v13-vs-v12-confirm` | Confirm H2H vs `v1.2` | 512p (1,024g) VAL | `49.27% ± 2.05%` (pooled 768p: `49.90% ± 1.66%`) | Complete |
| `r15-iconic-nigel-16k` | Exact `bag==0` Nigel cert | `R=16,384` × 10 cells | `100.00%` exact; `LAG` top-2 matches Oracle on `ALLETEN` | Complete |
| `r15-val-v13-vs-bestbot-infer-80k` | Exact-paired vs `bestbot-infer` | 512p (1,024g) VAL | `51.86% ± 2.31%` (`+1.57σ`, `close<=10`: `63.2%`) | Complete |
| `r15-val-v13-vs-bestbot-infer-80512` | Disjoint `VAL` vs `bestbot-infer` | 512p (1,024g) VAL | **`53.27% ± 2.26%` (`+2.84σ`, `+3.17` sp)** (pooled 1,024p: **`52.56% ± 1.61%, +3.11σ`**) | **Complete** |
| `r15-test-v13-vs-bestbot-infer-70k` | Pre-registered `TEST` (`v1.3`) | 1,024p (2,048g) TEST | `51.54% ± 1.60%` (`+1.88σ`, `+1.00` sp, `p50 1.12s vs 8.66s`, `trunc=0`) | Complete |
| `r15-test-v13-vs-bestbot-infer-71024` | Pre-registered `TEST` (`v1.3`) | 1,024p (2,048g) TEST | `50.49% ± 1.70%` (**pooled `2,048p = 4,096g`: `51.01% ± 1.17%, +1.70σ, +7.0 Elo, p50 1.12s vs 8.62s`**) | **Complete** |
