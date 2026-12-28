# Rung 25 Report — Midgame (`bag >= 15`) Strength Autopsy, Multi-Target Pilot, Smooth 4-Ply & Dual-Ceiling Study

**Date:** 2026-12-27 – 2026-12-28  
**Hardware:** 8× NVIDIA H100 80GB (224-vCPU Sapphire Rapids KVM)  
**Parent Baseline:** Rung 24 (`R24-Full`: `v1.5` + `eg_backend="blood_late"` `250/1000` + midgame `M2_2x` `512/768/768, eoc=1e-4` + `bag 3..7` batched `blood_eg0`)

---

## Executive Summary

After Rungs 20–24 upgraded late-game & pre-endgame play (`bag <= 14`), Rung 25 systematically investigated where (if anywhere) real **midgame (`bag >= 15`)** playing strength remains across model targets, model capacity, calibration, inner reply strength, search depth, search width, and opponent-leave belief — using strictly non-circular terminal-outcome judges across **58,241 fresh `VAL` midgame/shared-prefix roots** (Gate 0 + Phase 1 + Phase 2 + Phase 3A + Phase 3) on untouched disjoint `VAL` offsets (`410k`, `420k`, `430k`, `440k`, `450k`; `TEST_SEED = 42` strictly untouched).

**Headline verdicts (Opus high-effort audited):**

1. **No detectable midgame search gain ($\gtrsim 30\text{ bps/pg}$ at 80% power) above `M2_2x` (`R24-Full`) under the exact pre-draw-leave redraw one-step judge (`Phase 3`, `5,613` full-coverage `p = 1.0` roots, `640` player-games):**
   - **`M3_4x` (`1024/1536/1536, eoc=5e-5`, `+6.07 s/pg`):** `-6.7 ± 22.3 bps/pg` (`AS4+Blood`), `+3.7 ± 20.9 bps/pg` (`HASTY`), `BOTH = 118/125`. Phase 2's post-hoc `bag 21..28` lead (`36/13`) did not replicate (`18/20`, `-2.5 / -5.8 bps/pg`).
   - **Smooth 4-ply Stage 3 (`as_sym_de_ply4 R3=512`, `+1.74 s/pg`):** `-28.8 ± 28.5 bps/pg` (`AS4+B`), `-4.6 ± 23.8 bps/pg` (`HASTY`), `BOTH = 193/203` (`bag 15..28`: `-4.7 / -6.4`, `47/46`).
   - **Bundled high-compute search (`M3_4x` + `as_sym_de_ply4 R3=1024` + `AS12` inner `k=4`, `+14.03 s/pg`):** `-8.7 ± 28.8 bps/pg` (`AS4+B`), `-11.3 ± 24.6 bps/pg` (`HASTY`), `BOTH = 191/204`.
   - **Why (Phase 1 `w7`, `6,000` unseen roots):** `AS12-a` already explains **`R² = 0.926`** of noise-free 4-ply sibling variance at `bag >= 50` (`203 bps` RMSE), **`0.878`** at `bag 29..49` (`265 bps`), and **`0.805`** at `bag 15..28` (`348 bps`), compared to only `0.567` (`822 bps`) in `bag 1..14`. Midgame search depth/width above `M2_2x` is deprioritized; **`R24-Full`'s `M2_2x` remains the midgame default** (saving `+6.07 s/pg` vs `M3_4x`).
2. **Every other midgame model/search lever tested was cleanly closed:**
   - **Spread-head objective (`A4_spread`):** dead zero in WP (`-6.2 / -10.3 bps`).
   - **Stage-0/1 funnel recall (`Q24` / `S0-18` vs `bestbot-infer`):** clean (`0.9%` outside `Q24`, `1.7%` outside `S0-18`; ZeroBerry wins on both subsets).
   - **Online unshrunk terminal argmax (`A6_term_sel`) & `bag 15..28` terminal Stage 3 (`S3_m2_term_s3`, `+2.08 s/pg`):** killed (`-291.1 bps`, `z = -3.74`; `-5.6 / -5.4 bps`, `79/98`) — `0/1` terminal rollout variance dominates leaf bias reduction.
   - **Stronger inner reply (`6L192 k=4`, `+0.81 s/pg`):** dead zero (`-0.7 / -9.0 bps`, `26/27`).
   - **`ens3` Stage-3 leaf & `16L256` depth scaling:** `< 1%` sibling MSE reduction for `3×` compute (`8.46 -> 8.39`); `AS12-16L256` (`11.1M`) was statistically identical to `AS12-10L256` (`51.95%` vs `52.08%` vs `AS11`; `w7` sibling MSE `8.485` vs `8.460`).
   - **Martingale bias & monotonic logit calibration (`t1_term_best`, `cal(AS12)`):** `AS12-a` exhibits a universal `-340.3 ± 33.9 bps` (`-20.1σ`) midgame optimism bias traced to `Q11-S` (`rollout_as_k=0`) ply-1 opponent replies in Gen-12 training data (`a = 1.0537, b = -0.1874` cuts `w7` martingale residual to `-13.9 bps`). However, removing it via 2-parameter calibration flips only **`1/132` (`0.8%`)** of `M2_2x` search moves (`0` overlap with `t1_term`), and pure-terminal fine-tuning (`t1_term_best`) cut absolute terminal MSE 29% while leaving sibling MSE flat (`8.45 -> 8.31`) and single-pass H2H at `49.26% ± 1.19%`.
3. **Largest remaining midgame information signal (`P3_belief_ceiling` — residual Value of Exact Pre-Draw Leave over `v1.5` `NML2`):**
   - Giving `M2_2x` the opponent's exact pre-draw kept leave `(L, E)` while still resampling newly drawn replacement tiles `D` uniformly from the pre-draw bag gained **`+165.1 ± 40.5 bps/pg (+7.99σ, 533/313)`** under `AS4+Blood` and **`+117.7 ± 33.9 bps/pg (+6.80σ, 526/332)`** under the cross-lineage `HASTY` judge (`BOTH = 342/142`, identical on `TUNE 170/68` and `CONFIRM 172/74`; `bag 15..28`: `+38.7 / +29.1`, `bag >= 29`: `+126.5 / +88.6`).
   - **Important caveat (Opus audit):** This is a one-step deviation sum in self-play measuring the **residual value of knowing the exact leave over `v1.5` `NML2`**, which sums both **irreducible hidden-leave entropy** (unrecoverable by any public belief model) and **recoverable public-belief error** (whose lower bound is `0`). Scoping Rung 26 belief work requires first measuring `Uniform` vs `NML2` vs `Exact Leave` on **Macondo / human opponent games**.

---

## Gate 0 — Non-Circular Midgame Autopsy vs. `bestbot-infer` (`1,415` Roots)

- **Script / Data:** [scripts/r25_gate0_midgame_autopsy.py](../scripts/r25_gate0_midgame_autopsy.py) → [runs/r25-midgame-autopsy/gate0_midgame_autopsy.json](../runs/r25-midgame-autopsy/gate0_midgame_autopsy.json)
- **Setup:** `80` paired games (`160` games = `1,415` fresh `bag >= 15` roots, `8.844` roots/pg, `VAL_SEED + 410,000`, `40p TUNE / 40p CONFIRM`) of `v1.5 (blood_late)` vs uncapped `MacondoZig bestbot-infer (inferbudget=200)`. Judged against `A0_m2` (`M2_2x`) with exact true opponent rack + coupled bag orders (`HASTY K=256`, `AS4+Blood K=128`, crossed `J0/J1/J2 K=64`).

| Arm vs `A0_m2` (`M2_2x`) | Flips | `HASTY` (`K=256`) bps/pg | `AS4+Blood` (`K=128`) bps/pg | Verdict |
|---|---:|---:|---:|---|
| `A2_static` (positive control) | — | `-144.0 ± 152.0` (`-3.18 pts, z=-2.36`) | `-136.7 ± 175.7` (`-2.18 pts`) | Sanity check passed |
| `A0_v15` (`M1_1x`) | — | `+51.6 ± 117.2` (`-0.40 pts`) | `+24.7 ± 142.8` (`-0.37 pts`) | Noise within ±120 bps |
| `A1_highR` (`512/1536/1536, eoc=0`) | — | `+60.8 ± 97.8` (`+0.62 pts`) | `+24.2 ± 93.2` (`+0.49 pts`) | Tested cleanly in P2/P3 |
| `A4_spread` (unshrunk spread head) | — | `-6.2 ± 120.8` (`+0.94 pts`) | `-10.3 ± 126.5` (`+1.04 pts`) | **Closed (dead zero WP)** |
| `A5_strong_inner` (`AS12 10L k=4`) | `9.1%` | `+16.7 ± 108.3` | `+12.7 ± 129.8` | Tested cleanly in P2/P3 |
| `A6_term_sel` (`128w` unshrunk top-2) | — | — | **`-291.1 ± 152.5` (`z=-3.74`)** | **Killed** |
| `A3_bestbot` (uncapped Macondo) | `23.0%` | `+102.8 ± 154.7` (`+0.25 pts`) | `-16.4 ± 171.4` (`-0.97 pts`) | Funnel clean (`0.9%` out of `Q24`, `1.7%` out of `S0-18`, ZB wins both) |

---

## Phase 1 — Shared-Prefix Pure-Terminal & Waypoint Pilot (`48,000` Roots)

- **Scripts / Data:** [scripts/r25_gen_shared_prefix_pilot.py](../scripts/r25_gen_shared_prefix_pilot.py), [scripts/r25_phase1_killgate.py](../scripts/r25_phase1_killgate.py) → [runs/r25-midgame-autopsy/phase1_killgate.json](../runs/r25-midgame-autopsy/phase1_killgate.json), [phase1_arms_eval.json](../runs/r25-midgame-autopsy/phase1_arms_eval.json)
- **Dataset:** `48,000` fresh roots (`8` GPUs × `6,000`, `K=8, R=8`, `3.07M` complete `AS4(k=4)+Blood(1000)` terminal trajectories + exact waypoints `l2, l4, l6` + matched `C0 Q11-S` 4-ply control, `seed >= 2,500,000`, strict game-disjoint `42k` train `w0..w6` / `6k` val `w7`, `28.1m` wall).

### Held-Out `w7` (`6,000` Unseen Roots) Noise-Free Sibling Decomposition (`×10⁻⁴ WP²`)

| Stratum | `n` | `AS12` Martingale `E[z-r0]` | Noise-Free `R²(r0 vs l4)` | Fit Gap `E[(D_r0-D_l4)²]` (RMSE) | Cross-Half `Bias²(r0)` | Cross-Half `Bias²(l4)` |
|---|---:|---:|---:|---:|---:|---:|
| `bag 1..14` | `1,063` | `-158.1 ± 63.4 bp` | `0.567` | `67.50` (`822 bp`) | `+64.04 ± 20.93` | **`+10.28 ± 9.01`** (`z=-5.21`) |
| **`bag 15..28`** | `956` | `-267.3 ± 71.0 bp` | `0.805` | `12.10` (`348 bp`) | `+15.72 ± 12.09` | `+10.82 ± 9.22` |
| `bag 29..49` | `1,416` | `-365.0 ± 60.0 bp` | `0.878` | `7.01` (`265 bp`) | `+1.20 ± 12.95` | — |
| `bag >= 50` | `2,565` | `-353.9 ± 43.5 bp` | **`0.926`** | **`4.11` (`203 bp`)** | `+9.75 ± 11.18` | — |
| `mid >= 15` | `4,937` | **`-340.3 ± 33.9 bp`** (`-20.1σ`) | `0.887` | `6.49` (`255 bp`) | `+8.45 ± 7.37` | `+7.26 ± 6.61` (`z=-0.62`) |

### Matched 4-Arm `10L256` Fine-Tune Pilot (`42k` Train → `4,000g` Untouched `VAL + 420k` H2H vs. Frozen `AS12-a`)

| Arm (`ckpt_best`) | Single-Pass H2H vs `AS12-a` | `w7` Mid Martingale `E[z-y]` | `w7` Mid Abs MSE | `w7` Mid Sib MSE |
|---|---:|---:|---:|---:|
| Frozen `AS12-a` | `50.00%` | `-340.3 bp` | `50.04` | `8.45` |
| `c0_q11` (`Q11-S` 4-ply control) | `49.69% ± 1.12%` (`-0.45`) | `-371.6 bp` | `52.54` | `8.62` |
| `c1_l4` (`AS4` 4-ply waypoint) | `49.20% ± 1.12%` (`-1.08`) | `-256.6 bp` | `43.49` | `8.35` |
| `h1_hyb28` (`term <=28 / l4 >=29`) | `49.86% ± 1.13%` (`+0.14`) | `-232.0 bp` | `42.04` | `8.24` |
| `t1_term` (pure terminal `R=8`) | `49.26% ± 1.19%` (`+0.37`) | **`-27.5 bp`** (`-92%` bias) | **`35.57`** (`-29%`) | `8.31` |

- **Additional Phase 1 kills:** `4L160` residual model `r_hat` failed to improve `w7` sibling MSE (`8.69` vs `8.45`); `ens3` Stage-3 leaf cut `w7` sibling MSE by `< 1%` (`8.460 -> 8.386`, pairwise RMS disagreement `42–57 bps` for `3×` compute); `AS12-16L256` (`11.1M`) scored `8.485` vs `AS12-10L256`'s `8.460`.
- **2-parameter monotonic logit calibration (fit strictly on `w0..w6`):** `g(p) = sigmoid(1.0537 * logit(p) - 0.1874)` cut `w7` `r0 -> z` NLL `0.51864 -> 0.51535` and martingale residual `-340.3 -> -13.9 bps` (`l2 -> z`: `a = 1.0758, b = -0.1722`, `-303.0 -> -7.9 bps`). However, Phase 3A pre-flight (`132` roots) showed `cal(AS12)` flipped only **`1/132` (`0.8%`)** of `M2_2x` moves (`0` overlap with `t1_term`) → closed.

---

## Phase 2 — Fixed-Rack Midgame Search Bank (`3,213` Roots, `256` Pairs = `1,024` Player-Games)

- **Script / Data:** [scripts/r25_phase2_search_bank.py](../scripts/r25_phase2_search_bank.py) → [runs/r25-midgame-autopsy/phase2_search_bank.json](../runs/r25-midgame-autopsy/phase2_search_bank.json)
- **Setup:** Untouched `VAL_SEED + 430,000`, `1,769` `bag 15..28` roots (`p = 1.0`) + `1,444` `bag >= 29` roots (`p = 0.20`, Horvitz-Thompson weighted `×5`), fixed true opponent rack judge (`AS4+Blood K=256`, `HASTY K=512`).

| Arm vs `S0_m2` (`M2_2x`) | Slice | Flips | Extra s/pg | `AS4+Blood` bps/pg (W/L) | `HASTY` bps/pg (W/L) | `BOTH` W/L | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `S1_m3_4x` (`1024/1536/1536, eoc=5e-5`) | `ALL_MID` | `7.9%` | `+6.48s` | `+42.1 ± 60.7` (`137/103`) | `+6.4 ± 60.0` (`133/111`) | `90/63` (`36/13` in `b21-28`) | Tested in Phase 3 (`p=1.0`, RB judge) |
| `S2_m2_t1leaf` (`t1_term` ply-2 leaf) | `ALL_MID` | `6.8%` | `-0.12s` | `+14.3 ± 52.2` (`112/98`) | `+16.3 ± 60.1` (`119/97`) | `78/60` (`19/26` in `b15-20`) | Calibration mechanism falsified (`0.8%` flips) |
| `S3_m2_term_s3` (`late_terminal R3=256`) | `BAG_15_28` | `17.0%` | `+2.08s` | **`-5.6 ± 27.5`** (`130/147`) | **`-5.5 ± 28.5`** (`135/154`) | **`79/98`** | **Killed (0/1 rollout variance > bias cut)** |
| `S4_m2_6l192` (`6L192 k=4` inner) | `ALL_MID` | `3.1%` | `+0.81s` | **`-0.7 ± 26.5`** (`47/45`) | **`-9.0 ± 30.7`** (`47/47`) | **`26/27`** | **Killed (dead zero)** |

- **Methodological discovery from Phase 2:** Replaying extreme outliers (`p=156 ply=17`: `-7,148 bps` where `true_opp = DEEHPRS` held `SPHERED`; `p=183 ply=18`: `+4,062 bps` where `true_opp = AEGINOR`) confirmed zero search bugs — fixed true-rack judging carries `±874 bps/flip` fresh-bingo-draw variance, magnified by `5×` Horvitz-Thompson weights on `bag >= 29`.

---

## Phase 3 — Full-Coverage (`p = 1.0`) Smooth 4-Ply & Dual-Ceiling Bank (`5,613` Roots)

- **Code / Script / Data:** `as_sym_de_ply4` in [zeroberry/search.py](../zeroberry/search.py) (Opus audited; latent non-`fast_single` max-bias exclusion fixed, `151` pytest pass), [scripts/r25_phase3_ceiling_and_ply4.py](../scripts/r25_phase3_ceiling_and_ply4.py) → [runs/r25-midgame-autopsy/phase3_ceiling_and_ply4.json](../runs/r25-midgame-autopsy/phase3_ceiling_and_ply4.json)
- **Methodological upgrade (Astra 6.3 Sec 7.1 + Fable):**
  1. Full midgame coverage (`p = 1.0`, eliminating `5×` subsampling variance inflation) across `160` pairs (`640` player-games, `5,613` roots, untouched `VAL_SEED + 450,000`, `80p TUNE / 80p CONFIRM`).
  2. **Exact Conditional Pre-Draw-Leave Redraw Judge:** Conditions on the opponent's exact pre-draw leave `L` (and excludes exchanged tiles `E` on exchanges before redraw, matching MAGPIE `gameplay.c:546` draw-before-return semantics) via `mrl_vec_fork_crn_opp_leave_csr`, integrating out the exchangeable newly drawn replacement tiles `D` with **zero belief model bias** (Phase 3A measured `31%` flip variance reduction, `var_ratio = 0.691`, cutting `ALL_MID` CI from `±60` to `±21–29 bps/pg`).

| Arm vs `S0_m2` (`M2_2x`, `NML2`) | Slice | Flips | Extra s/pg | `AS4+Blood` (`K=256`, RB) | `HASTY` (`K=512`, RB) | `BOTH` W/L (`TUNE` / `CONFIRM`) |
|---|---|---:|---:|---:|---:|---|
| **`P3_m3_4x`** (`1024/1536/1536, eoc=5e-5`) | `ALL_MID` | `8.5%` | `+6.07s` | `-6.7 ± 22.3` (`216/241`) | `+3.7 ± 20.9` (`241/227`) | `118/125` (`56/66` / `62/59`) |
| ↳ `P3_m3_4x` | `BAG_21_28` | `8.9%` | `+0.72s` | `-2.5 ± 6.9` (`24/28`) | `-5.8 ± 9.1` (`26/28`) | `18/20` *(P2 `36/13` did not replicate)* |
| **`P3_ply4`** (`as_sym_de_ply4 R3=512, k=2`) | `ALL_MID` | `13.3%` | `+1.74s` | `-28.8 ± 28.5` (`346/371`) | `-4.6 ± 23.8` (`374/365`) | `193/203` (`98/106` / `95/97`) |
| ↳ `P3_ply4` | `BAG_15_28` | `14.7%` | `+0.32s` | `-4.7 ± 11.7` (`74/78`) | `-6.4 ± 13.1` (`85/78`) | `47/46` (`23/27` / `24/19`) |
| **`P3_search_ceiling`** (`M3 + ply4 R3=1024 + AS12 k=4`) | `ALL_MID` | `13.7%` | `+14.03s` | `-8.7 ± 28.8` (`365/373`) | `-11.3 ± 24.6` (`367/382`) | `191/204` (`97/109` / `94/95`) |
| ↳ `P3_search_ceiling` | `BAG_15_28` | `13.7%` | `+2.51s` | `-5.1 ± 13.9` (`69/75`) | `-8.1 ± 14.2` (`75/73`) | `37/41` (`17/20` / `20/21`) |
| **`P3_belief_ceiling`** (`M2_2x` + exact pre-draw leave) | `ALL_MID` | **`15.6%`** | `-0.13s` | **`+165.1 ± 40.5`** (`+7.99σ`, `533/313`) | **`+117.7 ± 33.9`** (`+6.80σ`, `526/332`) | **`342/142`** (`170/68` / `172/74`) |
| ↳ `P3_belief_ceiling` | `BAG_15_28` | `16.5%` | `+0.00s` | **`+38.7 ± 19.1`** (`+3.98σ`, `108/61`) | **`+29.1 ± 15.8`** (`+3.60σ`, `109/72`) | **`68/29`** (`34/12` / `34/17`) |
| ↳ `P3_belief_ceiling` | `BAG_29_PLUS` | `15.4%` | `-0.14s` | **`+126.5 ± 35.1`** (`+7.06σ`, `425/252`) | **`+88.6 ± 27.9`** (`+6.22σ`, `417/260`) | **`274/113`** (`136/56` / `138/57`) |

---

## Conclusions & Next Steps

1. **Keep `R24-Full` (`M2_2x` + `blood_late 250/1000` + `bag 3..7` batched `blood_eg0`) as the `v1.6` candidate:** Rung 25 ruled out midgame search gains $\gtrsim 30\text{ bps/pg}$ above `M2_2x` across width (`M3_4x`), smooth 4-ply (`as_sym_de_ply4`), terminal `bag 15..28` Stage 3, inner reply strength, leaf calibration, and model ensemble/depth — saving `+6.07 s/pg` to `+14.03 s/pg` of wasted midgame compute.
2. **Immediate Next Milestone (`v1.6` Confirmation & Release):** Confirm the frozen `v1.6` stack (`R24-Full`) on held-out `TEST_SEED = 42` vs. uncapped `MacondoZig bestbot-infer`, and publish `v1.6` + the Nigel / `ALLETEN` technical write-up.
3. **Rung 26 Scoping (Midgame Belief Decomposition):** Before sizing any midgame belief training/inference upgrade, measure `Uniform` vs. `v1.5 NML2` vs. `Exact Pre-Draw Leave` on **Macondo and human opponent games** (separating `NML2`'s already-captured share, irreducible hidden-leave entropy, and any genuine recoverable public-belief gap in `bag >= 15`).
