# Rung 27 — Belief-to-Action Gap, Full-Game Macondo Loss Attribution, Teacher Decomposition & Midgame Ceiling Study

**Dates:** 2026-12-28 | **Hardware:** 8× NVIDIA H100 80GB (`224` vCPUs) | **Frozen Baseline:** `Zeroberry v1.6` (`R24-Full`, dense leaves, `artifacts/weights/v1.6/nwl23`) | **Firewall:** `0` `TEST_SEED = 42` games, `0/69` sealed human test games touched | **Audited:** Opus high-effort (`R27.0` + `R27.1`–`R27.3`), `153 passed, 3 skipped` (`pytest`).

---

## Executive Summary

Rung 27 executed four tightly staged, zero-prior, anti-eyeballing gates on `8×H100` (~`26.5` GPU-hours across `R27.0`–`R27.3`) to pinpoint where `Zeroberry v1.6` can still gain real H2H Elo against uncapped `MacondoZig bestbot-infer (inferbudget=200)`:

1. **`R27.0` (Belief-to-Action Gap, `64p = 128g`, `826` Macondo midgame placement roots, `N=2048`):** Proved **`66%`** of public kept-leave bits are destroyed by tile replenishment (`H_leave = 10.38b → H_rack = 17.08b`; `NML2`: `+1.124b → +0.383b` = `2.2%` of `H_rack`; unclipped `BMA`: `+1.564b → +0.523b` = `3.1%`). Unclipped `BMA` (`P2048`) improved debiased advantage MSE (`+145 ± 100, z=+2.83`) yet **regressed** decision regret vs `N2048` (`+11.45 ± 10.33 bps/pg, z=+2.17`) due to lower ESS (`760` vs `1,219`), while `N2048` beat uniform by `+2.4 ± 17.5 bps/pg` (`EXACT` oracle: `+148.1 ± 54.8, +5.30σ`). **Decision:** Closed midgame (`bag >= 15`) public rack-belief tuning; retain `v1.5 NML2`.
2. **`R27.1` (Full-Game Per-Phase Loss Attribution vs `bestbot-infer`, `96p = 192g`, `VAL_SEED + 520_000`, `4,833` turns, `1,372` disagreements):** Realized H2H `WR = 52.60% ± 4.20%` (`+260.4 ± 419.9 bps`), leaf-free `AS4+Blood` net = `+146.5 ± 212.7 bps/pg` (`HASTY = -737.7 ± 221.1`). Per-phase `AS4+Blood` net showed `v1.6` dominates in pre-endgame **`bag 3..14` (`+285.3 bps/pg`: `bag 3..7 = +244.9 ± 150.1`, `bag 8..14 = +40.4 ± 85.3`)**, ties exactly at `bag == 0` (`60/60` exact Blood ties), sits near parity at `bag 1..2` (`-17.3 ± 99.9`), and showed an apparent midgame **`bag >= 15` deficit of `-121.6 ± 111.9 bps/pg`** (`mv=0: -86.7 ± 80.2`, `mv=1: -34.9 ± 71.4`), with `110%` of the net midgame deficit (`-133.6 ± 82.9, z=-3.16`; `+1..+9` pts: `-106.4 ± 71.0, z=-2.94`) on `zb_sc > mac_sc` (`78%` already inside Stage-0 top-18).
3. **`R27.2` (Frozen-Root Teacher Decomposition, Horizon Ladder & Unselected Greed Test, `96p`, `833` disagreements `K=256` + `1,000` unselected roots `K=128` + Macondo `infer=0` counterfactual):** **Decisively killed Gen-13 terminal-CRN (`UNIF_RK`) training.** Under `UNIF_RK`, `v1.6` is ahead overall (`+75.5 ± 92.7, z=+1.60`) and beats Macondo on `zb_sc > mac_sc` (`+96.0 ± 73.4, z=+2.56`); the historical Gen-12 4-ply teacher `A` (`Q11 H=4 + AS11 leaf`) matches terminal `AS4+Blood` `C` on `zb_sc > mac_sc` (`+91.3` vs `+96.0`, bias `-4.7 ± 64.9 bps/pg`); within-root regression on `1,000` unselected roots (`4,000` candidates) shows zero unconditional score greed against `UNIF_RK` truth (`b_pred = +1.089 ± 0.060`, `b_score = -0.49 ± 1.56 bps/pt, t=-0.62`); and terminal rollouts (`wSD = 4,784` vs `1,823 bps`, `6.9×` variance) lose in recoverable decision gain `G(T; R)` vs historical 4-ply `A` across `R in {8..128}`. Instead, `R27.2` uncovered a large **`UNIF_RK → EXACT_LV` reversal** (`+185.4 ± 151.6, z=+2.40` overall; `+225.1 ± 106.2, z=+4.16` on `zb_sc > mac_sc`; `HASTY +241.4 ± 111.6, z=+4.24` overall / `+129.2 ± 90.2, z=+2.81` on `zb_sc > mac_sc`; cleanly replicated on identical rollout code in `R27.3` Part A at `-209.6 ± 137.1` overall / `-193.1 ± 100.0` on `zb_sc > mac_sc`), occurring exclusively when the opponent kept `k >= 2` tiles (`k=0..1`: `-12.7 ± 68.0`).
4. **`R27.3` (Paired `EXACT_LV - UNIF_RK` Per-Ply Ledger & Unselected `mv=0` Rack-Knowledge Regret Ladder, `96p`, `833` disagreements `K=256` + all `1,708` unselected `mv=0` roots `R_sel=128`, disjoint `K_j=256/512`):**
   - Paired `EXACT_LV - UNIF_RK` spread ledger (`pts/root`, `ZB - MAC`): `all_mid = -0.69 ± 0.51` (`ply 1 opp = -0.42 ± 0.32`, `ply 2 own = -0.21 ± 0.21` → `91%` of net spread shift on plies 1+2; `zb > mac = -1.07 ± 0.79` with `ply 1 opp = -1.00 ± 0.51` and `ply 2 own = -0.28 ± 0.29` → `119%`). In WP units (`Part A` horizon ladder), `H2` captures `70%` (`all_mid`) / `75%` (`zb > mac`) of the terminal `PRES - UNIF` shift, leaving `25–30%` accruing after ply 2.
   - Leave-one-pair-out `k`-stratified strong-player marginal leave prior (`MARG`, `+0.127 bits/leave` per-tile with-replacement approx., ~`1/9` of `NML2`) recovered **no detectable fraction of the oracle ceiling** on `k >= 1` (`n = 1,305` unselected `mv=0` roots): `MARG_H2` vs `UNIF_H2` = **`-2.4 ± 83.9 bps/pg` (`AS4+B`) / `+31.1 ± 66.7` (`HASTY`)** (`MARG_H4` vs `UNIF_H4` = `+31.7 ± 108.4 / +7.3 ± 83.6`), ruling out gains above ~`81–98 bps/pg` (~`40–50%` of the oracle upper bound) and closing the `preserve_opp_leave=True` marginal-prior Gen-13 hypothesis at current signal-to-cost.
   - Oracle `PRES_H2` vs `UNIF_H2` = **`+194.9 ± 81.8 (+4.67σ)` / `+221.1 ± 74.9 (+5.79σ)`** (upper bound using true hidden kept leave `L`). At fixed `R = 128`, `PRES_H2` (`wSD = 1,157 bps`) strictly outperforms `PRES_H4` (`-98.7 / -109.5`, `wSD = 1,895 bps`) and `PRES_TERM` (`-539.3 / -506.8`, `wSD = 4,796 bps`) on the bias–variance frontier.

> **Shared-Sample Caveat (Opus Audit):** `R27.1`, `R27.2`, and `R27.3` share the same 96 pairs (`192` games, `VAL_SEED + 520_000`), and the `zb_sc > mac_sc` slice was discovered in `R27.1`. All `|z| ≈ 2–3` post-hoc slice figures are therefore diagnostic / hypothesis-generating; any future training or search promotion must be confirmed on fresh disjoint `VAL` pairs.

---

## Gate 0 (`R27.0`) — Midgame Belief-to-Action Gap (`64p = 128g`, `826` Roots)

- **Script & Report:** `scripts/r27_gate0_belief_action_gap.py` → `runs/r27-gate0-belief-action-gap/r27_gate0_report.json` (`VAL_SEED + 510_000`, `25.8 min` on `8×H100`).
- **Setup:** `826` eligible midgame (`bag >= 15`) Macondo placement roots; `N = 2,048` (`16 × 128` nested blocks) + deployed-matched `R = 768` `block-0` control + exact `C(7, k) <= 35` post-draw rack identity (`0` unmatched subsets).

### Stage 1 — Exact Information Survival Through Replenishment
- Prior kept-leave entropy: `H_leave = 10.378 bits` → post-draw full-rack entropy: `H_rack = 17.080 bits`.
- **`v1.5 NML2`:** `+1.1239 bits` (`10.8%` of `H_leave`) → **`+0.3831 bits`** (`2.2%` of `H_rack`, **`34.1%` survival**).
- **Unclipped `BMA` (`bma_unclip_qsp`):** `+1.5639 bits` (`15.1%` of `H_leave`) → **`+0.5231 bits`** (`3.1%` of `H_rack`, **`33.5%` survival**, `Δ = +0.1400 bits`).
- Two-thirds (`66%`) of kept-leave information is destroyed by tile replenishment (`12.3%` survival at `k=1`, `33.9%` at `k=4`).
- Effective sample size (`ESS`): `N128 = 79.8 / P128 = 50.2`; `N2048 = 1,219.4 / P2048 = 760.0`.

### Stages 2–3 — Debiased Advantage MSE & Cross-Half Regret
- `U2048`: `0.00% Info/T`, `148.1 ± 54.8 bps/pg` internal regret.
- `N2048`: `+8.84% Info/T`, `145.7 ± 51.6 bps/pg` (`+2.4 ± 17.5 bps/pg` vs Uniform).
- `P2048`: `+12.04% Info/T` (debiased `mse_gain = +145 ± 100, z=+2.83`), yet **`157.2 ± 51.1 bps/pg`** regret (`P2048 - N2048 = +11.45 ± 10.33 bps/pg, z=+2.17` worse — variance-limited by lower ESS `760` vs `1,219`).
- `EXACT` oracle: `+100.00% Info/T`, `+148.1 ± 54.8 bps/pg (+5.30σ)`. (`G_exact_2048 = -90.1 ± 140.4`, `G_hasty_2048 = -20.1 ± 139.2`.)
- *(Opus `R27.0` audit note: The exploratory `reveal_1..5` ladder used `W=256` vs `U2048`'s `W=2048` on shrinking subsets `n=771 → 19`, so we do not claim reveal-ladder convexity; midgame belief closure rests strictly on the `66%` redraw loss, `N2048` `+2.4 ± 17.5` over uniform, and `P2048` ESS variance limit.)*

---

## Gate 1 (`R27.1`) — Full-Game Per-Phase Loss Attribution vs `bestbot-infer` (`96p = 192g`)

- **Script & Report:** `scripts/r27_gate1_macondo_loss_attribution.py` → `runs/r27-gate1-macondo-loss-attribution/r27_gate1_report.json` (`VAL_SEED + 520_000`, `4,833` turns, `1,372` disagreements, `81.9 min` on `8×H100`).
- **Realized H2H Match Anchor:** `WR = 52.60% ± 4.20%` (`+260.4 ± 419.9 bps`), Spread `+1.66 ± 8.20 pts`.
- **Summed Leaf-Free Net Across All `4,833` Turns:** `AS4+Blood` = **`+146.5 ± 212.7 bps/pg`** (`ZB+ = 622.0`, `MAC+ = 474.4`, target reliability `0.814`). Cross-lineage `HASTY` = `-737.7 ± 221.1 bps/pg` (strongly pro-Macondo offset, rejected by the realized match anchor at ~`4σ`; phase attributions depend on judge lineage).

| Phase | Turns (`Dis%`) | `AS4+Blood` Net (`ZB+` / `MAC+`) | `HASTY` Net | `mv=0` `AS4+B` (`MAC+` / `in_S0`) | `MAC_in_Q24` / `S0_18` |
|---|---:|---:|---:|---:|---:|
| `bag 50+` | `1,774 (20.6%)` | `-53.2 ± 72.7` (`11.5 / 63.7`) | `-87.8 ± 68.7` | — | `98.6% / 98.6%` |
| `bag 29..49` | `963 (23.4%)` | `-15.5 ± 70.4` (`38.9 / 58.0`) | `-73.2 ± 56.5` | — | `95.6% / 93.8%` |
| `bag 15..28` | `685 (35.5%)` | `-52.9 ± 54.7` (`32.6 / 83.4`) | `-146.7 ± 59.0` | — | `93.0% / 88.5%` |
| **`MID >= 15`** | **`3,422 (24.4%)`** | **`-121.6 ± 111.9` (`z=-2.13`)** | **`-307.7 ± 99.5`** | **`-86.7 ± 80.2` (`108.1` / `77.7`)** | **`96.0% / 94.4%`** |
| `bag 8..14` | `363 (52.6%)` | `+40.4 ± 85.3` (`132.1 / 90.8`) | `-147.3 ± 100.1` | `+38.2 ± 69.4` (`42.2` / `34.0`) | `78.5% / 75.4%` |
| **`bag 3..7`** | **`277 (65.3%)`** | **`+244.9 ± 150.1` (`335.2 / 87.6`)** | `-225.3 ± 141.1` | **`+129.9 ± 92.7` (`43.2` / `38.6`)** | `75.7% / 71.8%` |
| `bag 1..2` | `174 (60.9%)` | `-17.3 ± 99.9` (`71.6 / 90.9`) | `-57.4 ± 98.1` | `+3.9 ± 92.4` (`64.7` / `46.6`) | `67.0% / 58.5%` |
| `bag 0` | `597 (10.1%)` | `+0.0 ± 0.0` *(exact Blood tie)* | `+0.0 ± 0.0` | `+0.0 ± 0.0` | `75.0% / 73.3%` |

- **Midgame Score-Sign Split (`n = 834`):** `zb_sc > mac_sc` (`n = 418`, `50.1%`): `AS4+B = -133.6 ± 82.9 (z=-3.16)` (`~110%` of the `-121.6` net deficit; `+1..+9` pts `n = 273`: `-106.4 ± 71.0, z=-2.94`), `HASTY = -208.3 ± 80.3`; `mac_sc > zb_sc` (`n = 251`): `AS4+B = +16.6 ± 59.2`, `HASTY = -60.7 ± 50.0`. All 9 scored ZeroBerry checkpoints (`Q11-S`, `4L160`, `6L192`, `6L256`, `10L256-a`, `ens3+TTA`, `r25_c1_l4`, `r25_h1_hyb28`, `r25_t1_term`) predicted `+118 to +140 bps/root` for `a_zb` on `zb_sc > mac_sc`.
- **Forensic Replay of Top `bag 1..2` Losses (`5` roots = `80.4` of `90.9 bps/pg`):** `(60,1,26)` (`-35.2%`) hit the `>= 0.99` `early_exit` skip (`bag12_no_decided_skip=False`, already measured in Rung 16 at `+3.48 bps/g` total across `512g` with `p95=62.7s` on blowouts); `(95,0,24)` (`-29.7%`) sat at rank #31 outside `bag2_m=28`; `(17,0,26)` (`-33.6%`) and `(62,0,24)` (`-29.3%`) were normal `NML2` vs `UNIF` posterior weighting variance on `8–36` worlds.

---

## Gate 2 (`R27.2`) — Frozen-Root Teacher Decomposition, Horizon Ladder & Unselected Greed Test

- **Script & Report:** `scripts/r27_gate2_teacher_decomp.py` → `runs/r27-gate2-teacher-decomp/r27_gate2_report.json` (`51 min` on `8×H100`).
- **Replay Parity:** `191/192` games bit-exact vs `R27.1` (`0.000000` neural parity after zero-leak 7-tile placeholder rack fix in `load_cgp`); 1 game (`(71,0,8)`) had a 9-turn Macondo Stop99 tie-flip (`833` midgame disagreements vs `834` in `R27.1`, shifting `D` from `-121.6` to `-110.0 bps/pg`).

### 1. Telescoping Decomposition (`bps/pg` over `192g`, 96-pair clustered CI95; `+` favors ZB)
`N - D = (N - A)[student/selection] + (A - B)[bootstrap] + (B - Cnb)[policy] + (Cnb - C)[Blood] + (C - D)[rack info]`

| Slice (`n`) | `N (AS10)` | `A (Q11 h4)` | `B (Q11 ∞)` | `Cnb (AS4 ∞)` | `C (AS4+B UNIF)` | `D (AS4+B EXACT)` | `C - D` (`z`) | `HASTY U - E` (`z`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all_mid (833)`** | `+307.6±69.1` | `+104.9±43.0` | `-1.1±101.1` | `+72.5±93.1` | `+75.5±92.7` (`+1.60`) | `-110.0±107.1` | **`+185.4±151.6 (+2.40)`** | **`+241.4±111.6 (+4.24)`** |
| **`zb > mac (419)`** | `+257.3±57.5` | `+91.3±32.9` | `+46.4±72.3` | `+99.3±74.8` | **`+96.0±73.4 (+2.56)`** | `-129.1±81.2` | **`+225.1±106.2 (+4.16)`** | **`+129.2±90.2 (+2.81)`** |
| `+1..+9 (274)` | `+125.6±30.0` | `+52.3±33.2` | `+46.6±62.1` | `+52.0±57.8` | `+47.0±57.3` | `-101.9±69.0` | `+148.9±91.0 (+3.21)` | `+90.6±67.4 (+2.63)` |
| `+10+ (145)` | `+131.6±42.1` | `+39.0±25.1` | `-0.2±51.5` | `+47.3±45.0` | `+49.0±45.1` | `-27.2±45.3` | `+76.2±59.0 (+2.53)` | — |
| `mac > zb (250)` | `+31.6±22.3` | `+5.5±24.4` | `-54.1±53.5` | `-41.7±53.8` | `-33.5±53.2` | `+16.4±59.2` | `-49.8±85.7 (-1.14)` | `+58.7±61.8 (+1.86)` |
| `mv=0 ZB (437)` | `+152.9±38.1` | `+60.5±40.3` | `+24.5±80.1` | `+49.1±70.3` | `+56.3±71.4` | `-83.4±79.3` | `+139.7±111.7 (+2.45)` | — |
| `mv=1 MAC (396)` | `+154.6±45.7` | `+44.4±34.1` | `-25.6±67.6` | `+23.4±61.5` | `+19.2±65.1` | `-26.6±68.6` | `+45.8±98.6 (+0.93)` | — |

- *(Opus audit note: In `R27.2`, `C` ran `_run_horizon_ladder` with `use_coarse_filter=False` while `D` reused `R27.1`'s `_run_as4_blood_to_end` with `use_coarse_filter=True`. `R27.3` Part A reran `PRES` on the exact same `use_coarse_filter=False` code path and matched cleanly: `PRES - UNIF` = **`-209.6 ± 137.1`** overall / **`-193.1 ± 100.0`** on `zb > mac`.)*
- **Stratified by kept-leave size `k`:** `k = 0..1` (`n = 221`): `U - E = -12.7 ± 68.0 (z=-0.37)`; `k = 2..3` (`263`): `+52.5 ± 70.4`; `k = 4` (`204`): `+90.0 ± 73.4 (+2.40σ)`; `k = 5..7` (`145`): `+56.7 ± 77.9`.
- **Seat difference (`mv=0 - mv=1`):** `C - D = +93.9 ± 146.5 (z=+1.26)` — no significant seat interaction (absence of evidence, not proof of symmetry).

### 2. Why Terminal-CRN (`UNIF_RK`) Failed All Four Gates
1. **Zero detected bootstrap/policy/Blood bias on `zb > mac`:** `A - B = +45.0 ± 71.0`, `B - Cnb = -52.9 ± 87.5`, `Cnb - C = +3.3 ± 22.5` (net `A - C = -4.7 ± 64.9 bps/pg`; `all_mid A - C = +29.4 bps/pg`).
2. **Brutal variance economics (`6.9×` variance):** Per-world SD jumps from `1,105 bps` (`H=2`) and `1,823 bps` (`H=4`) to `4,784 bps` (`as4_bl` terminal, `2.62×` SD = `6.89×` variance). Independent-split recoverable decision gain `ΔG = G(as4_bl) - G(A)` across all budgets `R in {8, 16, 32, 64, 128}` (`bps/pg`):
   - `R=8`: `UNIF +2.0±23.5`, `EXACT -29.5±25.5 (z=-2.27)`, `HASTY_U -34.0±19.7 (z=-3.37)`
   - `R=16`: `UNIF -12.8±30.0`, **`EXACT -40.0±26.2 (z=-2.99)`**, **`HASTY_U -34.6±21.9 (z=-3.10)`**
   - `R=32`: `UNIF -15.0±29.0`, `EXACT -30.5±36.7`, `HASTY_U -19.8±31.7`
   - `R=64`: `UNIF -35.1±47.8`, `EXACT -37.7±41.6`, `HASTY_U -50.1±35.6 (z=-2.76)`
   - `R=128`: `UNIF -50.7±70.9`, `EXACT -54.5±63.9`, `HASTY_U -17.9±42.1`
3. **Unselected midgame regression (`1,000` roots, `4,000` top-4 Stage-0 candidates, `K=128`, `UNIF_RK` truth):** `truth_AS4B ~ b_pred * pred_AS10 + b_score * score` gives **`b_pred = +1.089 ± 0.060`**, **`b_score = -0.49 ± 1.56 bps/pt (t=-0.62)`** (`agreements_only`: `-0.12 ± 1.80`; `bag 50+`: `-0.42`; `29..49`: `+0.31`; `15..28`: `-1.16`). Slope-1 residual `(C - N) ~ score` is `+1.53 ± 1.08 (t=+2.76)` (slight under-dispersion of `pred`, opposite of score greed — strictly against `UNIF_RK` truth).
4. **Frozen `AS10-a` 768-d trunk 5-fold pair-grouped CV ridge probes on `C_unif - N_as10`:** Disagreements (`n=833`, `rel=0.238`): `R²_raw = -0.0270, corr = -0.0508`; Unselected (`n=4,000`, `rel=0.118`): `R²_raw = -0.0107, corr = +0.0349`. Both hit `alpha = 10,000` (grid top) across all 5 folds (`768` features vs `~666` rows/fold) → **no detectable linear signal (underpowered)** against `UNIF_RK` truth.

### 3. Macondo `infer=0` Counterfactual (`M_0`, `infer_ran = 0` verified)
- `all_mid`: `U(Z, M_0) = -18.0 ± 88.2`, `(E - U)(Z, M_0) = -56.4 ± 127.6`, `E(M_0, M_I) = -48.6 ± 69.3 (z=-1.37)` (`sum = -122.99 == E_Z_MI_crn3` by construction; independent `R27.1` `D = -110.0` differs by MC noise on `87` 3rd-move roots).
- **Important statistical caveat (Opus + Astra + Fable):** Reseeding `infer=0` flips Macondo's move **`27.0%`** of the time vs `29.8%` for `M_0 != M_I`, and `M_0 == Z` (`19.3%` of roots) mechanically books ~`20–30%` of the `C - D` reversal into `M_0 → M_I` even under pure seed noise. Thus the nominal `~72%` (`+142.1 bps/pg` point estimate `I_E - I_U` on `all_mid`) cannot be cleanly attributed to Macondo's inference without a fresh-seed `M_I'` (`infer=200`) placebo.

---

## Gate 3 (`R27.3`) — Paired `EXACT - UNIF` Per-Ply Ledger & Unselected `mv=0` Regret Ladder

- **Script & Report:** `scripts/r27_gate3_rack_regret_ladder.py` → `runs/r27-gate3-rack-regret-ladder/r27_gate3_report.json` (`40.3 min` on `8×H100`).

### 1. Part A (`833` Disagreements, Matched-Seed `PRES` vs `UNIF`, `K=256`, Identical Rollout Code)
- **Paired `EXACT_LV - UNIF_RK` Per-Ply Spread Ledger (`pts/root`, `ZB - MAC`, NOT WP bps):**
  - `all_mid (833)`: `TOTAL = -0.69 ± 0.51` (`ply 1 opp = -0.42 ± 0.32`, `ply 2 own = -0.21 ± 0.21` → **`91%`** of net spread shift on plies 1+2; own plies `2..10 = -0.55 ± 0.29`, opp plies `1..11 = -0.14` n.s. as later opp plies partially offset ply 1).
  - `zb > mac (419)`: `TOTAL = -1.07 ± 0.79` (`ply 1 opp = -1.00 ± 0.51`, `ply 2 own = -0.28 ± 0.29` → **`119%`** on plies 1+2).
  - `k >= 2 (612)`: `TOTAL = -0.98 ± 0.70` (`89%` on plies 1+2); `mv=0 (437)`: `-0.71 ± 0.75` (`102%`); `mv=1 (396)`: `-0.65 ± 0.74` (`77%`).
  - `k == 0` control (`186`): `ply 1 = +0.00 ± 0.00`, `ply 2 = +0.00 ± 0.01`, `TOTAL = +0.05 ± 0.09` (`≈ 0`; `end_adj +0.024 ± 0.022` from minor bf16 batch-size rounding).
- **`PRES` WP Horizon Ladder & Debiased Variance Decomposition (`k >= 2`):**
  - `all_mid` `PRES - UNIF`: `H2 = -146.7 ± 76.9` (`70%` of terminal), `H4 = -163.8 ± 77.8` (`78%`), `AS4_nb = -209.5 ± 138.0`, `AS4+B = -209.6 ± 137.1` (`H2` bias vs terminal = `+153.9 ± 100.4` overall, `+131.3 ± 91.7` on `k>=2`).
  - `zb > mac` `PRES - UNIF`: `H2 = -145.3 ± 62.1` (`75%` of terminal), `H4 = -163.9 ± 69.0` (`85%`), `AS4+B = -193.1 ± 100.0` (`H2` bias vs terminal = `+67.2 ± 66.1`).
  - Retained-leave variance ratio (`k >= 2`): `H2`: `wSD_P = 1,157 bps`, `bRMS = 265 bps` (`b²/w² = 0.053`, `K* = 19.0`); `H4`: `wSD_P = 1,895 bps`, `bRMS = 257 bps` (`b²/w² = 0.018`, `K* = 54.4`); `AS4+B`: `wSD_P = 4,796 bps`, `bRMS = 236 bps` (`K* = 413.0`).

### 2. Part B — Unselected `mv=0` Rack-Knowledge Regret Ladder (Pure Stage-0 Top-8, `R_sel=128`, Disjoint `V_PRES` Judges `K=256/512`)
- **Empirical strong-player kept-leave enrichment (`mean_k = 2.59` for both engines):** `? = 3.57%` / `S = 7.17%` on kept tiles (`~1.29×` rack-wide after `4.41` uniform draws); leave-one-pair-out per-tile with-replacement log-likelihood gain of `MARG` over uniform = **`+0.1272 bits/leave`** (~`1/9` of `NML2`'s `+1.124 bits`).
- **Pre-registered Regret Ladder on `k >= 1` (`n = 1,305` active unselected `mv=0` roots, `192` ZB games; `k == 0` 100-root independent-UNIF-reseed check reported separately below):**

| Contrast (`k >= 1`, `n = 1,305` unselected `mv=0` roots) | Flips (`%`) | `AS4+Blood` (`bps/pg`, `z`) | `HASTY` (`bps/pg`, `z`) |
|---|---:|---:|---:|
| `S0_static` vs `UNIF_H2` | `411 (31.5%)` | `-101.0 ± 87.5 (-2.26)` | `-47.1 ± 63.8 (-1.45)` |
| `UNIF_H4` vs `UNIF_H2` | `391 (30.0%)` | `-139.4 ± 80.0 (-3.42)` | `-116.6 ± 66.0 (-3.46)` |
| **`MARG_H2` vs `UNIF_H2`** *(marginal leave prior)* | `421 (32.3%)` | **`-2.4 ± 83.9 (-0.06)`** | **`+31.1 ± 66.7 (+0.91)`** |
| **`MARG_H4` vs `UNIF_H4`** *(marginal leave prior @ 4-ply)* | `565 (43.3%)` | **`+31.7 ± 108.4 (+0.57)`** | **`+7.3 ± 83.6 (+0.17)`** |
| `deployed_v16_NML2` vs `UNIF_H2` *(uncontrolled search/cand)* | `331 (25.4%)` | `+11.5 ± 71.0 (+0.32)` | `+35.4 ± 58.7 (+1.18)` |
| **`PRES_H2` vs `UNIF_H2` *(Oracle upper bound)*** | `477 (36.6%)` | **`+194.9 ± 81.8 (+4.67)`** | **`+221.1 ± 74.9 (+5.79)`** |
| `PRES_H4` vs `UNIF_H2` *(Oracle @ 4-ply, R=128)* | `583 (44.7%)` | `+96.2 ± 85.0 (+2.22)` | `+111.6 ± 86.4 (+2.53)` |
| `PRES_H4` vs `PRES_H2` *(variance penalty @ R=128)* | `387 (29.7%)` | `-98.7 ± 67.3 (-2.87)` | `-109.5 ± 57.6 (-3.73)` |
| `PRES_TERM` vs `PRES_H2` *(variance penalty @ R=128)* | `678 (52.0%)` | `-539.3 ± 98.3 (-10.75)` | `-506.8 ± 89.0 (-11.16)` |

- **`k == 0` independent-UNIF-reseed check (`n = 100`, `30` flips):** `MARG_H2` (which falls back to an independent `R=128` UNIF seed when `k == 0`) scored `-12.0 ± 11.5 (z=-2.05)` `AS4+B` / `-17.5 ± 13.0 (z=-2.64)` `HASTY` (expected `0.0`, reflecting correlated judges + small-flip-count finite-sample CI tightness — hence primary `MARG` conclusions are reported strictly on `k >= 1` above).
- **Interpretation:**
  1. **Marginal prior (`MARG`):** Recovers no detectable fraction of the `+195 / +221 bps/pg` oracle upper bound (`-2.4 ± 83.9` / `+31.1 ± 66.7` on `k >= 1`), ruling out gains above ~`81–98 bps/pg` (~`40–50%` of oracle). Do **not** spend a Gen-13 flywheel on `preserve_opp_leave=True` expecting a marginal-prior breakthrough.
  2. **Horizon / persistence:** At `R = 128`, `H2` (`SE ≈ 102 bps`) sits strictly ahead of `H4` (`SE ≈ 167 bps`) and `TERM` (`SE ≈ 424 bps`; matching `H2`'s noise would require `R ≈ 340` for `H4` and `R ≈ 2,200` for `TERM`). Part A shows `25–30%` of the `PRES - UNIF` WP shift still accrues after ply 2, so `H2` wins on the **finite-budget bias–variance frontier**, not because persistence is strictly zero.

---

## Overall Verdict & Implications for Next Steps

Across Rungs 25, 26, and 27, every plausible strictly zero-prior midgame (`bag >= 15`) lever — search width (`M3_4x`), search depth (`4-ply`, terminal Stage 3), inner rollout upgrades, neural calibration, `16L` / `ens3` leaf scaling, terminal-CRN (`UNIF_RK`) training, `preserve_opp_leave=True` marginal-prior training, and unclipped public rack-belief (`BMA`) — has been systematically audited and closed or bounded tightly. Frozen **`Zeroberry v1.6` (`R24-Full`)** stands cleanly as our strongest release, beating uncapped `MacondoZig bestbot-infer` through its dominant pre-endgame (`bag 3..14`: `+285.3 bps/pg`) while holding parity/edge under `UNIF_RK` in the midgame.

**Remaining optional / Rung 28 directions:**
1. **`v1.6` HuggingFace Release & Nigel / `ALLETEN` Post:** Upload staged `artifacts/weights/v1.6/nwl23/` to `int3/zeroberry`, verify Apple M4 latency, and publish the `ALLETEN` / Nigel analysis.
2. **Optional Fresh-Seed `M_I'` Placebo & Variance-Matched Persistence Test:** If revisiting midgame belief, first run the `M_I'` (`infer=200` fresh-seed) placebo on `R27.2` to isolate true Macondo inference above stochastic flips, and test whether opponent-specific history-conditioned belief can beat `v1.5 NML2` on fresh `VAL` pairs without sacrificing human-game robustness.
3. **Optional `bag 1..2` / Blood Polish:** Pure-MIT Blood deep-`7v7` move ordering + cold-TT tier budget carryover (`R23` Opus finding #4).
