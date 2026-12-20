# ZeroBerry v1.0 — Phase 2 Residual Interpretability Report: Alien Rules vs. Prosaic Amortization

> **Executive Verdict:** ZeroBerry `v1.0`'s `+8.27 pp` (`58.27% ± 0.55%`, `+13.48 pts` on `TEST_SEED = 42`; **`59.52% ± 1.77%`, `+12.72 pts`** on matched 1,000-pair `VAL_SEED = 100_000`) advantage over Classic `HastyBot` (`score + KLV2`) is **predominantly consistent with prosaic mechanisms** (lookahead + lead/bag WP conversion); no robust self-play-only rule was isolated, though `~40%` of the matched VAL win-rate gap remains unexplained by the zero-net Pure-C ladder.
>
> 1. **No generalizable "alien" rule survived fresh replication (with a real `Q/H` continuation nuance).** Independent 128-world fresh rollouts of all 66 Stage-3A `Bin 3` (`Q/Q` or `Q/H` ONLY) candidates yielded $G_{\text{own}} = +0.99\text{ pts } [-0.41, +2.44]\ (z = +1.37)$ (vs. Astra's selection-contaminated 32-world `Bin 3` estimate of `+4.90`, not in committed JSON; note Stage 3A's script defines $G_{\text{own}}$ as unsigned `Q/H − H/H`, whose like-for-like fresh estimate is `C1`), with `C2(Q/Q − H/Q) = +0.03 [-1.87, +1.86]` (not detected; `-0.51 [-2.40, +1.33]` on the 54 no-blank racks), **but `C1(Q/H − H/H) = +1.95 [+0.29, +3.62]` (`z = +2.28`)**: against a HastyBot opponent (the arena setting), ZeroBerry's `Bin 3` choices gain value when `ZeroBerry-Q` continues, while ordinary `H/H` truth also reverted back to **`+1.90 pts [+0.33, +3.51]`**. At a post-hoc $t(G_{\text{own}}) > +2.5$ cutoff (6 positions at pre-registered $t > 2$), 4/5 have bags verified in committed JSONs (`pos 6711`: bag 13, `1143`: 9, `7124`: 10, `2366`: 9; `pos 2304` bag=10 was inspected directly from `val_dataset.npz` and not stored in JSON) — all late pre-endgame transitions where `HastyBot` lacks learned pre-endgame play (`ZeroBerry-Q` net, no PEG search).
> 2. **Prosaic Pure-C 4-ply CRN + 2-param Gaussian WP (zero neural nets, public unseen pool, but with an exact HastyBot opponent model in rollouts) recovers `58.5%` `[≈33%–84%]` of the matched VAL WR gap and `72.8%` `[≈39%–105%]` of spread; the only statistically significant ladder rung is WP conversion (`+2.25 pp [+0.12, +4.42]`).** In a 2,000-position common-state substitution audit (`256,000` independent terminal `H/H` rollouts), strictly zero-NN `C8_wp` captures **`68.6%`** of ZeroBerry's signed WP gain on `Z ≠ H` turns (`56.5%` via identical moves; cross-fitted upper-bound $R_{\text{shared}} = 81.7\%$; net signed ratio `39.8%`; exact agreement on `Z ≠ H` only `35.0%`), and `C8Z_wp` (ZeroBerry's move force-included on the `5.7%` of positions where it falls outside Hasty's Top-8) captures **`78.0%`** on `Z ≠ H` turns (`64.2%` via identical moves; upper-bound $R_{\text{shared}} = 91.2\%$; net signed ratio `49.2%`; exact agreement on `Z ≠ H` `38.8%`).
> 3. **Why compact zero-search rules saturate near `52.0%–52.8%`:** Three new coordinate-free, `≤ 6`-line rules — **`r19_excess_duplicate_risk`** (`-7.07 × tiles_drawn × Σ leave[l]·(p_unseen[l] - p_normal[l])`, `+3.16 pp` offline VAL WP-regret to `36.06%`, CRN `H/H` spread `+2.73 ± 1.74 pts, +3.08z`, WP `+0.45 ± 1.05 pp, +0.83z`; `Q/Q` spread `+1.45 pts, +1.82z`) and **`a02_priv_bingo_lane`** (`H/H` spread `+3.77 ± 2.42 pts, +3.04z`) — leave closed-loop VAL statistically flat at `52.04%–52.84%` because each rule flips `≤ 4%` of turns (`≈0.2 pp/game` expected, below arena CI). More broadly, the remaining gap is plausibly hard to compress into dictionary-free 15-line arithmetic, consistent with Stage 0C's cross-set share (`91.2%`; unrelated to $R_{\text{shared}}$) and Stage 2D's holistic $g(\text{board}, \text{full\_leave})$ broadcast across all 27 tile tokens (`90.9%` shared within active leave slots; active-only component `≈8.5%`).

**Strict Hygiene Guarantee (`HEAD = c57d2e2`):** Every Phase 2 experiment was executed strictly inside `interp/phase2/`, `runs/interp-phase2/`, and gitignored `artifacts/tmp/interp-phase2/`. Zero files in `zeroberry/`, `csrc/`, or `runs/index.jsonl` were modified (`git diff --stat` empty), and **`TEST_SEED = 42` was NEVER touched** during Phase 2 (verified: no `TEST_SEED` import or `split="test"` in `interp/phase2/`; literal `42`s in scripts are sklearn/numpy RNG seeds only).

---

## 1. Two-Ledger Win-Delta Accounting (`VAL_SEED = 100_000`)

To keep zero-search symbolic compression cleanly separated from computational explanation, we maintain two disjoint ledgers on `VAL_SEED = 100_000` (all vs. Classic `HastyBot` without PAT/pegadjust/poolshift):

![Two-Ledger VAL Win-Delta Accounting](phase2_two_ledger_win_delta.png)

### Ledger 1 — Compact Zero-Search Rule / Cyborg Ledger (`≤ 20` Coordinate-Free Rules, `≤ 15` Lines Each, Zero Search)

| Arm | Rules | Offline VAL 20k H24 WPR | VAL Paired Arena (`VAL_SEED = 100k`) | Spread (pts) | Notes |
|---|---:|---:|---:|---:|---|
| Classic `HastyBot` | 0 | 0.00% | `50.00%` | `+0.00` | `score + KLV2` baseline |
| `Cyborg-16` (Phase 1 frozen) | 16 | 31.99% | `52.06% ± 0.87%` (4,000p) | `+5.25 ± 1.49` | `52.49% (+5.76)` on Phase 1 TEST 4kp |
| `Cyborg-18` (`C16 + a02 + a01b`) | 18 | 32.90% | `52.84% ± 1.23%` (2,000p) | `+5.88 ± 2.13` | H2H vs `C16`: `50.11%, +0.53 ± 0.98` (null); dropping `r09` fell to `51.61%` |
| `Cyborg-19` (`C18 + r19_dup`) | 19 | **36.06%** | `52.04% ± 0.86%` (4,000p) | `+4.24 ± 1.47` | H2H vs `C18` (2kp): `49.26% ± 0.95%, +0.66 ± 1.42` (null) |
| `Cyborg-20` (`C19 + r20_blank`) | 20 | 36.04% | `52.50% ± 1.21%` (2,000p) | `+5.83 ± 2.07` | Unpaired vs `C18`/`C19` |

*Offline vs. closed-loop power check:* `r19` changes the chosen move on `4.0%` of VAL positions (`806 / 20,000`) with per-flip CRN WP gain `+0.45 ± 1.05 pp` (`z = +0.83`), implying `≈ 0.04 × 12 × 0.45 ≈ 0.2 pp/game` closed-loop — far below the `±0.86 pp` arena CI. Both Phase-2 H2H tests are null (`C18 vs C16 = 50.11%`, `C19 vs C18 = 49.26%`), so `C16 → C20` is statistically flat in closed-loop play around `52.0%–52.8%`.

### Ledger 2 — Mechanism / Prosaic Lookahead Ledger (Zero Neural Nets, Strictly Public Unseen Pool `preserve_opp_leave=False`)

All 5 arms in Stage 3C (`stage3c_val1000p.json`) were evaluated on the **exact same 1,000 paired seeds (`2,000` full games/arm)** with a 2-parameter pure-prosaic remaining-spread std curve $\sigma(\text{bag}) = \sqrt{1358.8 + 106.87\cdot \text{bag}}$ calibrated on 400 Hasty-vs-Hasty TRAIN games (`seed = 1_500_000`, zero neural nets). Note that Pure-C rollouts use HastyBot as the continuation/opponent model (which matches the arena opponent).

| Arm (`K=8, W=48` CRN, `W=1` at `bag=0`) | VAL 1,000p WR | Spread (pts) | Paired `Z − Arm` ΔWR [95% CI] | Paired `Z − Arm` ΔSp [95% CI] | % of Matched ZB Gap (WR / Sp) |
|---|---:|---:|---:|---:|---:|
| `S1_2ply_sp` (`a → b*`, spread) | `53.25% ± 1.77%` | `+5.83 ± 3.06` | `+6.28 pp [+3.95, +8.63]` | `+6.88 [+2.96, +10.80]` | `34.1%` / `45.9%` |
| `S2_4ply_sp` (`a → b* → c* → d*`, spread) | `53.80% ± 1.83%` | **`+9.26 ± 3.07`** | `+5.72 pp [+3.25, +8.20]` | `+3.46 [-0.62, +7.77]` | `39.9%` / **`72.8%`** (`[≈39%–105%]`) |
| `S1_2ply_wp` (`a → b*` + Gaussian WP) | `55.50% ± 1.82%` | `+6.78 ± 3.14` | `+4.03 pp [+1.70, +6.42]` | `+5.94 [+1.97, +10.13]` | `57.7%` / `53.3%` |
| `S3_4ply_wp` (`a → b* → c* → d*` + Gaussian WP) | **`55.57% ± 1.72%`** | `+6.96 ± 3.13` | `+3.95 pp [+1.57, +6.35]` | `+5.76 [+1.54, +10.06]` | **`58.5%`** (`[≈33%–84%]`) / `54.7%` |
| `Z_as_tta` (Matched `ZeroBerry v1.0 AS-a+TTA`, 0 search) | **`59.52% ± 1.77%`** | **`+12.72 ± 3.07`** | `—` | `—` | `100.0%` / `100.0%` |

*(Paired contrasts inside Stage 3C: `S1_wp − S1_sp = +2.25 pp [+0.12, +4.42]` is the only statistically significant rung on WR; 4-ply adds nothing measurable to WR over 2-ply (`S3_wp` 55.57% vs `S1_wp` 55.50%; `S2_sp − S1_sp = +0.55 pp [-1.90, +3.08]`, `+3.42 [-0.66, +7.38]` pts).)*

---

## 2. Stage-by-Stage Causal & Mechanistic Findings

![Phase 2 Mechanistic & Alien Audit](phase2_mechanisms_and_alien_audit.png)

### Stage 0 — Localizing the Prize & Killing Noise/Coordinate Hypotheses
- **Stage 0A (Noise Ceiling & `opp_reply`):** 3-checkpoint ensemble (`AS-a/b/c`) + transpose TTA reliability on VAL Slice A (`21,711` exact-score pairs) is **`98.6%`** (`97.9%` on `r_16`, `93.0%–96.5%` even beyond `opp_reply`), killing `H0` (neural noise). Banned 450-dim `(row, col)` coordinate tables add only `+0.1%` $R^2$ after `opp_reply`, killing `H2` (coordinate memorization). Adding independent-checkpoint `−Δopp_reply` jumps exact-score Slice A $R^2$ from `0.447` → **`0.776`** (`0.801` GBDT).
- **Stage 0B (Shock Finding — Prize Sizing):** Constraining `ZeroBerry AS-a + TTA` to play HastyBot's #1 tile multiset (pure placement choice, Slice A) yields **`49.86% ± 1.06% (+0.45 pts)`** over 2,000 VAL pairs (vs. `57.80% (+14.44)` unrestricted positive control in the exact same harness). Pure same-leave placement is `< 0.5–0.8 pp` of ZeroBerry's edge.
- **Stage 0D (Full Midgame H24 WP-Regret Partition, `n=20,000` VAL positions, `6,374` `ZB ≠ C16` disagreements):** `38.4%` `unexplained_diff_leave_board` (`n=2,120`), `30.4%` `opp_reply_driven (≥3pt)` (`n=1,142`), `10.3%` `pure_wp_variance` (`n=1,567`, trading `-4.94 pts` spread for `+0.45 pp` WP), `9.1%` `same_leave_placement`, `6.3%` `exchange_vs_place`, `5.5%` `static_leave_lzb`.

### Stage 0C, 2C & 2D — Mechanistic Localization & Holistic $g(\text{board}, \text{full\_leave})$ Broadcast
- **Stage 0C (Paired Bidirectional Patching):** `91.2%` of Slice A value enters through lexical cross-sets (`base_cs +0.803`, `playable_cs +0.179` on `y` / `+0.374` on `y_beyond_opp`; `tile_id` only `+0.058`). At **Layer 6**, board squares (`changed_cs_empty` 0.97) sharply route into the `27` tile tokens (`0.00` at L0 → `0.50` at L5 → **`0.75`** at L6) and `CLS` (`0.47`), while all 225 board squares drop to `0.000–0.028`.
- **Stage 2C (Register-Smuggling Split):** Across all 27 tile tokens on Slice A, `86.5%` of $\|\Delta \text{tile\_out}\|^2$ is shared across all 27 slots (`tile_shared`), carrying `75.4%` (`+0.554 / +0.735`) of `ro_leave_pool` transfer, while `ro_spec_true_leave` carried `24.6%` (`+0.180`) vs `-0.008` for wrong-leave weights. On `diff_leave_h24`, `ro_cls (+0.439) + c1_shared_board_shift (+0.302)` accounted for `74%` of `r_post_lex` readout transfer vs `26%` for letter-weighted terms (`c2 +0.165, c3 +0.093`).
- **Stage 2D — Holistic $g(\text{board}, \text{full\_leave})$ Broadcast (Near-Uniform to All 27 Tile Slots, Panel A above):** Following Jez's refinement checking whether the network broadcasts a holistic vector specifically to active leave slots ($c_l > 0$), testing strictly within active leave slots ($|L_{\text{act}}| \ge 2$, `n=831` pairs) shows:
  - At L10, **`90.9%` of vector variance** and **`88.9%` of unit-weight readout probe variance** ($\Delta v_{\text{unit}}[l]$) inside $L_{\text{act}}$ is shared across all active leave letters ($\cos(\text{act}, \text{act}) = +0.866$, $\cos(\text{act}, \text{inact}) = +0.820$). Crucially, the broadcast is **nearly uniform across all 27 tile slots**, not selectively active-only: all-27 shared variance (`5.47`) is comparable to active-shared (`5.25`), the active-minus-all27 component is only `≈8.5%` (`0.49 / 5.78`), and in the `S`-only synthetic leave condition inactive `T` (`+0.294`) and `M` (`+0.300`) move at least as much as active `S` (`+0.182`).
  - Within-active-leave hook specificity across all 26 letters is real but modest: within-leave slope = **`+0.109` pts per restricted cross-set opening** (`r = +0.122`, `n = 1,784` active-letter observations); hook-minus-bystander difference = **`+0.201 ± 0.053` pts** (`z = +3.82`, `n = 762`, unclustered observations).
  - **Counterfactual Partner-Swap (`n = 82` S-hook opening board pairs, `T` and `M` unchanged; synthetic 2-tile leaves with unadjusted unseen pool, so inputs are OOD; $\Delta v_{\text{unit}}$ is a unit-weight readout probe):** Replacing `M` with `S` (`leave={M,T}` → `{S,T}`) shifts ZeroBerry's relative preference for the more-S-hook afterstate (`-1.05 → -0.06`) by **`+0.983 ± 0.286 pts` (`+3.44z`)**, while **bystander `T`'s unit readout probe jumps by `+0.501 ± 0.125 pts` (`+4.02z`)** (with `all27` jumping `+0.525 pts`), compared to only **`+0.068 ± 0.143 pts` (`+0.48z`)** for within-leave `S − T` inside `{S,T}`.

### Stage 1A & 3B — Lexical Oracle, Pool-Conditioned Leave & Distributional Tempo
- **Stage 1A (Pure-C Lexical Rollout Oracle, `14,500` pairs × `64` CRN worlds = `928,000` worlds):**
  - Exact-score Slice A: `129 prims` ($R^2 = 0.367$) → `+3+t/bingo opp` (`0.698`, `+33.1 pp`) → `+own ply-2` (`0.780`) → `+4-ply` (**`0.783`**, `76.3%` disattenuated partial $R^2$; `0.876` on `q_opp`).
  - `diff_leave_h24`: `129 prims` (`0.308`) → `+3+t/bingo opp` (`0.412`) → **`+own ply-2` (`0.585`, `+17.3 pp`, beating `neural_opp_head = 0.457`)** → `+4-ply` (**`0.610`**, `57.6%` disattenuated partial $R^2$ at `MC_rel = 0.757`, implying `~0.707` infinite-world lexical $R^2$).
- **Stage 3B Part 1 (Zero-Board Pool-Conditioned Leave `H2`):** Adding zero board information (`leave × bag × unseen_pool` GBDT) jumps `C16` offline VAL H24 WP-regret from `31.99%` → **`34.46%` (`+2.47 pp`)** with `corr(r_post_lex) = +0.193` (vs. `+0.06 pp` for `leave_only` and `+0.42 pp` for `leave_bag`). Astra's 6-line centered Rule 19 (`r19_excess_duplicate_risk`) alone lifts `C18` from `32.90% → 36.06%` (`+3.16 pp`), while a GBDT on the `C19` residual still reaches `38.69%` (`+2.63 pp` more contextual pool structure).
- **Stage 3B Parts 2–3 (Distributional Volatility & Lead-Sweep):** Given oracle spread $\mu = \text{zb\_sp}$, $\Phi(\mu/\sigma(\text{bag\_pre}))$ recovers `85.13%` of ZeroBerry's WP regret, **$\Phi(\mu/\sigma(\text{bag\_after}))$ jumps to `87.16%` (`+2.03 pp` purely from `bag_after`)**, and 14 learned action-volatility features add only `+0.05 pp` (`87.21%`). Sweeping `lead_pre` from `-60` to `+60` across 256 fixed VAL boards flips `89/256 (34.8%)` of moves via pure tempo/variance control (`Move_behind − Move_ahead`: `tiles_played = -0.618`, `klv2_leave = +1.575`, `bag_after_le6 = -0.034`).

### Stage 3A & 3E — Truth Anchor & Independent 128-World Bin-3 Alien Audit
- **Stage 3A (500 stratified VAL `diff_leave_h24` pairs: 128w `H/H` + 32w `2×2` factorial `H/H, Q/H, H/Q, Q/Q`):**
  - `r_post_lex` is genuine game-outcome signal, NOT shared teacher hallucination: truth slope on `r_post_lex` is **`+0.432`** (`H/H_128w`, `r=+0.298`) → **`+0.647`** (`Q/H_32w`) / **`+0.607`** (`Q/Q_32w`), and `+0.527` (`H/H_128w`: `+2.12 pts / +1.41% WP`) on the `mystery` subset (`n=236`). *(Note: on the random-remainder half `n=250`, 32w `Q/Q` truth slope was `-0.11`, reflecting 32w noise on small residuals while `H/H_128w` was `+0.584`.)*
  - Full-game `H/H` horizon (`>4` plies) nearly doubles CV $R^2$ on `r_post_lex` (`0.0303 → 0.0542`, `r=0.273`).
  - Initial 32w triage of `|r_post_lex| ≥ 3 pts` (`n=296`): `Bin 1 (H/H)` = `180 (60.8%)`, `Bin 2 (Neither)` = `50 (16.9%)`, `Bin 3 (Q/Q or Q/H ONLY)` = `66 (22.3%)`.
- **Stage 3E (Independent 128-World Fresh Replication of All 66 Frozen `Bin 3` Positions, Panel B above):**
  - Disjoint seed base (`9_500_000` vs `7_100_000`), per-position bootstrapped 95% CIs (`n_clusters = 66 = n`, since `pos_game_idx` was absent in `val_dataset.npz`):
    - **All 66 `Bin 3`:** $G_{\text{own}} = +0.99\text{ pts } [-0.41, +2.44]\ (z=+1.37)$, **`C1(Q/H−H/H) = +1.95 [+0.29, +3.62]` (`z=+2.28`)**, `C2(Q/Q−H/Q) = +0.03 [-1.87, +1.86]` (not detected), **`fresh_HH = +1.90 [+0.33, +3.51]`**!
    - **54 No-Blank Racks:** $G_{\text{own}} = +0.71\text{ pts } [-0.72, +2.16]\ (z=+0.97)$, `C1 = +1.94 [+0.11, +3.78]`, `C2 = -0.51 [-2.40, +1.33]`, **`fresh_HH = +2.01 [+0.31, +3.61]`**.
    - **12 Blank-on-Rack Positions:** $G_{\text{own}} = +2.23\text{ pts } [-1.64, +6.35]$, `C1 = +2.01`, `C2 = +2.45`.
  - **Surviving individual cases (`n = 6` at pre-registered $t(G_{\text{own}}) > 2$; `5` at post-hoc $t > 2.5$):** The 5 strongest positions (`pos 6711, 1143, 7124, 2304, 2366`, 4/5 with `bag ∈ [9, 13]` verified in committed JSONs and `pos 2304` bag=10 inspected from `val_dataset.npz`) have negative fresh `H/H` (`-3.4` to `-9.5`) and strongly positive `Q/Q` (`+2.6` to `+28.9`), confirming real continuation-dependent value in late pre-endgame transitions where `ZeroBerry-Q` has learned pre-endgame play (`Q` net, no PEG search) that Classic `HastyBot` lacks.

### Stage 3F — Closing Decision-Level Proof: Partial Truth-Slope & 2,000-Position Substitution Audit
- **Part A — Fable's Partial Truth-Slope Test (all 500 Stage-3A pairs × 128 disjoint Pure-C 4-ply worlds):**
  - Pure-C 4-ply correlates **`r = +0.725`** (`57.6%` disattenuated $R^2$) with ZeroBerry's total move preferences and **`r = +0.589`** (`40.0%` disattenuated $R^2$) with its residual beyond `score + KLV2`.
  - Controlling for Pure-C 4-ply (`b_pureC = +0.489 [+0.389, +0.591]`), `r_post_lex` retains a partial truth slope of **`+0.299 [+0.182, +0.428]`** under `H/H 128w` (`+0.533 [+0.345, +0.716]` under `Q/Q 32w`) — note `b_r_post_lex` is biased upward by errors-in-variables from Pure-C control noise (`rel = 0.763`, `r = 0.258`). On the `191` disagreements, `ZB − Pure-C` is a statistical dead heat (`H/H: -0.51 [-1.59, +0.63] pts`, `Q/Q: +0.09 [-1.65, +1.86] pts`).
- **Part B — Astra's Common-Position Substitution Audit (`n = 2,000` representative VAL positions from `val_dataset.npz`, adjudicated on `128` disjoint terminal `H/H` worlds, Panel C above):**
  - *Setup note:* Here `Z` = `argmax` of stored `AS-a` `mv_as_wp` over the pilot `val_dataset.npz` candidate set (not deployed `Q-top48 + AS + TTA`, so `Z ∈ Hasty Top-8 = 94.3%` is partly shaped by the stored candidate set); Pure-C searches `W = 64` (vs. Stage 3C's `W = 48`); and the `H/H` adjudicator shares Pure-C's Hasty continuation model (favoring `C`). Both strictly zero-NN `C8_wp` and forced-inclusion `C8Z_wp` (forcing `Z` into candidates on the `5.7%` outside Top-8) are shown:

| Decision Bucket (`C8_wp` zero-NN / `C8Z_wp` +forced `Z`) | Freq (`C8_wp` / `C8Z_wp`) | `Z − H` WP Contrib | `C − H` WP Contrib | `Z − H` Sp Contrib | `C − H` Sp Contrib | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **`Z = C = H`** | 47.8% / 47.8% | `+0.000` / `+0.000 pp` | `+0.000` / `+0.000 pp` | `+0.000` / `+0.000` | `+0.000` / `+0.000` | Common baseline |
| **`Z = C ≠ H`** | 12.9% / 14.3% | `+0.266` / `+0.303 pp` | `+0.266` / `+0.303 pp` | `+0.486` / `+0.558` | `+0.486` / `+0.558` | **Identical shared correction (`56.5%` / `64.2%` of Z's WP)** |
| **`Z ≠ H & C = H`** | 10.1% / 9.9% | `+0.025` / `+0.018 pp` | `+0.000` / `+0.000 pp` | `-0.190` / `-0.189` | `+0.000` / `+0.000` | Small Z-only WP gain (`5.3%` / `3.8%` of Z's WP) |
| **`All_diff`** (`Z ≠ C`, both `≠ H`) | 13.8% / 12.6% | `+0.180` / `+0.151 pp` | `+0.057` / `+0.065 pp` | `+0.198` / `+0.125` | `+0.134` / `+0.116` | Both reject Hasty; Z captures `+0.123` / `+0.086 pp` more |
| **`C ≠ H & Z = H`** | 15.6% / 15.6% | `+0.000` / `+0.000 pp` | **`-0.135` / `-0.135 pp`** | `+0.000` / `+0.000` | **`-0.324` / `-0.324`** | C deviates from Hasty and loses under H/H truth; cause untested (finite-W noise vs truncated KLV/WP leaf bias) |
| **Total (all 2,000 positions)** | **100.0%** | **`+0.472 ± 0.135 pp`** | **`+0.188` / `+0.232 pp`** | **`+0.494 ± 0.246`** | **`+0.297` / `+0.350`** | Net WP ratio `39.8%` (`C8_wp`) / `49.2%` (`C8Z_wp`); `C8Z_sp` Sp = `+0.545` (`110%`) |

*Per-turn accounting (not a direct decomposition of the Stage 3C arena gap, since `Z`, `W`, and state distributions differ):* For `C8Z_wp`, `Z − C = +0.240 pp/turn` splits into **`56.3%`** (`+0.135`) from `C ≠ H & Z = H` + **`35.9%`** (`+0.086`) from `All_diff` + **`7.5%`** (`+0.018`) from `Z ≠ H & C = H`. (For strictly zero-NN `C8_wp`, `Z − C = +0.284 pp/turn` = `47.5%` `C ≠ H & Z = H` + `43.3%` `All_diff` + `8.8%` `Z ≠ H & C = H`.)

---

## 3. Verified Phase 2 Compact Rules (Full Code, All `≤ 6` Lines, Exact 8-Way $D_4$ Symmetric)

All 4 rules pass `interp/phase2/test_phase2_invariants.py` (3/3 tests: exact 8-way $D_4$ invariance `atol=1e-4`, `≤ 15` lines, algebraic identities):

```python
# Rule 17 (5 lines) — Private Bingo-Lane Key (w = +0.945; CRN H/H: +3.77 +- 2.42 pts, +3.04z)
def alien_priv_bingo_lane(a: AlienContext) -> np.ndarray:
    """Private new/strong playable hook for my kept S/blank opening an empty 7+ bingo lane."""
    c = a.base
    has_key = (c.leave[:, 0] > 0.5) | (c.leave[:, 19] > 0.5)
    priv_lane = a.priv_hook_bingo_lanes * (c.bag_pre >= 7.0)
    return (has_key * np.log1p(priv_lane)).astype(np.float32)

# Rule 18 (4 lines) — Pre-Pre-Endgame Exchange-Lock Cliff (w = +0.316; bag 8..15 -> bag_after <= 6)
def alien_exch_lock_le6(a: AlienContext) -> np.ndarray:
    """In pre-pre-endgame (bag 8..15), crossing bag_after <= 6 locks opponent out of exchanging."""
    c = a.base
    return ((c.bag_pre >= 8.0) & (c.bag_pre <= 15.0) & (c.bag_after <= 6.0) & (c.move_type == 0)).astype(np.float32)

# Rule 19 (6 lines) — Excess Duplicate-Draw Risk (w = -7.074; +3.16 pp VAL WPR; CRN H/H sp +3.08z, wp +0.83z)
def rule_excess_duplicate_risk(a: AlienContext) -> np.ndarray:
    """Don't keep letters over-represented in the unseen pool relative to normal tile frequencies."""
    c = a.base
    p = c.unseen[:, 1:] / np.maximum(c.unseen_total[:, None], 1.0)
    excess = (c.leave[:, 1:] * (p - TILE_DIST_NORM[1:])).sum(axis=1)
    return ((c.bag_pre >= 1.0) * c.tiles_drawn * excess).astype(np.float32)

# Rule 20 (5 lines) — Blank Saturation (joint w19 = -7.116, w20 = -19.191)
def rule_blank_saturation(a: AlienContext) -> np.ndarray:
    """Discount drawing into a blank-rich unseen pool when you already hold a blank."""
    c = a.base
    p_blank = c.unseen[:, 0] / np.maximum(c.unseen_total, 1.0)
    return ((c.bag_pre >= 1.0) * (c.leave[:, 0] > 0.5) * c.tiles_drawn * p_blank).astype(np.float32)
```

---

## 4. Honest Limitations & Methodological Caveats

1. **Seed streams & harness inside `VAL_SEED = 100_000`:** Stage 3C used raw `arange(100000, 101000)` seeds in a custom harness (not `eval_paired.py` / `xoshiro_seeds`), and `K, W` were chosen on 64-pair benches reusing the first 64 of the 1,000 reporting seeds (`stage3c_bench64*.json`); a 6-ply arm (`S4`) was benched and dropped. Stages 2B and 3D used `ctx.xoshiro_seeds(100000, N)`. All within-stage contrasts are 100% seed-matched and strictly disjoint from `TEST_SEED = 42` and `TRAIN >= 1_000_000`.
2. **Stage 3A stratified sampling:** The 500 Stage-3A pairs took top-250 `|r_post_lex|` first and then sampled 250 uniformly from the remainder (representative of the remainder, not the full unfiltered distribution — whereas Stage 3F Part B sampled 2,000 positions uniformly across all `bag >= 1` VAL states).
3. **`Q` vs `AS-a` in Stage 3A/3E continuations:** Factorial continuations used `ZeroBerry-Q (1.8M)` for throughput; since `Bin 3` failed replication on `G_own` and `C2`, no broad self-play-only effect survived to require an `AS-a` continuation re-check.
4. **Upper-bound nature of $R_{\text{shared}}$:** Cross-fitted $R_{\text{shared}}$ (`81.7%` `C8_wp` / `91.2%` `C8Z_wp`) conditions on selection-half `Z > 0`, credits `Z`'s eval-half value whenever `C`'s selection-half value $\ge$ `Z`'s (even if `C`'s move differs), floors `C` at 0, and excludes `C ≠ H & Z = H` by construction — it is an **upper bound**, not a net substitution rate. The honest net signed WP ratios are `39.8%` (`C8_wp`) and `49.2%` (`C8Z_wp`), reported alongside the full 5-way partition.
5. **`H/H` opponent-model advantage:** Pure-C rollouts and Stage 3F's `H/H` adjudicator embed an exact `HastyBot` continuation/opponent model (which matches the arena opponent). Because Stage 3E shows `C1(Q/H − H/H) = +1.95`, `Z − C` gaps under `H/H` adjudication are **lower bounds**.
6. **No held-out confirmation (`TEST_SEED = 42` untouched):** All Phase 2 rule discovery, `K/W` tuning, and reporting occurred on `VAL_SEED = 100_000`, so every Phase 2 figure carries mild validation selection/winner's-curse uncertainty. Because `C18/C19/C20` did not deliver a statistically decisive closed-loop gain over Phase 1's frozen `C16` (`52.49%` on TEST), we kept `TEST_SEED = 42` untouched.
7. **Provenance:** No `runs/index.jsonl` row or `config.yaml` has been committed yet (deferred pending Jez's review/commit approval); Stage 3C paired contrasts rely on gitignored `artifacts/tmp/interp-phase2/stage3c_val1000p_pairs.npz`; Stage 3E's bootstrap fell back to per-position resampling (`n_clusters = 66 = n`) because `val_dataset.npz` does not store `pos_game_idx`.
