# Beating Classic HastyBot — Idea & Experiment Log

**Goal:** Train a **strictly zero-prior** neural Zeroberry (zero KLV2 inputs, zero static equity, zero hand-crafted strategy heuristics, permutation-invariant move scoring) that **decisively beats Classic HastyBot** on held-out `TEST_SEED=42` (10,000 paired seeds = 20,000 games):
- Win rate `> 50.0%` with **95% CI lower bound `> 50.0%`**
- Mean spread `> 0.0` with **95% CI lower bound `> 0.0`**

## Starting Point (2026-12-10, after Rung 2)

- **Best checkpoint:** `2026-12-10-r2-01-spatial-aux` (1.78M 4L `d=192` Pre-LN Transformer + CSR all-moves `Q(s, a)` + 4 pre-move spatial auxiliary heads + `EMA(0.998)`, trained 5 epochs on 3.2M samples).
- **VAL_SEED=100,000 (10k confirm):** `49.18% ± 0.56%` (`-2.40 ± 0.96` spread) vs. HastyBot (`+0.97 pp / +3.55 pts` over Gen 4 without spatial aux).
- **Held-out TEST_SEED=42 (10k pairs):** **`49.40% ± 0.56%`** (`[48.84%, 49.97%]`), **`-1.34 ± 0.96` spread** vs. HastyBot (`428.72` vs. `430.07`); `66.32% (+39.16)` vs. Greedy.
- **Gap to 52%+:** Empirically ~`0.3 pp` win rate per point of spread → reaching `52%+` needs roughly `+8–9 pts/game` (`~0.7 pts/turn`).

## Core Diagnosis (Fable Consultation + Literature + Our Ablations)

1. **Label-noise-limited, not capacity-limited:**
   - Scaling to 6L/`d=256` (`4.29M` params) *regressed* by `-0.98 pp`, whereas `EMA(0.998)` (+5ep) gained `+1.43 pp` and dense spatial aux heads gained `+0.97 pp / +3.55 pts`.
   - Self-play Gens 3 → 4 → 5 plateaued because each training example labels **only 1 played move** with a **single full-game Monte Carlo outcome** (massive tile-draw variance over 20+ future plies), whereas the decisions separating 49.4% from 53% differ by only 1–3 points of equity.
   - Confirmed by literature: KataGo's auxiliary dense targets (`NoVAux` ablation) and `macondo-tf` (distilling 2-ply simulations into a Transformer static evaluator) both show that **dense, low-variance targets** — not deeper networks on noisy terminal bits — unlock 52–58% vs. HastyBot.
2. **#1 Behavioral Blind Spot (from 4-ply MAGPIE Disagreement Mining):**
   - 4 of our top 5 blind spots were **pre-endgame (`bag = 1..5`)** setups (only `7.15%` of uniform replay samples!), plus subtle defensive hook-opening vs. leave tradeoffs.
3. **Important Subtlety for Bootstrapping in crossword play:**
   - A 1-ply bootstrap `-V(s_{t+1})` (opponent's turn) sees the post-move board, **but does NOT see our leave** (hidden from opponent in `unseen_counts`).
   - A **2-ply bootstrap `V(s_{t+2})`** (our own next turn) sees **BOTH** the opponent's exact reply on the resulting board **AND** our exact new rack (our leave + drawn tiles) — while cutting out the random variance of turns `t+4 .. T`!

---

## Prioritized Idea Queue

| # | Idea | Mechanism / Why It Should Help | Strictly Zero-Prior? | Status | Result (VAL 10k confirm vs Hasty) |
|---|---|---|---|---|---|
| **0a** | **Inference-time `hybrid` bag threshold sweep** | Currently switches spread → WP at `bag <= 7`. Sweeping threshold (`0, 7, 14, 21, 35, pure spread, pure WP`) is free and checks if pre-endgame/late-midgame ranking is mis-switched. | Yes | Done | 2k screen: `bag>21` `+0.91 pp` vs `bag>7`. 10k confirm on R2a: `49.35% ± 0.56%` (`-2.74`) vs `49.18%` (`-2.40`). |
| **0b** | **Main-diagonal transpose symmetry (2× TTA + training aug)** | Standard crossword board & bonus layout are *exactly* symmetric under `(r, c) <-> (c, r)` with `dir <-> 1 - dir` and `H <-> V` cross-sets/scores/anchors (left-to-right / top-to-bottom reading order preserved). Doubles effective spatial data for free and enables 2× TTA at eval. | Yes (exact rule symmetry) | Implemented + 10k baseline TTA done; training in Stage 1 | Even *without* transpose training, 2× TTA on R2a gained `+0.50 pts` spread (`-2.74 -> -2.24`, `49.27%`). |
| **1** | **Rung 2b: All `5.4M` diverse shards + Transpose Aug + Move-Conditioned `opp_reply_score` Aux Head** | Uses all `5.4M` shards on disk (`37%` Gen 0 + `63%` Gen 1–4 neural) + exact transpose aug + a move-conditioned `opp_reply_score` regression head on `h32` (`Q_opp_reply(s, a)`), giving the Q-head a low-variance 1-ply defensive signal conditioned on the exact move `a`! | Yes | **DONE (`2026-12-10-r2b-all54m-trans-oppreply`)** | **`50.38% ± 0.55%` (`-1.09`)** vs Hasty; **`51.07% (+2.25)`** vs R2a! |
| **2** | **Fitted-Q 2-Ply-Stepped `TD(λ)` with All-Turn Replay (`Rung 3a`)** | Record every ply's frozen `V_prev(s_t)` during self-play and build 2-ply-stepped `TD(λ)` targets (`t+2, t+4, ..., T` from same mover's perspective, truncating on exploration moves). Cuts target variance 3–5× and yields ~8–10× more samples per game. | Yes | Backup behind #3 (CRN multi-move sim strictly subsumes 1-move TD) | — |
| **3** | **Zero-Prior 2-Ply CRN Neural Sim & Top-K Multi-Move Distillation (`Rung 3b`)** | True AlphaZero improvement operator for crossword play: C-backed `mrl_vec_fork_crn_csr` uses MAGPIE's two-sided bag (`R_eff=1` exact at `bag==0`) for top-`K` moves across `R` CRN worlds, evaluates leaf `V(s'') = max Q`, and distills all `K` moves per state (unbiased MSE pointwise + per-state pairwise spread & WP differences) back into single-forward-pass `ZeroBerryQNet` co-trained with `5.4M` replay. | Yes (uses only rules + own neural net `Q`) | **DONE (`2026-12-10-r3-01-crn-distill` + `2026-12-10-r3-best-test`)** | **VAL 10k: `52.45% ± 0.56%` (`+4.25 ± 0.95`)**; **TEST_SEED=42 10k: `52.64% ± 0.57%` (`+5.04 ± 0.97`)!** |
| **4** | **Pre-endgame (`bag = 1..7`) Focused Oversampling / Sim Mining** | Pre-endgame is only `7.15%` of uniform replay yet accounts for our largest blind spots vs. HastyBot (which has no PAT/pegadjust). Oversampling `bag <= 10` at 3× rate inside Stage 3 CRN data generation (`bag <= 7 = 41.3%`, `bag == 0 = 26.1%`). | Yes | **Included in Stage 3 (`sim_distill_gen1`, not separately ablated)** | Part of the `52.64% (+5.04)` Stage 3 bundle. |
| **5** | **2-Seed Ensemble / After-State Cross-Attention** | Only if single-net sim-distilled `Q` plateaus near 51–52% and we want extra margin. | Yes | Backup | — |

---

## Live Experiment Ledger

*(Updated after every completed run; canonical full metrics in `runs/index.jsonl` and `runs/<run_id>/notes.md`.)*

| Date / Run | Idea | VAL Screen (2k) vs Hasty | VAL Confirm (10k) vs Hasty | vs Rung 2a (10k) | Takeaway |
|---|---|---|---|---|---|
| `2026-12-10-r2-01-spatial-aux` (baseline) | Rung 2a (3.2M, 4 spatial aux, EMA) | — | `49.18% ± 0.56%` (`-2.40`) | `50.00%` (self) | TEST_SEED=42: `49.40% ± 0.56%` (`-1.34 ± 0.96`). |
| `2026-12-10-r2b-all54m-trans-oppreply` | All 5.4M + transpose aug + move-cond `opp_reply_score` aux + `bag>21` | — | **`50.38% ± 0.55%` (`-1.09`)** | **`51.07% (+2.25)`** | First single-pass model >50% WR on 10k VAL! Hasty score down to `429.24`. 2× TTA flat (`50.24% / -1.15`) -> symmetry already learned. |
| `2-ply CRN (K=4, R=32)` (operator check) | Zero-prior 2-ply CRN wrapping Rung 2b (150 VAL pairs) | **`58.67% ± 4.70%` (`+12.01 ± 7.52`)** (150p) | — | `+8.00 pp / +11.77 pts` vs 1-ply R2b (`50.67% / +0.24`) on same 150p | Strong 150-pair signal (wide CI): own score `431.0 -> 436.4`, Hasty `430.8 -> 424.4`, bingo `15.8% -> 16.9%`. |
| `2026-12-10-r3-01-crn-distill` | Single-pass Q distilled from 100k zero-prior 2-ply CRN states (`K=6, R=12`) + 5.4M replay co-training (seed 3001) | — | **`52.45% ± 0.56%` (`+4.25 ± 0.95`)** | **`52.90% (+6.07)`** vs R2b (matched `hybrid bag>21`) | **DECISIVE WIN!** Own score `428.2 -> 433.5`, bingo `15.2% -> 16.5%`, Hasty locked at `429.2`, `145.8 games/s`. |
| **`2026-12-10-r3-best-test`** (**HELD-OUT TEST_SEED=42**) | Canonical 10k-pair (20k-game) held-out eval of `r3-01-crn-distill` | — | **TEST 10k: `52.64% ± 0.57%` (`+5.04 ± 0.97`)** | `53.45% (+8.32)` vs R2a* | **GOAL ACHIEVED!** WR 95% CI `[52.08%, 53.21%]` (`+9.2σ`), spread CI `[+4.08, +6.01]` (`+10.2σ`), `68.98% (+45.44)` vs Greedy! |

*\*Caveats: (1) `vs_prev` in `eval_paired.py` loaded Rung 2a with default `rank_mode=wp` rather than Rung 2a's `hybrid bag>7`; `train_distill.py`'s VAL confirm read Rung 2b's saved `hybrid bag>21` config (`52.90% ± 0.54%`, `+6.07 ± 0.89` pts). (2) `r3-01-crn-distill` is a single training seed (`3001`), with `ckpt_best` selected from 4 periodic 500-pair VAL evals (`step 3,510`), so VAL confirm has minor selection bias while held-out `TEST_SEED=42` is strictly unbiased. (3) Total Rung 3 GPU compute is `~2.0h` (`1.58h` CRN data generation + `0.41h` distillation & confirm).*

## Summary of What Unlocked >52.6% vs. Classic HastyBot (Zero-Prior, Single Forward Pass)

1. **Exact main-diagonal board symmetry (`transpose_aug`) + all `5.4M` diverse replay shards + move-conditioned `opp_reply_score` aux head + `bag <= 21` hybrid WP switch** (`Rung 2b`): pushed single-pass Q from `49.18% (-2.40)` → **`50.38% (-1.09)`** (`+1.20 pp`), baking full symmetry into 1× inference (`150 games/s`).
2. **Zero-prior 2-ply Common-Random-Number (CRN) neural simulation (`mrl_vec_fork_crn_csr`)**: using MAGPIE's two-sided bag (`R_eff=1` exact at `bag == 0`) with strictly our own Rung 2b weights scored **`58.67% ± 4.70%` (`+12.01 ± 7.52` pts)** vs. `50.67% ± 4.25%` (`+0.24 ± 7.76` pts) for 1-ply Rung 2b on the same 150 VAL pairs (`+8.00 pp / +11.77 pts`).
3. **Multi-move CRN distillation + real-game replay co-training (`Rung 3 Gen 1`)**: distilling `100,000` diverse states (`600,000` 2-ply CRN move labels) — bundling wide-beta MSE pointwise + per-state pairwise spread/WP difference losses, 3× `bag <= 10` oversampling, and 50% `5.4M` replay co-training (hypothesized mechanisms; not individually ablated) — lifted single-forward-pass `ZeroBerryQNet` by **`+2.07 pp` / `+5.35 pts`** on VAL (`52.45% / +4.25`) and **`+3.24 pp` / `+6.39 pts`** on held-out `TEST_SEED=42` (`49.40% / -1.34` → **`52.64% ± 0.57%` / `+5.04 ± 0.97` pts**) in `~2.0` total GPU-hours!

---

## Phase 2: Spark De-Risking Suite for 8×H100 Scaling (2026-12-10)

Before renting an 8×H100 node, we are de-risking the 5 key scaling axes on Spark:

### Exp 1: Gen-2 Teacher Ceiling, CPU/GPU Profiling, & Game-Phase Breakdown (DONE)
- **Teacher ceiling (`150 VAL pairs`):**
  - `1-ply r3-01`: `54.50% ± 4.22%` (`+7.78 ± 7.96` pts; `438.18` vs `430.40`).
  - `2-ply CRN(r3-01, K=4, R=32)`: **`55.67% ± 4.59%`** (**`+11.41 ± 7.35` pts**; `437.02` vs `425.61`) — still **`+3.63 pts/game`** stronger than `r3-01`, driven entirely by cutting HastyBot's score `-4.79 pts` (`430.4 -> 425.6`).
- **CRN `K=6, R=12` profiling on Spark (GB10 + 20 Arm64 cores):**
  - **MAGPIE C (`fork_crn_csr` + `step_obs_gen_csr`): `4.6%` of wall time!**
  - **GPU neural inference (`ply1 opp` + `ply2 leaf`): `95.4%` of wall time!**
  - *H100 implication:* GPU-bound on Spark; on an 8×H100 node (~12–16 CPU cores/GPU), faster GPU inference pushes sequential MAGPIE C share to ~35–45% of wall time, yielding a realistic **`~45–60×` Spark** aggregate speedup.
- **Game-phase breakdown (`r3-01` vs HastyBot, 1,000 VAL pairs = 2,000 games):**
  - `mid (22..50)`: **`+3.30 pts/game`** (`+0.97 pts/turn`)
  - `late_mid (8..21)`: **`+1.83 pts/game`** (`+1.07 pts/turn`)
  - `pre_end (1..7)`: **`-1.48 pts/game`** (`-1.61 pts/turn`) — **the ONLY remaining losing phase!**
  - `early + endgame` (combined to cancel start-player turn parity): **`+2.98 pts/game`** (total `+6.62 pts/game`).

### Live Phase-2 Experiment Table (`VAL_SEED=100,000`, 10k Confirm)

| Exp / Run | Axis Tested | VAL Confirm (10k) vs Hasty | vs `r3-01` (10k) | Takeaway |
|---|---|---|---|---|
| `2026-12-10-r3-01-crn-distill` (baseline) | `1.78M` 4L `d=192`, Gen-1 `100k` CRN + `5.4M` replay | `52.45% ± 0.56%` (`+4.25 ± 0.95`) | `50.00%` (self) | TEST_SEED=42: `52.64% ± 0.57%` (`+5.04 ± 0.97`). |
| `2026-12-10-r3-02-perim-crn-distill` | **Exp 3:** Strict 1-var A/B adding `use_move_perimeter` (32 adjacent empty squares + tile emb, zero-init warm-start) | `52.51% ± 0.56%` (`+3.82 ± 0.96`) | `50.30% (+0.26 ± 0.66)` | **REJECTED:** Statistically tied with `r3-01` (`<1σ`), but `1.85×` slower (`145.8 -> 78.8 g/s`). Trunk self-attention already captures neighbors! |
| `2026-12-10-r3-03-scale-6L256-crn-distill` | **Exp 2:** Capacity scaling (`6L d=256`, `4.30M` params from scratch, 20 ep = 7,800 steps on identical `100k` CRN + `5.4M` replay) | **`52.22% ± 0.56%` (`+4.24 ± 0.96`)** | `49.61% (-0.14 ± 0.89)` | **NO REGRESSION UNDER CRN:** From scratch in 7.8k steps matched warm-started `1.78M` (25.8k steps), beat own score (`434.9` vs `433.5`) & bingo (`16.87%`), `125.4 g/s` (`-14%`), saturated `100k` states -> scale capacity only alongside larger CRN datasets. |
| `2026-12-10-r3-04-recipe-lowrep-crn-distill` | **Exp 5:** Recipe ablation (`replay_weight=0.15`, `pair_weight=15.0`, `10` ep on `100k` CRN + `5.4M` replay, warm-start from `r2b`) | `52.43% ± 0.56%` (`+4.17 ± 0.95`) | `49.58% (-0.31 ± 0.70)` | **KEEP DEFAULT (`replay=0.5, pair=10`):** Tied vs Hasty, `-1.26 pts` softer vs Greedy (`69.09%` vs `70.00%`). All 4 runs on Gen-1 `100k` plateau at `~52.45% / +4.25` -> **data-limited!** |
| `2026-12-11-r3-gen2-1.78M` | **Exp 4A:** Gen-2 `1.78M` warm-started from `r3-01` on `120k` Gen-2 CRN (`K=6, R=12`, 4-ply for `bag<=7`) + `5.4M` replay | **`52.98% ± 0.56%` (`+5.65 ± 0.96`)** | **`50.86% (+1.28 ± 0.82)`** (`+3.0σ`) | **COMPOUNDED!** `+1.40` spread over Gen 1, `435.8` own score, `16.99%` bingo, `144.4 g/s`. |
| `2026-12-11-r3-gen2-4.30M-6L256` | **Exp 4B:** Gen-2 `4.30M` (`6L d=256`) warm-started from `r3-03` on identical `120k` Gen-2 CRN + `5.4M` replay | **`53.19% ± 0.55%` (`+5.18 ± 0.95`)** | `49.54% (-0.59 ± 0.88)` vs Gen-2 `1.78M` | **TIED WITH `1.78M` AT `14%` SLOWER (`124.9 g/s`):** Peak own score (`436.1`) & bingo (`17.13%`), slightly behind on spread (`+5.18` vs `+5.65`, `-1.3σ` h2h). Pilot `4.30M` on `1M–2M` H100 states before scaling to `14M`. |
| **`2026-12-11-r3-gen2-best-test`** (**HELD-OUT TEST_SEED=42**) | Canonical 10k-pair (20k-game) held-out eval of `r3-gen2-1.78M` | **TEST 10k: `53.16% ± 0.57%` (`+6.56 ± 0.97`)** | **`50.91% (+1.44 ± 0.80)`** vs Gen 1 (`+3.5σ`) | **NEW HELD-OUT RECORD!** WR `+10.9σ`, spread `+13.3σ`, `69.88% (+47.18)` vs Greedy, `141.6 g/s`. See [h100-scaling-readiness.md](h100-scaling-readiness.md)! |
| `2026-12-11-r3-gen2-1.78M-leavepres` | **Exp 6 (Pre-H100 A/B):** `preserve_opp_leave=1` (`120k` `gen=12` CRN states, `K=6, R=12`, 4-ply `bag<=7`; matched recipe vs `r3-gen2-1.78M`) | **`53.39% ± 0.56%` (`+6.37 ± 0.96`)** | `50.14% (+0.48 ± 0.78)` vs uniform Gen 2 (`+1.2σ` spread, `+0.28σ` WR) | **Consistent ~1σ lean (`+0.41 pp / +0.72 pts` vs Hasty, `-0.64` Hasty score, `70.19%` vs Greedy);** not individually significant (`n=1`, `gen=12` vs `gen=11`), `-3%` gen speed (`15.5 states/s`). **Adopted (`PRESERVE_OPP_LEAVE=1`) for 8×H100.** |


