# Zeroberry 8×H100 Sprint Report (Rung 4: Gen 3 → Gen 5 & `Zeroberry-AS`)

**Date:** 2026-12-12  
**Hardware:** 8× NVIDIA H100 80GB HBM3, 224 Xeon 8480+ cores (4 NUMA nodes), 1.8 TiB RAM (~8 hours wall time).  
**Starting Point:** Spark Gen-2 held-out champion (`2026-12-11-r3-gen2-1.78M`: `53.16% ± 0.57%`, `+6.56 ± 0.97` pts vs Classic HastyBot on `TEST_SEED=42`; leave-preserving sibling `53.39% / +6.37` on `VAL_SEED`).

---

## 1. Headline Held-Out `TEST_SEED=42` Results (10,000 Paired Seeds = 20,000 Games)

Strictly zero-prior end-to-end: zero KLV2 leave tables, zero static equity prefilters, zero search at inference; move permutation invariance and after-state C parity verified within our 43-test suite.

| Track / Model | Params | Speed (vs Hasty) | Held-Out `TEST_SEED=42` vs Classic HastyBot | Spread vs HastyBot | vs Greedy | Direct H2H |
|---|---:|---:|---:|---:|---:|---|
| Spark Gen-2 Single-Pass (`r3-gen2-1.78M`) | `1.78M` | `141.6 g/s` (Spark) | `53.16% ± 0.57%` | `+6.56 ± 0.97` | `69.88% (+47.18)` | — |
| **Track 1: H100 Gen-5 Single-Pass `Zeroberry-Q`** (`h100-r4-gen5-1.78M-asdistill`) | **`1.78M`** | **`425.1 g/s`** | **`55.43% ± 0.55%`** (`+19.2σ`) | **`+10.05 ± 0.95`** (`438.4` vs `428.3`) | **`72.35% (+50.86)`** | **`52.80% ± 0.54%`** (`+10.1σ` WR; `+3.98 ± 0.87` pts, `+8.9σ`) vs Spark Gen-2 |
| **Track 2: H100 Gen-5 2-Stage `Zeroberry-AS`** (`h100-r4-gen5-as-6L256`, top-12) | **`4.50M`** (+ `1.78M` prop) | **`113.2 g/s`** | **`57.16% ± 0.55%`** (`+25.3σ`) | **`+11.35 ± 0.95`** (`437.8` vs `426.5`) | **`72.25% (+51.05)`** | **`51.20% ± 0.54%`** (`+4.4σ` WR; `+0.86 ± 0.86` pts, `+1.95σ`) vs Track 1 |

*VAL → TEST honesty check:* Track 1 dropped `-0.73 pp` (`~1.8σ`) from 10k `VAL_SEED` (`56.16%`) to held-out `TEST_SEED=42` (`55.43%`), consistent with selection bias from choosing `ckpt_best` on 500 `VAL_SEED` pairs (~5% overlap with 10k `VAL_SEED`), while spread held (`+10.13` VAL vs `+10.05` TEST). Track 2 showed no drop (`57.12% / +11.32` VAL vs `57.16% / +11.35` TEST). Held-out `TEST_SEED=42` has zero overlap and was run once per track.

---

## 2. Four Key Discoveries & Systems Wins

1. **4.3× H100 CRN Throughput + Process-Level Pipelining:**
   - Initial 1-GPU smoke test hit `14.6 states/s` (eager Q-head + small batches). Adding `torch.compile(dynamic=True)`, `chunk_size=262144`, `parent_batch_size=512`, `sim_batch_size=8192`, zero-copy full-batch indexing, and NUMA `taskset` pinning lifted 1-GPU speed **4.3×** to `63.2 states/s`.
   - Adding `WORKERS_PER_GPU=2` process-level pipelining (`16` workers across 8 GPUs) raised H100 power from `~210 W → ~360–430 W` and cut `2.0M`-state generation time from `67m` to `55.5m` (`~600 states/s` aggregate).

2. **Phase 1 Teacher Audit Measured `58.75%` Lower-Bound Headroom & Exposed Online Winner's Curse:**
   - Across 8 screened teacher configurations (`1k–2k` `VAL_SEED` pairs each), wrapping Gen-2 (`53.4%`) in `K=4, R=64, 4ply<=5` reached **`58.75% ± 1.77% (+16.80 ± 3.14 pts)`** vs HastyBot (`+9.7 pts` above the `2k`-pair single-pass reference `+7.13 ± 2.21`), indicating substantial zero-prior headroom (a noisy lower bound given `±1.77 pp` CI and best-of-8 screening).
   - Within-world CRN spread-diff std is `22.4 pts` (`rho ≈ 0.63`), so online `argmax` over `K=16, R=8` (`diff_SE = 8.10 pts`) collapsed to `47.66% (-9.70 pts)` from selection bias, whereas offline regression averages out zero-mean noise across `2M` states.
   - We chose `4ply<=5` over `4ply<=10` because `4ply<=10` was `1.45×` slower and slightly below pure 2-ply at `R=16` (`+3.44` vs `+4.19`), while `4ply<=5` was cheap and slightly positive at `R=64` (`+16.80` vs `+16.38`, within `±3 pt` CI; `4ply<=5` vs `4ply<=10` was not tested directly head-to-head).
   - Split-sample `Regret@K` (`N=940, R=32+32`) showed midgame (`bag>10`) `K=1` regret near zero (`-0.08 pts`) while pre-endgame (`bag=1..10`) and `bag==0` regret were **`+5.11` and `+4.11 pts/turn`**, with `K=8..16` capturing `80–93%`.

3. **Pre-Move Trunk Saturation vs. Post-Move `Zeroberry-AS` Scaling (Confirming Astra 6.3):**
   - On identical `2.0M` Gen-3 CRN states (`16M` move labels):
     - Adding zero-init multiplicative square-letter interaction (`--sq-tile-interaction`, `+6,144` params) gave an immediate **`+3.8σ`** WR win (`54.56% → 55.07%`, H2H `50.83% ± 0.43%`, `+1.05 ± 0.70` pts).
     - Scaling pre-move `ZeroBerryQNet` `1.78M → 4.30M` (`6L d=256`) was flat (`-0.14 pp` vs HastyBot: `54.93%` vs `55.07%`; H2H `50.27% ± 0.53%`, `-0.28 ± 0.86` pts).
     - Moving to exact deterministic post-move after-states (**`Zeroberry-AS`** via C `MRLAfterstatePool`) unlocked capacity scaling: `4L d=192` (`54.91% / +7.32`) → **`6L d=256` (`56.06% / +10.09`, `+1.15 pp / +2.77 pts`; H2H `51.42% ± 0.54%`, `+5.2σ` WR vs pre-move Arm B)**.
     - A larger `8L d=384` (`12.85M`) run trained from scratch for 5 epochs on mixed Gen-3+Gen-4 shards scored `55.30% / +8.40` (confounded by scratch init, mixed data, and fewer epochs vs warm-started `6L d=256`).
     - Across Gen 3 → Gen 4 → Gen 5 (`6L d=256`, moving from `top-8` to `top-12` with stronger proposal nets), `Zeroberry-AS` progressed `56.06% → 56.87% → 57.12%` VAL (note: Gen 4 → Gen 5 `+0.25 pp` vs HastyBot is within noise and no direct AS-vs-AS H2H was run; `TEST_SEED=42` confirmed **`57.16% ± 0.55%` / `+11.35 pts`**).

4. **Two-Track Flywheel (`Q → CRN → AS → AS-to-Q → Stronger CRN`):**
   - Relabeling `2.0M` CRN states with TTA `Zeroberry-AS` (`70% AS + 30% CRN`) took **65–72 seconds** across 8×H100.
   - Distilling post-move `Zeroberry-AS` back into single-pass `1.78M` `Zeroberry-Q` yielded mixed-to-positive single-pass gains: in Gen 4, `+3.1σ` WR H2H (`50.76% ± 0.48%`) with flat spread (`+0.02 ± 0.75` pts, Hasty spread `+9.89 → +9.57`); in Gen 5, `+1.2σ` WR H2H (`50.26% ± 0.41%`) and `+2.4σ` spread H2H (`+0.78 ± 0.65` pts), bringing single-pass `1.78M` to **`55.43% ± 0.55%` (`+10.05 pts`)** on held-out `TEST_SEED=42` (`52.80% / +10.1σ` H2H over Spark Gen-2).

---

## 3. Complete `VAL_SEED=100,000` (10k Confirm) H100 Progression

| Run ID | Gen | Architecture | VAL WR vs Hasty | VAL Spread | vs Greedy | Direct H2H (`vs_prev`) |
|---|---:|---|---:|---:|---:|---|
| `h100-r4-gen3-1.78M-ctrl` | 3 | `1.78M` pre-move Q (ctrl) | `54.56% ± 0.56%` | `+8.17` | `71.23%` | `51.68%` (`+6.2σ` WR) vs Gen-2 leavepres |
| `h100-r4-gen3-1.78M-sqinter` | 3 | `1.78M` Q + `sqinter` | `55.07% ± 0.56%` | `+8.41` | `70.87%` | `50.83%` (`+3.8σ` WR) vs Gen-3 ctrl |
| `h100-r4-gen3-4.30M-sqinter` | 3 | `4.30M` Q + `sqinter` | `54.93% ± 0.56%` | `+8.36` | `71.64%` | `50.27%` (`-0.28` pts, tie) vs Gen-3 sqinter |
| `h100-r4-gen3-as-4L192` | 3 | `1.78M` AS (top-8, scratch) | `54.91% ± 0.56%` | `+7.32` | `71.41%` | `50.61%` (`+2.2σ` WR) vs Gen-3 sqinter |
| `h100-r4-gen3-as-6L256` | 3 | `4.50M` AS (top-8, scratch) | `56.06% ± 0.55%` | `+10.09` | `71.62%` | `51.42%` (`+5.2σ` WR) vs Gen-3 sqinter |
| `h100-r4-gen4-1.78M-sqinter` | 4 | `1.78M` Q + `sqinter` | `55.66% ± 0.55%` | `+9.89` | `71.45%` | `50.55%` (`+2.2σ` WR) vs Gen-3 sqinter |
| `h100-r4-gen4-as-6L256` | 4 | `4.50M` AS (top-12, warm) | `56.87% ± 0.56%` | `+10.30` | `71.70%` | `50.95%` (`+3.4σ` WR) vs Gen-4 sqinter |
| `h100-r4-gen4-as-8L384` | 4 | `12.85M` AS (top-12, scratch) | `55.30% ± 0.56%` | `+8.40` | `71.51%` | `49.90%` (`-1.14` pts) vs Gen-4 sqinter |
| `h100-r4-gen4-1.78M-asdistill` | 4 | `1.78M` Q (AS→Q distill) | `55.96% ± 0.56%` | `+9.57` | `71.45%` | `50.76%` (`+3.1σ` WR, `+0.02` pts) vs Gen-4 sqinter |
| `h100-r4-gen5-as-6L256` | 5 | `4.50M` AS (top-12, warm) | **`57.12% ± 0.56%`** | **`+11.32`** | **`72.39%`** | **`51.38%`** (`+5.0σ` WR) vs Gen-4 asdistill |
| `h100-r4-gen5-1.78M-asdistill` | 5 | `1.78M` Q (AS→Q distill) | **`56.16% ± 0.55%`** | **`+10.13`** | `71.70%` | `50.26%` (`+1.2σ` WR, `+0.78` pts / `+2.4σ` sp) vs Gen-4 asdistill |
