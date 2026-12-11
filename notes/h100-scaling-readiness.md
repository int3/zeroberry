# 8×H100 Scaling Readiness Report & Playbook

**Date:** 2026-12-11
**Purpose:** Synthesize all Spark (DGX GB10) de-risking experiments so an **8×H100** sprint converts every GPU-hour directly into maximum zero-prior Elo vs. Classic HastyBot (realistic target **`~54.5–56%+`**, stretch **`56–60%`** in a single forward pass).

---

## 1. Executive Summary — What Spark De-Risked

| Scaling Axis | Spark Experiment | Measured Result (`VAL_SEED`, 10k pairs unless noted) | 8×H100 Decision |
|---|---|---|---|
| **Zero-Prior Improvement Operator** | 2-ply CRN (`K=4, R=32`) wrapping R2b & R3-G1 (150 VAL pairs) + 10k-pair iterated distillation | 150p operator checks (wide CI, suggestive): R2b→CRN `50.67% (+0.24)` → `58.67% ± 4.70% (+12.01 ± 7.52)`; R3-G1→CRN `54.50% (+7.78)` → `55.67% ± 4.59% (+11.41 ± 7.35)`. Real proof is 10k held-out compounding (`49.40% → 52.64% → 53.16%`). | **VALIDATED BY COMPOUNDING.** Zero-prior CRN distillation delivers statistically significant multi-gen gains using only rules + own weights. |
| **CPU vs. GPU Bottleneck** | Timed profiling of CRN `K=6, R=12` on GB10 + 20 Arm64 cores | **MAGPIE C = `4.6%`** (`fork_crn_csr 2.4%` + `step_obs_gen 2.2%`), **GPU = `95.4%`** (sequential per batch) | **GPU-bound on Spark; balanced on H100.** With ~8–10× faster GPU inference and 12–16 cores/GPU, C rises to ~35–45% of wall time → realistic aggregate speedup **`~45–60×` Spark**. |
| **Iterated Gen 1 → Gen 2 Compounding** | `120k` Gen-2 CRN states from `r3-01` w/ **4-ply CRN for `bag <= 7`** (`16.0 states/s`, `8.5%` slower than pure 2-ply) | `1.78M`: `52.45% (+4.25)` → **`52.98% (+5.65)`** (`50.86% / +1.28` h2h, `+3.0σ`)<br>`4.30M`: `52.22% (+4.24)` → **`53.19% (+5.18)`** (`436.1` own score, `17.13%` bingo) | **COMPOUNDS CLEANLY.** Run **3–4 iterated CRN generations** on 8×H100 (`1M–2M` fresh states per gen). |
| **Model Capacity Scaling** | `4.30M` (`6L d=256`) vs `1.78M` (`4L d=192`) on `100k`–`120k` CRN states | Unlike Rung 1 (where `4.3M` regressed `-0.98 pp` on noisy MC labels), under CRN `4.30M` matched `1.78M` from scratch in Gen 1 (`+4.24`) and **tied** `1.78M` in Gen 2 (`53.19% / +5.18` vs `52.98% / +5.65`; h2h `49.54% / -0.59 ± 0.88`, `-1.3σ`) at `14%` slower inference (`124.9` vs `144.4 g/s`), with peak own score (`436.1`) & bingo (`17.13%`). | **TIED AT 120K STATES (`14%` slower); SCALE ONLY WITH MORE DATA.** Pilot `4.30M` (`6L d=256`) on `1M–2M` H100 states first; only jump to `8L d=384` (`14M`) if `4.30M` pulls clearly ahead of `1.78M`. |
| **Move-Head Architecture** | Strict 1-var A/B: `use_move_perimeter` (32 adjacent empty squares + tile emb) | `52.51% (+3.82)` vs `52.45% (+4.25)`; h2h `50.30% (+0.26 ± 0.66)`, **`1.85×` slower** (`145.8 -> 78.8 g/s`) | **REJECT.** Trunk self-attention + 4 spatial aux heads already capture neighbors; keep the fast placed-squares move head. |
| **Distillation Loss Recipe** | `replay_weight=0.15, pair_weight=15` vs `replay_weight=0.50, pair_weight=10` | `52.43% (+4.17)` vs Hasty (tied), `-1.26 pts` softer vs Greedy (`69.09%` vs `70.00%`) | **KEEP DEFAULT (`replay_weight=0.50, pair_weight=10.0`, `spread_beta=1.0`, `pair_beta=0.5`, `EMA 0.998`, `transpose_aug=True`).** |
| **Leave-Preserving Offline CRN** | A/B (`gen=12` vs `gen=11`): `preserve_opp_leave=1` (keep opp's real leave, CRN-resample refill + bag; exclude exchanged tiles) on `120k` Gen-2 states | `53.39% (+6.37)` vs Uniform `52.98% (+5.65)` (`+0.41 pp / +0.72 pts`, ~`1σ` lean, `-0.64` Hasty score); `70.19%` vs Greedy; h2h `50.14% (+0.48 ± 0.78, +1.2σ` spread / `+0.28σ` WR); `15.5` vs `16.0 states/s` | **ADOPT (`PRESERVE_OPP_LEAVE=1`).** Sound in principle + consistent `~1σ` lean across all 3 opponents; not individually significant (`n=1`, different state sample), no measured downside apart from 3% slower gen. |
| **Symmetry & Inference Ranking** | Main-diagonal `transpose_aug` + `2× TTA` + `hybrid` `bag>21` | `transpose_aug` bakes exact symmetry into 1× inference (`2× TTA` was flat on R2b: `50.24%` vs `50.38%`). | **Keep `transpose_aug=True`, single-pass inference (`tta_transpose=False`), `rank_mode=hybrid`, `hybrid_bag_threshold=21`.** |

---

## 2. Spark Progression Ledger (Strictly Zero-Prior, Single Forward Pass)

| Milestone | Params | VAL Confirm (10k) vs Hasty | Held-Out `TEST_SEED=42` (10k) vs Hasty | Key Lever |
|---|---|---|---|---|
| Greedy Baseline (`r0`) | — | `33.68% (-40.65)` | `33.20% (-41.32)` | Raw immediate score |
| Rung 1 Gen 2 (`r1-gen2-res-slide`) | `1.78M` | `47.60% (-6.27)` | `47.86% (-6.26)` | Encode-once QNet + residual spread |
| Rung 1 Gen 3+EMA (`r1-ab-ema-5ep`) | `1.78M` | `48.66% (-4.10)` | — | `5` epochs + `EMA(0.998)` (`+1.43 pp` vs non-EMA Gen 3) |
| Rung 2a (`r2-01-spatial-aux`) | `1.78M` | `49.18% (-2.40)` | `49.40% (-1.34)` | 4 per-square spatial aux heads (`-4.2` Hasty score) |
| Rung 2b (`r2b-all54m-trans-oppreply`) | `1.78M` | `50.38% (-1.09)` | — | All `5.4M` shards + transpose aug + `opp_reply_score` aux + `bag>21` |
| Rung 3 Gen 1 (`r3-01-crn-distill`) | `1.78M` | `52.45% (+4.25)` | **`52.64% ± 0.57% (+5.04 ± 0.97)`** | `100k` zero-prior 2-ply CRN (`K=6, R=12`) multi-move distillation |
| Rung 3 Gen 2 (`r3-gen2-1.78M`) | `1.78M` | **`52.98% (+5.65)`** | **`53.16% ± 0.57% (+6.56 ± 0.97)`** | `120k` Gen-2 CRN w/ 4-ply for `bag<=7` (`+1.51` TEST spread, `+3.5σ` vs Gen 1) |
| Rung 3 Gen 2 (`r3-gen2-4.30M-6L256`) | `4.30M` | **`53.19% (+5.18)`** | — | `6L d=256` tied w/ `1.78M` (`-0.59` h2h), `436.1` own score, `17.13%` bingo, `14%` slower |
| Rung 3 Gen 2 Leave-Pres (`r3-gen2-1.78M-leavepres`) | `1.78M` | **`53.39% (+6.37)`** | — | `preserve_opp_leave=1` A/B (`-0.64` Hasty score, `70.19%` vs Greedy, `+0.48` h2h vs uniform) |

*Caveats: (1) Phase-2 comparisons are single training seed (`n=1`), so differences `< 0.5 pp` are within seed/eval noise. (2) `ckpt_best` is selected on 500-pair periodic `VAL_SEED` checks (~5% overlap with the 10k `VAL_SEED` confirm); held-out `TEST_SEED=42` has zero overlap and was run once per milestone.*

---

## 3. Recommended 8×H100 Sprint Plan (~6–8 Hours Total Wall Time)

### Hardware Target & Memory Caveats
- **Node:** `8×H100 80GB SXM5` (NVLink/NVSwitch) with **`>= 96–128` CPU cores** (12–16 cores/GPU), **`>= 512 GB` host RAM**, and `>= 150 GB` free NVMe.
- **Host RAM warning (important!):** `zeroberry/distill.py` currently loads the full CRN dataset + `5.4M` replay buffer via `np.load` on **every DDP rank** (`~28 GB × 8 ranks ≈ 224 GB` of **host RAM**, not GPU HBM; GPU VRAM is only ~10–20 GB/rank). On a standard `>= 512 GB` / `1 TB` 8×H100 node this fits comfortably; if host RAM is `< 384 GB`, either cap `--max-replay-samples` or add `mmap_mode="r"` / rank-sharding before launching. Note also that DDP workers sample independent random minibatches per rank (so an "epoch" is approximate by step count rather than an exact disjoint partition).
- **Sync from Spark:** Push git repo + copy `artifacts/checkpoints/2026-12-11-r3-gen2-1.78M/ckpt_best.pt` and `2026-12-11-r3-gen2-4.30M-6L256/ckpt_best.pt`, plus `artifacts/selfplay_data/gen0` (~7 GB) for OOD anchor coverage.

### Sprint Schedule (Realistic Target: `~54.5–56%+`, Stretch: `56–60%`)

1. **Step 0 — Refresh the Stale Replay Buffer (Core Step, ~20–30 min on 8×H100):**
   - Our current `5.4M` replay buffer comes from Rung 0–2a policies (`33%–49%` vs HastyBot) and receives `replay_weight=0.5` every generation. As CRN teachers climb past `54%+`, stale replay labels will increasingly drag the model back.
   - Generate **`~2M–3M` fresh neural self-play samples** from `r3-gen2-1.78M` (using `scripts/generate_selfplay.py` with disjoint `gen=15` worker seeds) and co-train on a refreshed mix: **~35% `gen0` (OOD coverage) + ~65% fresh `53%+` neural replay** (refresh again after Gen 4!).

2. **Gen 3 CRN Data Generation (~45–90 min on 8×H100):**
   - Generate **`1,500,000–2,000,000` fresh CRN states** (`K=8, R=16`, **4-ply CRN for `bag <= 10`**, **`PRESERVE_OPP_LEAVE=1`** — `~12M–16M` zero-prior move labels!), deliberately seeding from our highest-VAL checkpoint `r3-gen2-1.78M-leavepres` (`53.39% / +6.37`, statistically tied with held-out TEST-confirmed `r3-gen2-1.78M`). Note that `K=8, R=16` + 4-ply `bag<=10` does `~1.8×` more simulation work per state than our profiled `K=6, R=12`, and C engine time will be `~35–45%` of wall time on H100 (`~45–60×` Spark aggregate → expect `~500–800 states/s` across 8 GPUs, i.e., `~45–70 min` for `2M` states; benchmark 60s on 1 GPU first!):
   ```bash
   NUM_GPUS=8 GEN=20 STATES_PER_GPU=250000 TOP_K=8 NUM_WORLDS=16 \
     SIM_BATCH=2048 PARENT_BATCH=128 ENDGAME_4PLY=10 PRESERVE_OPP_LEAVE=1 \
     CKPT=artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     OUT_DIR=artifacts/selfplay_data/h100_gen3 \
     ./scripts/launch_multi_gpu_gen.sh
   ```

3. **Step 3 — LR & Capacity Pilot (`4.30M` `6L d=256` First!) (~30 min on 8×H100):**
   - Because `4.30M` was tied with `1.78M` on `120k` states and `global_batch=2048` (`8×` Spark's `256`) + `8L d=384` (`14M`) are untested, **de-risk before committing**:
   - First train **`4.30M` (`6L d=256`)** on `h100_gen3` (`2M` CRN states + refreshed replay) with a quick 2-point LR check (`lr=5e-4` vs `lr=8e-4`, `global_sim_batch=2048`, `global_replay_batch=4096`) and compare against a warm-started `1.78M` on `VAL_SEED` (2k screen → 10k confirm).
   - **Only jump to `8L d=384` (`~14M` params)** if `4.30M` clearly beats `1.78M` on `2M` CRN states:
   ```bash
   torchrun --standalone --nproc_per_node=8 scripts/train_distill.py \
     --run-id h100-r4-gen3-6L256 \
     --rung 4 --gen 3 \
     --sim-shards artifacts/selfplay_data/h100_gen3 \
     --replay-shards artifacts/selfplay_data/gen0 artifacts/selfplay_data/gen5_r3g2_fresh \
     --d-model 256 --n-heads 8 --n-layers 6 --d-ff 768 \
     --sim-batch-size 256 --replay-batch-size 512 \
     --epochs 6.0 --lr 5e-4 --min-lr 2e-5 \
     --pair-spread-weight 10.0 --pair-wp-weight 10.0 --replay-weight 0.5 \
     --ema-decay 0.998 --rank-mode hybrid --hybrid-bag-threshold 21 \
     --eval-val-pairs 500 --final-eval-split confirm --seed 4001
   ```

4. **Gen 4 & Gen 5 Iterated Compounding (~3–4 hours on 8×H100):**
   - Repeat with `GEN=21` and `GEN=22` (warm-starting the winning architecture, refreshing replay once after Gen 4, and optionally testing `ENDGAME_4PLY=14` or full 4-ply CRN at `K=6, R=12` once single-pass crosses `55%+`).

5. **Final Held-Out Milestone (`TEST_SEED=42`, 10k pairs):**
   - Run **ONE** canonical `scripts/eval_paired.py --test` on the final `VAL_SEED`-selected champion!

6. **Watch the Teacher-vs-Student Gap (Structural Next Lever Beyond `~55%`):**
   - Once `2M` CRN states + `4.3M` params run on 8×H100, periodically benchmark the 2-ply CRN teacher (`K=4, R=32`) vs. the single-pass pre-move `Q(s, a)` student. If single-pass `Q` plateaus around `~55%` while 2-ply CRN is `~58–60%`, the ceiling is likely that pre-move `Q(s, a)` cannot directly see post-move cross-checks — at which point distilling into a **zero-prior 2-stage `Q → after-state V(s')`** (over `Q`'s own top-16 moves, zero HastyBot) is the cleanest structural leap toward `58%+`.

---

## 4. Infrastructure Already Verified on Spark
- ✅ `scripts/launch_multi_gpu_gen.sh`: N-GPU parallel sharded CRN generator with disjoint `train_seed_for(gen, worker)` seeds, automatic CPU thread partitioning, `OMP/MKL/OPENBLAS_NUM_THREADS=1` (preventing thread oversubscription), and `PRESERVE_OPP_LEAVE` toggle.
- ✅ `zeroberry/distill.py` + `scripts/train_distill.py`: Built-in `torchrun` DDP (rank-0 checkpointing/W&B/eval, single coalesced `_flatten_dense_tensors` gradient `all_reduce`, 30-min process-group timeout, synced `aux_weights`, accurate multi-GPU `gpu_hours` + `wall_hours`, smoke-tested via 2-rank `torchrun`).
- ✅ `zeroberry/crn_sim.py` + `csrc/magpie_rl.c`: `endgame_4ply_bag_thresh` 4-ply CRN extension + `preserve_opp_leave` leave-preserving offline CRN resampling (unit-tested + Opus-checked).
- ✅ Zero-prior discipline locked end-to-end (`sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`, unit tests passing).
