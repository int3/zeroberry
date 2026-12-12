# ZeroBerry 8×H100 Self-Contained Execution Runbook

> **Status: COMPLETED (2026-12-12).** Kept as an operational/historical reference (bootstrap, Dropbox sync, multi-GPU CRN launch). See [notes/h100-sprint-report.md](notes/h100-sprint-report.md) for Rung 4 results, [notes/README.md](notes/README.md) for the chronological index, and [notes/roadmap.md](notes/roadmap.md) for the active Rung 5 plan.

**For the agent resuming on the 8×H100 VM:** Everything you need to pick up cleanly from the DGX Spark phase, execute the Astra-upgraded 8×H100 sprint, and safely exfiltrate all artifacts before VM shutdown is in this repo (`AGENTS.md`, `notes/h100-scaling-readiness.md`, `notes/astra-6.3-audit.md`, `runs/index.jsonl`, and this runbook).

---

## 1. Where We Are (Starting State)

ZeroBerry is a **strictly zero-prior** neural crossword board-game AI (zero KLV2 leave tables, zero static equity, zero hand-crafted strategy heuristics, permutation-invariant `Q(s, a)` head verified by unit test, single forward pass at inference).

- **Held-out `TEST_SEED=42` Champion (`2026-12-11-r3-gen2-best-test`, 10k paired seeds = 20k games):**
  - **vs. Classic HastyBot:** **`53.16% ± 0.57%`** (`+10.9σ`), **`+6.56 ± 0.97` pts** (`+13.3σ`), `436.10` vs `429.54`, `141.6 games/s`, `1.78M` params (`4L d=192`), single forward pass (`rank_mode=hybrid`, `bag > 21`).
  - **vs. Greedy:** `69.88% ± 0.55%` (`+47.18 ± 1.02` pts).
  - **vs. Gen 1 (`r3-01`):** `50.91% ± 0.51%` (`+1.44 ± 0.80` pts, `+3.5σ`).
- **Best `VAL_SEED=100,000` Checkpoint (`2026-12-11-r3-gen2-1.78M-leavepres`, 10k confirm):**
  - **`53.39% ± 0.56%`** (`+6.37 ± 0.96` pts) vs HastyBot, `70.19%` vs Greedy (`+0.41 pp / +0.72 pts`, ~`1σ` lean over uniform Gen 2 with `preserve_opp_leave=1`).
- **Pre-H100 Code Upgrades Already Landed on `main` (from Astra 6.3 + Opus audits):**
  - ✅ **DDP rank-sharded datasets (`zeroberry/distill.py`, `zeroberry/replay.py`):** Each rank loads only `1/world_size` of CRN & replay shards (`~3.5 GB` GPU HBM per H100 instead of `~28 GB`), giving 100% exact unique coverage per nominal epoch across all 8 ranks.
  - ✅ **Coalesced DDP gradient all-reduce** (`_flatten_dense_tensors`, zero-materialized unused grads, 30-min timeout) + accurate multi-GPU `gpu_hours` & `wall_hours`.
  - ✅ **Selectable `candidate_mode` (`zeroberry/crn_sim.py`):** Live CRN eval now defaults to pure **`neural_topk`** (fixes the old `K-2` bug that cut `K=4` to 2 neural moves!); distillation defaults to **`neural_plus_explore`** (`K-1` neural + 1 exploratory slot, zero raw-score heuristic).
  - ✅ **Vectorized CRN accumulation + saved uncertainty moments:** Every generated CRN shard now automatically stores `sim_spread_std`, `sim_diff_se` (exact within-world CRN SE of `cand_k - cand_0`), and `sim_terminal_frac` (plus `candidate_mode_id`, `preserve_opp_leave`, `endgame_4ply_bag_thresh`).
  - ✅ **Zero-init multiplicative square-letter interaction (`--sq-tile-interaction` in `zeroberry/models/qnet.py`):** Fixes the additive `sq_mean` binding blind spot while keeping exact step-0 warm-start parity and permutation/transpose invariance. Also supports `--d-sq-proj`, `--d-leave-ctx`, `--d-q-hidden`.
  - ✅ **Fixed hybrid ranking diagnostics** (`distill_top1_acc` and `top1_changed_rate`) and C monotonic `lock_id` in `csrc/magpie_rl.c`.

---

## 2. Hard Rules & Operational Safeguards

1. **Zero-prior & seed discipline (`AGENTS.md`):**
   - `TEST_SEED=42` (10k pairs) is **ONE final milestone eval ONLY** at the end of the sprint! Never tune or pick checkpoints on test.
   - Use strictly disjoint `GEN` indices for every data-gen run (`GEN=0` OOD anchor, `GEN=15` fresh replay, `GEN=19` smoke/pilot, `GEN=20` Gen-3 CRN, `GEN=21` Gen-4 CRN, `GEN=22` Gen-5 CRN, `GEN=25` Gen-4 replay refresh).
   - Always pass `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`.
   - `preserve_opp_leave=True` is **offline training labeling ONLY** — NEVER enabled during live evaluation!
2. **Memory & EMA hygiene:**
   - With DDP rank-sharding (`world_size=8`), `2M` CRN states (`~9 GB` global) + `5M` replay (`~18 GB` global) uses only **`~3.5 GB/GPU` HBM** and **`~3.5 GB/rank` peak host RAM**. Still check `free -h` and `nvidia-smi` during bootstrap.
   - **EMA scaling warning:** At `global_sim_batch=2048` (`8×` Spark's `256`), `ema_decay=0.998` has an `8×` longer sample half-life (`708k` states vs `88.6k` on Spark). Compare `ckpt_best` (EMA) vs raw weights or test `ema_decay=0.995` if warm-started runs lag.
3. **Network bandwidth cap (`CRITICAL`):**
   - **Always cap uploads/downloads well below 10 Gbps.** `scripts/sync_dropbox.sh` enforces `--bwlimit 250M` (`2.0 Gbps`) by default — do not exceed `500M` (`4.0 Gbps`).
4. **No persistent VM storage (`CRITICAL`):**
   - Commit & `git push` `runs/` logs after **every** milestone!
   - Run `./scripts/sync_dropbox.sh push-h100` after **every** generation so checkpoints are off the VM immediately.
5. **Advisor CLIs:** Use Opus (`claude -p --model opus --no-session-persistence`) for code/conclusion spot-checks, and Fable / Astra 6.3 (`codex exec -m gpt-6.3-astra -s read-only -c 'approval_policy="never"' --ephemeral`) for architecture & bottleneck debates (see `notes/astra-6.3-audit.md`).

---

## 3. Step-by-Step 8×H100 Sprint Plan (~7–9 Hours Wall Time)

*Honest target expectations (per Astra 6.3 audit):*
- *Scaled pre-move `ZeroBerryQNet` + better CRN teacher + `--sq-tile-interaction`: realistic **`~55.0–56.5%`** single-pass vs Classic HastyBot.*
- *Reaching **`58.4%+`** (`macondo-tf` territory) likely requires the **`ZeroBerry-AS` after-state evaluator** (Phase 2D) and/or **exact `bag == 0` solver labels** (Phase 3B) — prioritize testing both on H100 rather than blindly scaling the pre-move trunk to `14M`!*

### Phase 0: Bootstrap, Pull Seed Checkpoints & Profile (~20 min)
```bash
# 1. Build MAGPIE (NWL23 + .wmp + libmagpie_core.a), libmagpie_rl.so, .venv, and run 39 unit tests
./scripts/bootstrap_h100.sh

# 2. Pull starting Spark checkpoints (~60 MB; add --with-gen0 if gen0 was uploaded)
export RCLONE_REMOTE="dropbox:ZeroBerry"   # adjust to match `rclone listremotes`
./scripts/sync_dropbox.sh pull-seed

# 3. Verify W&B key (optional; never echo/print ~/wb-key) and advisor CLIs
test -f ~/wb-key && echo "wb-key present"
claude -p --model opus --no-session-persistence "Reply OK" || echo "NOTE: claude auth needed"
codex exec -m gpt-6.3-astra -s read-only -c 'approval_policy="never"' --ephemeral "Reply OK" || echo "NOTE: codex auth needed"

# 4. 60-second 1-GPU CRN throughput smoke test (disjoint gen=19, discard after timing)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/generate_sim_distill.py \
  --checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
  --out-dir artifacts/tmp/smoke_h100_perf \
  --gen 19 --worker 0 --states 4000 \
  --top-k 8 --num-worlds 16 --sim-batch-size 2048 --parent-batch-size 128 \
  --num-threads $(( $(nproc) / 8 )) --endgame-4ply-bag-thresh 10 \
  --candidate-mode neural_plus_explore --preserve-opp-leave --log-every 2000
rm -rf artifacts/tmp/smoke_h100_perf
```

### Phase 1: Teacher Ceiling Audit + Fresh Replay Mix (~60 min)

1. **Real Teacher Ceiling Measurement (DO THIS BEFORE GENERATING 2M STATES! ~20–30 min):**
   - Our Spark teacher check was only `150` pairs (`±4.6 pp` CI!) with the old `K=4` `legacy_reserved` bug (only 2 neural moves!).
   - On H100, run a **1,000–2,000 pair `VAL_SEED` screen** (`±1.2–1.8 pp` CI) comparing equal-budget (`128` sims) CRN teachers wrapping `2026-12-11-r3-gen2-1.78M-leavepres`:
     - Arm T1: `--crn-top-k 8 --crn-worlds 16 --crn-candidate-mode neural_topk --crn-endgame-4ply 10`
     - Arm T2: `--crn-top-k 16 --crn-worlds 8 --crn-candidate-mode neural_topk --crn-endgame-4ply 10`
     - (Run across 2 GPUs in parallel! Remember live eval ALWAYS keeps `preserve_opp_leave=False`.)
   ```bash
   CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 .venv/bin/python scripts/eval_paired.py \
     --agent artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     --opponents hasty --screen --pairs 1000 --batch-size 64 --num-threads $(( $(nproc) / 4 )) \
     --rank-mode hybrid --hybrid-bag-threshold 21 \
     --crn-top-k 8 --crn-worlds 16 --crn-sim-batch 2048 --crn-candidate-mode neural_topk --crn-endgame-4ply 10 \
     --out artifacts/tmp/teacher_k8_r16_1k.json &
   P1=$!
   CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/eval_paired.py \
     --agent artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     --opponents hasty --screen --pairs 1000 --batch-size 64 --num-threads $(( $(nproc) / 4 )) \
     --rank-mode hybrid --hybrid-bag-threshold 21 \
     --crn-top-k 16 --crn-worlds 8 --crn-sim-batch 2048 --crn-candidate-mode neural_topk --crn-endgame-4ply 10 \
     --out artifacts/tmp/teacher_k16_r8_1k.json &
   P2=$!
   wait "$P1" && wait "$P2"
   ```
   - Pick the winning `(K, R)` for Phase 2 data gen (if `K=16, R=8` wins, proposal breadth was our bottleneck!).

2. **Build Fresh Replay Mix (~20–30 min, checking every worker's exit status):**
   - **OOD anchor (`gen0`, `2.0M` Greedy+exploration samples = 4 workers × 250k games × 2 samples/game):**
   ```bash
   if [ ! -d "artifacts/selfplay_data/gen0" ]; then
     PIDS=()
     for w in 0 1 2 3; do
       OMP_NUM_THREADS=1 .venv/bin/python scripts/generate_selfplay.py \
         --out-dir artifacts/selfplay_data/gen0 \
         --gen 0 --worker "$w" --num-games 250000 --samples-per-game 2 \
         --batch-size 128 --num-threads $(( $(nproc) / 4 )) \
         --shard-size 250000 > "artifacts/tmp/gen0_w${w}.log" 2>&1 &
       PIDS+=($!)
     done
     for pid in "${PIDS[@]}"; do wait "$pid"; done
   fi
   ```
   - **Fresh `53.4%` neural replay (`gen5_r3g2_fresh`, `3.0M` samples = 8 GPUs × 187,500 games × 2 samples/game, `GEN=15`):**
   ```bash
   THREADS_PER_GPU=$(( $(nproc) / 8 ))
   PIDS=()
   for w in 0 1 2 3 4 5 6 7; do
     CUDA_VISIBLE_DEVICES="$w" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       .venv/bin/python scripts/generate_selfplay.py \
       --checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
       --out-dir artifacts/selfplay_data/gen5_r3g2_fresh \
       --gen 15 --worker "$w" --num-games 187500 --samples-per-game 2 \
       --batch-size 128 --num-threads "$THREADS_PER_GPU" \
       --rank-mode hybrid --hybrid-bag-threshold 21 \
       --top-k 4 --top-k-prob 0.20 --epsilon 0.02 --exchange-boost 0.35 --random-opening-plies 1 \
       --shard-size 250000 > "artifacts/tmp/gen5_w${w}.log" 2>&1 &
     PIDS+=($!)
   done
   for pid in "${PIDS[@]}"; do wait "$pid"; done
   ```
   *(Note Astra §4.6: also test training with `gen5_r3g2_fresh` ONLY vs `gen0 + gen5_r3g2_fresh`, or measure CRN-vs-replay gradient cosine similarity, so old Greedy replay outcomes don't fight CRN action gradients!)*

### Phase 2: Gen-3 CRN Data Gen + High-Leverage Architecture Pilots (~2.5 hours)

1. **Generate `1.6M–2.0M` Gen-3 CRN states (`GEN=20`, winning `K, R` from Phase 1, `CANDIDATE_MODE=neural_plus_explore`, `PRESERVE_OPP_LEAVE=1`, `ENDGAME_4PLY=10`; ~60–90 min on 8×H100):**
   ```bash
   NUM_GPUS=8 GEN=20 STATES_PER_GPU=250000 TOP_K=8 NUM_WORLDS=16 \
     SIM_BATCH=2048 PARENT_BATCH=128 ENDGAME_4PLY=10 \
     PRESERVE_OPP_LEAVE=1 CANDIDATE_MODE=neural_plus_explore \
     CKPT=artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     OUT_DIR=artifacts/selfplay_data/h100_gen3 \
     ./scripts/launch_multi_gpu_gen.sh
   ```
   Verify all 8 workers' shard counts and total states before training!

2. **Architecture Pilot on `h100_gen3` (ALL using `.venv/bin/torchrun --standalone --nproc_per_node=8`, `~15–20 min` each):**
   - **Arm A — `1.78M` Control:** warm-started from `2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt` (`--lr 4e-4 --epochs 6.0`).
   - **Arm B — `1.78M + --sq-tile-interaction` (Astra #2):** exact same warm-start & recipe, adding ONLY `--sq-tile-interaction --d-sq-interact 32`!
   - **Arm C — `4.30M (6L d=256) + --sq-tile-interaction`:** warm-started from `2026-12-11-r3-gen2-4.30M-6L256/ckpt_best.pt` (`--lr 5e-4 --epochs 6.0 --sq-tile-interaction --d-sq-interact 32`), plus test `ema_decay=0.995` if `0.998` lags at `global_batch=2048`.
   ```bash
   # Example Arm B (1.78M + multiplicative square-letter interaction)
   WANDB_API_KEY="$(cat ~/wb-key)" .venv/bin/torchrun --standalone --nproc_per_node=8 scripts/train_distill.py \
     --run-id h100-r4-gen3-1.78M-sqinter \
     --rung 4 --gen 3 \
     --parent-run 2026-12-11-r3-gen2-1.78M-leavepres \
     --init-checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     --prev-checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     --sim-shards artifacts/selfplay_data/h100_gen3 \
     --replay-shards artifacts/selfplay_data/gen0 artifacts/selfplay_data/gen5_r3g2_fresh \
     --sq-tile-interaction --d-sq-interact 32 \
     --sim-batch-size 256 --replay-batch-size 512 \
     --epochs 6.0 --lr 4e-4 --min-lr 2e-5 \
     --pair-spread-weight 10.0 --pair-wp-weight 10.0 --replay-weight 0.5 \
     --ema-decay 0.998 --rank-mode hybrid --hybrid-bag-threshold 21 \
     --eval-val-pairs 500 --final-eval-split confirm --seed 4001
   ```
   - **Decision Gate:** Only consider `8L d=384` (`14M`) if `4.30M` beats `1.78M` convincingly (`>= +0.5 pp` / `+1.0 pt` spread AND positive direct H2H). If scaling the trunk plateaus while `--sq-tile-interaction` helps, scale the **action head** (`--d-sq-proj 96 --d-leave-ctx 64 --d-q-hidden 384`) or jump directly to **Phase 2D (`ZeroBerry-AS`)**!

3. **Backup after Gen 3:**
   ```bash
   ./scripts/sync_dropbox.sh push-h100
   git add runs/ && git commit -m "H100 Gen 3 pilot results" && git push
   ```

4. **Phase 2D — High-Upside `ZeroBerry-AS` After-State Pilot (Astra #5 — Path to `58.4%+`!):**
   - Rather than spending all remaining H100 hours blindly iterating pre-move `Q`, **build and test a zero-prior post-move After-State evaluator `V(afterstate(s, a))`** directly on the existing `h100_gen3` CRN labels (`2M × K` candidate labels already on disk — ZERO new data gen needed for the pilot!):
     - Add a lightweight C helper `mrl_extract_afterstate` (applies move `a` on a copied board *without* drawing random tiles or revealing opponent's rack, updates exact cross-sets/anchors/score/leave/bag/unseen, and extracts standard `ObsView` + mover's `leave_counts`).
     - Train a compact `ZeroBerryASNet` (`4L d=192` or `6L d=256`) predicting residual spread + WDL from exact post-move board + leave + unseen + score, using the exact same `h100_gen3` pointwise + pairwise CRN targets.
     - Evaluate **2-stage zero-prior `ZeroBerry-Q → top-8/12 → ZeroBerry-AS`** on `VAL_SEED` (2k screen → 10k confirm) vs HastyBot and direct H2H vs single-pass `ZeroBerry-Q`!
     - If `ZeroBerry-AS` jumps `+1.5–3.0+ pp` over pre-move `Q`, use **`ZeroBerry-AS` as both our competitive engine AND the stronger Gen-4 CRN teacher** (and distill back into single-pass `ZeroBerry-Q`, reporting both tracks cleanly!).

### Phase 3: Gen 4 & Gen 5 Iterated Compounding + Endgame Solver (~3 hours)
- **3A. Iterated CRN Generations (`GEN=21`, `GEN=22`):** Advance with the winning architecture (`ZeroBerry-Q` or `ZeroBerry-AS`), refreshing neural replay once after Gen 4 (`GEN=25`) and gating each generation on measured 10k VAL H2H improvement.
- **3B. Exact `bag == 0` Solver Teacher (Astra #4, if time permits):** MAGPIE already contains an exact endgame solver in `third_party/MAGPIE/src/impl/endgame.c` (using zero KLV — pure rules + alpha-beta + transposition table!). Replacing 4-ply neural rollouts at `bag == 0` with exact solved targets gives ground-truth endgame labels and an exact `bag == 0` policy-regret diagnostic.
- **3C. Longer-term `Scribblez`-tier levers (see `notes/astra-6.3-audit.md` §11):** Public 2–4 turn action history + learned zero-prior opponent-rack belief head `P(R_opp | H_t, x_t)` + refill luck-correction control variate.
- **Backup checkpoints + `git push` `runs/` after EVERY generation!**

### Phase 4: Final Held-Out Milestone (`TEST_SEED=42`) & Mandatory Pre-Shutdown Sync
1. Select the single best `VAL_SEED` champion (report single-pass `ZeroBerry-Q` and, if built, 2-stage `ZeroBerry-AS` separately!) and run **ONE** canonical held-out eval (`TEST_SEED=42`, 10k paired seeds = 20k games):
   ```bash
   mkdir -p runs/h100-r4-best-test
   .venv/bin/python scripts/eval_paired.py \
     --agent artifacts/checkpoints/<h100_champion>/ckpt_best.pt \
     --opponents greedy hasty \
     --prev artifacts/checkpoints/2026-12-11-r3-gen2-1.78M/ckpt_best.pt \
     --test --rank-mode hybrid --hybrid-bag-threshold 21 \
     --run-id h100-r4-best-test \
     --out runs/h100-r4-best-test/eval.json
   ```
2. Run **Opus spot-check** (and optionally Astra 6.3 review) on final numbers, update `runs/index.jsonl`, `runs/<id>/notes.md`, `TODO.md`, and `README.md`, and `git push`.
3. **BEFORE VM SHUTDOWN — verify all artifacts are safely off the VM:**
   ```bash
   ./scripts/sync_dropbox.sh push-h100 --with-shards
   ./scripts/sync_dropbox.sh status
   git status -s && git log -n 5 --oneline
   ```
