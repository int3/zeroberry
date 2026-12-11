# ZeroBerry 8×H100 Self-Contained Execution Runbook

**For the agent resuming on the 8×H100 VM:** Everything you need to pick up cleanly from the DGX Spark de-risking phase, run the 8×H100 sprint, and safely exfiltrate all artifacts before VM shutdown is in this repo (`AGENTS.md`, `notes/h100-scaling-readiness.md`, `runs/index.jsonl`, and this runbook).

---

## 1. Where We Are (Starting State)

ZeroBerry is a **strictly zero-prior** neural crossword board-game AI (zero KLV2 inputs, zero static equity, zero hand-crafted heuristics, permutation-invariant `Q(s, a)` head verified by unit test, single forward pass at inference).

- **Held-out `TEST_SEED=42` Champion (`2026-12-11-r3-gen2-best-test`, 10k paired seeds = 20k games):**
  - **vs. Classic HastyBot:** **`53.16% ± 0.57%`** (`+10.9σ`), **`+6.56 ± 0.97` pts** (`+13.3σ`), `436.10` vs `429.54`, `141.6 games/s`, `1.78M` params (`4L d=192`), single forward pass (`rank_mode=hybrid`, `bag > 21`).
  - **vs. Greedy:** `69.88% ± 0.55%` (`+47.18 ± 1.02` pts).
  - **vs. Gen 1 (`r3-01`):** `50.91% ± 0.51%` (`+1.44 ± 0.80` pts, `+3.5σ`).
- **Best `VAL_SEED=100,000` Checkpoint (`2026-12-11-r3-gen2-1.78M-leavepres`, 10k confirm):**
  - **`53.39% ± 0.56%`** (`+6.37 ± 0.96` pts) vs HastyBot, `70.19%` vs Greedy (`+0.41 pp / +0.72 pts` consistent ~1σ lean over uniform Gen 2 with `preserve_opp_leave=1`).
- **Spark De-Risking Verdicts Already Settled (do NOT waste H100 hours re-testing these):**
  - ❌ **Reject `use_move_perimeter`:** tied (`+0.26 ± 0.66` pts) at `1.85×` slower inference.
  - ✅ **Keep default distillation recipe:** `replay_weight=0.50`, `pair_spread_weight=10.0`, `pair_wp_weight=10.0`, `distill_spread_weight=2.0`, `EMA=0.998`, `transpose_aug=True`, single-pass inference (`tta_transpose=False`), `rank_mode=hybrid`, `hybrid_bag_threshold=21`.
  - ✅ **Enable `PRESERVE_OPP_LEAVE=1`** for offline CRN labeling (default `False` everywhere else; never on at eval!).
  - ✅ **Enable 4-ply pre-endgame CRN (`ENDGAME_4PLY=10`)** for `bag <= 10`.
  - ⚠️ **Model capacity (`4.30M` `6L d=256`):** Tied with `1.78M` on `120k` states (`53.19% / +5.18`, `14%` slower) — **pilot `4.30M` vs `1.78M` on `1.5M–2M` H100 states before scaling to `8L d=384` (`14M`).**

---

## 2. Hard Rules & Failure Modes to Watch

1. **Zero-prior & seed discipline (`AGENTS.md`):**
   - `TEST_SEED=42` (10k pairs) is **ONE final milestone eval ONLY** at the end of the sprint! Never tune or pick checkpoints on test.
   - Use strictly disjoint `GEN` indices for every data-generation step (`GEN=15` fresh replay, `GEN=20` Gen-3 CRN, `GEN=21` Gen-4 CRN, `GEN=22` Gen-5 CRN, `GEN=25` Gen-4 replay refresh).
   - Always pass `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`.
2. **Host RAM check before DDP (`CRITICAL`):**
   - `zeroberry/distill.py` loads both CRN shards and replay shards via `np.load` into **CPU host RAM on EVERY DDP rank** (`~28 GB × 8 ranks ≈ 224 GB` host RAM; GPU VRAM is only ~15–20 GB/rank).
   - Run `free -h` first! On a `>= 512 GB` host this fits easily. If host RAM `< 384 GB`, either cap `--max-replay-samples 2500000` or add `mmap_mode="r"` / rank-sharding in `zeroberry/distill.py` before launching 8-rank `torchrun`.
3. **Network bandwidth cap (`CRITICAL`):**
   - **Always cap uploads/downloads well below 10 Gbps** so we never impact other customers on the cluster.
   - `scripts/sync_dropbox.sh` enforces `--bwlimit 250M` (`2.0 Gbps`) by default — do not raise above `500M` (`4.0 Gbps`).
4. **No persistent VM storage (`CRITICAL`):**
   - Commit & `git push` `runs/` logs after **every** milestone!
   - Run `./scripts/sync_dropbox.sh push-h100` after **every** generation (not just at the end!) so checkpoints are safely off the VM if anything interrupts the session.

---

## 3. Step-by-Step 8×H100 Sprint Plan (~6–8 Hours Total)

### Phase 0: Bootstrap & Pull Seed Checkpoints (~10 min)
```bash
# 1. Build MAGPIE (NWL23 + .wmp + libmagpie_core.a), libmagpie_rl.so, .venv, and run 38 unit tests
./scripts/bootstrap_h100.sh

# 2. Pull starting Spark checkpoints (~60 MB; add --with-gen0 if gen0 was uploaded to Dropbox)
export RCLONE_REMOTE="dropbox:ZeroBerry"   # adjust remote name to match `rclone listremotes`
./scripts/sync_dropbox.sh pull-seed

# 3. Verify W&B key (optional; never echo/print ~/wb-key) and Opus CLI
test -f ~/wb-key && echo "wb-key present"
claude -p --model opus --no-session-persistence "Reply OK" || echo "NOTE: claude auth needed"
```

### Phase 1 (Step 0): Build Fresh Replay Mix (~20–30 min)
Our Spark `5.4M` replay came from `33%–49%` policies and takes `replay_weight=0.5`. Refresh it so stale replay doesn't drag back `54%+` CRN teachers:

1. **OOD anchor (`gen0`, `2.0M` Greedy+exploration samples, ~7.1 GB):**
   - If you didn't pull `gen0` with `--with-gen0`, regenerate it on CPU in ~3–5 min across parallel workers (`gen=0`, `worker=0..3`, `500k` games each, `1` sample/game or `2` samples/game = `2.0M` samples):
   ```bash
   # 4 parallel CPU workers generating 2.0M gen0 Greedy+exploration samples (~3-5 min)
   for w in 0 1 2 3; do
     OMP_NUM_THREADS=1 .venv/bin/python scripts/generate_selfplay.py \
       --out-dir artifacts/selfplay_data/gen0 \
       --gen 0 --worker "$w" --num-games 250000 --samples-per-game 2 \
       --batch-size 128 --num-threads $(( $(nproc) / 4 )) \
       --shard-size 250000 > "artifacts/tmp/gen0_w${w}.log" 2>&1 &
   done
   wait
   ```
2. **Fresh `53.4%` neural replay (`gen5_r3g2_fresh`, `~3.0M` samples, ~10 GB):**
   - Launch 8 GPU workers (`GEN=15`, `worker=0..7`, `187,500` games × `2` samples/game = `375k/GPU` = `3.0M` total samples) using `artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt`:
   ```bash
   THREADS_PER_GPU=$(( $(nproc) / 8 ))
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
   done
   wait
   ```
   *(Co-training mix = `2.0M` `gen0` + `3.0M` `gen5_r3g2_fresh` = `5.0M` samples: ~40% OOD anchor, ~60% fresh `53.4%` neural!)*

### Phase 2: Gen 3 CRN Data Gen + LR & Capacity Pilot (~1.5–2 hours)

1. **60-second single-GPU throughput check first**, then generate **`2,000,000` Gen-3 CRN states** (`K=8, R=16`, 4-ply `bag <= 10`, `PRESERVE_OPP_LEAVE=1`, `GEN=20`; ~9 GB uncompressed, ~45–70 min on 8×H100):
   ```bash
   NUM_GPUS=8 GEN=20 STATES_PER_GPU=250000 TOP_K=8 NUM_WORLDS=16 \
     SIM_BATCH=2048 PARENT_BATCH=128 ENDGAME_4PLY=10 PRESERVE_OPP_LEAVE=1 \
     CKPT=artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     OUT_DIR=artifacts/selfplay_data/h100_gen3 \
     ./scripts/launch_multi_gpu_gen.sh
   ```

2. **Capacity & LR Pilot on `h100_gen3` (`2M` states) — de-risk BEFORE jumping to `14M`!**
   - Run **Arm A (`1.78M` warm-start)** vs **Arm B (`4.30M` `6L d=256`, `lr=5e-4`)** (and optionally `lr=8e-4` if `5e-4` underfits) with `global_sim_batch=2048`, `global_replay_batch=4096`:
   ```bash
   # Arm A: 1.78M warm-start (~15 min)
   torchrun --standalone --nproc_per_node=8 scripts/train_distill.py \
     --run-id h100-r4-gen3-1.78M \
     --rung 4 --gen 3 \
     --parent-run 2026-12-11-r3-gen2-1.78M-leavepres \
     --init-checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     --prev-checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-1.78M-leavepres/ckpt_best.pt \
     --sim-shards artifacts/selfplay_data/h100_gen3 \
     --replay-shards artifacts/selfplay_data/gen0 artifacts/selfplay_data/gen5_r3g2_fresh \
     --d-model 192 --n-heads 6 --n-layers 4 --d-ff 576 \
     --sim-batch-size 256 --replay-batch-size 512 \
     --epochs 6.0 --lr 4e-4 --min-lr 2e-5 \
     --pair-spread-weight 10.0 --pair-wp-weight 10.0 --replay-weight 0.5 \
     --ema-decay 0.998 --rank-mode hybrid --hybrid-bag-threshold 21 \
     --eval-val-pairs 500 --final-eval-split confirm --seed 4001

   # Arm B: 4.30M (6L d=256) warm-started from Spark Gen-2 4.30M (~20 min)
   torchrun --standalone --nproc_per_node=8 scripts/train_distill.py \
     --run-id h100-r4-gen3-4.30M-6L256 \
     --rung 4 --gen 3 \
     --parent-run 2026-12-11-r3-gen2-4.30M-6L256 \
     --init-checkpoint artifacts/checkpoints/2026-12-11-r3-gen2-4.30M-6L256/ckpt_best.pt \
     --prev-checkpoint artifacts/checkpoints/h100-r4-gen3-1.78M/ckpt_best.pt \
     --sim-shards artifacts/selfplay_data/h100_gen3 \
     --replay-shards artifacts/selfplay_data/gen0 artifacts/selfplay_data/gen5_r3g2_fresh \
     --d-model 256 --n-heads 8 --n-layers 6 --d-ff 768 \
     --sim-batch-size 256 --replay-batch-size 512 \
     --epochs 6.0 --lr 5e-4 --min-lr 2e-5 \
     --pair-spread-weight 10.0 --pair-wp-weight 10.0 --replay-weight 0.5 \
     --ema-decay 0.998 --rank-mode hybrid --hybrid-bag-threshold 21 \
     --eval-val-pairs 500 --final-eval-split confirm --seed 4002
   ```
   - **Decision gate:**
     - Only scale to **`8L d=384` (`~14M` params, `n_heads=8, d_ff=1152`)** if `4.30M` clearly beats `1.78M` on `2M` states (by `>= +0.5 pp` / `+1.0 pt` spread on 10k VAL confirm). Otherwise stick with the winning architecture for Gen 4 & Gen 5!
   - **Checkpoint backup after Gen 3:**
     ```bash
     ./scripts/sync_dropbox.sh push-h100
     git add runs/ && git commit -m "H100 Gen 3 results" && git push
     ```

### Phase 3: Gen 4 & Gen 5 Iterated Compounding (~3–4 hours)
- Repeat CRN generation (`GEN=21`, then `GEN=22`, `2M` states/gen, `K=8, R=16`, `ENDGAME_4PLY=10`, `PRESERVE_OPP_LEAVE=1`) and DDP distillation (warm-starting the winning Gen-3 architecture).
- Refresh the neural replay buffer once after Gen 4 (`GEN=25`, `2.5M–3.0M` fresh samples from the Gen-4 winner) before Gen-5 training.
- **Monitor the teacher-vs-student gap** (150–300 VAL pairs, `preserve_opp_leave=False`!):
  ```bash
  .venv/bin/python scripts/eval_paired.py \
    --agent artifacts/checkpoints/<best_gen4>/ckpt_best.pt \
    --opponents hasty --screen --pairs 300 --crn-top-k 4 --crn-worlds 32 \
    --rank-mode hybrid --hybrid-bag-threshold 21
  ```
  - If single-pass pre-move `Q(s, a)` plateaus around `~55%` while 2-ply CRN is `~58–60%`, the bottleneck is pre-move `Q` not seeing post-move cross-checks — consider distilling into a **zero-prior 2-stage `Q → after-state V(s')`** (over `Q`'s own top-16 moves).
- **Backup checkpoints + git push `runs/` after EVERY generation!**

### Phase 4: Final Held-Out Milestone (`TEST_SEED=42`) & Mandatory Pre-Shutdown Sync
1. Pick the single highest-`VAL_SEED` champion and run **ONE** canonical held-out test eval (`TEST_SEED=42`, 10,000 paired seeds = 20,000 games):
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
2. Run an **Opus spot-check** on the final results, update `runs/index.jsonl`, `runs/<id>/notes.md`, `TODO.md`, and `notes/h100-scaling-readiness.md`, and `git push`!
3. **BEFORE VM SHUTDOWN — verify all artifacts are safely off the VM:**
   ```bash
   # Upload all H100 checkpoints (always) + final-gen shards (optional; ~10-55 GB total at <=2 Gbps)
   ./scripts/sync_dropbox.sh push-h100 --with-shards
   ./scripts/sync_dropbox.sh status
   git status -s && git log -n 5 --oneline
   ```
   *(Realistic H100 target: **`~54.5–56%+`** single-pass vs Classic HastyBot on held-out `TEST_SEED=42`; stretch: **`56–60%`**.)*
