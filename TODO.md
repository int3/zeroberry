# TODO

Living queue for `zeroberry`. Keep this file short (<100 lines); experiment history lives in `runs/index.jsonl`.

## Active — Rung 1 (Naive Zero-Prior Self-Play + Dashboard) — COMPLETE

- [x] Install PyTorch (`cu130` for GB10), `wandb`, `fastapi`, `uvicorn`, `pyyaml` into `.venv`; verify CUDA on NVIDIA GB10 and W&B auth via `~/wb-key` (never print key).
- [x] Add flat CSR ragged move buffer mode to `csrc/magpie_rl.c` & `VecGameEnv` + exact parity test vs. padded mode.
- [x] Lock disjoint `TEST_SEED=42` / `VAL_SEED=100_000` / `TRAIN_SEED_BASE=1_000_000` constants in `zeroberry/eval.py` and add canonical `scripts/eval_paired.py`.
- [x] Build compact replay dataset writer (1–2 random turns/game, pre-move obs + played move + terminal WDL/spread + Rung-2-ready next-turn placed-square masks).
- [x] Implement encode-once, all-moves `Q(s, a)` Transformer (`~1.5–2.5M` params) + permutation-invariance & zero-prior unit tests.
- [x] Build lightweight local web UI (`FastAPI` + `Plotly.js` reading `runs/`) on `0.0.0.0:8000` (Runs/Ladder tab + Training Curves tab + Run Detail view) and start it.
- [x] Run Rung 1 Gen 0 (Greedy + exploration) → Gen 1 → Gen 2 → Gen 3+ outcome-only self-play, logging to `runs/` + W&B and saving milestone checkpoints, plus held-out `TEST_SEED=42` milestone eval (`47.86% ± 0.56%` vs HastyBot, `64.33% ± 0.56%` vs Greedy).

## Active — Rung 2 (Dense Spatial Aux Heads & Interpretability) — COMPLETE

- [x] Add 4 per-square spatial auxiliary heads (`my_placed`, `opp_reply`, `my_placed|win`, `opp_reply|opp_win`) with auto gradient-norm balancing on the exact same dataset/loop and measure the strict 1-variable delta (`48.21% -> 49.18%` confirm, `+3.55 pts`, `-4.19 pts` HastyBot score; held-out `TEST_SEED=42`: **`49.40% ± 0.56%`**, `-1.34 ± 0.96` spread vs HastyBot, `66.32% ± 0.57%` vs Greedy).
- [x] Run concept-emergence linear probes across `random_init` → Gen 1 → Gen 4 → Rung 2 checkpoints (`runs/probes/emergence.json`: KLV2 `R²=0.843`, Rung 2 `next_turn_bingo_auc 0.633 -> 0.685`, `trunk_best_klv2_r2 0.203 -> 0.417`, `lane_openness_r2 0.470 -> 0.589`, `opp_next_score_r2 0.039 -> 0.056`).
- [x] Disagreement mining vs. HastyBot w/ 4-ply MAGPIE sims (`runs/disagreements/top_disagreements.json`: 160 judged, 57 smart wins vs 89 blind spots; pre-endgame `bag=1..5` setups identified as #1 blind spot) + add Emergence and Board & Disagreements (15×15 + spatial heatmap overlay) tabs to `:8000` web UI.

## Active — Rung 3 (Zero-Prior 2-Ply CRN Distillation — Beating Classic HastyBot) — MILESTONE ACHIEVED

- [x] Rung 2b (`2026-12-10-r2b-all54m-trans-oppreply`): all `5.4M` diverse shards + exact main-diagonal transpose aug + 4 spatial aux + move-conditioned `opp_reply_score` aux + `hybrid` `bag>21` (`50.38% ± 0.55%`, `-1.09` VAL 10k confirm; `+2.25 pts` vs Rung 2a).
- [x] Build C-backed `mrl_vec_fork_crn_csr` + `zeroberry/crn_sim.py` zero-prior 2-ply CRN neural simulator (verified `58.67% ± 4.70%`, `+12.01` pts vs HastyBot at `K=4, R=32` on 150 VAL pairs) + `zeroberry/distill.py` multi-move distillation & replay co-training.
- [x] Rung 3 Gen 1 (`2026-12-10-r3-01-crn-distill` + `2026-12-10-r3-best-test`): held-out `TEST_SEED=42` `52.64% ± 0.57%` (`+5.04 ± 0.97` pts) vs HastyBot.
- [x] Phase-2 8×H100 De-Risking Suite (`notes/h100-scaling-readiness.md`): CPU `4.6%` / GPU `95.4%` CRN profiling; rejected `use_move_perimeter` (`+0.26` pts, `1.85×` slower); confirmed `4.30M` `6L d=256` stops regressing under CRN (tied w/ `1.78M` at `53.19% / +5.18`, `17.13%` bingo, `14%` slower — scale only with larger datasets); kept `replay_weight=0.50, pair_weight=10.0`; built multi-GPU `torchrun` DDP + `scripts/launch_multi_gpu_gen.sh` + 4-ply pre-endgame CRN (`bag <= 7`).
- [x] Rung 3 Gen 2 (`2026-12-11-r3-gen2-1.78M` + `2026-12-11-r3-gen2-best-test`): **Held-out `TEST_SEED=42` (10k pairs = 20k games): `53.16% ± 0.57%` (`[52.59%, 53.73%]`, `+10.9σ`), `+6.56 ± 0.97` pts (`[+5.59, +7.52]`, `+13.3σ`) vs Classic HastyBot at `141.6 games/s`; `69.88% (+47.18)` vs Greedy; `50.91% (+1.44 pts, +3.5σ)` vs Gen 1!**
- [x] Leave-preserving offline CRN A/B (`2026-12-11-r3-gen2-1.78M-leavepres`): **VAL 10k `53.39% ± 0.56% (+6.37 ± 0.96)` vs HastyBot (`+0.41 pp / +0.72 pts`, ~`1σ` lean, `-0.64` Hasty score), `70.19% (+47.13)` vs Greedy, `50.14% (+0.48 ± 0.78, +1.2σ` spread) h2h vs uniform Gen 2** -> adopted `PRESERVE_OPP_LEAVE=1` for 8×H100!

## Active — Rung 4 (8×H100 Sprint: `ZeroBerry-AS` + AS-to-Q Flywheel) — COMPLETE

- [x] Execute 8×H100 sprint (`notes/h100-sprint-report.md`): 4.3× H100 CRN throughput optimization (`14.6 -> 63.2 states/s/GPU` + `WORKERS_PER_GPU=2` pipelining -> `600 states/s` aggregate); Phase 1 teacher audit (`K=4, R=64, 4ply<=5` reached **`58.75% ± 1.77% / +16.80 pts`** lower-bound headroom; diagnosed `K=16, R=8` online winner's curse); refreshed `5.0M` replay (`gen0` + fresh neural); 3 iterated `2.0M`-state CRN generations (`GEN=20, 21, 22`, `6.0M` total states); validated `--sq-tile-interaction` (`+3.8σ` WR H2H), confirmed pre-move `4.30M` trunk saturation (`-0.14 pp`, `50.27%` H2H) vs post-move **`ZeroBerry-AS`** scaling (`+1.15 pp / +2.77 pts` from `4L192 -> 6L256`), and built AS→Q distillation.
- [x] Held-out `TEST_SEED=42` (10k pairs = 20k games) Rung 4 milestones:
  - **Track 1 (Single-Pass `ZeroBerry-Q`, `1.78M`, `425.1 g/s`):** **`55.43% ± 0.55%`** (`+10.05 ± 0.95` pts) vs Classic HastyBot, `72.35% (+50.86)` vs Greedy, **`52.80% ± 0.54% (+10.1σ WR, +3.98 pts / +8.9σ spread)`** H2H vs Spark Gen-2 TEST champion!
  - **Track 2 (2-Stage `ZeroBerry-AS`, `4.50M` top-12 reranker, `113.2 g/s`, zero search):** **`57.16% ± 0.55%`** (`+11.35 ± 0.95` pts) vs Classic HastyBot, `72.25% (+51.05)` vs Greedy, **`51.20% ± 0.54% (+4.4σ WR, +0.86 ± 0.86 pts)`** H2H vs Track 1 single-pass!

## Parking Lot — Beyond 57.2% (Next Structural Levers)

- [ ] Wrap MAGPIE's exact pure-rules `bag == 0` endgame solver (`third_party/MAGPIE/src/impl/endgame.c`) for exact endgame labels & `bag == 0` policy-regret diagnostics (Astra #4).
- [ ] Add public 2–4 turn action history + learned zero-prior opponent-rack belief head `P(R_opp | H_t, x_t)` + draw-luck control variate (Astra §11).
- [ ] Re-run concept-emergence probes & disagreement mining on `h100-r4-gen5-1.78M-asdistill` and `h100-r4-gen5-as-6L256`.
- [ ] Distill best teacher net into quantized C NNUE inside MAGPIE's rollouts.
- [ ] Public Eric-Jang-style interactive writeup & playable browser demo.
