# zeroberry

Zero-prior self-play Zeroberry + concept-emergence study (developed across NVIDIA DGX Spark GB10 and 8×H100 nodes).

Read [BRIEF.md](BRIEF.md), [TODO.md](TODO.md), and [runs/index.jsonl](runs/index.jsonl) at session start (plus [H100_RUNBOOK.md](H100_RUNBOOK.md) if resuming on an 8×H100 node). Keep this file tight (<150 lines); put deep analyses in `notes/`, not here.

## Repo layout & source of truth

```text
zeroberry/
├── csrc/                           # Thin GPL-3.0 C adapter over MAGPIE (magpie_rl.h/.c, pthread pool, CSR, CRN)
├── zeroberry/
│   ├── _lib.py, env.py, eval.py    # ctypes bindings, VecGameEnv, disjoint-seed paired evaluator
│   ├── models/                     # qnet.py (ZeroBerryQNet), afterstate.py (ZeroBerry-AS), belief.py, policy.py
│   ├── search.py, crn_sim.py       # Online CRN + PEG + exact bag 0/1/2 search & offline CRN rollout generator
│   ├── macondo_bridge.py, gcg_redactor.py  # MacondoZig SIU bridge & strictly zero-leak CUSTOM_BOT GCG redactor
│   ├── train.py, distill.py, replay.py     # Outcome/spatial-aux training, multi-move CRN distillation (DDP), replay
│   └── dashboard.py                # FastAPI + Plotly local experiment dashboard
├── scripts/                        # Setup, data-gen, DDP training, eval_paired.py, eval_vs_macondo.py, HF download
├── runs/                           # Append-only index.jsonl + per-run configs, metrics, evals & notes
├── notes/                          # Agent-facing chronological index (notes/README.md), deep dives & rung reports
├── reports/                        # Human-facing technical reports published to zeroberry.jezng.com/reports/ (see reports/AGENTS.md)
├── tests/                          # Unit tests (C ABI, CSR parity, zero-prior, CRN, afterstate, belief, redactor)
└── artifacts/ & third_party/       # Gitignored checkpoints, weights, selfplay_data, tmp, MAGPIE, Macondo
```

- `runs/index.jsonl`: append-only 1-line-per-run ledger (`run_id`, `rung`, `gen`, `git_sha`, `parent_run`, eval stats, `gpu_hours`, `status`, 1-line `takeaway`). Every real training/eval run appends a row—including rejected ideas and dead ends.
- `runs/<run_id>/`: `config.yaml`, `metrics.jsonl`, `eval.json`, and short `notes.md` (<=50 lines: hypothesis, result, diagnosed cause). Commit `runs/` to git; never commit giant binaries/checkpoints.
- `notes/`: **agent-facing** durable deep dives, methodology logs, ablations, and rung reports storing full technical context (e.g. `notes/rung7-report.md`).
- `reports/`: **human-facing** technical reports built with Astro and published to `zeroberry.jezng.com/reports/` (see [reports/AGENTS.md](reports/AGENTS.md)). Draft reports can be committed freely to `master` and remain unpublished until marked `published: true` in `reports/src/data/reports.ts`.
- `artifacts/` (gitignored): `checkpoints/`, `weights/`, `selfplay_data/`, `tmp/`. Put ephemeral agent scratch in `artifacts/tmp/`, never in git.
- `SCRATCHPAD.md` (gitignored): lightweight message relay file where external agents (e.g., Jez's local MacBook agent) can leave messages or thoughts for you. Read it when Jez tells you to, and clear its contents once you're done acting on it.
- **Git workflow:** Prefer rebasing (`git pull --rebase` / `git rebase`) over merge commits to keep history linear.
- **Writing `README.md`:** Write `README.md` for human readers without prior context — optimize for "what will an outside reader take away?", not internal process, caveats, or implementation minutiae. Keep tables and prose tight and high-signal (matching the Headline Results section), avoid duplicating detailed breakdowns from `notes/`, and make sure `notes/` is self-contained with all deep methodology, ablations, memory/flag details, and future-work notes rather than leaving information only in `README.md`.

## Training & scaling workflow

- **Rung 1–2 (outcome + spatial-aux self-play):** `scripts/generate_selfplay.py` → `scripts/train_rung1.py`.
- **Rung 3+ (CRN distillation flywheel):** `scripts/launch_multi_gpu_gen.sh` / `scripts/generate_sim_distill.py` (disjoint `seed >= 1_000_000`) → `torchrun --nproc_per_node=8 scripts/train_distill.py` (supports `ZeroBerryQNet`, `ZeroBerryASNet` with `--use-playable-cs`, replay co-training, and `--compile`).
- **Belief network:** `scripts/generate_belief_data.py` → `scripts/train_belief.py` (always pair each belief checkpoint with its exact training observer Q via `--belief-observer-q`).
- **Search calibration:** `scripts/calibrate_search_tau.py` estimates unbiased split-half $\hat\tau(b)$ directly from self-play (never hand-pick phase scalars).
- **8×H100 sprint details & Dropbox sync:** See [H100_RUNBOOK.md](H100_RUNBOOK.md) (`scripts/bootstrap_h100.sh`, `scripts/sync_dropbox.sh`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

## Measurement & zero-prior discipline

- **Disjoint immutable seed ranges** (in `zeroberry/eval.py`):
  - **Held-out Test:** `TEST_SEED = 42`, 10,000 pairs (20,000 games). Rung milestones and final tables ONLY—never tune hyperparams or pick checkpoints on test!
  - **Validation Screen:** `VAL_SEED = 100_000`, 2,000 pairs (~±1.2% CI) for fast screening.
  - **Validation Confirm:** `VAL_SEED = 100_000`, 10,000 pairs (~±0.56% CI) for checkpoint promotion.
  - **Training Self-Play:** `seed >= 1_000_000`, strictly disjoint per generation and worker.
- **Canonical evaluator:** All evals run through `scripts/eval_paired.py` (paired seeds, classic HastyBot without PAT/pegadjust/poolshift). Never report unpaired win rates or stitch numbers from incompatible harnesses.
- **Zero-prior hygiene:** Zero-prior models always run with `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`, and a permutation-invariant `Q(s, a)` head verified by unit test. Never feed KLV leave values or move-list indices to the model.
- **Explain the mechanism, not just the number:** When a run regresses or stalls, diagnose why (gradient norms, exchange collapse, blowout saturation, exploration rate, data diversity) and record it in `runs/<id>/notes.md`.
- **Bitter-lesson / anti-eyeballing discipline:** Do **not** invent *a priori* heuristics, magic constants, or eyeballed weighting/curve-fitting formulas (e.g., picking `(b+2)^4` regression weights or hand-tuned phase/pruning thresholds by eyeballing a few summary points). Needing an arbitrary eyeballed tweak to make a formula behave is a **red flag** that the underlying functional form, unit scaling, or statistical model itself is misspecified—stop and diagnose the model (and measure held-out goodness-of-fit / CV) rather than patching it with ad-hoc constants. Never bundle unablated non-neutral training/eval hyperparameters (`dropout > 0`, `loss_weight != 1.0`, `scale != 1.0`) without an isolated neutral control.

## Compute, W&B & disk policy

- **GPU lock:** Wrap every heavy GPU training/self-play/eval job with `./scripts/gpu_lock.sh <cmd>` so jobs never collide on the GB10.
- **W&B mirroring:** Load the API key from `~/wb-key` at runtime into `WANDB_API_KEY` (project `zeroberry`). **Never print, echo, log, or commit the key.** Always write canonical `runs/<id>/metrics.jsonl` locally alongside W&B.
- **Disk & checkpoints:** Keep all `runs/` metadata/metrics and **milestone checkpoints** per generation (e.g. early/mid/final per gen for Rung 2 concept-emergence probes). Prune intermediate step checkpoints and superseded raw self-play shards automatically to stay tidy.

## Operating modes

- **Interactive mode (default when Jez is chatting):** Ask before launching GPU jobs >5 minutes; answer concisely; explain mechanisms. **Never silently descope** a request — if a requirement seems impractical (latency, memory, size, etc.), state the concrete constraint and get Jez's explicit agreement before simplifying.
- **Overnight / Hillclimb mode (when Jez launches an unattended run):** Keep the Spark GPU productively busy working through `BRIEF.md` / `TODO.md` without blocking to ask for permission. Run smoke checks and unit tests *before* long training jobs; commit clean code and `runs/` logs as each milestone lands; diagnose anomalies; stop cleanly at the rung boundary (`BRIEF.md`) and leave a crisp morning summary.

## Model roles

When Neon is the primary agent:

- **Opus spot-check:** Use the `claude` CLI (`claude -p --model opus --effort high --no-session-persistence`) to review substantive changes (C/Python wrapper code, model/loss/eval logic, and experiment conclusions) for accuracy, edge cases, and thoroughness. Chat-only responses don't need a spot-check unless Jez asks.
- **Fable brainstorming:** Use the `claude` CLI (`claude -p --model fable --effort high --no-session-persistence`) to generate deeper ideas on complex topics (RL training dynamics, architecture tradeoffs, interpretability probes, diagnosing stalled runs).
- **Astra 6.3 advisor:** Use the `codex` CLI (`codex exec -m gpt-6.3-astra -c 'model_reasoning_effort="high"' -s read-only -c 'approval_policy="never"' --ephemeral`) as a second independent advisor alongside Fable for strategic critiques, architecture/scaling reviews, and diagnosing training or ceiling bottlenecks.
- **Lead consultations with first-principles motivation, not just pre-baked options:** Separate **problem brainstorming** from **pre-launch statistical audits**. Whenever consulting Fable or Astra on a stuck problem, failure mode, or new direction, state the underlying goal and failure mechanism first (*why* the current model family fails in principle) *before* presenting specific candidate ideas, and explicitly invite them to challenge the framing or propose cleaner alternative formulations—don't just hand them Option A/B/C to audit.
- **Pre-launch anti-eyeballing audit check:** Run the anti-eyeballing check with Fable/Astra **before** launching non-trivial training or hyperparameter-tuning runs (not just post-hoc), and on every Opus/Fable/Astra spot-check or design review explicitly ask them to hunt for *a priori* guesses, magic constants, bundled unablated hyperparameters, eyeballed weighting/curve-fitting choices, unit mismatches, or unverified parametric assumptions that should instead be derived from the sampling model or validated with held-out CV/ablations.
- **Auth errors:** If the `claude` or `codex` CLI fails because a token needs refreshing (or any other auth error), flag it to Jez rather than silently skipping the check or consultation.
