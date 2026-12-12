# zeroberry

Zero-prior self-play ZeroBerry + concept-emergence study on NVIDIA DGX Spark (GB10 GPU, 20 Arm64 Grace cores, 128 GB unified memory).

Read [BRIEF.md](BRIEF.md), [TODO.md](TODO.md), and [runs/index.jsonl](runs/index.jsonl) at session start (plus [H100_RUNBOOK.md](H100_RUNBOOK.md) if resuming on an 8×H100 node). Keep this file tight (<150 lines); put deep analyses in `notes/`, not here.

## Repo layout & source of truth

- `runs/index.jsonl`: append-only 1-line-per-run ledger (`run_id`, `rung`, `gen`, `git_sha`, `parent_run`, eval stats, `gpu_hours`, `status`, 1-line `takeaway`). Every real training/eval run appends a row—including rejected ideas and dead ends.
- `runs/<run_id>/`: `config.yaml`, `metrics.jsonl`, `eval.json`, and short `notes.md` (<=50 lines: hypothesis, result, diagnosed cause). Commit `runs/` to git; never commit giant binaries/checkpoints.
- `notes/`: durable deep dives only when warranted (e.g. `notes/rung0-report.md`).
- `artifacts/` (gitignored): `checkpoints/`, `selfplay_data/`, `tmp/`. Put ephemeral agent scratch in `artifacts/tmp/`, never in git.
- `SCRATCHPAD.md` (gitignored): lightweight message relay file where external agents (e.g., Jez's local MacBook agent) can leave messages or thoughts for you. Read it when Jez tells you to, and clear its contents once you're done acting on it.

## Measurement & zero-prior discipline

- **Disjoint immutable seed ranges** (in `zeroberry/eval.py`):
  - **Held-out Test:** `TEST_SEED = 42`, 10,000 pairs (20,000 games). Rung milestones and final tables ONLY—never tune hyperparams or pick checkpoints on test!
  - **Validation Screen:** `VAL_SEED = 100_000`, 2,000 pairs (~±1.2% CI) for fast screening.
  - **Validation Confirm:** `VAL_SEED = 100_000`, 10,000 pairs (~±0.56% CI) for checkpoint promotion.
  - **Training Self-Play:** `seed >= 1_000_000`, strictly disjoint per generation and worker.
- **Canonical evaluator:** All evals run through `scripts/eval_paired.py` (paired seeds, classic HastyBot without PAT/pegadjust/poolshift). Never report unpaired win rates or stitch numbers from incompatible harnesses.
- **Zero-prior hygiene:** Zero-prior models always run with `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`, and a permutation-invariant `Q(s, a)` head verified by unit test. Never feed KLV leave values or move-list indices to the model.
- **Explain the mechanism, not just the number:** When a run regresses or stalls, diagnose why (gradient norms, exchange collapse, blowout saturation, exploration rate, data diversity) and record it in `runs/<id>/notes.md`.

## Compute, W&B & disk policy

- **GPU lock:** Wrap every heavy GPU training/self-play/eval job with `./scripts/gpu_lock.sh <cmd>` so jobs never collide on the GB10.
- **W&B mirroring:** Load the API key from `~/wb-key` at runtime into `WANDB_API_KEY` (project `zeroberry`). **Never print, echo, log, or commit the key.** Always write canonical `runs/<id>/metrics.jsonl` locally alongside W&B.
- **Disk & checkpoints:** Keep all `runs/` metadata/metrics and **milestone checkpoints** per generation (e.g. early/mid/final per gen for Rung 2 concept-emergence probes). Prune intermediate step checkpoints and superseded raw self-play shards automatically to stay tidy.

## Operating modes

- **Interactive mode (default when Jez is chatting):** Ask before launching GPU jobs >5 minutes; answer concisely; explain mechanisms.
- **Overnight / Hillclimb mode (when Jez launches an unattended run):** Keep the Spark GPU productively busy working through `BRIEF.md` / `TODO.md` without blocking to ask for permission. Run smoke checks and unit tests *before* long training jobs; commit clean code and `runs/` logs as each milestone lands; diagnose anomalies; stop cleanly at the rung boundary (`BRIEF.md`) and leave a crisp morning summary.

## Model roles

When Neon is the primary agent:

- **Opus spot-check:** Use the `claude` CLI (`claude -p --model opus --no-session-persistence`) to review substantive changes (C/Python wrapper code, model/loss/eval logic, and experiment conclusions) for accuracy, edge cases, and thoroughness. Chat-only responses don't need a spot-check unless Jez asks.
- **Fable brainstorming:** Use the `claude` CLI (`claude -p --model fable --no-session-persistence`) to generate deeper ideas on complex topics (RL training dynamics, architecture tradeoffs, interpretability probes, diagnosing stalled runs).
- **Astra 6.3 advisor:** Use the `codex` CLI (`codex exec -m gpt-6.3-astra -s read-only -c 'approval_policy="never"' --ephemeral`) as a second independent advisor alongside Fable for strategic critiques, architecture/scaling reviews, and diagnosing training or ceiling bottlenecks.
- **Auth errors:** If the `claude` or `codex` CLI fails because a token needs refreshing (or any other auth error), flag it to Jez rather than silently skipping the check or consultation.
