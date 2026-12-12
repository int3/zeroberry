# ZeroBerry Active Brief — Rung 5 (Weekend 8×H100 Sprint)

> **Status:** Rungs 0–4 are complete (`55.43%` single-pass `ZeroBerry-Q` and `57.16%` zero-search 2-stage `ZeroBerry-AS` vs Classic HastyBot on held-out `TEST_SEED=42`).  
> **Chronological record:** See [notes/README.md](notes/README.md) (archived Rung 1 brief moved to [notes/rung1-brief.md](notes/rung1-brief.md); completed Rung 4 report in [notes/h100-sprint-report.md](notes/h100-sprint-report.md)).  
> **Full Rung 5 plan:** See [notes/roadmap.md](notes/roadmap.md).

---

## Current Mission (2026-12-12 – 12-14, 8×H100 Node)

**Goal:** Beat **`macondo-tf`** (`58.42%` vs HastyBot) and challenge/beat **Macondo's Monte Carlo sim bots** (`2-ply` `58.62%`, `5-ply` `62.80%`, `SIMMING_INFER_BOT`) given a **fixed compute and/or wall-clock time budget**, while remaining **100% zero-prior** (zero KLV2 leaves, zero static-equity prefilter, zero hand-crafted strategy heuristics). Single-pass inference is **not** a hard restriction — report both no-search and matched-budget search tracks clearly.

## Ordered Milestones

1. **Phase A — External Engine Harness & Baselines:** Set up Macondo `v1.0.2` (`macondo-zig` SIU + `macondo-tf` / `macondo-tf-selfplay` ONNX on H100 via local KServe v2 GPU server), build paired-seed H2H harness (`scripts/eval_vs_macondo.py`), and rank our Rung 4 champions against `macondo-tf` and Macondo's sim ladder with ms/move timing.
2. **Phase B — Pure-Rules Exact Endgame + Online `ZeroBerry-AS` Search:** Wrap `third_party/MAGPIE/src/impl/endgame.c` (`bag == 0` exact solver) and implement adaptive 2-stage CRN search wrapping `ZeroBerry-AS` with tunable ms/move budgets.
3. **Phase C — Systems Speedups:** Pinned-memory C→GPU H2D transfers, 8-GPU sharded evaluation, full-game `WORKERS_PER_GPU=4` validation, and CUDA graphs for fixed-shape `ZeroBerry-AS` batches.
4. **Phase D — Algorithmic Upgrades & Gen 6–8 Self-Play:** Draw-luck control variate, public move history + learned zero-prior opponent-rack belief `P(R_opp | H_t, x_t)`, deeper `ZeroBerry-AS` scaling (`8L–12L d=256`), and AS→Q distillation.
5. **Final `TEST_SEED=42` Milestone Evaluation, Opus Audit & Dropbox Backup:** Run held-out `10,000`-pair evaluations, sync all milestone checkpoints via `scripts/sync_dropbox.sh`, and push `runs/` + reports to `origin/main`.
