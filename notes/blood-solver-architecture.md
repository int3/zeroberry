# Clean-Sheet Blood Solver Architecture (Fable + Astra 6.3 Synthesis)

**Core Conclusion (Unanimous from Fable & Astra 6.3):** Do **not** blindly port MAGPIE's search stack, and do **not** prematurely micro-optimize the scalar kernel — **redesign the outer shape, search primitive, and sharing scope** around ZeroBerry's actual workload.

---

## 1. Why ZeroBerry's Workload Differs Fundamentally from MAGPIE's

MAGPIE's architecture evolved path-dependently for **one human-queried position at a time**, optimizing **exact spread margin** on CPU without a neural evaluator. ZeroBerry's workload is structurally different in four ways:
1. **WDL-only primary objective:** ZeroBerry cares about Win/Draw/Loss (`cur_lead + Δ* > 0`, `== 0`, `< 0`), not `+47` vs `+45` (exact spread is only needed for tie-breaks or parity verification).
2. **Multi-world shared-board families:** At `bag == 1` (`≤8` worlds) and `bag == 2` (`≤36` worlds), all worlds after candidate `a` share the **exact same post-move board, cross-sets, and anchors** — only the split of unseen tiles between the two racks changes. All 36 unordered `bag == 2` worlds fit in a single `u64` bitmask!
3. **Co-designed with a fast GPU neural evaluator (`ZeroBerryEG0Net`):** Predicts the exact same score-invariant quantity `Δ*` (`80.7%` pivotal acc, `0.83%` regret at 1-ply, `~25k` boards/s on H100).
4. **Massively batched across 64–1,024 parallel rollout slots on 224 CPUs** (not single-position ABDADA multi-threading).

### Keep vs. Throw Away

| Keep (Timeless Fundamentals) | Throw Away (Single-Position Spread Artifacts) |
|---|---|
| GADDAG + incremental cross-sets & anchors on make/unmake | Full-window PVS + aspiration windows as the primary WDL driver |
| Zobrist TT storing bounds + witness move (generation-salted, never `memset`) | Per-call 4 MiB TT resets & per-call pruned-GADDAG rebuilds (`41%` of `bud=500` wall time!) |
| Null-window cutoffs & witness-move-first ordering (skip movegen on TT cut!) | Depth-based iterative deepening for WDL (`1.85×` extra movegens without PV ordering) |
| Exact game-rule shortcuts (immediate going-out `2×opp_rack`, 6-zeros, forced pass) | Single-position ABDADA within-tree threading (parallelize across cells/roots instead!) |
| Zero-alloc arenas, deterministic `MovegenBudget`, honest `is_exact` / proven bounds | Interactive PV display callbacks, timers, static rack-point leaves, greedy playouts, KLV2 |

---

## 2. Five Clean-Sheet Architectural Pillars

### Pillar 1: One Primitive — Score-Invariant Threshold Proof `prove_ge(pos, θ, budget) → [lo, hi]`
- Define `Δ*(B, R, O, c)` as the exact optimal future spread swing from the mover's perspective (identical to `ZeroBerryEG0Net`'s target!).
- Primary primitive tests `Δ* >= θ` via a single null-window search (verified mathematically by Astra against full minimax across `81,000` synthetic trees):
  - **WDL:** One test at `θ = 1 - cur_lead` (can we win?). Only if that fails, test `θ = -cur_lead` (can we draw?).
  - **Exact spread (tie-breaks / MAGPIE parity):** MTD(f) over the *exact same primitive*, seeded by `ZeroBerryEG0Net`'s median `Δ`!
  - Eliminates PVS and aspiration windows from the WDL hot path completely.

### Pillar 2: Lead-Independent 2-Bound TT Scoped to the Root Group
- Keyed on `(board, both_racks, side_to_move, consec_zeros)`; stores `[lower_delta, upper_delta, witness_move, generation]` on `Δ*` (never WDL flags!).
- Because Scrabble endgames are a DAG (the board only grows and `consec_zeros` is in the key), numeric `[lo, hi]` bounds on `Δ*` are **valid for ANY threshold `θ` from ANY candidate, world, or path**.
- Scoped to the **root group** (persistent worker state across all candidates × worlds of a root — zero per-call `memset`!).

### Pillar 3: Unit of Work = Root Group (`CandidateFamily` + \*-Minimax Elimination)
- Instead of `for cand: for world: solve_endgame()`, pass the entire `(M candidates × W worlds, weights p_w)` family to Blood.
- Maintain exact `[L_a, U_a]` marginalized WP bounds per candidate (including partial proofs: even ruling out a win `u_w <= 0.5` while draw remains possible tightens `U_a`!).
- **Proving a loss takes 1 opponent refutation; proving a win takes all replies failing** → refute challengers first, spend expensive proofs only on contenders, and make cells **suspendable by effort budget** (TT preserves progress so 1 straggler never stalls a batch!).

### Pillar 4: Shared-Board `u64`-Masked Superset Movegen (and Line Play-Table Cache)
- After candidate `a`, every world's opponent rack is `U - D_w`. Precompute `has_count[letter][count] -> u64` over all `≤36` worlds.
- **One GADDAG traversal** over the shared post-move board intersects `next_worlds = cur_worlds & has_count[letter][used]` (pruning when `== 0`), emitting `SharedMove { placement, score, legal_worlds: u64 }`.
  - On `bag == 2` (9 distinct unseen tiles, 36 worlds), a 1-tile reply is shared across **28/36 worlds**, a 2-tile reply across **21/36**, a 3-tile reply across **15/36**!
  - Whenever reply `r` refutes candidate `a` in world `w`, immediately try `r` first as a refutation witness in all sibling worlds in `r.legal_worlds`!
- **Speculative Phase 2 upgrade (Fable):** Cache plays per `(line_state_hash, player)` — since future endgame plays on an untouched row/col are a subset of root-rack plays, node expansion becomes a SIMD packed-nibble containment filter (`simd<T,N>`), running GADDAG only on the 1–2 lines touched by a move (giving cross-ply, cross-world, AND cross-candidate sharing simultaneously!).

### Pillar 5: Two-Layer CPU/GPU Co-Design (Zero GPU Inside the Blood Hot Loop)
- **Layer A (outer controller):** Shallow public/multi-world tree (1–3 plies) batching frontier boards to `ZeroBerryEG0Net` in ONE GPU call for candidate/world ordering, calibrated `P(win)` on unproven cells, and neural-guided proof scheduling.
- **Layer B (Blood scalar kernel):** Pure `prove_ge(pos, θ, budget)` with zero GPU calls in the hot loop.
- **Label flywheel:** Every proven bound `Δ* >= θ` or `Δ* < θ` yields an exact interval-censored training target for `ZeroBerryEG0Net`'s 361-bin `Δ` head!

---

## 3. Staged Roadmap (Measure Before Building!)

1. **Phase 0 — Workload Telemetry & Frozen ZeroBerry Benchmark Trace (no search rewrites yet):**
   - Replace the MAGPIE-filtered 183-pos suite as the optimization yardstick with a frozen **ZeroBerry production trace** (actual `bag == 0/1/2` roots + inner rollouts with real score margins, plus outlier tail).
   - Measure exact time split (`T_setup + T_geometry + T_gen + T_search + T_sched`), per-cell cost tail, line-state recurrence (gates line play-table cache!), and sibling-world refutation overlap.
2. **Phase 1 — Threshold WDL Kernel & Right API (`prove_ge`, 2-Bound TT, Incremental Cross-Sets):**
   - Build `prove_ge`, lead-independent `[lo, hi]` TT, TT-witness-first cutoff (skip movegen when witness refutes!), incremental cross-sets, reusable worker handle, and MTD(f) spread mode.
   - Gate: `183/183` exact spread parity via MTD(f) + `100%` WDL-sign parity on ZeroBerry trace; throughput matches or beats `mrl_vec_solve_endgame_v2`.
   - Immediate win: **MIT drop-in replacement for MAGPIE on `bag == 0` roots and per-cell `bag 1/2` solving**.
3. **Phase 2 — Shared-Board Multi-World PEG Solver (`u64` Masks + \*-Minimax Elimination):**
   - Build `CandidateFamily`, `u64`-masked superset movegen, sibling-world refutation sharing, suspendable effort-budgeted cells, exact `[L_a, U_a]` elimination (plus line play-table cache if Phase 0 justifies it).
   - Gate: exact argmax & `[L_a, U_a]` parity against brute-force Phase 1; measure exact root-decision latency & exact-proof rate vs MAGPIE.
4. **Phase 3 — Neural-Guided Proof Scheduling & Frontier Search:**
   - Wire `ZeroBerryEG0Net` priors into Phase 2 cell scheduling + selective exact verification + interval-censored label generation; gate strictly at matched wall-clock latency against our `eg4`/`eg10` 1-ply baselines.
