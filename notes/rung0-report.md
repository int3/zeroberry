# Rung 0 Verification & Benchmark Report

**Hardware:** NVIDIA DGX Spark — 20 Arm64 Grace CPU cores, 128 GB unified memory, Ubuntu 24.04 (`aarch64`), GCC 13.3.0, Python 3.12.15 (`.venv` via `uv`), NumPy 2.5.5.  
**MAGPIE Pin:** `jvc56/MAGPIE` commit `b94dae95185115f9bd700f418e494b947eef3eba` (`NWL23.kwg`, `NWL23.klv2`, `NWL23.wmp`; `NWL23.rit` skipped by default while `use_rit` remains wired in the API).

---

## 1. C ABI & Tensor Layouts

Shared library: `build/libmagpie_rl.so` (~905 KB), compiled with `-O3 -flto=auto -march=native -DNDEBUG -fPIC -DBOARD_DIM=15 -DRACK_SIZE=7` directly against `third_party/MAGPIE/libmagpie_core.a` (zero string parsing in the RL loop).

### Public C ABI (`csrc/magpie_rl.h`)

| Group | Functions |
|---|---|
| Context & metadata | `mrl_ctx_create`, `mrl_ctx_destroy`, `mrl_ctx_get_board_layout`, `mrl_ctx_get_letter_dist`, `mrl_xoshiro_seeds` |
| Single-game | `mrl_game_create`, `mrl_game_destroy`, `mrl_game_reset_paired`, `mrl_game_get_obs`, `mrl_game_gen_moves`, `mrl_game_copy_moves`, `mrl_game_play_move_idx`, `mrl_game_play_greedy`, `mrl_game_play_hasty`, `mrl_game_get_scores`, `mrl_game_get_rack`, `mrl_game_get_move_list_capacity`, `mrl_game_format_move` |
| C-batched `VecGameEnv` | `mrl_vec_create`, `mrl_vec_destroy`, `mrl_vec_reset_paired`, `mrl_vec_play_policy`, `mrl_vec_step_obs_gen`, `mrl_vec_copy_moves`, `mrl_vec_get_scores` |
| Pure-C paired match runner | `mrl_run_paired_match` |

### Static Metadata (cached once on `GameContext`)

| Field | Shape | Dtype | Semantics |
|---|---|---|---|
| `letter_mult` | `(15, 15)` | `uint8` | `1`, `2` (DL), `3` (TL) |
| `word_mult` | `(15, 15)` | `uint8` | `1`, `2` (DW incl. center `(7,7)`), `3` (TW) |
| `bonus_raw` | `(15, 15)` | `uint8` | MAGPIE `BonusSquare.raw` (`0x11`, `0x12`, `0x13`, `0x21`, `0x31`) |
| `tile_counts` | `(27,)` | `uint8` | Standard English 100-tile bag (`0`=blank, `1..26`=A–Z) |
| `tile_scores` | `(27,)` | `int32` | Tile face values (`0` for blank, `1..10` for A–Z) |

### Pre-Move Observation Arrays (`ObsView` / `MRLObsBuffers`)

For `CrosswordGame`, leading batch dim `B` is omitted; for `VecGameEnv`, leading dim is `B`.

| Field | Shape | Dtype | Semantics |
|---|---|---|---|
| `board_tiles` | `(B, 15, 15)` | `uint8` | `0`=empty, `1..26`=A–Z (blank bit stripped) |
| `board_is_blank` | `(B, 15, 15)` | `uint8` | `1` iff occupied square holds a played blank |
| `cross_sets` | `(B, 15, 15, 2)` | `uint64` | Empty squares: bits `1..26` = legal letters A–Z, bit `0` = blank indicator (`1` iff any bit `1..26` set); `0` on occupied squares. `dir=0` constrains horizontal plays (vertical cross-words), `dir=1` constrains vertical plays (horizontal cross-words). Upper bits `>=27` masked to `0`. |
| `cross_scores` | `(B, 15, 15, 2)` | `int32` | Perpendicular cross-word points (`0` on occupied squares) |
| `anchors` | `(B, 15, 15, 2)` | `uint8` | MAGPIE anchor flags (`0`/`1`) per direction |
| `my_rack` | `(B, 27)` | `uint8` | Current player's rack tile counts (`0`=blank, `1..26`=A–Z) |
| `unseen_counts` | `(B, 27)` | `uint8` | `bag + opponent_rack` counts (strictly public info; never leaks opponent rack) |
| `scalars` | `(B, 10)` | `int32` | `[my_score, opp_score, bag_size, opp_rack_size, consecutive_scoreless, turn_number, player_on_turn, starting_player, game_over, end_reason]` |

> **Terminal score note:** When `game_over == 1`, `player_on_turn` may be either seat. Always read final rewards via `get_scores()` with known seat indices rather than `scalars[MY_SCORE/OPP_SCORE]`.

### All-Legal-Moves Arrays (`MovesView` / `MRLMoveBuffers`)

Generated via `MOVE_RECORD_ALL` with automatic internal `MoveList` doubling (`count < capacity` guard — zero silent evictions) and automatic Python buffer growth + `copy_moves` retry on `MRL_ERR_CAPACITY`.

| Field | Shape | Dtype | Semantics |
|---|---|---|---|
| `move_type` | `(B, M)` | `uint8` | `0`=tile placement, `1`=exchange, `2`=pass |
| `row`, `col`, `dir` | `(B, M)` | `uint8` | Start coordinates & direction (`0`=H, `1`=V); `0` for exchange/pass |
| `tiles_length` | `(B, M)` | `uint8` | Word span length for placement, `tiles_played` for exchange, `0` for pass |
| `tiles_played` | `(B, M)` | `uint8` | Number of tiles drawn from rack (`0` for pass) |
| `tiles` | `(B, M, 15)` | `uint8` | Placement: `0`=played-through, `1..26`=placed letter (blank bit stripped). Exchange: `0`=blank, `1..26`=exchanged letter (ascending). Pass: all `0`. |
| `tile_is_blank` | `(B, M, 15)` | `uint8` | `1` iff `tiles[k]` is a played blank (placement) or exchanged blank (exchange) |
| `score` | `(B, M)` | `int32` | Exact integer move score (points; includes +50 bingo bonus) |
| `leave_counts` | `(B, M, 27)` | `uint8` | Remaining rack counts after the move |
| `is_bingo` | `(B, M)` | `uint8` | `1` iff placement using all 7 rack tiles |
| `static_equity` *(opt.)* | `(B, M)` | `float32` | Diagnostic only (`include_diagnostics=True`); `-inf` for pass. Never allocated or fed to zero-prior models. |
| `klv_leave_value` *(opt.)* | `(B, M)` | `float32` | Diagnostic only (`include_diagnostics=True`); pure KLV leave value in points. |

---

## 2. Verified Baselines & Ground-Truth CLI Cross-Check

All matches disable MAGPIE's PAT, pre-endgame adjustments, pool-shift, and opening book (`-pat none -pegadjust none -poolshift 0 -book false`) so HastyBot matches classic static equity (`score + KLV2`).

### Exact Cross-Check vs. Native MAGPIE CLI (`seed=42`, paired seeds)

| Match | Pairs (Games) | Player 0 Win Rate (95% Paired CI) | W / L / D | Pairs 2-0 / 1-1 / 0-2 / W-D or L-D | Mean Spread / Game (95% Paired CI) | Mean Scores | Total Turns | CLI Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **HastyBot vs. Greedy** | 5,000 (10,000) | **66.95% ± 0.78%** `[66.17%, 67.73%]` | 6,680 / 3,290 / 30 | 1,917 / 2,822 / 231 / 30 | **+41.21 ± 1.45** `[+39.76, +42.66]` | 444.49 vs 403.28 | 236,784 | **Exact match** |
| **HastyBot vs. Greedy** | 10,000 (20,000) | **66.80% ± 0.56%** `[66.24%, 67.36%]` | 13,329 / 6,608 / 63 | 3,865 / 5,552 / 520 / 63 | **+41.32 ± 1.03** `[+40.29, +42.35]` | 444.47 vs 403.15 | 473,508 | **Exact match** |
| **Greedy vs. HastyBot** *(mirror of 10k pairs above)* | 10,000 (20,000) | **33.20% ± 0.56%** `[32.64%, 33.76%]` | 6,608 / 13,329 / 63 | 520 / 5,552 / 3,865 / 63 | **-41.32 ± 1.03** `[-42.35, -40.29]` | 403.15 vs 444.47 | 473,508 | **Exact match** |
| **Greedy vs. Greedy** | 5,000 (10,000) | **50.00% ± 0.00%** `[50.00%, 50.00%]` | 4,980 / 4,980 / 40 | 0 / 5,000 / 0 / 0 | **0.00 ± 0.00** | 410.97 vs 410.97 | 248,054 | Symmetry exact |

*Note:* Both the 5,000-pair (10,000-game) and 10,000-pair (20,000-game) `HastyBot vs. Greedy` runs matched `./third_party/MAGPIE/bin/magpie` `autoplay` bit-for-bit on game count, turn count, win/loss/tie counts, mean scores, and mirrored-pair spread + SE (the `Greedy vs. HastyBot` row is the exact mirror of the 10k-pair run).

---

## 3. DGX Spark Throughput Benchmarks

### Pure-C & Native CLI Throughput (NWL23, `use_wmp=True`, `use_rit=False`)

| Benchmark | Threads | MoveGen Mode | Games | Elapsed | Games / sec | Turns / sec |
|---|---:|---|---:|---:|---:|---:|
| MAGPIE CLI `autoplay` (`HastyBot vs. Greedy`, incl. startup & file load) | 20 | `BEST` | 10,000 | 0.48s | 20,807 | 492,681 |
| MAGPIE CLI `autoplay` (`HastyBot vs. Greedy`, incl. startup & file load) | 20 | `BEST` | 20,000 | 0.87s | 23,055 | 545,845 |
| Pure-C wrapper `HastyBot vs. Greedy` | 1 | `BEST` | 1,000 | 0.58s | 1,728 | 40,650 |
| Pure-C wrapper `HastyBot vs. Greedy` | 20 | `BEST` | 20,000 | 0.76s | **26,460** | **626,443** |
| Pure-C wrapper `Greedy vs. Greedy` | 1 | `BEST` | 1,000 | 0.54s | 1,851 | 45,784 |
| Pure-C wrapper `Greedy vs. Greedy` | 20 | `BEST` | 10,000 | 0.36s | **27,399** | **679,649** |
| Pure-C wrapper `HastyBot vs. Greedy` | 20 | `ALL` | 2,000 | 0.53s | 3,797 | 89,589 |

### Python-in-the-Loop C-Batched `VecGameEnv` Throughput (Full Obs + ALL Legal Moves into NumPy, 20 Threads, 1,024 Games, `sort_moves=False`)

| Config | Batch `B` | Python Policy | Games / sec | Turns / sec | C Time | Python Time |
|---|---:|---|---:|---:|---:|---:|
| `WMP=True` | 64 | Vectorized NumPy Greedy | 898 | 22,199 | 0.96s | 0.15s |
| `WMP=True` | 256 | Vectorized NumPy Greedy | **1,114** | **27,527** | 0.65s | 0.20s |
| `WMP=True` | 512 | Vectorized NumPy Greedy | 1,093 | 27,018 | 0.55s | 0.25s |
| `WMP=True` | 256 | Uniform Random | 1,042 | **62,781** | 0.89s | 0.02s |
| `WMP=False` | 256 | Vectorized NumPy Greedy | 878 | 21,889 | 0.87s | 0.20s |
| `WMP=False` | 256 | Uniform Random | 799 | 48,075 | 1.17s | 0.02s |

**Takeaways:**
- `use_wmp=True` gives a **+27% to +30% speedup** even under exhaustive `MOVE_RECORD_ALL` (and passes exact set-equality parity tests against `use_wmp=False`).
- At `B=256`, the C-batched `VecGameEnv` delivers **27.5k turns/sec** (~1,114 games/sec at ~25 turns/game) with vectorized NumPy Greedy and **62.8k turns/sec** (~1,042 games/sec at ~60 turns/game, mostly cheaper short/random plays) with uniform random — ~2.4–5.4B turns/day ceiling on CPU alone, leaving wide headroom for GB10 GPU training batches in Rung 1.

---

## 4. Verification Summary & Gotchas Caught

- **Test suite (`pytest`):** 21/21 tests passing in ~1.5s (`tests/test_wrapper.py`, `tests/test_vec_env.py`, `tests/test_eval.py`) covering paired-seed determinism & seat-swap symmetry, `Greedy vs. Greedy` exact 50% / 0 spread, tile conservation & zero opponent-rack leakage, `WMP=True` vs `WMP=False` and `ALL` vs `BEST` parity, exchanges (`bag >= 7` vs `< 7`) & pass, blanks & bingos, 6 consecutive scoreless turns, going-out `2×` opponent rack scoring, `MoveList` & buffer capacity guards, `VecGameEnv` multi-threaded parity & atomic validation, and MAGPIE CLI `autoplay` cross-check; `ruff check` clean and zero warnings in `csrc/`.
- **Upstream MAGPIE gotcha caught by tests:** MAGPIE's `get_leave_for_move()` skips `letter == PLAYED_THROUGH_MARKER` (`0`) without checking `move_type == GAME_EVENT_TILE_PLACEMENT_MOVE`, which silently fails to subtract blank tiles (`BLANK_MACHINE_LETTER == 0`) on exchange moves. Our wrapper implements `compute_leave_for_move()` directly and verifies `leave_counts + exchanged == my_rack` across all exchange subsets including blanks.
- **MoveGen `target_equity` gotcha handled:** Every `MoveGenArgs` sets `.target_equity = EQUITY_MAX_VALUE` and `.disable_pat = true` so MAGPIE's inference threshold early-exit and PAT defense terms are never triggered.
- **Opus spot-check hardening applied:**
  - Compile-time `_Static_assert` checks against MAGPIE's `BOARD_DIM`, `RACK_SIZE`, `MAX_ALPHABET_SIZE`, `MOVE_MAX_TILES`, and `GAME_END_REASON_*`.
  - Atomic pre-validation of all batched `move_indices` before mutating any env in `mrl_vec_step_obs_gen`.
  - Full-batch refill (`env_mask=None`) on `MRL_ERR_CAPACITY` regrowth so masked-out envs never lose their move lists.
  - `GameContext` tracks and auto-closes open `CrosswordGame`/`VecGameEnv` children before `mrl_ctx_destroy` to prevent use-after-free.
  - PID/fork guard, concurrent-caller busy guard, and global worker thread ceiling (`384 < MAX_THREADS=512`) so MAGPIE's TLS `MoveGen` pool can never abort Python.

---

## 5. Open Design Questions to Settle Before Rung 1

1. **Padded `(B, M, ...)` vs. flat CSR ragged move buffers:** Currently `VecGameEnv` writes into padded `(B, M, ...)` NumPy arrays (`68` bytes/move core, `76` with diagnostics; e.g., `B=256, M=4096` ≈ 71 MB, `B=1024, M=4096` ≈ 285 MB; if one blank-heavy rack hits `M=8192`, the whole batch grows to `8192`). For Rung 1's encode-once `Q(s, a)` on GB10 GPU, do we want to keep padded `(B, M)` (simpler indexing, slice to `num_moves.max()` before H2D copy) or add a flat CSR/offset-indexed move buffer mode (`total_moves` + `move_offsets[B+1]`) to minimize host→GPU transfer and avoid wasted padding?
2. **Rollout buffer copy semantics:** `ObsView` and `MovesView` are zero-copy live views overwritten on the next step. For Rung 1 trajectories, we should store compact move encodings (e.g., only the chosen move + top/sampled moves or per-step obs + scalar reward/WDL targets) rather than copying all `N` legal moves into the replay buffer unless needed for off-policy Q-learning.
3. **Train / Validation / Test seed ranges:** Reserve disjoint seed ranges before starting Rung 1 so checkpoint selection never overfits to the final evaluation set (e.g., `seed=42` / `0..9,999` reserved strictly for held-out test, a separate `val_seed` for checkpoint selection, and random/disjoint seeds for self-play training).
4. **Move ordering & zero-prior hygiene:** Always run Rung 1 self-play with `sort_moves=False`, `sort_by_equity=False`, `include_diagnostics=False`, and a permutation-invariant `Q(s, a)` head (never feeding move index as a feature, since MAGPIE's unsorted `MOVE_RECORD_ALL` array is still a min-heap ordered by score).
5. **Optional `NWL23.rit` (~1.9 GB):** Pure-C `HastyBot vs. Greedy` already runs at **26,460 games/s** on 20 cores without `.rit`, so `.rit` is unnecessary unless we later run massive HastyBot rollouts.
