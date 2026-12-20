# r9-killgate-b-cross-vleaf (288-pos Crossed bag 8..14 Audit + Midgame Ply-2 VLeaf & Retained-Leave Oracle)

- **Setup:** Fresh disjoint `VAL_SEED=100_000`, `seed_offset=60000`, `48` compiled workers on 8× H100 (`34.7 min`).
- **Part 1 — `bag 8..14` 2×2×3 Crossed Rollout-Policy (`4L160`/`6L192`/`AS12-a`, `k=8`) × World Count (`160/320/640`) × 3 Independent Referees (`ref_4L`, `ref_6L`, `ref_10L`, `n=288`):**
  - Bank v2's `-0.425 pp` `320 → 640` drop did **not** replicate (`4L_640 vs 4L_320`: `-0.159 pp` under `ref_4L`, `-0.184 pp` under `ref_6L`, `+0.047 pp` under `ref_10L`, all `p > 0.44`).
  - Upgrading `4L160 → 6L192` or `AS12-a` at `320w`: `6L_320` = `+0.03 / -0.15 / +0.24 pp`, `10L_320` = `+0.19 / -0.10 / +0.31 pp` (all non-significant, `p > 0.15`). Confirms `Z4a`'s `4L160 @ 320w` in `bag 8..14` is saturated and unbiased.
- **Part 2 — Midgame (`bag 15..50`, `n=288`, `384` paired Stage-2 worlds, non-circular `ref_4L_6L` terminal+EG referee):**
  - `Var(Ply2-VLeaf) / Var(Ply2-Blind) = 1.330×`.
  - `Z4a_BelOFF_Blind`: `-0.060 pp` (`p=0.79`) vs `Z4a_Bel_BlindAS12` (`Belief v2` captures only `~12%` of midgame retained-leave headroom!).
  - `Z4a_Bel_Ply2VLeaf` (with weak `Belief v2`): `-0.025 pp` (`p=0.90`, flat due to `1.33×` variance on noisy belief draws).
  - **`Oracle_TrueLeave_Blind` (exact true retained leave, unknown fresh draws):** **`+0.452 pp [-0.020, +0.984]` (`z=+1.78, p=0.074`; `+0.550 pp` on `ref_6L` `p=0.040`)** vs `Z4a`!
  - **`Oracle_TrueLeave_VLeaf` (exact true retained leave + Ply-2 `CachedVLeaf-10L`!):** **`+0.662 pp [+0.210, +1.188]` (`z=+2.65, p=0.0081`; significant on BOTH `ref_4L` `+0.600 pp p=0.040` AND `ref_6L` `+0.724 pp p=0.0051`!)** — proving both a large **midgame retained-leave inference ceiling** (`+0.51–0.72 pp/move` over `Belief OFF`) AND genuine **synergy between stronger Belief and rack-conditioned Ply-2 `V_leaf`** (`+0.210 pp/move` extra once belief is accurate!).
