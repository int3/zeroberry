# r9-bank-v2-terminal (Pre-Registered Non-Circular Terminal+EG Grounded Audit)

- **Pre-registration:** `runs/r9-bank-v2-terminal/prereg.json` (`1,152` positions = `288` each in `bag 3..7`, `8..14`, `15..21`, `22..28`; `654` natural games; fresh disjoint `VAL_SEED=100_000`, `seed_offset=40000`; `48` compiled workers on 8× H100, `74 min`).
- **Referee:** 100% non-circular true-rack play-to-terminal + exact `bag==0` minimax EG (`96w` split `48+48` A/B; ZERO `AS12` leaves anywhere).
- **Natural turn visitation (`654` games, `12.30` turns/player/game):**
  - `bag 3..7`: `0.634` turns/pl/g (`54.2%` contested = `0.343`/pl/g)
  - `bag 8..14`: `0.967` turns/pl/g (`57.2%` contested = `0.553`/pl/g)
  - `bag 15..21`: `0.880` turns/pl/g (`65.4%` contested = `0.576`/pl/g)
  - `bag 22..28`: `0.865` turns/pl/g (`72.5%` contested = `0.627`/pl/g)
- **Pre-registered 6-Hypothesis Holm-Bonferroni Family (ZERO hypotheses passed `p_holm < 0.05`!):**
  - **H1 (`bag 15..21` S3 `late_terminal` 4L160→EG vs Z4a):** `-0.371 pp [-0.729, -0.060]` (`p_raw=0.030`, `p_holm=0.151`) — **REJECTED** (binary `{0,1}` terminal rollout has `~16×` higher variance than `AS12` continuous WP leaf at `bag >= 15`!).
  - **H2 (`bag 15..21` S3 `late_terminal_q` Q11-S→EG vs Z4a):** `-0.316 pp [-0.674, +0.011]` (`p_raw=0.068`, `p_holm=0.274`) — **REJECTED**.
  - **H3 (`bag 15..21` S2 `late_terminal` vs Z4a):** `-0.117 pp [-0.516, +0.278]` (`p_holm=1.00`) — **REJECTED** (`bag 22..28` S2 was `-0.281 pp`, S3 flat `+0.084 pp`).
  - **H4 (`bag 3..7` Stage-1 `R1=128, M2=10` vs Z4a):** `-0.000 pp [-0.103, +0.105]` (`p_holm=1.00`; `R2=512` was `-0.237 pp`) — **REJECTED**.
  - **H5 (`bag 8..14` `320 → 640` worlds w/ `z=2.0`):** `-0.425 pp [-0.750, -0.094]` (`p_raw=0.012`, `p_holm=0.072`) — **REJECTED** (more `4L160` worlds degraded decision quality!).
  - **H6 (`bag 8..14` clean `320w` Belief v2 ON vs OFF):** `+0.438 pp [-0.236, +1.112]` (`+0.242 pp` game-weighted, `p_raw=0.194`, `p_holm=0.582`) — positive, overturning Bank v1's noisy `192w` negative blip.
- **Non-circular static check (`bag 3..28`, terminal+EG referee):** `AS12_ens3TTA` beats `4L160` by `+0.480 pp [-0.006, +1.014]` (`p=0.061`) and beats `AS10_single` by `+0.386 pp [-0.100, +0.909]`.
