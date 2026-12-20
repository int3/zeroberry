# r9-bank-v3-prod

## Hypothesis
Stage 1+2 search evaluation (`search_hybrid_bag=0`, pure WP throughout Stage 0, Stage 1, and Stage 2; using `r9-vleaf-V001-opp1` in Stage 1 for all arms, without `R8-Champ-Z4a`'s Stage 3 `as_sym_de_ply2`) across `512` strictly independent games (`VAL_SEED + 200_000`, `300000..370063`, asserted disjoint from prior `VAL` slices; 1 reservoir-sampled natural `bag 15..86` turn per game, independent `AS11` 4.52M opponent, non-circular `48+48` split `ref_4L` + `ref_6L` terminal+EG referees with 10ms EG soft limit):
- `A0_Z4a`: Stage 1+2 baseline (`Belief v2` + Blind `AS12-a` `as_ply2_k1`)
- `A1_VLeaf`: `Belief v2` + Ply-2 `CachedVLeaf-10L` (`r9-vleaf-V001-opp1`)
- `A2_CF4L_Blind` / `A3_CF4L_VLeaf`: Pure WP-unit `4L160` (`beta=200`, `lam=0`, `alpha_post=0` RAW from follow-up zero-prior sweep on `sp_z4a`) feeding Stage 1 and Stage 2 (resampled from one `N_prop=256` pool)
- `A4_Exact1M_Blind` / `A4_Exact1M_VLeaf`: Memoryless 1-move importance-sampled `AS11` proxy (`N_prop=256`, `ESS_med=80`, top-15 WP shortlist)
- `A5_Oracle_VLeaf`: True retained-leave oracle + Ply-2 VLeaf

## Results (`n = 512` independent games, `10.94` qualifying `bag 15..86` turns/game = `5.47`/player)
- **Realised bits (`bag 15..86`, `AS11` opp):** `BelV2 (eps15) = +1.137` (`raw = +1.217`), `CF4L_WP (RAW) = +1.959 (+0.821, ESS=108)`, `Exact1M proxy (RAW) = +2.680 (+1.543, ESS=80)`.
- **Stage 1+2 decision value vs `A0_Z4a` (`nat_w`):**
  - `A1_VLeaf`: `+0.015 pp [-0.173, +0.195]` (`z=+0.16, p=0.870`), `r4=-0.172, r6=+0.173` — no gain detected.
  - `A2_CF4L_Blind`: `+0.086 pp [-0.129, +0.293]` (`z=+0.80, p=0.426`) — not detected at this power.
  - `A3_CF4L_VLeaf`: `+0.105 pp [-0.130, +0.343]` (`z=+0.89, p=0.371`); `A3 - A1 = +0.090 pp (p=0.455)`.
  - `A4_Exact1M_Blind / VLeaf`: `-0.006 pp (p=0.954)` / `-0.092 pp (p=0.360)`; even on `ESS >= 40` (`n=392`), `+0.039 / -0.039 pp`, while `ESS < 40` (`n=120`) dropped to `-0.171 / -0.247 pp` (`extra_diagnostics.json`).
  - `A5_Oracle_VLeaf`: **`+0.434 pp [+0.208, +0.662]` (`z=+3.67, p=0.0002`)**.
- **Stage 1+2 survivor split-half `tau` & combiner check (`extra_diagnostics.json`):**
  - `A0_Z4a`: `tau_hat = 0.0099` (`k*=0.65`) for `bag >= 35` vs frozen `0.0098`; `0.0149` (`k*=1.43`) for `bag 15..34` vs frozen `0.0176`.
  - Recalibrating `tau` (`+0.001 pp`), removing `se_floor` (`+0.032 pp, p=0.12`), or unshrunk (`-0.029 pp, p=0.66`) made no measurable Stage 1+2 decision difference.

## Takeaway
No statistically significant Stage 1+2 gain was detected from Ply-2 `CachedVLeaf-10L` (`+0.015 pp, p=0.87`), `CF4L_WP` (`+0.086..+0.105 pp, p=0.37–0.43`), the memoryless 1-move `AS11` proxy (`-0.006..-0.092 pp`), or `tau` recalibration (`+0.001 pp`). Retained-Leave Oracle remains strong (`+0.434 pp, z=+3.67`).
