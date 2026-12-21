# `r9-test-z4a-vs-bestbot-infer1000` — Pre-Registered Held-Out `TEST` (`inferbudget=1000`)

- **Pre-registration:** [prereg.json](prereg.json) (`1d90d36` / `cfd18a6`, fixed `N = 4,096` pairs = `8,192` games, zero peeking / zero early stopping, strictly disjoint `TEST_SEED = 42` `pair_offset = 50000` `[50042, 54138)`).
- **Agent:** Pinned **`Zeroberry v1.1` (`R8-Champ-Z4a`)** (`v1.0` weights + `r8-cached-vleaf-10L/ckpt_best.pt` + `r8-as-4L160-leaf-distill/ckpt_final.pt`, pure WP `search_hybrid_bag=0`, `Belief v2`, strictly zero-prior).
- **Opponent:** Truly uncapped **`MacondoZig v1.0.2 bestbot-infer`** (`go auto`, `5–14` ply Stop99, `top-100`, `cap=1000`, `bestcap=10000`, **`inferbudget=1000`**, `infertime=600s`, `movetime=900s`, `3` threads).
- **Hypothesis:** Verify on an untouched held-out `TEST` slice that Zeroberry `v1.1` still decisively beats `bestbot-infer` (`95%` CI lower bound `> 50.0%` and `trunc == 0`) when Macondo's rack-inference budget is raised `5×` from `200` to `1000`.

## Result (Primary Endpoint PASSED)

- **Win Rate:** **`51.32% ± 0.83%`** (**`+3.11σ`**, two-sided **`p = 0.001875`**, **`+9.2 [+3.4, +15.0]` Elo**; `95%` CI `[50.49%, 52.16%] > 50.0%`).
- **Spread:** **`+1.59 ± 1.39 pts`** (**`+2.24σ`**, `420.53` vs `418.94`, median `+3.0`).
- **Diagnostics:** Close games (`<=10` pts) `52.6%` (`798` games); `bag == 0` lead `49.7%` (`+2.67` pts mean lead; `90.8%` WR when leading, `12.1%` when trailing); bingos `15.68%` vs `15.78%`, exchanges `2.72%` vs `2.56%`.
- **Macondo integrity:** `infer_movetime_trunc = 0 / 68,526` (`infer_mean_sims = 660.8`, `infer_mean_bits = 1.509` vs `170.9 / 1.295` at `inferbudget=200`).
- **Throughput / Latency (`64w × 3t` on 8×H100, `20.57 h` wall = `164.5` GPU-h):** Zeroberry `8.02 s` mean / `3.21 s` p50 / `51.63 s` p95 vs. Macondo `37.48 s` mean / `22.87 s` p50 / `89.16 s` p95 (`4.67×` faster mean / `7.11×` faster p50 on cluster).

## Takeaway

Raising Macondo's `inferbudget` `5×` (`200 → 1000`, `+0.214` bits of inference at `2.68×` slower Macondo move time) reduced Zeroberry's unpaired `TEST` margin by only `-0.25 ± 1.16 pp` (`51.57% → 51.32%`) and `-0.07 ± 1.98 pts` (`+1.66 → +1.59`), closely matching our Rung 8 `512`-pair CV forecast (`50.84% ± 1.91%`, `+1.80 ± 3.35 pts`). Zeroberry `v1.1` unambiguously beats truly uncapped `MacondoZig v1.0.2 bestbot-infer` at both `inferbudget=200` and `inferbudget=1000`.
