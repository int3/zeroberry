# Rung 15 — Queue 1 H2H: W1 Exactness + `lagged_v5_x_qfull` vs. Pinned `v1.2`

## Hypothesis
Wire the sealed-test belief winner `lagged_v5_x_qfull` (`Belief v5` DP lagged prior × zero-truncation 8-tier `logit(Q)` BMA over 100% legal moves, `N=128`, `eps=0.2585`, `bag 1..86`) together with locked R14 Workstream 1 endgame exactness (`late_eg_retry`, `late_eg_no_trunc_fw`, `bag12_eg_no_trunc_fw=False`, `eg_close_fw_exact_only`) and benchmark head-to-head against exact pinned `v1.2` on `256` fresh `VAL` pairs (`pair_offset=95000`).

## Result (`runs/r15-val-h2h-laggedbma-vs-v12/eval.json`, 4,668s on 4×H100)
- **Win Rate:** **`51.17% ± 2.83%`** (`z = +0.81`, discordant **`30` 2–0 vs `24` 0–2**, `200` 1–1 splits)
- **Spread:** **`+1.22 ± 4.96 pts`** (`z = +0.48`)
- **`bag == 0` mean lead:** **`+1.62 pts`** (`51.07%` lead fraction)
- **Latency (BEFORE the 4.7× fixed-batch Q speedup `58388ed`):**
  - `p50`: **`1,097 ms`** vs `1,061 ms` (`+36 ms` = `+3.4%`)
  - `mean`: `6,058 ms` vs `5,071 ms` (`+987 ms` = `+19.5%`, largely driven by the per-`U` cuDNN shape-autotune penalty since fixed in `58388ed`)

## Takeaway
Clean positive H2H screen (`51.17%`, `30 vs 24`, `+1.62` `bag0_lead`) with near-identical median latency (`+3.4%`) even before the fixed-batch Q optimization (`420ms -> 89.7ms` eager). Next: quantify decision-level lift of `lagged_v5_x_qfull` vs `v5_eps11` vs `v2_prod` vs `uniform` on our paired belief decision bank (`r15-belief-decision-bank`) before locking `v1.3` for high-power confirmation.
