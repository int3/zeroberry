# r9-killgate-a-residual-probe

## Hypothesis
Evaluate whether a blind post-hoc residual MLP on frozen `AS12-a` trunk tokens (`640k` exact-EG blind self-play train / `32k` disjoint VAL) captures substantial unlearned blind outcome signal beyond per-bucket Platt calibration (`scale` + 3 biases per bucket), and compare against rack-conditioned `CachedVLeaf-10L`. Also audit `Belief v2` learned uniform component `pi0` on `val_search`.

## Results
- Frozen `AS12-a` exhibits a `+0.025..+0.035` argmax WP optimism bias; per-bucket Platt calibration improves VAL WDL CE by `-0.0029 nats`.
- Beyond per-bucket Platt, the blind residual MLP on frozen `AS12-a` gains **`-0.0031 nats` pooled** (driven largely by `bag_after = 0` rows that Platt does not calibrate, plus `bag 1..7 = -0.0030 nats`), while midgame/early buckets show very small frozen-trunk blind residual: **`-0.00036 nats` (`bag >= 50`)** and **`-0.00059 nats` (`bag 29..49`)**.
- Rack-conditioned `CachedVLeaf-10L` adds `-0.026 .. -0.042 nats` across every bucket.
- `Belief v2` learned `pi0 = 0.000` on `val_search` placements (`3,816` turns); `defensive_eps = 0.15` prevents `1.39% -> 0.00%` `<-3 bit` exclusions for `0.025 bits`.

## Takeaway
A frozen-trunk blind residual head adds minimal midgame/early-game signal beyond per-bucket Platt (`-0.00036..-0.00059 nats`), though `bag_after = 0` and `bag 1..7` retain `-0.0030 nats` and end-to-end trunk retraining remains untested.
