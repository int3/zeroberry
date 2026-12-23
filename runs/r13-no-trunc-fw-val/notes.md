# r13-no-trunc-fw-val — Controlled 4-Arm Bank A + Bank B Validation of `late_eg_no_trunc_fw`

**Script:** `scripts/r13_validate_no_trunc_fw.py`
**Arms (rotated order, explicit warmup, idle 8×H100):**
- `v12_current` (`retry=False, no_trunc_fw=False`)
- `retry_only` (`retry=True, no_trunc_fw=False`)
- `no_trunc_only` (`retry=False, no_trunc_fw=True`)
- `retry_no_trunc` (`retry=True, no_trunc_fw=True`)

## Results

### Bank B (`bag 3..14` at `8k`, `128` fresh roots = `16,384` worlds, `256k retry+no_trunc` ref)
- **`retry_no_trunc` decisively dominates every other arm on accuracy while beating `v1.2` on speed:**
  - `v12_current`: `1.495%` world flips, `133.2 bps` MAE, `122.2 bps` diff err, `5,974 ms` mean
  - `retry_only`: `0.934%` flips, `80.3 bps` MAE, `98.3 bps` diff err, `3,500 ms` mean
  - `no_trunc_only`: `1.245%` flips, `114.6 bps` MAE, `118.7 bps` diff err, `6,669 ms` mean
  - **`retry_no_trunc`:** **`0.641%` flips (`-57.1%` vs `v1.2`, `-31.4%` vs `retry_only`, `p < 0.005`)**, **`57.1 bps` MAE**, **`69.0 bps` diff err (`-53.3 ± 26.2` vs `v1.2`, `-29.3 ± 23.4` vs `retry_only`)**, **`4,394 ms` mean (`1.36×` faster than `v1.2`)**.

### Bank A (`bag 1–2` at `32k`, `210` non-decided turns, `2M retry+no_trunc` ref)
- **Parity (`fallback_ply0 == 0`):** `13/13` (`100%`) bit-identical across all 4 arms.
- **Proven retry worlds jumped `66.40% → 71.41%`** (`retry_no_trunc` vs `retry_only`), and latency **improved** (`17,751 → 15,902 ms` mean, `8,650 → 8,306 ms` p50).
- **Crucial diagnostic split (revealing why interval BnB + targeted escalation is needed!):**
  - On the `162` turns where the `2M` ref was 100% proven exact: `retry_only` had **`0.00 bps`** regret, while `retry_no_trunc` regressed on **`6` turns** (`72.19 ± 37.23 bps`: e.g. `pair=80031` `-4,839 bps`, `80412` `-3,184 bps`) where `late_rollout_as_k = 4` (`Q` top-4!) missed a short tactic the depth-3 solver saw, hallucinating an unproven loser above the proven winner.
  - On the `48` hard unproven-ref turns: `retry_no_trunc` beat `retry_only` on **`17` vs `8` turns** (`+4,177 bps` on `80508`, `+1,762` on `80467`, `+1,624` on `80460`, `+1,566` on `80173`, `+1,440` on `80244`, `+1,163` on `80411`), leaving pooled `regret_all_ref` nearly tied (`87.3` vs `83.7 bps`, both beating `v12_current`'s `141.0 bps`).

## Diagnosed Mechanism & Next Step
Both `retry_only`'s hallucinations (`80508`, `80244`) AND `retry_no_trunc`'s `6` proven-ref regressions (`80031`, `80412`) share the **exact same root cause**: treating unproven `32k` fallback worlds as point estimates inside `bag 1–2` BnB instead of maintaining exact `[L(a), U(a)]` proof intervals and escalating budget *only* on the few unproven worlds whose interval overlaps the incumbent!
