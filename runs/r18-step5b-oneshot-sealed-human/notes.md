# r18-step5b-oneshot-sealed-human

- **Purpose:** Strictly one-shot read-only external OOD diagnostic on the `69` (`68` valid, `871` turns, `sha256=24f3dd3feb5d`) `human_sealed_test` games (`N = 2048` + exact split-half jackknife) run AFTER locking `A7_nml2_0p` purely from zero-prior self-play.
- **Result (`r18_nml2_0p` vs frozen `v1.4` `C1_proper`):**
  - **`bag <= 14` (`172` turns / `52` games, `Z = 1.385`):** `NML2 JK = +0.2918b` vs `v1.4 JK = +0.3119b` (statistically tied: `d = -0.0201b`, 95% CI `[-0.1134, +0.0697]`), while cutting tail loss **`>2.2×`**: `CVaR5 = -0.711b` vs `-1.612b` (`+0.901b` safer, `[+0.751, +1.014]`), `min = -0.882b` vs `-1.878b`.
  - **`ALL` (`871` turns / `68` games, `Z = 1.427`):** `NML2 JK = +0.6751b` vs `v1.4 JK = +0.8983b` (`d = -0.2231b`, `[-0.2656, -0.1827]`), with **`+0.807b` safer `CVaR5`** (`-0.698b` vs `-1.505b`) and `min = -0.882b` vs `-1.901b` (`0.00%` misses `< -2.0b`).
- **Mechanism:** `NML2` pays the exact universal `-log2(Z) ≈ -0.51b` insurance premium in `bag >= 15` NLL to guarantee a hard `-1.000b` floor on every rack with zero fitted parameters — and achieves statistical parity in `bag <= 14` NLL with `>2.2×` safer worst-5% tail loss, translating to `+1.51%` full-game H2H over `v1.4`.
