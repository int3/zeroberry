# r16-gate-b-confirm

## Hypothesis
One-shot confirmation of locked strictly zero-prior Gate B winner `B1_linear_sp` (CVaR5-safe minimax regret on `spread` utility) on **256 brand-new never-seen Macondo games** (`phase1a_traces.jsonl[512:768]`) and `human_dev_repaired` (`58g/531t`), keeping all `69` `human_sealed_test` games 100% sealed.

## Result (`45.6s` on 8×H100)
- **256 Brand-New Macondo (`2,103` turns):**
  - ALL: **`+1.4440` vs `v1.3 +1.2362` (`+0.2078 ± 0.0286 [+0.154, +0.264]`, `+7.3σ`!)**, `CVaR5 -1.282` (v1.3 `-1.180`)
  - `bag <= 14`: `+0.5827` vs `+0.5967` (`-0.014 ± 0.070`), **safer `CVaR5` (`-1.446` vs `-1.559`)**
  - `bag >= 15`: **`+1.6261` vs `+1.3714` (`+0.2547 ± 0.0329`, `+7.7σ`!)**
- **`human_dev_repaired` (`58g / 531t`):**
  - ALL: `+0.6480` vs `v1.3 +0.7453` (`-0.0973 ± 0.0643 [-0.225, +0.023]`), **safer `CVaR5` (`-1.514` vs `-1.675`)**
  - `bag <= 14`: `+0.2566` vs `+0.4539` (`-0.197 ± 0.209`), **safer `CVaR5` (`-1.556` vs `-1.775`)**
  - `bag >= 15`: `+0.6941` vs `+0.7797` (`-0.086 ± 0.067`), **safer `CVaR5` (`-1.506` vs `-1.643`)**
- **`ALLETEN` Ply 22 (`U = 1,201`):** `P(S)=78.7%, P(E)=88.9%, P(ERS)=52.0%` (v1.3 `24.6%`), **`EIRSTU=1.63% (+2.617b)`** (highest true-leave score ever, `+0.78b` over `v1.3`!).

## Diagnosed Cause & Verdict
`B1_linear_sp` passed Macondo (`+7.3σ`), human `CVaR5` safety (`-1.514` vs `-1.675`), and `ALLETEN` (`+2.62b`), **but** regressed `-0.097 ± 0.064b` on `human_dev` mean bits — likely because all 5 zero-prior training families were exact-argmax `AS-10L`/`AS-4L` variants (no continuous evaluation-noise opponent), causing `w1` to collapse to a pure spike-and-slab (`35.4% U + 63.8% T=1 pt`, `0.000` on `T=2..8` pts). Consulting Fable + Astra 6.3 before unsealing `human_sealed_test`.
