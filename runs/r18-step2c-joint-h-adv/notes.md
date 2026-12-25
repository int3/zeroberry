# r18-step2c-joint-h-adv

- **Hypothesis:** Test Astra 6.3's Joint Hidden-Rack ($H \mid T$) mechanism (integrating over all $\le 36$ consistent `(H, bag)` worlds via MAGPIE's two-rack CGP) and evaluate a true non-clairvoyant Pre-Move Local Best-Response Adversary across `N=24` unconditioned `bag_before == 2` VAL positions (`25` contested subgames).
- **Result:**
  - **Joint-$H$ mechanism dramatically confirmed:** Integrating over our hidden rack $H \mid T$ shrinks per-rack loss by **`30×–100×`** (`3,000 bp → +30.56 bp` for `sp_bma9`, `3,500 bp → +113.89 bp` for `v1.4`), restoring **`98.8%` Joint-$H$ safe exploitation capacity** (`67.41 / 68.23 bp`).
  - **True Pre-Move Local BR Adversary (`n=24`):** `B_v5_uncon` had `Delta_BR = +0.00 bp` (`0/24` exploited); `B_sp_bma9`, `B_th_bma`, and `I_v14_uncon` were each exploited on only `1/24` positions (`Delta_BR = +17.36 bp`, `D_max = 416.67 bp`).
- **Diagnosed mechanism:** Single-rack safety LPs over-estimate exploitability by `~50×` because the opponent cannot see our rack $H$ when choosing their move! Since exact online Joint-$H$ range solving is intractable, unconstrained search over a mathematically safe, tail-bounded zero-prior posterior (Shtarkov NML) is the right scalable architecture.
