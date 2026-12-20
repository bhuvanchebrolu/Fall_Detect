# EXP-P3-13C — Statistical Comparison (`L2` vs. `L0` at `val_ev100`)

- **Paired Fold Differences (`L2 − L0` across 5 folds):**
  - `ΔPure-ADL Ep/hr`: **`-10.20 ep/hr`** (`-8.64`, `-6.27`, `-29.34`, `-2.25`, `-4.48`; **`5 / 5` folds improved**).
  - `ΔEventRecall`: `-0.0057` (`0.0`, `0.0`, `-0.0133`, `0.0`, `-0.0133`; `3 / 5` folds tied, `2 / 5` folds `-1` event each).
  - `ΔPR-AUC`: `+0.0003` (`+0.0036`, `+0.0018`, `-0.0037`, `-0.0009`, `+0.0007`; `3 / 5` folds improved).
- **Subject-Clustered Bootstrap (`B = 2,000`, `25` independent WEDA subjects):**
  - `ΔPure-ADL FP windows (L2 − L0)` 95% CI: **`[-55.0, -13.0]`**, **`P(L2_FP < L0_FP) = 1.0000`** (statistically robust reduction across subjects).
  - `ΔEventRecall (L2 − L0)` 95% CI: **`[-0.0133, 0.0000]`** (interval includes `0`; the 2 additional misses are isolated to 2 subjects: `U13` in Fold 3 and `U07` in Fold 5).
- **Limitations:** Only `14` young fall subjects exist in WEDA-FALL; paired fold tests (`N = 5`) have limited statistical power for rare event misses.
