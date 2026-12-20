# EXP-P3-13C — Threshold Robustness & Operating-Point Analysis

- **Inner-Val Provenance Verified:** All `val_ev100` thresholds (`L0`: `[0.90, 0.75, 0.70, 0.95, 0.925]`; `L2`: `[0.95, 0.875, 0.825, 0.95, 0.925]`) were selected exclusively on `inner_val` in `run_exp_p3_13b.py`. Outer-test data is analyzed **descriptively only** below and is never used for threshold selection.
- **Why `L2` Cut False Alarms Across `5/5` Folds (`per_fold_operating_point_comparison.csv`):** `L2` simultaneously improved probability separation (PR-AUC `0.9335`, ROC-AUC `0.9771`) and allowed `inner_val` to select higher `val_ev100` thresholds on Folds 1–3 (`+0.05` to `+0.125`) while keeping identical thresholds on Folds 4–5 (`0.95`, `0.925`) — yet Folds 4–5 STILL cut Ep/hr (`11.25 → 9.00` and `6.72 → 2.24`), proving genuine hard-negative suppression beyond mere threshold shifting.
- **Descriptive Nearby Thresholds for `L2` (Outer-Test Descriptive ONLY):**
  - `τ - 0.100`: `348 / 350` (`99.43%`), `58` pure-ADL FP windows.
  - `τ - 0.050`: `347 / 350` (`99.14%`), `43` pure-ADL FP windows (recovers `F08/U07_R04`, which had `max_prob = 0.9081` vs `0.925`).
  - `τ + 0.000` (frozen `val_ev100`): `346 / 350` (`98.86%`), `30` pure-ADL FP windows.
  - `τ + 0.025`: `341 / 350` (`97.43%`), `25` pure-ADL FP windows (sharp recall cliff above `val_ev100`).
