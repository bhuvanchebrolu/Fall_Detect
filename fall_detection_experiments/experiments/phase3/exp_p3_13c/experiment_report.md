# EXP-P3-13C — L2 Safety & Operating-Point Audit Report

## Final Decision: **`L2 SAFETY TRADE-OFF ACCEPTABLE`**

## 1. Reconciliation & Missed-Event Audit (`l0_l2_missed_event_audit.csv`)
- **Reconciled Event Counts (`val_ev100`):** `L0 = 348 / 350 (99.43%)`, `L2 = 346 / 350 (98.86%)`.
- **Both Missed (`2` events):** `F08/U14_R03` (Fold 4, `peak_A = 20.89 m/s²`) and `F08/U14_R04` (Fold 4, `peak_A = 25.23 m/s²`).
- **Detected by `L0`, Missed by `L2` (`2` events):**
  1. `F08/U07_R04` (Fold 5, Subject 7, `peak_A = 35.18 m/s²`): `L2 max_prob = 0.9081` vs `thr = 0.925` (near-threshold miss by `0.017`).
  2. `F07/U13_R02` (Fold 3, Subject 13, `peak_A = 63.63 m/s²`): `L2 max_prob = 0.6413` vs `thr = 0.825` (high-impact fall, NOT low-energy).

## 2. Low-Energy Recall Reconciliation (`low_energy_event_level_comparison.csv`)
- **Window-Level Artifact:** The `25.7%` (`113/440`) vs `13.6%` (`60/440`) drop in `EXP-P3-13B` was strictly on pre/post-impact **boundary windows** (`window peak_A < 20 m/s²`).
- **Event-Level Safety:** **`0 / 350`** WEDA fall events have `recording peak_A < 20 m/s²`. On the `9` lowest-energy events (`recording peak_A < 30 m/s²`), **`L2` matches `L0` identically (`7 / 9 = 77.78%`, `Δ = 0`)**.

## 3. Operating-Point & Statistical Justification
- `L2` reduces Pure-ADL Ep/hr by **`-52.8%`** (`19.30 → 9.10 ep/hr`) on **`5 / 5` folds** (including Folds 4–5 where thresholds were identical to `L0`).
- Subject-clustered bootstrap (`B = 2,000`, `25` subjects): `ΔPure-ADL FP windows` 95% CI `[-55.0, -13.0]` (**`P(L2_FP < L0_FP) = 1.0000`**); `ΔEventRecall` 95% CI `[-0.0133, 0.0000]` (contains `0`).
- Therefore, **`L2 SAFETY TRADE-OFF ACCEPTABLE`**: `L2` is the recommended WEDA-trained `InceptionLite_L1` checkpoint (`24,929` params, `46.27 KB` INT8).
