# EXP-P3-13A — Reproducibility & Integrity Audit

- **Timestamp (Local):** `2026-12-03`
- **Mode:** Strictly Read-Only Strategy & Leakage Audit (zero training, zero fine-tuning, zero model evaluation, zero package installs, zero modifications to existing artifacts).
- **Frozen Asset Verification:**
  - `63 / 63` frozen WEDA / Phase 2B / Phase 3 artifact hashes verified unchanged (`0` mismatches).
  - `5 / 5` `InceptionLite_L1` fold checkpoint SHA-256 hashes verified unchanged (`0` mismatches).
  - `shared_subject_folds.json` pairwise subject disjointness verified on all `5` folds.
  - `exp_p3_11c/trial_level_predictions.csv` SHA-256 verified unchanged (`f77be8b158fa61adf4e9d47bc52ba102ef8976a6e1bf0357f359594d0e73a92c`).
- **Storage Isolation:** All outputs written strictly on `D:` under `D:\Fall_Detection_Latest\fall_detection_experiments\experiments\phase3\exp_p3_13a\`.
- **All 7 Deliverables Verified:**
  1. `training_strategy_design.md`
  2. `hard_negative_eligibility_by_fold.csv`
  3. `activity_sampling_plan.csv`
  4. `low_energy_fall_protection_audit.md`
  5. `leakage_prevention_audit.md`
  6. `evaluation_protocol.md`
  7. `reproducibility_audit.md`
- **Final Decision:** **`READY FOR TRAINING`**
