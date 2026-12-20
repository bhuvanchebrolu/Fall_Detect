# EXP-P3-12 — Reproducibility & Integrity Audit

- **Timestamp (UTC):** `2026-12-03T12:00:33Z` (`718.58 s` wall time)
- **Mode:** Strictly Read-Only Diagnostic (zero training, zero fine-tuning, zero model inference, zero package installs, zero artifact modifications).
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_12/run_exp_p3_12.py`
- **Frozen Artifact Manifest (`63` files):**
  - **Before execution:** `63 / 63` SHA-256 verified (`0` mismatches).
  - **After execution:** `63 / 63` SHA-256 verified (`0` mismatches).
- **EXP-P3-06 Checkpoints & EXP-P3-11C Inputs Verified Before & After:**
  - All `5 / 5` `InceptionLite_L1` `.weights.h5` checkpoints verified unchanged.
  - `exp_p3_11c/trial_level_predictions.csv` SHA-256: `f77be8b158fa61adf4e9d47bc52ba102ef8976a6e1bf0357f359594d0e73a92c` (unchanged).
- **All 9 Deliverables Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_12/`:**
  1. `domain_shift_diagnostic_report.md`
  2. `sensor_distribution_comparison.csv`
  3. `orientation_gravity_analysis.csv`
  4. `frequency_temporal_comparison.csv`
  5. `error_attribution_by_activity.csv`
  6. `error_attribution_by_participant.csv`
  7. `cross_dataset_failure_comparison.csv`
  8. `improvement_recommendation_matrix.csv`
  9. `reproducibility_audit.md`
