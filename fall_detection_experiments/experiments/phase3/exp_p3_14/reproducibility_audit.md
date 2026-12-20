# EXP-P3-14 — Reproducibility & Integrity Audit

- **Timestamp (Local):** `2026-12-04 15:29:42` (`370.9 s` total wall time)
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_14/run_exp_p3_14.py`
- **Mode:** Strictly Zero-Shot External Evaluation (zero training, zero fine-tuning, zero SisFall calibration/thresholding, zero modifications to `L0`/`EXP-P3-11C`/WEDA).
- **Hash Verification (Before & After):**
  - `63 / 63` frozen WEDA / Phase 2B / Phase 3 hashes verified unchanged (`0` mismatches).
  - `EXP-P3-11C` `L0` `trial_level_predictions.csv` SHA-256 verified unchanged (`f77be8b158fa61adf4e9d47bc52ba102ef8976a6e1bf0357f359594d0e73a92c`).
  - All `5 / 5` `EXP-P3-13B` `L2` checkpoints (`fold_{1..5}_best.weights.h5`) verified and evaluated independently with paired WEDA normalizers and frozen `val_ev100` thresholds (`[0.95, 0.875, 0.825, 0.95, 0.925]`).
- **All Deliverables Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_14/`:**
  - `experiment_report.md`, `l0_l2_paired_comparison.csv`, `per_fold_metrics.csv`, `subgroup_metrics.csv`, `fall_type_metrics.csv`, `adl_type_false_alarms.csv`, `subject_level_metrics.csv`, `bootstrap_comparison.csv`, `l2_trial_level_predictions.csv`, `reproducibility_audit.md`.
