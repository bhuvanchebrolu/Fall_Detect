# EXP-P3-13C — Reproducibility & Integrity Audit

- **Mode:** Strictly Read-Only Audit (zero training, zero fine-tuning, zero inference, zero threshold changes, zero modifications to existing artifacts).
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_13c/run_exp_p3_13c.py`
- **Hash Verification (Before & After):**
  - `63 / 63` frozen WEDA / Phase 2B / Phase 3 hashes verified unchanged (`0` mismatches).
  - `EXP-P3-11C` SisFall `trial_level_predictions.csv` SHA-256 verified unchanged (`f77be8b158fa61adf4e9d47bc52ba102ef8976a6e1bf0357f359594d0e73a92c`).
  - `L0` and `L2` `pooled_oof_predictions.csv` (`15,772` windows each) verified aligned and reconciled (`348/350` vs `346/350`).
- **Deliverables Created Under `fall_detection_experiments/experiments/phase3/exp_p3_13c/`:**
  - `l0_l2_missed_event_audit.csv`
  - `low_energy_event_level_comparison.csv`
  - `low_energy_window_level_reconciliation.md`
  - `threshold_robustness_analysis.md`
  - `per_fold_operating_point_comparison.csv`
  - `statistical_comparison.md`
  - `reproducibility_audit.md`
  - `experiment_report.md`
