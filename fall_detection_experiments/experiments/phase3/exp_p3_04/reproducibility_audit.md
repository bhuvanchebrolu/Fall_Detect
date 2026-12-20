# EXP-P3-04: Reproducibility & Integrity Audit

- **Timestamp (UTC):** `2026-12-03T07:18:31Z`
- **Audit Script:** `fall_detection_experiments/experiments/phase3/exp_p3_04/run_exp_p3_04.py`
- **Mode:** Strictly read-only (zero training, zero checkpoint/prediction/config/firmware edits, zero outer-test tuning).
- **Frozen Artifact SHA-256 Verification:** All **`63/63`** frozen Phase 2B, config, baseline, notebook, and `model_data (3) (1).h` files verified unchanged before and after execution (`0` mismatches).
- **Explicitly Reported Unavailable Metadata:** Per-epoch training/validation loss and PR-AUC history logs were not saved during Phase 2B / EXP-P3-03 runs; convergence was audited using stored `best_epoch`, `epochs_run`, `best_inner_val_loss`, and `inner_val` vs. `outer_test` gaps.
- **Outputs Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_04/`:**
  - `generalization_audit.md`
  - `fold_level_metrics.csv`
  - `subject_level_metrics.csv`
  - `activity_error_analysis.csv`
  - `reproducibility_audit.md`
