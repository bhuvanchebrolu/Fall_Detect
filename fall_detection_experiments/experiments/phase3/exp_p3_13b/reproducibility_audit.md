# EXP-P3-13B — Reproducibility & Integrity Audit

- **Completion Timestamp (Local):** `2026-12-04 15:02:50`
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_13b/run_exp_p3_13b.py`
- **Execution Policy:** Sequential fresh subprocess per `(arm, fold)` (`20 / 20` complete), CPU-only TensorFlow 2.19.0 (`intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS`), `0.25 GB` low-RAM safety abort (triggered once cleanly during an early system RAM spike and resumed without data loss).
- **Provenance & Leakage Verification:**
  - `63 / 63` frozen WEDA / Phase 2B / Phase 3 artifact hashes verified unchanged before every fold and during final aggregation (`0` mismatches).
  - `5 / 5` frozen `EXP-P3-06` checkpoints SHA-256 verified before `L2`/`L3` `inner_train`-only mining (`training_optimistic = True` explicitly logged in `hard_negative_selection_audit.csv`).
  - `inner_train ∩ inner_val ∩ outer_test = ∅` asserted on all `20 / 20` runs; SisFall strictly excluded.
  - `L0` reproduced `EXP-P3-06` **identically** (`PR-AUC 0.9333`, `val_f1_max` F1 `0.8708`, `val_ev100` `348/350`, `46.27 KB` INT8).
- **All Required Deliverables Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_13b/`:**
  1. `experiment_report.md`
  2. `per_fold_metrics.csv`
  3. `pooled_metrics.csv`
  4. `sampling_statistics.csv`
  5. `hard_negative_selection_audit.csv`
  6. `low_energy_fall_comparison.csv`
  7. `training_history.csv`
  8. `model_comparison.csv`
  9. `reproducibility_audit.md`
  10. `L0..L3/checkpoints/fold_{1..5}_best.weights.h5` & `fold_{1..5}_int8.tflite` (`20/20`, `46.27 KB` each)
  11. `L0..L3/completed_folds/fold_{1..5}_oof.csv` & `L0..L3/pooled_oof_predictions.csv`
