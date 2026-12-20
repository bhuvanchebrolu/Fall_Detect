# EXP-P3-16 — Reproducibility & Integrity Audit

- **Timestamp (Local):** `2026-12-04 15:39:13` (`71.0 s` wall time)
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_16/run_exp_p3_16.py`
- **Frozen Artifact Verification:** `63 / 63` frozen WEDA / Phase 2B / Phase 3 hashes verified unchanged before and after execution (`0` mismatches). Zero float32 weights, thresholds, or previous `.tflite` files were overwritten.
- **Calibration Isolation:** Strictly `inner_train` natural windows (`500`/fold: `250` fall + `250` ADL); zero `inner_val`, `outer_test`, or SisFall samples used.
- **Deliverables Created Under `fall_detection_experiments/experiments/phase3/exp_p3_16/`:**
  - `experiment_report.md`, `calibration_distribution.csv`, `per_fold_parity.csv`, `pooled_parity.csv`, `event_level_parity.csv`, `model_artifact_audit.csv`, `reproducibility_audit.md`, `run_exp_p3_16.py`
  - `10` new INT8 `.tflite` models: `L0/fold_{1..5}_int8.tflite` and `L2/fold_{1..5}_int8.tflite` (`46.27 KB` each).
