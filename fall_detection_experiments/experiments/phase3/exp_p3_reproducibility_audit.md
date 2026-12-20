# Phase 3 (`EXP-P3-01` + `EXP-P3-02`) Reproducibility & Safeguard Audit

- **Timestamp (UTC):** `2026-12-02T15:38:31Z`
- **Experiment Script:** `fall_detection_experiments/experiments/phase3/run_exp_p3_01_02.py`
- **Experiment Fingerprint (SHA-256 prefix):** `06fe0fbda5f5305a29fa70c7`
- **Runtime & Hardware:** `100.0 s` total on local Windows CPU (`intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS`, `2.66 GB` free RAM at exit).

## Safeguard Verification Checklist

1. **Frozen Artifact Integrity (Before & After):** All **`63/63`** frozen Phase 2B checkpoints, OOF CSVs, fold JSONs, configs, `original_notebook_backup.ipynb`, `notebookee6a96e8db (2).ipynb`, and `model_data (3) (1).h` matched their pre-run SHA-256 hashes with **`0` mismatches**.
2. **Bit-Exact `inner_val` Reproduction:** Read-only forward passes of frozen `strategy_c2/checkpoints/fold_{1..5}_best.weights.h5` reproduced stored `inner_val_metrics["val_f1_max"]` confusion counts (`TP/TN/FP/FN`) **100% exactly on all 5 folds** (`2,716 / 2,379 / 2,415 / 2,433 / 2,521` windows).
3. **Zero Outer-Test Leakage:** Temperature `T`, threshold `tau`, and temporal parameters (`alpha`, `delta`) were fitted exclusively on `inner_val` per fold and evaluated once on disjoint `outer_test` subjects (`val_subjs.isdisjoint(te_subjs)` asserted on all 5 folds).
4. **Recording Boundary Isolation:** `apply_temporal_rule_recording()` executes strictly per `trial_id`, resetting EMA/hysteresis/buffer state at every recording boundary.
5. **No Retraining / Firmware Untouched:** Zero weight updates, zero architecture edits, zero firmware or `model_data (3) (1).h` edits.

## Deliverables Verified Under `fall_detection_experiments/experiments/phase3/`
- `exp_p3_temporal_confirmation_report.md`
- `exp_p3_calibration_report.md`
- `exp_p3_combined_comparison.md`
- `exp_p3_reproducibility_audit.md`
- `exp_p3_fold_metrics.csv`
- `exp_p3_selected_parameters.json`
- `exp_p3_alert_sequences.csv`
- `exp_p3_visualizations/` (`01_reliability_diagram.png`, `02_pareto_fa_vs_event_recall.png`, `03_method_comparison_fa_and_latency.png`)
