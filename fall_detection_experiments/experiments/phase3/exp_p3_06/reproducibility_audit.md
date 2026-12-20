# EXP-P3-06: Reproducibility & Integrity Audit

- **Timestamp (UTC):** `2026-12-03T10:32:21Z`
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_06/run_exp_p3_06.py`
- **Model:** `inception_time_lite_1d` (`24,929` params < `45,000` budget; `46.27 KB` INT8 `.tflite` exported from Fold 1 using `inner_train` representative data only).
- **Protocol Verified:** Strategy C2 preprocessing, frozen 5 subject-level folds (`shared_subject_folds.json`), L1 overlap-weighted BCE loss, identical augmentation RNG (`seed + fold_idx`, `inner_train` only), seeds (`142..542`), `tf_op_determinism=True`, safe CPU policy (`intra=6, inter=1, BELOW_NORMAL`), fresh process per fold, atomic checkpointing.
- **Subject Isolation:** `in_tr_mask`, `in_val_mask`, `out_te_mask` asserted pairwise disjoint on all 5 folds; `val_ev100` constraint met on `5/5` folds.
- **Frozen Artifact SHA-256 Verification:** All **`63/63`** frozen Phase 2B, config, baseline, notebook, and `model_data (3) (1).h` files verified unchanged before every fold and during final aggregation (`0` mismatches).
- **Outputs Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_06/`:**
  - `exp_p3_06_report.md`
  - `fold_metrics.csv`
  - `selected_parameters.json`
  - `model_summary.txt`
  - `reproducibility_audit.md`
