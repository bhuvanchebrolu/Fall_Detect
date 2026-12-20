# EXP-P3-03: Reproducibility & Integrity Audit

- **Timestamp (UTC):** `2026-12-03T07:01:11Z`
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_03/run_exp_p3_03.py`
- **Model & Data Preserved:** Exact `29,185`-parameter 1D-CNN, exact Strategy C2 preprocessed dataset (`15,772` windows), exact `shared_subject_folds.json`, exact augmentation RNG (`seed + fold_idx`, `inner_train` only), exact fold seeds (`142, 242, 342, 442, 542`), `tf_op_determinism=True`, safe CPU policy (`intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS`).

## Verification Checklist

1. **All 5 Folds Completed per Evaluated Variant:**
   - `L1_overlap_weighted_bce`: Folds 1–5 complete (checkpoints, OOF CSVs, fingerprinted JSON markers).
   - `L2_focal`: Folds 1–5 complete (checkpoints, OOF CSVs, fingerprinted JSON markers).
   - `L3_overlap_weighted_focal`: Folds 1–5 complete (checkpoints, OOF CSVs, fingerprinted JSON markers).
   - `L0_baseline`: Frozen Phase 2B Strategy C2 results loaded read-only (zero retraining).
2. **Outer-Test Isolation Verified:** `in_tr_mask`, `in_val_mask`, and `out_te_mask` asserted pairwise disjoint on every fold; augmentation, normalization, sample weights, early stopping, and threshold selection (`val_f1_max`, `val_f2_max`, `val_ev100`) used `inner_train`/`inner_val` exclusively.
3. **Frozen Artifact SHA-256 Verification:** All **`63/63`** frozen Phase 2B, config, baseline, notebook, and `model_data (3) (1).h` files verified unchanged before every fold and during final aggregation (`0` mismatches).
4. **Outputs Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_03/`:**
   - `exp_p3_03_report.md`
   - `exp_p3_03_fold_metrics.csv`
   - `exp_p3_03_selected_parameters.json`
   - `exp_p3_03_reproducibility_audit.md`
