# EXP-P3-11C — Reproducibility & Integrity Audit

- **Timestamp (UTC):** `2026-12-03T11:35:40Z` (`478.98 s` total wall time)
- **Runner Script:** `fall_detection_experiments/experiments/phase3/exp_p3_11c/run_exp_p3_11c.py`
- **Execution Policy:** CPU-only TensorFlow 2.19.0 (`intra=6, inter=1, BELOW_NORMAL_PRIORITY_CLASS`), strictly read-only inference (zero training, zero fine-tuning, zero SisFall normalization/threshold fitting, zero package installs).
- **Frozen WEDA / Phase 2B / Phase 3 Manifest (`63` files):**
  - **Before execution:** `63 / 63` SHA-256 verified (`0` mismatches).
  - **After execution:** `63 / 63` SHA-256 verified (`0` mismatches).
- **Frozen `InceptionLite_L1` Checkpoints & Thresholds Verified:**
  - `fold_1_best.weights.h5`: `60e504b69185b48d608ca79e5544e121f9a63ce823f2488383f9b36a707e46d9` (`val_ev100=0.900`, `val_f1_max=0.400`)
  - `fold_2_best.weights.h5`: `6cb4962282b1c68e144e8efe57be65e38c7fa342c3323c65d2d08af22dd964c9` (`val_ev100=0.750`, `val_f1_max=0.700`)
  - `fold_3_best.weights.h5`: `e31648d509792adfb5b1b812d676e28b636080a31a6cbbaacc1983d16f46723a` (`val_ev100=0.700`, `val_f1_max=0.500`)
  - `fold_4_best.weights.h5`: `d516d8e147ab9c5fd8e0a1d623affb54900bf29ab73ff2dba97472ff91384c16` (`val_ev100=0.950`, `val_f1_max=0.650`)
  - `fold_5_best.weights.h5`: `96d83962d1b5800d35967e9e097af5e80548959621d8ec5c4545f446c8d8b3c4` (`val_ev100=0.925`, `val_f1_max=0.650`)
  - `selected_parameters.json`: `e3b16f420fa1930e5047025171cfbc79af621b457f925538270e58d10a9eae7e`
  - Paired normalizers: `phase2b/strategy_c2/completed_folds/fold_{1..5}_complete.json` (`clip=6.0`).
- **SisFall Input Verified:** `4,505` trials (`107,980` windows at `50 Hz`, `ADXL345` + `ITG3200`, `resample_poly(1, 4, padtype='line')`, `__MACOSX` excluded).
- **All 8 Deliverables Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_11c/`:**
  1. `sisfall_zero_shot_external_evaluation_report.md`
  2. `fold_level_metrics.csv`
  3. `subject_level_metrics.csv`
  4. `fall_type_metrics.csv`
  5. `adl_type_metrics.csv`
  6. `trial_level_predictions.csv`
  7. `statistical_analysis.json`
  8. `reproducibility_audit.md`
