# EXP-P3-13A — Evaluation Protocol for `EXP-P3-13B`

## 1. Fixed Components (Identical Across Arms `L0–L3`)
- **Architecture:** `InceptionLite_L1` (`24,929` params, `128 × 8` input, 3-segment pooling, ESP32-S3 INT8 compatible).
- **Preprocessing & Splits:** Strategy C2 (`configs/strategy_c2.json`) and frozen 5 subject-level folds (`shared_subject_folds.json`).
- **Training:** L1 overlap-weighted BCE, Adam (`lr=1e-3`), batch size `64`, max `40` epochs, EarlyStopping (`val_loss`, patience `8`, `restore_best_weights=True`), seeds `142..542`, `tf_op_determinism=True`, safe CPU policy (`intra=6, inter=1, BELOW_NORMAL`, fresh process per fold).
- **Thresholding:** `val_ev100` (primary) and `val_f1_max` (secondary) selected strictly on `inner_val`.

## 2. Required Metrics (5-Fold Mean ± SD + Pooled OOF + Subject-Clustered Bootstrap `B=2,000`)
- Event-level fall recall (`350` falls), Precision, F1, F2, PR-AUC, ROC-AUC.
- Pure-ADL false alarms per hour (`Ep/hr`) and false-alarm duration per hour.
- Low-energy fall recall (`peak_A < 20 m/s²`, `F06`, `F08`) and per-fall-type recall (`F01–F08`).
- Per-ADL-category false alarms (`D05`, `D07`, `D08`, `D09`, and all other ADLs).
- Detection latency (valid on WEDA with manual fall-onset annotations).
- Model parameters (`24,929`) and full-integer INT8 `.tflite` size (`~46.27 KB`).
