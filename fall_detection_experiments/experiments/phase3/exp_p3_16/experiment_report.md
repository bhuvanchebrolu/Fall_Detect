# EXP-P3-16 — Stratified INT8 Re-Quantization & Full Outer-Test Parity Audit

## Final Decisions
- **`L0` (5 Stratified INT8 Models):** **`DESKTOP INT8 PARITY ACCEPTABLE`**
- **`L2` (5 Stratified INT8 Models):** **`DESKTOP INT8 PARITY ACCEPTABLE`**

> **Important Distinction:** These results verify **desktop** Float32-vs-INT8 numerical and event-level parity across all `15,772` outer-test windows. Actual ESP32-S3 on-device latency, tensor arena, and hardware parity still require firmware source code and connected watch hardware.

---

## 1. Root Cause of Prior INT8 Drift & Stratified Fix (`calibration_distribution.csv`)
- **Prior Bug (`X_tr_aug[:200]`):** The unshuffled prefix of `inner_train` contained almost exclusively ADL windows, starving activation-range calibration of fall-impact peaks (`MAE ~ 0.224`, `38%` disagreements in `EXP-P3-15`).
- **Stratified Fix (`inner_train` ONLY):** `500` natural unaugmented `inner_train` windows per fold (`250` falls across all `8` fall types + `250` ADLs across all `19` ADL types, evenly spaced across `peak_A` quantiles; zero `inner_val`, `outer_test`, or SisFall data).

## 2. Pooled Full Outer-Test Parity (`15,772` Windows, `350` Fall Events, Frozen `val_ev100` Thresholds)

| Model | Size (5 Folds) | MAE (F32 vs INT8) | Max Abs Err | Disagreements (`15,772`) | PR-AUC (F32 → INT8) | Event Recall (F32 → INT8) | Pure-ADL FP Win (F32 → INT8) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L0`** | `46.27 KB` | **`0.01427`** (`-93.6%`) | `0.68048` | `94` (**`0.596%`**) | `0.9333 → 0.9199` | `348/350 (99.43%) → 349/350 (99.71%)` (`+1`) | `62 → 60` |
| **`L2`** | `46.27 KB` | **`0.01100`** (`-95.1%`) | `0.50773` | `68` (**`0.431%`**) | `0.9335 → 0.9250` | `346/350 (98.86%) → 345/350 (98.57%)` (`-1`) | `30 → 32` |

- `L2` shows tighter INT8 parity than `L0` on every numerical metric (`MAE 0.0110 vs 0.0143`, `0.431% vs 0.596%` disagreements, `PR-AUC 0.9250 vs 0.9199`).
- All `10 / 10` re-exported models (`L0/fold_{1..5}_int8.tflite` and `L2/fold_{1..5}_int8.tflite`) preserve exact `(1, 128, 8) int8` → `(1, 1) int8` contracts, `46.27 KB` size, and `14` TFLite Micro-native ops with zero retraining or weight modification.
