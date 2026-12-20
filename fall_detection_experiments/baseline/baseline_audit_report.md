# Fall Detection 1D-CNN — Baseline Preservation & Experimental Audit Report

**Audit Date:** 2026-12-02  
**Audited Notebook:** [`notebookee6a96e8db (2).ipynb`](file:///d:/Fall_Detection_Latest/notebookee6a96e8db%20%282%29.ipynb) (SHA-256: `BC61EE69B3B2EF0489D164996FCAA2C6DFE6728FBCCF7B07C3434E1ABF7EBCED`)  
**Preserved Backup:** [`original_notebook_backup.ipynb`](file:///d:/Fall_Detection_Latest/fall_detection_experiments/baseline/original_notebook_backup.ipynb)  
**Working Copy (Unmodified for Task 2):** [`working_fall_detection_cnn.ipynb`](file:///d:/Fall_Detection_Latest/fall_detection_experiments/experiments/cnn_improvements/working_fall_detection_cnn.ipynb)  
**Baseline Configuration:** [`baseline_configuration.json`](file:///d:/Fall_Detection_Latest/fall_detection_experiments/baseline/baseline_configuration.json)  
**Target Deployment Hardware:** ESP32-S3 (TensorFlow Lite for Microcontrollers, INT8)

> **Important Notice on Metrics:** All quantitative performance figures reported in this audit are **historical reference outputs** recorded inside the original notebook from its prior Kaggle execution. No training was executed during Task 1, and these metrics have **not** been newly reproduced.

---

## Issue Classification Key

Every finding in this report is explicitly classified into one of three categories:

- **[CONFIRMED IMPLEMENTATION ISSUE]** — Directly verified in the notebook code, saved outputs, model header, or firmware binary.
- **[POTENTIAL RISK REQUIRING VERIFICATION]** — Plausible methodological, data, or deployment risk that cannot be conclusively confirmed without access to the raw WEDA CSV files (on Kaggle) or C++ firmware source code.
- **[SUGGESTED FUTURE IMPROVEMENT]** — Enhancement opportunity beyond bug/leakage remediation for later tasks.

---

## 1. Existing Pipeline Architecture

The original notebook contains **16 cells** (Cells `0`–`15`; Cell `15` is empty, Cell `14` is a leftover duplicate timestamp-parsing check). It was executed on **Kaggle** (Python `3.12.12`, TensorFlow `2.19.0`, dual NVIDIA Tesla T4 GPUs).

| Stage | Cell(s) | Function / Component | Summary of Existing Implementation |
|---|---|---|---|
| 1. Imports & Seeds | Cell 0 | `SEED = 42`, `RNG` | Imports `numpy`, `pandas`, `scipy.stats` (unused), `GroupKFold`, `sklearn.metrics`, `tensorflow.keras`. Suppresses all warnings. Sets `np.random.seed(42)`, `tf.random.set_seed(42)`, `np.random.default_rng(42)`. |
| 2. Configuration | Cell 1 | Global constants | Sets Kaggle WEDA paths (`50Hz`, `fall_timestamps.csv`), `FREQ=50`, `WINDOW=128`, `STEP=32`, 8 channels (`SIGNAL_COLS`), MPU9250 sensor noise constants, `N_AUG_PER_WINDOW=3`, `OVERLAP_THRESH=0.30`. |
| 3. Trial Loading & Resampling | Cell 2 | `load_trial(folder, base)` | Loads `*_accel.csv` and `*_gyro.csv`, sorts by timestamp, intersects time ranges, drops trials `< 2.56 s`, linearly interpolates (`np.interp`) onto uniform 50 Hz grid, computes magnitudes `A` and `G`. |
| 4. Fall Timestamp Parsing | Cell 3 (+ dup Cell 14) | `build_ts_lookup(path)` | Parses 350 `(activity, trial_base) -> (start_time, end_time)` entries from `fall_timestamps.csv`. |
| 5. Windowing & Labeling | Cell 4 | `make_windows(df)` | Extracts 15,772 `(128, 8)` windows with stride 32 (75% overlap). Labels fall-folder windows `1` if overlap with annotated fall interval `>= 0.30`, else `0`. Extracts `subj` from `U##`. |
| 6. Data Augmentation | Cell 5 | `augment`, `augment_set` | Creates 3 augmented copies per window (4x total): optional time warp (`p=0.5`, `±15%`), 3D SO(3) rotation, scale jitter, accel bias, accel/gyro Gaussian noise, accel quantization jitter, magnitude recomputation. |
| 7. CNN Model Definition | Cell 6 | `build_cnn(light=True)` | 3 Conv1D-BN-ReLU-MaxPool-Dropout blocks + GlobalAveragePooling1D + Dense(64)-Dropout(0.4)-Dense(1, sigmoid). 29,185 params. Adam (`lr=1e-3`), `binary_crossentropy`. |
| 8. Cross-Validation | Cell 7 | 5-Fold `GroupKFold` | Splits by subject ID, augments train fold, normalizes (unclipped) using augmented train stats, trains with class weights and `validation_data=(Xte_n, yte)` for EarlyStopping. Evaluates at threshold `0.5`. |
| 9. Threshold Sweep | Cell 8 | F2-optimal sweep | Sweeps `0.05..0.95` (step `0.05`) on concatenated OOF test predictions (`oof_prob`, `oof_true`). Selects `BEST_THR = 0.45` maximizing F2 (`0.8588`). |
| 10. False Alarm Breakdown | Cell 9 | Activity FP table | Computes false alarm counts and rates by activity folder for `oof_true == 0` at `BEST_THR = 0.45`. |
| 11. Final Model Training | Cell 10 | `final = build_cnn()` | Augments entire dataset (63,088 windows), computes global `MEAN`/`STD`, clips to `±6.0σ`, trains with `validation_split=0.1` and EarlyStopping (`patience=8`). Prints C constants. |
| 12. INT8 TFLite Conversion | Cell 11 | `TFLiteConverter` | Full INT8 post-training quantization (`TFLITE_BUILTINS_INT8`, `int8` I/O) using 500 random windows from `Xn`. Produces 44,056-byte (43.0 KB) FlatBuffer. |
| 13. C Header & JSON Export | Cell 12 | `to_c_array` | Writes `model_data.h` (`alignas(16)`) and `deploy_params.json`. |
| 14. Quantized Evaluation | Cell 13 | Float vs INT8 parity | Compares float32 vs INT8 probabilities on 300 random windows from `Xn` (`corr=0.9997`, `MAE=0.0037`, `agreement@0.45=99.67%`). |

---

## 2. Existing CNN Architecture

Exact specification from Cell 6 (`build_cnn(input_shape=(128, 8), light=True)`):

| # | Layer Type | Configuration | Output Shape | Params |
|---|---|---|---|---:|
| 0 | `InputLayer` | `shape=(128, 8)` | `(None, 128, 8)` | 0 |
| 1 | `Conv1D` | `filters=32, kernel_size=7, padding='same', use_bias=False` | `(None, 128, 32)` | 1,792 |
| 2 | `BatchNormalization` | default (`momentum=0.99, epsilon=0.001`) | `(None, 128, 32)` | 128 |
| 3 | `Activation` | `'relu'` | `(None, 128, 32)` | 0 |
| 4 | `MaxPooling1D` | `pool_size=2` | `(None, 64, 32)` | 0 |
| 5 | `Dropout` | `rate=0.2` | `(None, 64, 32)` | 0 |
| 6 | `Conv1D` | `filters=64, kernel_size=5, padding='same', use_bias=False` | `(None, 64, 64)` | 10,240 |
| 7 | `BatchNormalization` | default | `(None, 64, 64)` | 256 |
| 8 | `Activation` | `'relu'` | `(None, 64, 64)` | 0 |
| 9 | `MaxPooling1D` | `pool_size=2` | `(None, 32, 64)` | 0 |
| 10 | `Dropout` | `rate=0.3` | `(None, 32, 64)` | 0 |
| 11 | `Conv1D` | `filters=64, kernel_size=3, padding='same', use_bias=False` | `(None, 32, 64)` | 12,288 |
| 12 | `BatchNormalization` | default | `(None, 32, 64)` | 256 |
| 13 | `Activation` | `'relu'` | `(None, 32, 64)` | 0 |
| 14 | `MaxPooling1D` | `pool_size=2` | `(None, 16, 64)` | 0 |
| 15 | `Dropout` | `rate=0.3` | `(None, 16, 64)` | 0 |
| 16 | `GlobalAveragePooling1D` | — | `(None, 64)` | 0 |
| 17 | `Dense` | `units=64, activation='relu', use_bias=True` | `(None, 64)` | 4,160 |
| 18 | `Dropout` | `rate=0.4` | `(None, 64)` | 0 |
| 19 | `Dense` | `units=1, activation='sigmoid', use_bias=True` | `(None, 1)` | 65 |

- **Total Parameters:** `29,185` (`114.00 KB` float32) — `28,865` trainable, `320` non-trainable (BatchNorm moving statistics).
- **Optimizer & Loss:** `Adam(learning_rate=1e-3)`, `loss='binary_crossentropy'`, `metrics=['accuracy']`, inverse-frequency `class_weight` (`w0 ≈ 0.5827`, `w1 ≈ 3.5221`, relative positive-to-negative weight ratio `≈ 6.04x`).
- **Hardware-Friendly Design Strength:** Placing `BatchNormalization` directly between `Conv1D(use_bias=False)` and `Activation('relu')` enables TFLite Converter to fold BatchNorm into Conv weights/biases during INT8 export.
- **[CONFIRMED IMPLEMENTATION ISSUE] Documentation Discrepancy:** [`README_IOT_TINYML_GUIDE.md`](file:///d:/Fall_Detection_Latest/README_IOT_TINYML_GUIDE.md#L114-L116) incorrectly describes a 2-layer CNN (kernels 5 and 3), whereas the actual notebook implements 3 Conv1D blocks (kernels 7, 5, 3). Likewise, [`README_ML_SYSTEM.md`](file:///d:/Fall_Detection_Latest/README_ML_SYSTEM.md#L189) states class weighting applies a `~3.5x` penalty; `3.52` is the absolute weight `w1`, while the actual ratio `w1 / w0` is `6.04x`.

---

## 3. Dataset, Subject Splitting & Preprocessing Audit

### 3.1 Dataset Summary (from Notebook Outputs)
- **Total windows:** `15,772` of shape `(128, 8)` (`2.56 s` window, `0.64 s` stride, `75%` overlap, `50 Hz`).
- **Class balance:** `2,239` Fall (`14.20%`) vs `13,533` Non-Fall (`85.80%`).
  - From Cell 9 breakdown, the `13,533` Non-Fall (`y == 0`) windows consist of `10,472` windows from pure ADL folders (`D01`–`D11`) and `3,061` non-fall windows (`< 30%` overlap with fall timestamps) from fall folders (`F01`–`F08`).
- **Trials & Timestamps:** `350` parsed fall timestamp entries; `0` skipped trials; `0` fall trials without timestamps.
- **Unique subjects:** `25` unique IDs: `[1..14, 21..31]`. No fallback ID `0` appeared in the recorded Kaggle run.

### 3.2 Subject-Level Splitting & `StratifiedGroupKFold` Audit (Area A)

Reconstructing exact positive counts per fold from Cell 7's saved outputs (`recall`, `precision`, `fp`, `fn` at threshold `0.50`) yields an exact reconciliation (`478 + 319 + 474 + 494 + 474 = 2,239` total fall windows; `TP = 1,983`, `FN = 256`, `FP = 611` matching Cell 8's `thr = 0.50` row):

| Fold | Reconstructed Fall Windows (`TP+FN`) | TP | FN | FP | Recall (`@0.5`) | Precision (`@0.5`) | F1 (`@0.5`) | ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 478 | 443 | 35 | 144 | 0.9268 | 0.7547 | 0.8319 | 0.9751 |
| 2 | **319** | 288 | 31 | 95 | 0.9028 | 0.7520 | 0.8205 | 0.9841 |
| 3 | 474 | 408 | 66 | 172 | 0.8608 | 0.7034 | **0.7742** | 0.9665 |
| 4 | 494 | 437 | 57 | 115 | 0.8846 | 0.7917 | 0.8356 | 0.9717 |
| 5 | 474 | 407 | 67 | 85 | 0.8586 | 0.8272 | 0.8427 | 0.9686 |
| **Summary** | **2,239** | **1,983** | **256** | **611** | **0.8867 ± 0.0289** | **0.7658 ± 0.0465** | **0.8210 ± 0.0273** | **0.9732 ± 0.0069** |

Findings:
1. **[CONFIRMED IMPLEMENTATION ISSUE] Imbalanced Positive Class Distribution Across Folds:** Fold 2 contains only `319` fall windows versus `474–494` in the other four folds (~35% lower fall volume). Because plain `GroupKFold` balances total group sample counts without considering class labels `y`, subjects with zero or very few falls (in WEDA, subjects `21–31` are elderly participants who typically perform ADLs only, consistent with `350` fall trials coming from the `14` subjects `1–14`) are unevenly distributed across folds.
2. **[CONFIRMED IMPLEMENTATION ISSUE] Historical F1 Range Discrepancy:** Previously reported summaries list F1 as `0.8319–0.8427`, omitting Fold 2 (`0.8205`) and Fold 3 (`0.7742`). The actual fold F1 range in Cell 7 is `0.7742–0.8427` (mean `0.8210 ± 0.0273`).
3. **[CONFIRMED IMPLEMENTATION ISSUE] Missing Subject Audit Logging:** Cell 7 stores `test_subjects` in `fold_rows` but omits it from the printed table; per-subject window and fall counts are never logged.
4. **[POTENTIAL RISK REQUIRING VERIFICATION] Per-Subject Fall/ADL Distribution & Silent ID Fallback:** Because raw WEDA CSVs are not in this local workspace, exact per-subject window/fall counts (especially verifying whether subjects `21–31` have zero falls) and exact `test_subjects` per fold must be audited on Kaggle in Task 2. Additionally, Cell 4 uses `except ValueError: subj = 0`, which silently merges any malformed filename into group `0` instead of failing loudly.
5. **[SUGGESTED FUTURE IMPROVEMENT] Suitability of `StratifiedGroupKFold`:** Confirmed available in `scikit-learn 1.7.2` (and in scikit-learn `>= 1.0` on Kaggle). `StratifiedGroupKFold(n_splits=5)` is well-suited here because it enforces strict subject disjointness while balancing the Fall/ADL class ratio across folds (and prevents any fold or inner validation split from ending up with all ADL-only elderly subjects and zero falls!). Do not replace `GroupKFold` without logging a side-by-side fold composition audit in Task 2.

---

## 4. Data Leakage Audit (Areas B, C, G)

> Note: [`README_ML_SYSTEM.md`](file:///d:/Fall_Detection_Latest/README_ML_SYSTEM.md#L269-L275) claims "No Data Leakage" and states CV EarlyStopping uses a "10% split of augmented training data" (Section 6). Inspection of the actual notebook code **contradicts both claims**.

### 4.1 Cross-Validation Leakage (Area B)
- **[CONFIRMED IMPLEMENTATION ISSUE] Outer Test Fold Used as `validation_data` for `EarlyStopping`:**
  In Cell 7:
  ```python
  model.fit(Xtr_n, ytr, epochs=40, batch_size=64,
            validation_data=(Xte_n, yte), class_weight=cw,
            callbacks=[callbacks.EarlyStopping(monitor='val_loss', patience=8,
                                               restore_best_weights=True)],
            verbose=0)
  ```
  The held-out test fold `(Xte_n, yte)` directly controls stopping epoch and checkpoint restoration (`restore_best_weights=True`). Thus outer test data influences model selection, introducing optimistic bias into every fold's Recall, Precision, F1, and ROC-AUC.
- **Intended Future Methodology (Task 2):** Nested subject-level splitting — keep the outer subject fold completely untouched for final evaluation; split the outer training subjects into an inner subject-level train/validation split (`StratifiedGroupKFold` / `GroupShuffleSplit` on training subjects) for `EarlyStopping`, checkpoint selection, and threshold tuning.

### 4.2 Final Training Leakage (Area C)
- **[CONFIRMED IMPLEMENTATION ISSUE] Severe Augmented-Sibling, Overlapping-Window, Subject-Level Leakage & Activity Skew in Cell 10:**
  In Cell 10:
  ```python
  Xa, ya, _ = augment_set(X, y, groups, N_AUG_PER_WINDOW, rng)
  MEAN = Xa.mean(axis=(0, 1))
  STD  = Xa.std(axis=(0, 1)); STD[STD == 0] = 1e-6
  Xn = np.clip((Xa - MEAN) / STD, -CLIP, CLIP)
  final.fit(Xn, ya, epochs=40, batch_size=64, validation_split=0.1, ...)
  ```
  This creates four compounding defects:
  1. **Augmented-sibling leakage:** `augment_set` stacks `[X, aug1(X), aug2(X), aug3(X)]` sequentially (`63,088` windows). Keras `validation_split=0.1` slices the **last 10% (`~6,309` windows) without shuffling** — all coming from the tail of `aug3(X)`. Every single validation window has 3 near-identical copies (`X`, `aug1`, `aug2`) inside the training partition!
  2. **Overlapping-window & subject-level leakage:** All 25 subjects and 75%-overlapping neighbor windows appear in both training and validation splits.
  3. **Extreme activity & class skew in validation:** Because `X` is constructed in sorted folder order (`D01..D11`, then `F01..F08`), the last `6,309` windows of `aug3` consist solely of `~95%` of `D11` (`1,009` windows) plus **100% of `F01`–`F08`** (`5,300` windows: `2,239` falls + `3,061` non-falls). Validation has `35.49%` falls (vs `14.20%` overall) and **zero windows from `D01`–`D10`** (completely excluding the hardest false-alarm ADLs `D08`, `D05`, `D07`, `D09`), and validates on 100% synthetic/augmented data rather than clean raw windows.
  4. **Pre-split normalization leakage:** `MEAN` and `STD` are computed on all of `Xa` before the 10% validation slice is separated.
- **Proposed Future Methodology:** For final deployment training, either: (a) hold out a clean, unaugmented, stratified subject-level validation set (e.g., 4–5 subjects) strictly before augmentation and normalization to drive EarlyStopping and monitor generalization, or (b) determine the fixed training epoch budget from the leak-free nested CV inner folds and train the final deployment model on 100% of subjects for that fixed epoch count without a leaked validation split.

### 4.3 Threshold Selection Bias (Area G)
- **[CONFIRMED IMPLEMENTATION ISSUE] Post-Hoc Threshold Tuning on Outer Test Predictions:**
  In Cell 8, `BEST_THR = 0.45` is chosen by maximizing F2-score directly on the concatenated outer-fold test predictions (`oof_prob`, `oof_true`), and then the same `oof_prob` is used to report `F2 = 0.8588`, confusion matrix (`TP=2004, FN=235, FP=707, TN=12826`), and activity false-alarm rates. This introduces optimistic threshold-selection bias on top of the Cell 7 EarlyStopping leakage.
- **[CONFIRMED IMPLEMENTATION ISSUE] Threshold-Objective & Operating-Point Observation:**
  - `BEST_THR = 0.45` yields `F2 = 0.8588`, Recall `89.50%`, Precision `73.92%`, `707` false alarms, `235` missed falls.
  - At `thr = 0.50`, F2 is virtually identical (`0.8584`, delta `-0.0004`), while false alarms drop by `13.6%` (`707 -> 611`), Precision increases to `76.45%`, and Recall is `88.57%` (+21 missed falls).
  - Furthermore, `221 / 707` (`31.3%`) of false alarms at `0.45` occur on non-fall boundary windows (`< 30%` overlap) inside fall trials `F01`–`F08`, while `486 / 707` (`68.7%`) occur on pure ADL trials `D01`–`D11` (dominated by `D08` jumping `22.57%`, `D05` rapid sitting `16.73%`, `D07` bending/squatting `16.49%`, `D09` running `14.29%`).
- **[CONFIRMED IMPLEMENTATION ISSUE] Uncalibrated Threshold Transfer:** `BEST_THR = 0.45` was tuned on unclipped float32 CV fold models, then applied unchanged to the `±6.0σ`-clipped, INT8-quantized final model without validation recalibration.
- **Intended Future Methodology:** Select per-fold thresholds exclusively on inner subject-level validation predictions, evaluate each outer test fold using its inner-selected threshold, and evaluate precision/recall/F1/F2 trade-offs aligned with balanced high-recall, low-false-alert objectives.

---

## 5. Normalization & Preprocessing Audit (Area D)

1. **[CONFIRMED IMPLEMENTATION ISSUE] Clipping Mismatch Between CV and Final/Deployed Model:**
   - Cell 7 (CV): **No clipping** is applied to `Xtr_n` or `Xte_n`.
   - Cell 10 (Final model) & `firmware.bin`: Inputs are clipped to `[-6.0, +6.0]` (`0.2036%` of values clipped in Cell 10).
   - Consequently, CV does not evaluate the exact preprocessing pipeline deployed to ESP32-S3. (Note: [`README_ML_SYSTEM.md`](file:///d:/Fall_Detection_Latest/README_ML_SYSTEM.md#L117) inaccurately states clipping is done inside the CV fold loop.)
2. **[CONFIRMED IMPLEMENTATION ISSUE] Minor Precision Truncation in Exported C Constants:**
   - Cell 10 prints `MEAN` and `STD` rounded to 4 decimal places (`:.4f`), and binary inspection confirms those 4-decimal floats are compiled into `firmware.bin`, whereas `Xn` in Python uses float32 precision from full `Xa` stats (negligible numerical impact, but worth standardizing via `deploy_params.json`).
3. **[POTENTIAL RISK REQUIRING VERIFICATION] Normalization Computed on Augmented Data:**
   - Both Cell 7 and Cell 10 compute `mu`/`sd` on *augmented* training windows (`Xtr` / `Xa`) rather than raw training windows. Because 75% of windows undergo uniform 3D SO(3) rotation, axial means shift toward `~0` and axial stds equalize (`6.50–6.76 m/s²`). This is leak-free inside CV (training-only) and consistent between Cell 7 and Cell 10, but alters input scaling compared to unaugmented live IMU streams.
4. **[POTENTIAL RISK REQUIRING VERIFICATION] Raw Sensor CSV Integrity & Firmware Unit Alignment:**
   - `load_trial` does not check for NaNs, duplicate timestamps, or long sampling dropouts before `np.interp` (cannot verify without Kaggle CSVs).
   - Binary inspection of `firmware.bin` confirmed exact embedding of `MEAN[8]`, `STD[8]`, `CLIP=6.0f`, `FALL_THRESHOLD=0.45f`, `IN_SCALE`, and `OUT_SCALE`, **but C++ firmware source files are not in the workspace**. Therefore, exact channel ordering (`ax, ay, az, gx, gy, gz, A, G`), physical units (`m/s²` vs `g`, `rad/s` vs `deg/s` — notably `firmware.bin` logs `Accel: %4.2f G` and `Gyro: %5.1f`), and sliding-window stride on the QMI8658 driver must be verified against the firmware C++ source.

---

## 6. Augmentation Audit (Area E)

- **Verified:** In Cell 7 (CV), `augment_set` is called strictly inside the fold loop on `Xtr, ytr, gtr` only; `Xte` is never augmented. Magnitude channels `A` and `G` are correctly recomputed at the end of `augment()`.
- **[CONFIRMED IMPLEMENTATION ISSUE] `time_warp` Asymmetric Edge Clamping & Truncation:**
  In Cell 5:
  ```python
  src = np.clip(np.arange(n) * rate, 0, n - 1)
  ```
  - When `rate = 1.15` (faster): the last **17 samples (`13.3%`, `0.34 s`)** are clamped to `w[127]`, creating an artificial flat-line/zero-motion plateau at the end of the window — which mimics post-fall immobility!
  - When `rate = 0.85` (slower): `src` ends at index `107.95`, **truncating the final `19` samples (`0.38 s`)** — potentially removing a fall impact near the end of the window while preserving the `Fall` label.
- **[CONFIRMED IMPLEMENTATION ISSUE] Sensor Noise Model vs. Actual Watch IMU Mismatch:**
  Augmentation noise/bias parameters (`ACC_NOISE_SIGMA=0.04`, `GYR_NOISE_SIGMA=0.004`, `SCALE_ERR_STD=0.015`, `ACC_BIAS_RANGE=0.15`) are explicitly labeled as measured from an **MPU9250**, whereas binary inspection of `firmware.bin` reveals the deployed watch uses a **QMI8658** IMU (`[Direct QMI8658] Initialized on 0x%02X. Gyro Bias: ...`).
- **[POTENTIAL RISK REQUIRING VERIFICATION] Full SO(3) 3D Rotation vs. Gravity/Posture Information:**
  Applying uniform 3D SO(3) rotation to 100% of augmented copies (75% of training data) provides full orientation invariance, which is beneficial for arbitrary wrist angles, but also randomizes gravity direction uniformly over the sphere—potentially weakening vertical-axis posture cues if wrist/waist orientation is partially consistent. Also note `README_ML_SYSTEM.md` claims `accel_y/accel_z` track standing-vs-lying posture despite full SO(3) augmentation.
- **[POTENTIAL RISK REQUIRING VERIFICATION] Unmodeled Gyroscope Drift & Physical Time-Warp Scaling:**
  Residual DC bias is added to accelerometer axes only (`gyro_bias` is not augmented, despite QMI8658 gyro bias calibration in firmware). Also `time_warp` does not scale angular velocity `g` by `rate`, and `np.sign(np.diag(r))` in `random_rotation` has a theoretical zero-diagonal edge case (`np.sign(0) == 0`).

---

## 7. Reproducibility & Training Mechanics Audit

- **[CONFIRMED IMPLEMENTATION ISSUE] Incomplete Determinism Controls:**
  Cell 0 sets `np.random.seed(42)` and `tf.random.set_seed(42)`, but does not set `random.seed(42)`, `PYTHONHASHSEED`, `tf.config.experimental.enable_op_determinism()`, or per-fold seed resets before `build_cnn()`. GPU runs on Tesla T4 will exhibit run-to-run variance.
- **[CONFIRMED IMPLEMENTATION ISSUE] Weighted Training Loss vs. Unweighted Validation Loss:**
  In Keras, `class_weight=cw` scales training loss (`w0 ≈ 0.58`, `w1 ≈ 3.52`) while `val_loss` monitored by `EarlyStopping` is unweighted binary cross-entropy. Because the training objective heavily upweights positives (~6.04× relative), the model outputs shifted probabilities that can raise unweighted `val_loss` even as discrimination improves (or trigger early stopping suboptimally).
- **[CONFIRMED IMPLEMENTATION ISSUE] Stray Duplicate Cell & Unused Metadata:**
  Cell 14 duplicates Cell 3's timestamp parsing and overwrites `TS` at the end of the notebook. Cell 12's `deploy_params.json` omits `clip` (`6.0`) and `freq` (`50`).

---

## 8. Embedded Deployment Audit (Area H)

Verified directly from Notebook Cells 10–13, [`model_data (3) (1).h`](file:///d:/Fall_Detection_Latest/model_data%20%283%29%20%281%29.h), and [`watch_firmware_latest_v2/firmware.bin`](file:///d:/Fall_Detection_Latest/watch_firmware_latest_v2/firmware.bin):

| Deployment Parameter | Value / Finding | Verification Status |
|---|---|---|
| Target MCU | ESP32-S3 (Xtensa LX7 dual-core, 512 KB SRAM) | Verified (`esp32-s3-devkitc-1` in firmware) |
| TFLM Runtime | `Chirale_TensorFLowLite` with CMSIS-NN int8 kernels | Verified in `firmware.bin` |
| Input Tensor | Shape `(1, 128, 8)`, dtype `int8`, `scale=0.04705882` (`12/255`), `zp=-1` | Verified in notebook, header & firmware |
| Output Tensor | Shape `(1, 1)`, dtype `int8`, `scale=0.00390625` (`1/256`), `zp=-128` | Verified in notebook, header & firmware |
| Normalization & Clip | `MEAN[8]`, `STD[8]` (4dp), `CLIP = 6.0f`, `FALL_THRESHOLD = 0.45f` | Verified identical in `firmware.bin` |
| FlatBuffer Size | `44,056 bytes` (`43.02 KB`), `alignas(16)` | Verified byte-for-byte match between `model_data (3) (1).h` and `firmware.bin` |
| TFLite Conversion | `Optimize.DEFAULT`, `TFLITE_BUILTINS_INT8`, 500-sample `representative_dataset` | Verified in Cell 11 |
| IMU Hardware | `Direct QMI8658` (firmware) vs `MPU9250` (notebook comments) | Confirmed mismatch in comments/noise profile |
| Tensor Arena & Latency | Exact `tensor_arena` bytes and latency not present in notebook or workspace source | Unavailable (C++ source absent) |

Findings:
1. **[CONFIRMED IMPLEMENTATION ISSUE] Quantized Model Evaluation Uses Training Samples Only:**
   Cell 13 evaluates float-vs-INT8 parity on `300` random samples drawn from **`Xn` (the augmented training set used for both training and PTQ calibration)**, and reports agreement only (`99.67%`)—not ground-truth Recall, Precision, F1, or FP/FN of the INT8 model on unseen subjects.
2. **[POTENTIAL RISK REQUIRING VERIFICATION] Firmware Source & On-Device Preprocessing Parity:**
   Because C++ source files are absent from `d:\Fall_Detection_Latest` (only compiled `.bin` files exist), unit conversions (`QMI8658` raw -> `m/s²`, `rad/s`), channel order, circular buffer indexing, and tensor arena headroom (`[ 44KB Model In Heap ]` observed in `firmware.bin`) must be verified against the firmware repository before flashing any updated model.
3. **[POTENTIAL RISK REQUIRING VERIFICATION] Unstratified PTQ Representative Dataset:**
   Cell 11 samples 500 windows uniformly at random from `Xn` (~71 falls, ~429 ADLs). Stratifying the calibration dataset to ensure balanced coverage of extreme high-G fall impacts and vigorous ADLs reduces risk of activation clipping under INT8.
4. **[SUGGESTED FUTURE IMPROVEMENT] ESP32-S3 Constraints for Future Architecture Changes:**
   Any future CNN improvements must remain strictly `TFLITE_BUILTINS_INT8`-compatible (avoiding ops unsupported by `Chirale_TensorFLowLite` / CMSIS-NN), preserve Conv-BN-ReLU folding, and fit comfortably within ESP32-S3 SRAM (`tensor_arena`) and real-time inference budget (`< 640 ms` window stride, targeting `< 20 ms` inference).

---

## 9. Prioritized Corrections for Task 2 (and Roadmap Beyond)

### Priority 1 — Task 2: Leak-Free Reproducible Evaluation Harness (Mandatory Before Model Changes)
1. **Fix CV EarlyStopping leakage (Area B) [Confirmed]:** Implement nested subject-level CV — keep outer test subjects strictly untouched; split outer training subjects into inner train/validation subjects for `EarlyStopping` and model selection.
2. **Audit subject-level class counts & evaluate `StratifiedGroupKFold` (Area A) [Confirmed]:** Log exact window/fall/ADL counts per subject and per fold on WEDA; switch from `GroupKFold` to `StratifiedGroupKFold(n_splits=5)` (with documented justification) so all folds and inner splits have balanced fall representation. Fail loudly on invalid subject IDs instead of silently assigning `subj = 0`.
3. **Fix post-hoc threshold selection bias (Area G) [Confirmed]:** Select classification thresholds using **inner validation predictions only**, evaluate outer test folds with those inner-selected thresholds, and log precision/recall/F1/F2/PR-AUC/ROC-AUC plus FP/FN breakdowns (separating pure ADL `D01–D11` FPs from fall-trial boundary `F01–F08` FPs).
4. **Align CV and deployment preprocessing (Area D) [Confirmed]:** Apply `CLIP = 6.0` consistently in CV folds (using training-fold `mu`/`sd`) so CV reflects the deployed preprocessing pipeline.
5. **Fix final-model training validation leakage (Area C) [Confirmed]:** Replace `validation_split=0.1` on unshuffled augmented data with a clean subject-level validation split (computed before augmentation and normalization) or fixed epoch budget derived from nested CV.
6. **Evaluate INT8 quantized models on unseen outer-fold test subjects (Area H) [Confirmed]:** Measure actual Recall, Precision, F1, F2, and float-vs-INT8 parity on held-out test subjects—not on 300 training samples.
7. **Tighten reproducibility & clean notebook hygiene [Confirmed]:** Set Python `random`, NumPy, and TensorFlow seeds consistently per fold, enable determinism where supported, remove duplicate Cell 14, and include `clip` and `freq` in `deploy_params.json`.

### Priority 2 — Subsequent Tasks (After Clean Baseline Is Reproduced)
8. **Fix `time_warp` boundary artifacts & align sensor augmentation (Area E) [Confirmed / Suggested]:** Center-anchor or trial-level time warping to eliminate the 0.34 s artificial end-of-window freeze; measure actual QMI8658 noise/bias characteristics and test ablation of full SO(3) vs constrained rotation.
9. **Address class weighting vs unweighted validation monitoring & balanced precision/recall [Suggested]:** Evaluate focal loss / calibrated class weights / probability calibration and PR-AUC-driven threshold selection to cut false alarms on `D08`, `D05`, `D07`, `D09` while maintaining high recall.
10. **Lightweight ESP32-S3-friendly architecture & feature improvements [Suggested]:** Explore multi-scale 1D convolutions, depthwise separable Conv1D, squeeze-and-excitation / channel attention, and temporal pooling (GAP + GMP) verified against TFLM CMSIS-NN INT8 constraints.
