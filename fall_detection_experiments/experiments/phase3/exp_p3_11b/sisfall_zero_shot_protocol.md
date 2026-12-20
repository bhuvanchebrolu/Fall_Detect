# EXP-P3-11B — SisFall Zero-Shot Cross-Location External Evaluation Protocol

**Protocol Status:** **`1. READY`** — All sensor, preprocessing, model, threshold, and statistical choices are frozen and anchored to verified WEDA/SisFall artifacts. **`EXP-P3-11C` inference is APPROVED** (not executed in this step).

**Scientific Framing:** This is a **strictly zero-shot, cross-dataset, cross-location stress test** (wrist-trained `InceptionLite_L1` → waist-mounted SisFall IMU). It is **NOT** a primary wrist-to-wrist validation experiment. No training, fine-tuning, calibration, normalization fitting, or threshold selection on SisFall is permitted.

---

## 1. Frozen Scope & Dataset
- **Source Dataset:** Verified local SisFall (`EXP-P3-11A`, `PASS`): `D:\Fall_Detection_Latest\data\sisfall\extracted\SisFall_dataset\` (archive SHA-256 `7F0DD1583E39FEE0F402A6855976EB12517F7EAECDACCE871D5B3421793AD665`).
- **Loader Filter (Mandatory):** Exclude all `__MACOSX` and `._*` AppleDouble resource-fork entries; load strictly the `4,505` verified `.txt` trial files (`1,798` falls across `F01–F15`; `2,707` ADLs across `D01–D19`, `14.535` hr).
- **Independent Subject Units:** `38` participants (`23` young `SA01–SA23`, ages 19–30; `15` elderly `SE01–SE15`, ages 60–75). Note: **`SE06` is the sole elderly participant with fall trials (`75` falls)**; `SE01–SE05` and `SE07–SE15` (`14` subjects) performed ADLs only (`0` falls).

## 2. Frozen Pipeline Summary
1. **Sensor & Channel Mapping** (see `sisfall_channel_mapping.csv`):
   - Accelerometer: **`ADXL345`** (`±16g`, 13-bit, cols 0–2) → `m/s²` (`72×` fewer saturated samples than `MMA8451Q`, `D01` median `|A| = 9.789 m/s²`).
   - Gyroscope: **`ITG3200`** (`±2000 °/s`, 16-bit, cols 3–5) → `rad/s`.
   - Channel order: `[accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z, A, G]` (`128 × 8`).
   - Coordinate alignment: **No synthetic rotation** applied; waist-vs-wrist axis mismatch is explicitly documented as a domain shift.
2. **Sampling & Preprocessing** (see `sisfall_preprocessing_specification.md`):
   - `200 Hz → 50 Hz` exact `4×` zero-phase anti-aliased decimation (`scipy.signal.resample_poly(x, 1, 4)` per trial, before computing `A, G`).
   - No WEDA burst-dejittering (SisFall is uniformly hardware-timed at `200 Hz`).
   - Windowing: `128` samples (`2.56 s`), stride `32` samples (`0.64 s`), trailing incomplete window dropped (`0/4,505` trials `< 128` samples).
   - Normalization: Exact frozen WEDA `inner_train` `(mean, std, clip=6.0)` per fold `k ∈ {1..5}` from `phase2b/strategy_c2/completed_folds/fold_{k}_complete.json`.
   - Sensitivity check (secondary): Repeat inference with `±4g` (`±39.2266 m/s²`) accelerometer clipping to separate WEDA Fitbit Sense range shift from waist-vs-wrist location shift.
3. **Model & Threshold Freeze** (see `sisfall_threshold_freeze_audit.md`):
   - Evaluate all `5` frozen `InceptionLite_L1` fold checkpoints (`fold_{1..5}_best.weights.h5`) independently using each fold's paired WEDA normalizer and frozen WEDA `inner_val` thresholds (`val_ev100` primary, `val_f1_max` secondary, `0.45` historical reference). Report **5-fold mean ± SD** and per-fold results; never select the best fold on SisFall.
4. **Trial-Level Evaluation & Statistics** (see `sisfall_trial_level_evaluation_specification.md`):
   - Trial-level fall recall (overall, young, elderly `SE06`, per `F01–F15`), ADL trial specificity, ADL FP trial rate, **Episode-level ADL FA/hr** and **Trial-level ADL FP/hr** (overall, young, elderly, per `D01–D19`).
   - Detection latency: **`UNAVAILABLE`** (SisFall lacks fall-onset timestamps).
   - Uncertainty: Subject-clustered bootstrap (`B = 2,000` resamples over the `38` independent subjects, stratified by cohort where applicable; `SE06` elderly fall recall reported as exact single-subject binomial CI without falsely bootstrapping `N=1` subject).

## 3. Protocol Audit & Known Limitations
| Audit Item | Finding | Impact / Mitigation |
| :--- | :--- | :--- |
| **Sensor units** | Exact SI match (`m/s²`, `rad/s`) verified (`D01` `|A| = 9.789 m/s²`) | None |
| **Coordinate conventions** | Waist-mounted board vs. wrist-worn Fitbit Sense; no shared anatomical frame | Documented as primary domain shift; no invented rotation; `InceptionLite_L1` was trained with `random_3d_rotation=true` |
| **Dynamic range** | `ADXL345` (`±16g`) vs. WEDA Fitbit Sense (`±4g`) | Secondary `±4g`-clipped ablation isolates range shift from location shift |
| **Preprocessing** | Offline zero-phase `resample_poly` vs. future causal ESP32-S3 filter | Explicitly distinguished; offline zero-phase valid for benchmark |
| **Label granularity** | Trial-level only (no fall-onset timestamps) | Strictly trial-level recall & ADL FA/hr; latency marked `UNAVAILABLE` |
| **Elderly fall cohort** | Only `1/15` elderly subjects (`SE06`) has fall trials | Report `SE06` separately; never generalize `N=1` elderly fall recall to all elderly |
| **Threshold freeze** | 5 fold-specific WEDA `inner_val` thresholds frozen (`selected_parameters.json`) | Resolved by 5-fold independent evaluation (mean ± SD); zero SisFall tuning |
