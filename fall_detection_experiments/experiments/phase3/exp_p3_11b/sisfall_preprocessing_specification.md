# EXP-P3-11B — SisFall Preprocessing Specification

## 1. Sensor Selection Justification
- **Selected Accelerometer:** **`ADXL345`** (columns `0–2`, `±16g`, 13-bit ADC).
  - **Rejected:** `MMA8451Q` (columns `6–8`, `±8g`, 14-bit ADC) — `EXP-P3-11A` verified `1,076` saturated samples (`72×` higher than `ADXL345`'s `15` saturated samples) and a resting `D01` median `|A| = 9.568 m/s²` vs. `ADXL345`'s `9.789 m/s²` (matching `9.80665 m/s²`). Sensors are **not** combined.
- **Selected Gyroscope:** **`ITG3200`** (columns `3–5`, `±2000 °/s`, 16-bit ADC; `9` saturated samples, `0.00006%`).
- **Axis Conventions:** No axis permutation, sign flip, or synthetic 3D rotation is applied. SisFall's waist-belt coordinate frame cannot be rigidly aligned to WEDA's left-wrist smartwatch frame; this coordinate & anatomical difference is explicitly preserved as the cross-location domain shift.

## 2. Sampling & Anti-Aliased Decimation (`200 Hz → 50 Hz`)
- **Input Sampling:** Uniform hardware-timed `200 Hz` (`Δt = 0.005 s`, no timestamp column).
- **WEDA Burst-Dejittering:** **NOT applied.** WEDA Strategy C2 burst-dejittering (`burst_gap_threshold_sec=0.030`, `long_gap_threshold_sec=0.300`) corrects Fitbit Sense Bluetooth packet bursts; SisFall has uniform `200 Hz` hardware sampling with no packet-burst artifacts.
- **Decimation Method:** `scipy.signal.resample_poly(x, up=1, down=4, axis=0, padtype='line')` applied independently to each trial's 6-axis SI array `[ax, ay, az, gx, gy, gz]`.
  - **Filter Design:** SciPy default polyphase FIR low-pass filter (`half_len = 10 * max(up, down) = 40` → `81`-tap FIR, Kaiser window `β = 5.0`, cutoff `f_c = 25.0 Hz` = exact Nyquist of `50 Hz`, stopband attenuation `~54 dB`).
  - **Phase Behavior:** Linear-phase / **zero-phase** (symmetric FIR with group delay compensated by `resample_poly`).
  - **Edge Handling:** `padtype='line'` (linear extrapolation of boundary values) to prevent zero-padding step transients on `~9.81 m/s²` gravity channels.
  - **Output Rate & Sample Counts:** Exact `50.0 Hz` (`N_50 = ceil(N_200 / 4)`). Across all `4,505` SisFall trials, `N_200 ∈ [1,999, 36,000]` → `N_50 ∈ [500, 9,000]` (`0` trials below `128` samples).
- **Magnitude Channels:** Compute `A = sqrt(ax² + ay² + az²)` and `G = sqrt(gx² + gy² + gz²)` **after** decimation to `50 Hz` (matching WEDA's 50 Hz magnitude definition).
- **Offline vs. ESP32-S3 Causal Note:** Zero-phase `resample_poly` is strictly for this offline benchmark. A future real-time ESP32-S3 firmware pipeline receiving `>50 Hz` IMU data must use a causal low-pass IIR/FIR filter (e.g., 2nd/4th-order Butterworth IIR) before decimation, or configure the hardware IMU ODR directly to `50 Hz` with onboard DLPF.

## 3. Windowing & Frozen Normalization
- **Window Length:** `128` samples (`2.56 s`), matching `configs/strategy_c2.json`.
- **Window Stride:** `32` samples (`0.64 s`), matching `configs/strategy_c2.json`.
- **Trial Boundaries & Incomplete Windows:** Windows never cross trial boundaries. Trailing samples `< 128` at the end of a trial are dropped (`range(0, N_50 - 128 + 1, 32)`). No zero-padding.
- **Normalization (Strictly Frozen WEDA):** For each fold `k ∈ {1..5}`, apply:
  `X_norm = np.clip((X - mu_k) / sd_k, -6.0, 6.0)`
  using the exact frozen `normalization['mean']`, `normalization['std']`, and `normalization['clip'] = 6.0` from `fall_detection_experiments/experiments/phase2b/strategy_c2/completed_folds/fold_{k}_complete.json`. **Zero statistics are computed from SisFall.**
- **Secondary Range-Shift Ablation (`±4g` Clipping):** Repeat the exact pipeline with `ax, ay, az` clipped to `[-39.2266, +39.2266] m/s²` (`±4g`) prior to magnitude computation and normalization, to separate WEDA's `±4g` Fitbit Sense range from waist-vs-wrist location shift.
