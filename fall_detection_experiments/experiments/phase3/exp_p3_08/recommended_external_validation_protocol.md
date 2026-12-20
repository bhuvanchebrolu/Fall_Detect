# Recommended External Validation Protocol (Zero-Shot `InceptionLite_L1`)

**Strict Anti-Leakage Rule:** External datasets are **100% evaluation-only**. Never retrain, fine-tune, re-normalize on external statistics, or tune thresholds on external data.

## 1. Pre-Evaluation Verification Gate (Mandatory Before Inference)
1. **Confirm Raw `100 Hz` UP-Fall Left-Wrist Files:** Verify `median(Δt) ≈ 0.010 s` (`~100 Hz`), `0` NaNs, and presence of 3-axis accel (`g`) + 3-axis gyro (`deg/s`). **Abort** if only the `~18.4 Hz` synced CSV is present.
2. **Audit Axis & Magnitude Sanity:** Verify resting `|A| ≈ 9.81 m/s²` after `× 9.80665` and resting `|G| ≈ 0 rad/s` after `× π/180`.

## 2. Deterministic External Preprocessing Pipeline
1. Sort timestamps monotonically and merge exact duplicates by mean.
2. Convert to SI units (`m/s²`, `rad/s`) and apply zero-phase anti-aliased decimation (`scipy.signal.resample_poly(x, 1, 2)` for `100 → 50 Hz`, or `(1, 4)` for SisFall `200 → 50 Hz`).
3. Compute `|A|` and `|G|` after decimation to form `(N, 8)` channels `[ax, ay, az, gx, gy, gz, |A|, |G|]`.
4. Slice into `128`-sample (`2.56 s`) windows with `32`-sample (`0.64 s`) stride (strictly within each recording; never cross recording boundaries).

## 3. Frozen Model Ensemble / Fold Evaluation
- Evaluate all **5 frozen `InceptionLite_L1` fold checkpoints** (`exp_p3_06/checkpoints/fold_{1..5}_best.weights.h5`), each using its **own frozen WEDA `inner_train` `(mu, sd, clip=6.0)`** and **own frozen WEDA `inner_val` thresholds (`val_f1_max` and `val_ev100`)**.
- Report **mean ± SD across the 5 frozen fold models** (and 5-fold probability ensemble as a secondary diagnostic):
  - **Trial/Event-Level Fall Recall** (`detected_fall_trials / total_fall_trials`), broken down by fall type and subject.
  - **Pure-ADL False-Alarm Episodes / Hour** & **False-Alert Duration (s/hr)**, broken down by ADL activity and subject.
  - **Trial-Level PR-AUC / ROC-AUC** (using `max(p)` per trial, since UP-Fall/SisFall lack WEDA's manual 4-phase timestamps).
  - **Sensitivity Check:** Report both native dynamic range and `±4g`-clipped (`±39.2 m/s²`) inputs to isolate Fitbit-clipping domain shift.
