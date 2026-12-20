# EXP-P3-10: SisFall External Dataset Compatibility Audit

**Benchmark Model (Frozen):** `InceptionLite_L1` (`24,929` params, `128 × 8` input at `50 Hz`, SI units `m/s²` and `rad/s`, trained on wrist-worn WEDA-FALL).  
**Local Availability:** SisFall is **not yet downloaded** under `D:\Fall_Detection_Latest\data\` (only `weda-dataset` and UP-Fall `CompleteDataSet.csv` are present). Specifications below are verified from Sucerquia et al. (*Sensors* 2017) and SisFall `Readme.txt`.

---

## 1. Technical Compatibility Breakdown

1. **Subjects & Demographics:** **`38` subjects** — `23` young adults (`19–30 yrs`) and **`15` elderly adults (`60–75 yrs`)**. Elderly participants performed ADLs only (except one 60-year-old Judo expert who also simulated falls).
2. **Sensors, Placement & Device:** Custom Freescale Kinetis `MKL25Z128VLK4` board mounted at the **waist (belt)** containing:
   - `ADXL345` 3-axis accelerometer (`±16g`, 13-bit ADC) — preferred over `MMA8451Q` (`±8g`, 14-bit) for wider impact headroom.
   - `ITG3200` 3-axis gyroscope (`±2000 °/s`, 16-bit ADC).
3. **Sampling Rate & Timestamps:** Uniform **`200 Hz`** hardware-timed sampling stored as 9-column semicolon-separated `.txt` files (no explicit timestamp column; sample index `i` maps directly to `t = i / 200.0 s`).
4. **SI Unit Conversion & 8-Channel Construction (100% Valid):**
   - `a_si = raw_adxl * (2 * 16 / 2^13) * 9.80665` (`m/s²`)
   - `g_si = raw_itg * (2 * 2000 / 2^16) * (π / 180.0)` (`rad/s`)
   - `|A| = ||a_si||₂`, `|G| = ||g_si||₂` → exact 8-channel WEDA layout `[ax, ay, az, gx, gy, gz, |A|, |G|]`.
5. **200 Hz → 50 Hz Decimation (100% Valid):** Exact `4×` zero-phase anti-aliased decimation (`scipy.signal.resample_poly(x, 1, 4)`) preserves all `0–25 Hz` dynamics without inventing any unobserved measurements.
6. **Saturation & Clipping:** `ADXL345` (`±16g`) rarely saturates compared to WEDA's Fitbit Sense (`±4g` = `±39.2 m/s²`). Both native and `±4g`-clipped inputs should be evaluated during stress testing to separate clipping shift from location shift.
7. **Usable Scale & Annotations:** **`4,505` recordings** — **`1,798` fall trials** (`15` fall types, `15 s` each) and **`2,707` pure-ADL trials** (`19` ADL types, `12–100 s` each, **`~12+` hours** of ADL). Labels are **trial-level only** (no manual fall-onset timestamps), so trial-level recall and pure-ADL episode FA/hr are the valid metrics (precise latency cannot be reported).
8. **Waist-Placement Limitation (Critical):** Waist kinematics differ fundamentally from wrist kinematics (no arm-swing spikes, lower wrist-bracing jerk, different trunk-vs-forearm gravity orientation). A wrist-trained CNN evaluated zero-shot on waist data will experience **anatomical domain shift** that cannot be cleanly separated from cross-subject generalization.

---

## 2. Final Decision

**Classification:** **`2. Suitable only for cross-location stress testing.`**

- **Why not #1 (Primary Zero-Shot):** Waist placement violates the wrist-placement assumption of `InceptionLite_L1`.
- **Why not #3 (Unsuitable):** SisFall has clean `200 Hz` uniform 6-axis IMU data (`4×` valid decimation to `50 Hz`), exact SI conversion, `1,798` falls, and **`~12+` hours of elderly + young ADLs** — making it an ideal **secondary cross-location & elderly-ADL stress test** (and a strong candidate if future work adds multi-location training or domain adaptation).
