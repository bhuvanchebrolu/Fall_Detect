# EXP-P3-08: Independent Dataset Compatibility Audit

**Benchmark Model (Frozen):** `InceptionLite_L1` (`24,929` params, `46.27 KB` INT8, Strategy C2 50 Hz input `128 × 8` = `[ax, ay, az, gx, gy, gz, |A|, |G|]` in `m/s²` and `rad/s`, trained on wrist-worn WEDA-FALL).  
**Local Availability Check:** Neither UP-Fall nor SisFall is currently downloaded under `D:\Fall_Detection_Latest\data\` (only `weda-dataset` is present). Specifications below are verified from primary published dataset documentation.

---

## 1. Dataset-by-Dataset Technical Audit

### 1.1 UP-Fall Detection Dataset (Left-Wrist Sensor)
- **Placement & Device:** **Left wrist**, MbientLab MetaSensor (MetaMotionR) — **matches WEDA-FALL's wrist placement** while testing a completely unseen sensor hardware and cohort.
- **Channels & Units:** 3-axis accelerometer (`g`) + 3-axis gyroscope (`deg/s`). Deterministic physical conversion to WEDA's 8 channels is **100% valid**:
  - `a_si = a_g * 9.80665` (`m/s²`), `g_si = g_deg * (π / 180.0)` (`rad/s`), `|A| = ||a_si||₂`, `|G| = ||g_si||₂`.
  - Note: WEDA-FALL's Fitbit Sense clips at `±4g` (`±39.2 m/s²`), whereas MbientLab MetaSensor has a wider dynamic range (`±16g`); soft-clipping or reporting both unclipped and `±4g`-clipped sensitivity is recommended, while channel normalization uses the **frozen WEDA `inner_train` `mu/sd` and `±6σ` clip**.
- **CRITICAL Sampling-Rate Gate:**
  - **Raw MetaSensor logs (`100 Hz`):** Valid `2×` anti-aliased decimation (`100 Hz → 50 Hz`, zero-phase low-pass `< 25 Hz`) **without inventing unobserved measurements**.
  - **Consolidated/synced multimodal CSV (`~18.4 Hz`):** **INVALID** for zero-shot 50 Hz evaluation — upsampling `18.4 → 50 Hz` cannot recover `9.2–25 Hz` impact dynamics and would produce misleading results.
- **Scale & Annotations:** `17` young subjects (`18–24 yrs`, `0` elderly), `5` fall types × `3` trials (`~255` falls, `10 s` each), `6` ADL types × `3` trials (`~306` ADL trials, `10–60 s`). Provides trial-level activity labels (no manual 4-phase `start_time/end_time` CSV like WEDA), so **trial/event-level recall and pure-ADL episode FA/hr** are the valid primary metrics.

### 1.2 SisFall (Waist-Mounted Stress Test)
- **Placement & Device:** **Waist (belt-mounted)** custom board with `ADXL345` (`±16g`, 13-bit ADC), `MMA8451Q` (`±8g`, 14-bit ADC), and `ITG3200` (`±2000 °/s`, 16-bit ADC).
- **Sampling Rate & Units:** Uniform **`200 Hz`** → exact `4×` anti-aliased decimation (`200 → 50 Hz`) with zero invented measurements. Documented ADC-to-SI formulas convert raw integers to `m/s²` and `rad/s` cleanly (`ADXL345` preferred over `MMA8451Q` for wider `±16g` impact headroom).
- **Scale & Population:** **`38` subjects** (`23` young `19–30 yrs` + **`15` elderly `60–75 yrs`**), `15` fall types (`~1,798` falls, `15 s`), `19` ADL types (`~2,707` ADLs, `~12+` hours).
- **Critical Incompatibility:** **Waist placement ≠ wrist placement.** Wrist-trained models rely on wrist-specific kinematics (arm swing, wrist impact bracing, watch orientation). Direct zero-shot evaluation on SisFall confounds **anatomical location shift (wrist → waist)** with true generalization failure, making it unsuitable as a primary zero-shot benchmark, though valuable as a **secondary cross-location & elderly-ADL stress test**.

---

## 2. Conclusions & Decision Summary

1. **Recommended Primary External Dataset:** **UP-Fall (Left-Wrist Sensor, `100 Hz` raw MetaSensor logs)** — it is the only candidate with matching **wrist placement**, both **3-axis accel + 3-axis gyro**, and a native sampling rate (`100 Hz ≥ 50 Hz`) allowing physically valid decimation without inventing data. Use **SisFall** only as a clearly labeled **secondary cross-location / elderly-ADL stress test**.
2. **Is Zero-Shot Evaluation Technically Valid?**
   - **UP-Fall (`100 Hz` raw wrist logs):** **YES** (at the event/trial level and pure-ADL episode FA/hr level), **provided** the raw `100 Hz` logs are obtained and verified (NOT the `18.4 Hz` synced CSV).
   - **SisFall (`200 Hz` waist):** **Only as a cross-location stress test**, not as an apples-to-apples wrist generalization test.
3. **Exact Preprocessing Adaptations Required:**
   - Unit conversion (`g → m/s²`, `deg/s → rad/s`) + magnitude computation (`|A|, |G|`).
   - Timestamp sanitization (sort + deduplicate) + zero-phase anti-aliased decimation (`100 Hz → 50 Hz` for UP-Fall; `200 Hz → 50 Hz` for SisFall).
   - Identical `128`-sample (`2.56 s`) windows, `32`-sample (`0.64 s`) stride, and **frozen WEDA `inner_train` normalization (`mu, sd, clip=6.0`)** and **frozen WEDA `inner_val` thresholds** (zero external tuning!).
4. **Expected Limitations:**
   - UP-Fall has **no elderly subjects**, **no exact fall-onset timestamps** (limiting latency/window-level metrics), and different wrist axis conventions (mitigated by WEDA's 3D-rotation augmentation during training, though sensor-frame axis alignment should still be verified!).
   - Both datasets remain scripted lab clips (not 24-hour free-living wear).
5. **Proceed to External Validation?** **YES — proceed to Experiment 2 (`UP-Fall` raw `100 Hz` left-wrist zero-shot evaluation)** once the user downloads/confirms the raw `100 Hz` UP-Fall wrist CSVs under `D:\Fall_Detection_Latest\data\up-fall\`. Do NOT use the `18.4 Hz` consolidated CSV.
