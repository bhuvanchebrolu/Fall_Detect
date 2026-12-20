# UP-Fall Dataset — Raw Sensor Availability Audit

**Mode:** Strictly read-only inspection of `D:\Fall_Detection_Latest\data\` (excluding `weda-dataset`). Zero modifications, zero upsampling, zero model evaluation.

## 1. Local File Inventory (`upfall_file_inventory.csv`)
- **Files found (non-WEDA):** **1 file only** — `data/CompleteDataSet.csv` (`82.238 MB`, `294,678` rows, `47` columns).
- **Native 100 Hz raw MetaSensor recordings:** **None found.**
- **Separate wrist accelerometer / gyroscope CSVs:** **None found.**
- **Higher-frequency wrist sensor files:** **None found.**

## 2. Dataset Structure & Identity Verification
- **Confirmed Identity:** `data/CompleteDataSet.csv` is the **synchronized consolidated multimodal UP-Fall dataset** (2-row header containing `Ankle`, `RightPocket`, `Belt`, `Neck`, and `Wrist` Accelerometer `g` + AngularVelocity `deg/s` + Luminosity `lx`, plus `Subject`, `Activity`, `Trial`, `Tag`).
- **Wrist Columns Present:** `WristAccelerometer` (`x/y/z` in `g`, cols 29–31) and `WristAngularVelocity` (`x/y/z` in `deg/s`, cols 32–34).
- **Coverage:**
  - **Subjects:** `17` (`1–17`)
  - **Activities:** `11` (`1–11`: 5 fall types + 6 ADL types)
  - **Trials:** `3` (`1–3`)
  - **Valid `(Subject, Activity, Trial)` recordings:** `559` (out of `17 × 11 × 3 = 561`; 2 missing trials)
  - **Tags:** `12` unique values (`1–11, 20`)
  - **Valid timestamps:** `294,678 / 294,678` (`100%`)

## 3. Actual Timestamp Interval (`Δt`) & Sampling-Rate Distribution (All 559 Recordings)
- **Inter-sample interval `Δt`:** `min ≈ 30 ms`, `p05 ≈ 40 ms`, **`median ≈ 49.4 ms`**, `mean ≈ 56–60 ms`, `p95 ≈ 90 ms`, `max ≈ 1,730 ms`.
- **Effective sampling rate across 559 recordings:** `min = 15.28 Hz`, **`median = 20.25 Hz`**, **`mean = 19.75 Hz`**, `max = 21.22 Hz`.
- **Recordings at `>= 50 Hz` or `100 Hz`:** **`0 / 559` (`0%`)**.

## 4. Conclusion
**NO — a genuine native `100 Hz` wrist dataset is NOT available locally.** Only the consolidated `~19.8 Hz` synchronized multimodal file (`data/CompleteDataSet.csv`) is present. Direct zero-shot evaluation of the 50 Hz `InceptionLite_L1` model on this file is **not technically valid** because upsampling `~20 Hz → 50 Hz` cannot recover unobserved `10–25 Hz` fall-impact frequencies.
