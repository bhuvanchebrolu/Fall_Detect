# WEDA-FALL (50 Hz) — File-Pairing & Dataset Integrity Audit Report

**Audit Date:** 2026-12-02  
**Dataset Root:** [`D:\Fall_Detection_Latest\data\weda-dataset\dataset`](file:///D:/Fall_Detection_Latest/data/weda-dataset/dataset)  
**Audit Script:** [`environment/audit_weda_dataset.py`](file:///D:/Fall_Detection_Latest/environment/audit_weda_dataset.py)  
**Machine-Readable Summary:** [`reports/weda_dataset_integrity_summary.json`](file:///D:/Fall_Detection_Latest/reports/weda_dataset_integrity_summary.json)

---

## 1. Memory Usage Check (Streaming Audit)

The dataset was audited by streaming one CSV pair at a time (never loading the full dataset into memory):

| Metric | Before Audit | After Audit |
|---|---:|---:|
| System Available RAM (of `15.61 GB`) | `1.50 GB` (`90.4%` used) | `1.56 GB` (`90.0%` used) |
| Audit Process RSS | `69.1 MB` | `76.1 MB` (`+7.0 MB` delta) |

> **RAM Advisory Before Real-Data Smoke Test / Training:** Available system RAM is currently `~1.5 GB` (primarily due to an unrelated `D:\Python311` background script using `1.34 GB`, Chrome using `1.63 GB`, and IDE processes). Before running 5-fold CPU training locally, closing unneeded processes to achieve `3–4+ GB` free RAM is recommended.

---

## 2. File Taxonomy & Sensor Modality Separation

Inspecting all `3,719` CSV files across the `19` activity folders (`D01`–`D11`, `F01`–`F08`) in `50Hz/`:

| Modality Suffix | File Count | Role | Columns |
|---|---:|---|---|
| `*_accel.csv` (excluding `*_vertical_accel.csv`) | **969** | Standard body-frame 3-axis accelerometer (**used by CNN**) | `accel_time_list, accel_x_list, accel_y_list, accel_z_list` |
| `*_gyro.csv` | **969** | Standard 3-axis gyroscope (**used by CNN**) | `gyro_time_list, gyro_x_list, gyro_y_list, gyro_z_list` |
| `*_orientation.csv` | **969** | Separate modality: orientation quaternion (`s, i, j, k`) | `orientation_time_list, orientation_s_list, orientation_i_list, orientation_j_list, orientation_k_list` |
| `*_vertical_accel.csv` | **812** | Separate modality: gravity-aligned vertical-frame acceleration | `vertical_Accel_x, vertical_Accel_y, vertical_Accel_z, accel_time_list` |
| Other / Unexpected files | **0** | None | — |

### Key Finding on the `1,781` Accelerometer-Related Files
- `969` (`*_accel.csv`) + `812` (`*_vertical_accel.csv`) = **`1,781`** exact.
- `*_vertical_accel.csv` and `*_orientation.csv` are **distinct sensor modalities**, not standard accelerometer recordings.
- Why `vertical_accel` has `812` files instead of `969`: `vertical_accel` exists **only** for the `14` young subjects (`U01`–`U14`: `42 × 18 + 56 = 812` trials) and is **absent** for all `157` trials of the `11` elderly subjects (`U21`–`U31` in `D01, D03, D04, D09, D10, D11`).
- **Pairing Safeguard:** Standard `*_accel.csv` and `*_gyro.csv` pair **1-to-1 with 100% completeness (`969 / 969` valid pairs; `0` accel-only, `0` gyro-only, `0` unmatched)**. Future loaders must explicitly filter `endswith("_accel.csv") and not endswith("_vertical_accel.csv")` and require the matching `*_gyro.csv` file rather than matching `"accel" in filename`.

---

## 3. CSV Column Value Format & Parsing Procedure

Despite the `_list` column naming convention:
- **Zero columns contain serialized Python lists or arrays.**
- Every column across `accel`, `gyro`, `vertical_accel`, and `orientation` stores **standard scalar `float64` values (one sample per row)**.
- Example (`50Hz/D01/U01_R01_accel.csv`):
  ```csv
  accel_time_list,accel_x_list,accel_y_list,accel_z_list
  0.0,-0.8,0.5,9.9
  0.002,-0.7,0.6,9.8
  0.004,-0.6,0.4,9.9
  ```
- **Correct Parsing Procedure:** Standard `pd.read_csv()` directly yields numeric `float64` columns without any string splitting or `ast.literal_eval`.
- **Verified Physical Units:**
  - Accelerometer: range `[-39.2, +39.2] m/s²` (±4g clip), median trial magnitude `|A| = 9.84 m/s²` → confirmed **`m/s²`**.
  - Gyroscope: range `[-32.9, +31.7] rad/s`, median trial magnitude `|G| = 0.731 rad/s` → confirmed **`rad/s`**.

---

## 4. Timestamp Alignment, Quality & Actual Sampling Frequency

| Quality Metric | Accelerometer (`969` trials) | Gyroscope (`969` trials) |
|---|---:|---:|
| Parse errors | `0` | `0` |
| Trials with `NaN` values | `0` | `0` |
| Trials `< 2.56 s` (dropped) | `0` (`min overlap = 3.144 s`) | `0` |
| Non-monotonic (out-of-order) raw timestamps | **`24` trials** | **`32` trials** |
| Trials with duplicate timestamps (`dt = 0`) | `0` | **`4` trials** |
| Mean effective sampling rate (across trials) | **`46.38 Hz`** | **`46.36 Hz`** |
| Median instantaneous rate (`1 / median(dt)`) | **`500.0 Hz`** (`dt = 2 ms`) | **`500.0 Hz`** (`dt = 2 ms`) |
| Median 95th-percentile `dt` | **`94.0 ms`** | **`100.0 ms`** |
| Trials with inter-burst gap `> 100 ms` | **`969 / 969` (100%)** | **`969 / 969` (100%)** |

### Timestamp Alignment (Accel vs. Gyro)
- Start offset `|ta[0] - tg[0]|`: median **`0.000 s`**, p95 **`0.000 s`**, max **`0.360 s`**.
- End offset `|ta[-1] - tg[-1]|`: median **`0.005 s`**, p95 **`0.025 s`**, max **`0.479 s`**.
- Overlapping trial durations: min **`3.144 s`**, median **`11.519 s`**, max **`40.311 s`**.

### Important Signal-Processing Finding: Smartwatch Packet-Burst Timestamping
Although nominally labeled `50Hz` (actual mean rate **`~46.4 Hz`**), raw samples are **not** uniformly spaced every `20 ms`. Instead, the Wear OS smartwatch logger delivers bursts of ~4–7 buffered samples stamped **`1–3 ms` apart** (`500 Hz` intra-burst), followed by **`~90–185 ms` pauses** between packet flushes.
- Sorting by timestamp (`.sort_values(...)`) is **mandatory** because `24` accel and `32` gyro trials have out-of-order rows.
- Linear resampling (`np.interp`) onto a uniform `50 Hz` grid is required to synchronize accel and gyro streams onto fixed `128`-sample windows, while noting for future tasks that linear interpolation spans the ~100 ms burst gaps.

---

## 5. `fall_timestamps.csv` Annotation Verification

| Check | Result |
|---|---:|
| Total rows in `fall_timestamps.csv` | **350** |
| Valid parsed intervals (`end_time > start_time`, finite floats) | **350 / 350 (100%)** |
| Duplicate recording keys | **0** |
| Invalid / malformed / `end <= start` rows | **0** |
| Orphan annotations (no matching paired recording) | **0** |
| Paired fall recordings (`F01`–`F08`) missing annotation | **0** |
| Annotations pointing to ADL folders (`D01`–`D11`) | **0** |
| Annotations outside trial `[t0, t1]` bounds | **0** |
| Fall trials producing `0` positive windows (`OVERLAP_THRESH=0.30`) | **0** |

All `350` annotation rows map **1-to-1** to the `350` paired fall trials (`F01`–`F07`: `42` trials each; `F08`: `56` trials; `7×42 + 56 = 350`).

---

## 6. Subject & Window Distribution Verification (`WINDOW=128, STEP=32, 50Hz`)

- **Total Windows:** **`15,772`** — **EXACT match** to the original Kaggle notebook (`2,239` Fall [`14.20%`], `13,533` Non-Fall [`85.80%`]).
- **Unique Subjects:** **`25`** — **`0`** invalid or missing subject IDs.
  - **14 Fall + ADL subjects (`U01`–`U14`):** Each has `33` ADL trials and `25` fall trials (`153`–`171` fall windows per subject).
  - **11 ADL-only subjects (`U21`–`U31`):** Each has `10`–`16` ADL trials and **`0` fall trials**.
- **CV Feasibility Conclusion:** Because `14` subjects each contribute `153`–`171` fall windows (`>= 5` folds) and `11` subjects are ADL-only, **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` is strictly feasible** and strongly preferable over plain `GroupKFold` for both outer 5-fold CV and inner validation splits.

| Subject | Category | ADL Trials | Fall Trials | Pure ADL Wins (`D*`) | Fall Boundary Wins (`F*`, `y=0`) | Fall Wins (`y=1`) | Total Wins |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Fall+ADL | 33 | 25 | 658 | 324 | 156 | 1,138 |
| 2 | Fall+ADL | 33 | 25 | 695 | 212 | 153 | 1,060 |
| 3 | Fall+ADL | 33 | 25 | 474 | 124 | 156 | 754 |
| 4 | Fall+ADL | 33 | 25 | 454 | 131 | 155 | 740 |
| 5 | Fall+ADL | 33 | 25 | 795 | 278 | 163 | 1,236 |
| 6 | Fall+ADL | 33 | 25 | 613 | 296 | 164 | 1,073 |
| 7 | Fall+ADL | 33 | 25 | 641 | 212 | 159 | 1,012 |
| 8 | Fall+ADL | 33 | 25 | 750 | 293 | 162 | 1,205 |
| 9 | Fall+ADL | 33 | 25 | 577 | 214 | 161 | 952 |
| 10 | Fall+ADL | 33 | 25 | 595 | 189 | 157 | 941 |
| 11 | Fall+ADL | 33 | 25 | 585 | 132 | 159 | 876 |
| 12 | Fall+ADL | 33 | 25 | 453 | 147 | 157 | 757 |
| 13 | Fall+ADL | 33 | 25 | 491 | 192 | 171 | 854 |
| 14 | Fall+ADL | 33 | 25 | 571 | 317 | 166 | 1,054 |
| 21–31 (11 subj) | ADL-only | 10–16 each (157 total) | 0 | 136–257 each (2,120 total) | 0 | 0 | 2,120 |
| **Total (25 subj)** | — | **619** | **350** | **10,472** | **3,061** | **2,239** | **15,772** |

---

## 7. Actionable Takeaway Before Training

1. **Dataset integrity is verified clean:** Zero missing files, zero unpaired `accel`/`gyro` trials, zero NaNs, zero invalid annotations, and exact `15,772`-window reproducibility.
2. **One minor loader hardening recommended for Phase 2:** Update base discovery in `working_fall_detection_cnn.ipynb` from `if "accel" in f` to strictly match `f.endswith("_accel.csv") and not f.endswith("_vertical_accel.csv")` and assert the paired `*_gyro.csv` exists before loading.
3. **Zero files modified:** The original dataset, original notebook, Task 1 backup, model header, and firmware remain untouched.
