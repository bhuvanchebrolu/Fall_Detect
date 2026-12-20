# EXP-P3-11A — SisFall Dataset Download & Integrity Verification Report

**Decision:** **`PASS`** — All **`4,505 / 4,505`** SisFall trial recordings passed readability, column-count, numerical-finiteness, SI-conversion, and 200 Hz duration verification.

---

## 1. Download & Archive Integrity
- **Source Mirror:** Hugging Face official-archive mirror (`https://huggingface.co/datasets/abys7315/Sisfall_Dataset/resolve/main/SisFall_dataset.zip`; primary `sistemic.udea.edu.co` endpoint is intermittently offline).
- **Local Storage (D: Drive Only):** `D:\Fall_Detection_Latest\data\sisfall\SisFall_dataset.zip` → extracted to `D:\Fall_Detection_Latest\data\sisfall\extracted\`.
- **Archive Size & Checksum:** `232.41 MB` (`232,407,821` bytes) | **SHA-256:** `7F0DD1583E39FEE0F402A6855976EB12517F7EAECDACCE871D5B3421793AD665` | `zipfile.testzip()`: **`None` (0 corrupt members)**.
- **Archive Note (Explicitly Documented):** The ZIP contains `4,505` macOS `__MACOSX/._*.txt` AppleDouble resource-fork metadata files alongside the `4,505` real SisFall `.txt` files (`+ 1` real `Readme.txt` + `1` `._Readme.txt`). All `__MACOSX` entries must be excluded by path filter during loading.

## 2. Dataset Completeness & Integrity (`4,505` Real Trial Files)
- **Subjects (`38` total):** `23` young (`SA01–SA23`) + `15` elderly (`SE01–SE15`).
- **Trial Counts:** **`4,505 / 4,505` `OK`** (`0` empty, `0` malformed, `0` non-finite, `0` duplicate filenames):
  - **Falls:** **`1,798` trials** across `15` fall types (`F01–F15`), `7.491` hours total (`~15.0 s/trial`).
  - **ADLs:** **`2,707` trials** across `19` ADL types (`D01–D19`), **`14.535` hours** total.
- **Total Samples:** `15,858,929` rows (`9` integer columns per row: `ADXL345 x/y/z`, `ITG3200 x/y/z`, `MMA8451Q x/y/z`) at uniform `200 Hz`.

## 3. Sensor Calibration, Ranges & Channel Selection
- **SI Conversion Verified Against EXP-P3-10:**
  - `ADXL345` (`±16g`, 13-bit): `raw * (32 / 8192) * 9.80665` → observed range `[-156.91, +156.83] m/s²`, `D01` median `|A| = 9.789 m/s²` (matches `9.807 m/s²` gravity!), only **`15`** saturated samples (`0.00009%`).
  - `ITG3200` (`±2000 °/s`, 16-bit): `raw * (4000 / 65536) * (π / 180)` → observed range `[-34.41, +34.91] rad/s`, only **`9`** saturated samples (`0.00006%`).
  - `MMA8451Q` (`±8g`, 14-bit): `raw * (16 / 16384) * 9.80665` → observed range `[-78.45, +78.44] m/s²`, `D01` median `|A| = 9.568 m/s²`, **`1,076`** saturated samples (`72×` more saturation than `ADXL345`).
- **Selected Channels for WEDA-Compatible `128 × 8` Input:** Use **`ADXL345` (cols 0–2)** + **`ITG3200` (cols 3–5)** + derived `|A|, |G|` (after `4×` anti-aliased decimation `200 → 50 Hz`), due to `ADXL345`'s `72×` lower saturation and accurate `1g` gravity scale.

## 4. Final Decision
**`PASS`** — SisFall is completely downloaded, intact, and verified on `D:` for cross-location stress testing (`EXP-P3-11B`). No model evaluation was performed in this step.
