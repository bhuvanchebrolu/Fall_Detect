# Recommended SisFall Cross-Location Stress-Test Protocol

**Scope:** Secondary cross-location & elderly-ADL stress test only (zero training, zero fine-tuning, zero external threshold tuning).

1. **Pre-Run Integrity Check (Once Downloaded to `D:\Fall_Detection_Latest\data\sisfall\`):**
   - Verify `4,505` `.txt` files across `SA01–SA23` and `SE01–SE15`, 9 integer columns per row, finite values, and resting `|A| ≈ 9.81 m/s²` after `ADXL345` scaling.
2. **Deterministic Preprocessing (`200 Hz → 50 Hz`):**
   - Convert `ADXL345` (cols 0–2) to `m/s²` and `ITG3200` (cols 3–5) to `rad/s`.
   - Apply zero-phase `4×` anti-aliased decimation (`resample_poly(x, 1, 4)`) strictly within each recording.
   - Compute `|A|` and `|G|`, slice `128 × 8` windows (`stride=32`).
   - Apply each frozen `InceptionLite_L1` fold's **WEDA `inner_train` `(mu, sd, clip=6.0)`** and **frozen WEDA `inner_val` thresholds (`val_f1_max`, `val_ev100`)**.
3. **Reporting:**
   - Report all 5 frozen fold models independently (mean ± SD) on: trial-level fall recall (overall + per `F01–F15`), pure-ADL episode FA/hr (young vs. elderly `SE01–SE15` separately + per `D01–D19`), and `±4g`-clipped sensitivity check.
   - Explicitly frame results as **wrist-to-waist cross-location stress test**, not primary wrist generalization.
