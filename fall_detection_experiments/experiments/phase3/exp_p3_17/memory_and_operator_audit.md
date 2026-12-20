# EXP-P3-17 — Memory & Operator Audit

- **Measured Model Flash:** `47,384` bytes (`46.27 KB`) for all `10 / 10` `L0` and `L2` INT8 `.tflite` models (`~4%` of the existing `1.16 MB` `firmware.bin`).
- **TFLite Micro Operator List (`13` graph ops + desktop `DELEGATE`):**
  - `ADD`, `AVERAGE_POOL_2D`, `CONCATENATION`, `CONV_2D`, `EXPAND_DIMS`, `FULLY_CONNECTED`, `LOGISTIC`, `MAX_POOL_2D`, `MUL`, `PACK`, `RESHAPE`, `SHAPE`, `STRIDED_SLICE`.
  - **Compatibility:** `100%` supported by `esp-tflite-micro` (register via `MicroMutableOpResolver<13>` to minimize flash overhead; ESP-NN accelerates `CONV_2D`, `FULLY_CONNECTED`, `ADD`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`).
- **RAM / Buffer Estimates (NOT Measured on Hardware):**
  - Sensor ring buffer (`128 × 8 × 4 B` float32): `4.0 KB` (`1.0 KB` if stored as INT8).
  - Tensor arena (estimated for `(1, 128, 64)` peak INT8 Inception activation + scratch): `~45–65 KB` (well within ESP32-S3's `512 KB` internal SRAM, but **must be measured on actual hardware**).
  - Task stack: `~8–16 KB` recommended for the FreeRTOS inference task.
