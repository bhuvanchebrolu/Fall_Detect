# EXP-P3-15 — ESP32-S3 Deployment Feasibility Report: L0 vs. L2

## Independent Final Classifications
- **`L0` (`exp_p3_06/checkpoints/fold_1_int8.tflite`):** **`DEPLOYMENT BLOCKED`**
- **`L2` (`exp_p3_13b/L2/checkpoints/fold_1_int8.tflite`):** **`DEPLOYMENT BLOCKED`**

---

## 1. Critical Blockers Identified (Zero Hardware Simulation)
1. **No ESP32-S3 Firmware Source Code:** `D:\Fall_Detection_Latest\watch_firmware_latest_v2\` contains **only precompiled binaries** (`bootloader.bin`, `boot_app0.bin`, `firmware.bin`, `partitions.bin`). No `.ino`, `.c`, `.cpp`, `CMakeLists.txt`, or `platformio.ini` firmware source exists in the workspace to integrate compile-time `L0`/`L2` selection.
2. **No Connected ESP32-S3 Hardware:** No ESP32-S3 watch is accessible for on-device flashing, latency, tensor arena, or watchdog benchmarking. All hardware measurements are recorded as `UNAVAILABLE` (never simulated).
3. **CRITICAL Desktop INT8 Quantization Drift (Both `L0` and `L2`):**
   - Both `L0_fold1` (`46.27 KB`, `14` ops) and `L2_fold1` (`46.27 KB`, `14` ops) exhibit severe Float32-vs-INT8 numerical error on `50` Fold 1 outer-test windows (25 fall + 25 ADL):
     - **`L0_fold1`:** `MAE = 0.22380`, `MaxErr = 0.85086`, **`19 / 50` classification disagreements** (`thr = 0.900`).
     - **`L2_fold1`:** `MAE = 0.22365`, `MaxErr = 0.79921`, **`19 / 50` classification disagreements** (`thr = 0.950`).
   - **Root Cause:** `export_int8_tflite_size` calibrated INT8 using `X_tr_aug[:200]` (unshuffled prefix windows, overwhelmingly ADLs), causing severe activation-range clipping on fall impacts.

---

## 2. Required Actions Before ESP32-S3 Deployment
1. Re-export INT8 `.tflite` models (without changing weights) using a **stratified representative dataset** (balanced fall + ADL `inner_train` windows, e.g., `500–1,000` windows) and verify desktop Float32-vs-INT8 `MAE < 0.01` and `0` disagreements.
2. Provide the ESP32-S3 watch firmware source repository and connect the ESP32-S3 hardware for live on-device latency, tensor arena, watchdog, and INT8 parity benchmarking.
