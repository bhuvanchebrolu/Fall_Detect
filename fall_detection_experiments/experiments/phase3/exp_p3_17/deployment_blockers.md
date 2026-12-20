# EXP-P3-17 — Deployment Blockers

1. **Primary Blocker — Missing Firmware Source Code:** `watch_firmware_latest_v2/` and `watch_firmware_latest_v2.zip` contain only precompiled `.bin` files (`bootloader.bin`, `boot_app0.bin`, `firmware.bin`, `partitions.bin`). Source code (`.ino`/`.c`/`.cpp`/`platformio.ini`/`CMakeLists.txt`) is required to integrate `L0`/`L2` C-array models, `MicroMutableOpResolver`, and compile-time model selection.
2. **Secondary Blocker — No Connected ESP32-S3 Hardware:** Physical ESP32-S3 watch + serial/flashing toolchain is required to measure actual tensor arena, latency, watchdog stability, and on-device INT8 parity.
3. **Tertiary Requirement — Causal Streaming Validation:** Live `50 Hz` IMU acquisition and causal preprocessing on the watch must be verified against offline Strategy C2 assumptions before deployment claims.
