# EXP-P3-17 — Firmware Source Audit

- **Inspected Locations:** `D:\Fall_Detection_Latest\watch_firmware_latest_v2\`, `watch_firmware_latest_v2.zip`, and project root.
- **Findings:**
  - `watch_firmware_latest_v2/` contains **ONLY 4 precompiled binaries**:
    - `bootloader.bin` (`15,104` bytes)
    - `boot_app0.bin` (`8,192` bytes)
    - `firmware.bin` (`1,214,864` bytes / `1.16 MB`)
    - `partitions.bin` (`3,072` bytes)
  - `watch_firmware_latest_v2.zip` contains the exact same 4 `.bin` files.
  - **Source Files Found:** **ZERO** (`.ino`, `.c`, `.cpp`, `CMakeLists.txt`, `platformio.ini`, `sdkconfig` are all absent). Only the frozen baseline C header `model_data (3) (1).h` exists at project root.
- **Verdict:** **Firmware source code is unavailable**; compile-time `L0`/`L2` integration cannot proceed until the firmware repository is provided.
