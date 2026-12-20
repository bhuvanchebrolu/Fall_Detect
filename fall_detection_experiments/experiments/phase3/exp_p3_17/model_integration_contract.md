# EXP-P3-17 — ESP32-S3 Model Integration Contract (`L0` / `L2` INT8)

- **Validated Artifacts (`EXP-P3-16`):** `L0/fold_{1..5}_int8.tflite` and `L2/fold_{1..5}_int8.tflite` (`47,384` bytes / `46.27 KB` each, C-array export via `xxd -i`).
- **Input Tensor:** Shape `(1, 128, 8)`, dtype `int8`, `scale = 0.047059`, `zero_point = -1`.
  - **Exact Channel Order:** `[accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z, A, G]`.
  - **Units:** Accelerometer in `m/s²`, gyroscope in `rad/s`, `A = sqrt(ax²+ay²+az²)`, `G = sqrt(gx²+gy²+gz²)`.
  - **Normalization:** `x_norm = clip((x - mu_k) / sd_k, -6.0, 6.0)` using the exact paired fold-`k` WEDA `inner_train` `(mu_k, sd_k)`.
  - **Quantization:** `x_q = clamp(round(x_norm / 0.047059) - 1, -128, 127)`.
- **Output Tensor:** Shape `(1, 1)`, dtype `int8`, `scale = 0.003906` (`1/256`), `zero_point = -128`.
  - **Dequantization:** `p = (y_q + 128) * 0.003906`.
  - **Thresholding:** Compare `p >= thr_k` (e.g., Fold 1 `L0 = 0.900`, `L2 = 0.950`), or directly in INT8: `y_q >= round(thr_k / 0.003906) - 128`.
- **Streaming & Buffering:** `128`-sample ring buffer (`2.56 s` at `50 Hz`), inference every `32` new samples (`0.64 s` / `640 ms` budget).
- **Causal Preprocessing Warning:** Offline Strategy C2 linear interpolation/dejittering **must NOT** be assumed equivalent to live streaming. Hardware IMU ODR should be configured natively to `50 Hz` with onboard DLPF and validated causally on-device.
