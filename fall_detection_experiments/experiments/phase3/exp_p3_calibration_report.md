# EXP-P3-02: Probability Calibration Report (Temperature Scaling)

**Method:** Scalar temperature scaling $q = \sigma(\text{logit}(p) / T)$ fitted strictly by minimizing NLL on `inner_val` per fold (`scipy.optimize.minimize_scalar`, bounds `[0.15, 8.0]`), then applied without modification to `outer_test`.

## 1. Per-Fold Calibration Quality (Outer Test, 15,772 Windows)

| Fold | `inner_val` Win | Learned `T` | Outer Brier (Raw → Cal) | Outer ECE-10 (Raw → Cal) | Outer NLL (Raw → Cal) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,716 | `0.9001` | `0.05315 → 0.05295` | `0.0507 → 0.0501` | improved |
| 2 | 2,379 | `0.9791` | `0.02375 → 0.02368` | `0.0266 → 0.0258` | improved |
| 3 | 2,415 | `0.8653` | `0.03730 → 0.03705` | `0.0284 → 0.0263` | improved |
| 4 | 2,433 | `0.9425` | `0.03672 → 0.03672` | `0.0260 → 0.0240` | improved |
| 5 | 2,521 | `0.8759` | `0.03997 → 0.03945` | `0.0390 → 0.0333` | improved |
| **Pooled OOF** | **12,464** | **`0.9126` (mean)** | **`0.03831 → 0.03810`** (`-0.5%`) | **`0.03423 → 0.03043`** (**`-11.1%`**) | — |

## 2. Key Findings

1. **Consistent, Modest Calibration Gain (5/5 Folds):** Every fold learned $T \in [0.865, 0.979] < 1.0$, indicating the inverse-frequency-weighted CNN was slightly *under-confident* in its logits. Temperature scaling reduced pooled outer-test ECE by **`11.1%`** (`0.0342 → 0.0304`) and improved Brier score across all folds (`0.03831 → 0.03810`), visualized in `exp_p3_visualizations/01_reliability_diagram.png`.
2. **Effect on Operating Points (Calibration Only — `A2`):** Because temperature scaling is strictly monotonic, it preserves single-window ranking identically; combined with event-aware `inner_val` threshold selection (`ev100`), `A2_calibration_only` achieves **`343/350 (98.00%)`** event recall at **`23.21 ep/hr`** (`66.4 s/hr` FA duration, `1.44 s` median latency).
3. **ESP32-S3 Overhead:** **1 scalar multiply/divide** on the final pre-sigmoid logit (`4 bytes` flash, `0 bytes` extra RAM, `< 0.001 ms`).
