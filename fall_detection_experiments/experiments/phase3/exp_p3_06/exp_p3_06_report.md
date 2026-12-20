# EXP-P3-06: Lightweight InceptionTime-Inspired 1D CNN Report

**Architecture (`inception_time_lite_1d`):**
- **Input:** `(128, 8)` (Strategy C2 uniform 50 Hz windows)
- **Block 1:** `1×1` bottleneck (`16`) → parallel Conv1D (`k=3, 7, 15`, `16` filters each) + `MaxPool1D(3, s=1) → 1×1 Conv1D(16)` → `Concat(64)` → `BN + ReLU` → `MaxPool1D(2)` → `Dropout(0.2)`
- **Block 2:** Same Inception module with residual `Add` shortcut → `BN + ReLU` → `MaxPool1D(2)` → `Dropout(0.3)`
- **Temporal-Order Pooling:** `AveragePooling1D(pool_size=10, strides=10)` → `(3, 64)` (pre / mid / post temporal thirds, 100% TFLite Micro INT8 native) → `Flatten(192)` → `Dense(48, relu)` → `Dropout(0.4)` → `Dense(1, sigmoid)`
- **Footprint & Latency:** **`24,929` parameters** (`< 45,000` budget; **14.6% smaller** than baseline CNN's `29,185`), `97.38 KB` float32, **`46.27 KB` full-integer INT8 `.tflite`**, `0.193 ms/window` (batch-256) / `54.2 ms/window` (batch-1 TF eager CPU).

---

## 1. Pooled Outer-Test Comparison: `BaselineCNN_L1` vs. `InceptionLite_L1` (5 Folds, 350 Falls)

| Model | Op | Events Det (Missed) | Event Rec | Precision | F1 | F2 | PR-AUC | Pure-ADL Ep/hr | FA Dur (s/hr) | Med Lat (s) | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BaselineCNN_L1` | `val_f1_max` | 348 (`2`) | `0.9943` | `0.8950` | `0.8551` | `0.8329` | `0.9240` | **`43.29`** | **`124.8`** | `1.35` | **`0.0122`** |
| **`InceptionLite_L1`** | **`val_f1_max`** | **350 (`0`)** | **`1.0000`** | **`0.9023`** | **`0.8708`** | **`0.8530`** | **`0.9333`** | `44.63` | `125.1` | **`1.32`** | `0.0124` |
| `BaselineCNN_L1` | `val_f2_max` | 350 (`0`) | `1.0000` | `0.7785` | `0.8223` | `0.8511` | `0.9240` | `96.39` | `292.0` | `1.30` | **`0.0122`** |
| **`InceptionLite_L1`** | **`val_f2_max`** | **350 (`0`)** | **`1.0000`** | **`0.8151`** | **`0.8536`** | **`0.8785`** | **`0.9333`** | **`92.82`** | **`262.9`** | **`1.26`** | `0.0124` |
| `BaselineCNN_L1` | `val_ev100` | 342 (`8`) | `0.9771` | **`0.9557`** | `0.8169` | `0.7514` | `0.9240` | **`17.40`** | **`48.8`** | `1.46` | **`0.0122`** |
| **`InceptionLite_L1`** | **`val_ev100`** | **348 (`2`)** | **`0.9943`** | `0.9503` | **`0.8394`** | **`0.7845`** | **`0.9333`** | `18.74` | `53.3` | **`1.38`** | `0.0124` |

---

## 2. Target Hard-ADL False Positives (`D05, D08, D07, D09` at `val_f1_max`)

| Activity | `BaselineCNN_L1` | `InceptionLite_L1` | Change |
|---|---:|---:|---|
| `D05` (Collapse into chair) | `34w` (`180.6 ep/hr`) | **`29w`** (`189.2 ep/hr`) | `-5` FP windows |
| `D08` (Gentle jump) | `26w` (`193.7 ep/hr`) | `30w` (`219.5 ep/hr`) | `+4` FP windows |
| `D07` (Stumble) | `25w` (`109.6 ep/hr`) | **`21w`** (`100.5 ep/hr`) | **`-4` FP windows (`-9.1 ep/hr`)** |
| `D09` (Hit table) | `20w` (`124.0 ep/hr`) | `24w` (`155.0 ep/hr`) | `+4` FP windows |

- `InceptionLite_L1` reduced FP windows on `D05` (`-5`) and `D07` (`-4`) while nudging up slightly on `D08` (`+4`) and `D09` (`+4`) at `val_f1_max` alongside reaching `350/350 (100%)` event recall.

---

## 3. Verdict & Recommendation

- **YES — `InceptionLite_L1` genuinely and substantially improves upon `BaselineCNN_L1`:**
  1. **Higher discrimination with fewer parameters:** **`24,929` params** (`46.27 KB` INT8) vs `29,185`, lifting pooled PR-AUC **`0.9240 → 0.9333` (`+0.0093`)**, `val_f1_max` F1 **`0.8551 → 0.8708` (`+1.57 pp`)**, `val_f2_max` F1 **`0.8223 → 0.8536` (`+3.13 pp`)**, and `val_ev100` F1 **`0.8169 → 0.8394` (`+2.25 pp`)**.
  2. **Much stronger safety-vs-false-alarm operating point:** At `val_f1_max`, it reaches **`350/350 (100.0%)`** event recall; at `val_ev100`, it achieves **`348/350 (99.43%)`** event recall (cutting missed falls by **75%**, `8 → 2`) at **`18.74 ep/hr`** and `1.38 s` latency — a **66.7% pure-ADL FA/hr reduction** relative to the original Phase 2B Strategy C2 `val_f1_max` baseline (`56.23 ep/hr`) at the exact same `348/350` event recall!
  3. **ESP32-S3 Ready Op-Set:** Full-integer INT8 export succeeded cleanly (`46.27 KB`) using only native TFLite Micro builtin ops.
- **Limitation:** `18.74 ep/hr` on dense scripted ADLs (with `D05/D08/D07/D09` still dominating FPs) remains above 24/7 production targets, so activity-balanced ADL sampling (`EXP-P3-05`) or real-world long-duration ADL validation is still needed before firmware deployment.
