# Phase 3: Combined Comparison (`EXP-P3-01` + `EXP-P3-02`)

## 1. Four-Ablation Comparison (Pooled Outer Test, 5 Folds, 350 Falls)

| Ablation | Representative Config | Events Det | Event Recall | Pure-ADL Ep/hr (SD) | FA Dur (s/hr) | Med Lat (s) | Win F1 / F2 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Original Baseline (`A0`)** | `orig_val_f1_max` | 348/350 | `0.9943` | `56.23` (`32.63`) | `161.7` | `1.32` | `0.847 / 0.834` | `0.03831` | `0.03423` |
| **1. Original Baseline (`A0`)** | `orig_val_f2_max` | 350/350 | `1.0000` | `100.85` (`41.38`) | `294.2` | `1.26` | `0.830 / 0.858` | `0.03831` | `0.03423` |
| **2. Temporal Only (`A1`)** | `ema` (`ev100`) | 342/350 | `0.9771` | `26.33` (`20.37`) | `91.2` | `1.88` | `0.766 / 0.743` | `0.03831` | `0.03423` |
| **2. Temporal Only (`A1`)** | `ema_hyst` (`ev98`) | 327/350 | `0.9343` | `11.16` (`14.71`) | `34.9` | `2.58` | `0.697 / 0.618` | `0.03831` | `0.03423` |
| **3. Calibration Only (`A2`)** | **`single` (`ev100`)** | **343/350** | **`0.9800`** | **`23.21` (`13.54`)** | **`66.4`** | **`1.44`** | **`0.810 / 0.750`** | **`0.03810`** | **`0.03043`** |
| **4. Cal + Temporal (`A3`)** | **`ema` (`ev100`)** | **343/350** | **`0.9800`** | `27.67` (`19.22`) | `94.0` | `1.88` | `0.768 / 0.745` | **`0.03810`** | **`0.03043`** |
| **4. Cal + Temporal (`A3`)** | `ema_hyst` (`ev98`) | 326/350 | `0.9314` | `10.71` (`13.77`) | `34.3` | `2.68` | `0.679 / 0.592` | **`0.03810`** | **`0.03043`** |

*Constraint reporting:* All `inner_val` constraints were satisfied (`5/5` folds) for every configuration **except `A3 consec2 (ev100)`** (`val_constraint_met = False` on 1 fold where no threshold met `1.00` under `consec2`).

## 2. Evidence-Based Recommendation & Deployment Reality

1. **Best Zero-Retraining Operating Configuration (`A2`: Temperature Scaling + Event-Aware `ev100` Single-Window Threshold):**
   - Cuts pure-ADL false alarms by **58.7%** (`56.23 → 23.21 ep/hr`), cuts fold-to-fold FA variance by **58.5%** (`32.63 → 13.54`), cuts false-alert duration by **58.9%** (`161.7 → 66.4 s/hr`), improves ECE by **11.1%**, and preserves **`98.00%` (`343/350`)** outer-test event recall with only `+0.12 s` latency (`1.44 s`).
   - Among temporal rules, **`A3 ema (ev100)`** is the only one reaching `98.00%` (`343/350`), but at slightly higher FA/hr (`27.67`) and latency (`1.88 s`). Aggressive temporal filtering (`ema_hyst ev98`) reaches `10.71 ep/hr` only by dropping event recall to `93.14%` (`24` missed falls), which is unsafe.
2. **NOT Deployment Ready Yet:** Even `23.21` pure-ADL episodes/hour (on dense scripted WEDA ADLs) is far too high for real-world 24/7 smartwatch wear, and `7/350` falls are missed at `ev100`. Post-processing alone hits a clear ceiling because hard-ADL impulses (`D08/D05/D07/D09`) produce high-confidence multi-window triggers (`p > 0.90`).
3. **Recommended Next Step:** Proceed to **model/training-level Phase 3 interventions** (`EXP-P3-03` overlap-weighted boundary loss / Focal Loss + `EXP-P3-05` activity-balanced ADL sampling + `EXP-P3-06` temporal-order pooling) on Strategy C2, keeping temperature scaling + event-aware `inner_val` selection as the standard evaluation head.
