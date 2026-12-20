# EXP-P3-13B — Controlled Training Report: Activity Diversity & Hard-Negative Mining

## Final Classification: **`PARTIAL IMPROVEMENT`**

**Winner: Arm `L2` (Training-Only Hard-Negative Mining)**
- **Consistent False-Alarm Reduction Across `5/5` Folds:** At the primary `val_ev100` operating point, `L2` cuts Pure-ADL false alarms by **`-52.8%`** (`19.30 ± 16.15 → 9.10 ± 6.13 ep/hr`) and false-alarm duration by **`-51.6%`** (`17.71 → 8.57 s/hr`), beating `L0` on **every single fold** (`F1: 21.6→13.0`, `F2: 10.5→4.2`, `F3: 46.5→17.1`, `F4: 11.3→9.0`, `F5: 6.7→2.2`).
- **Threshold-Free Discrimination Improved:** Pooled PR-AUC (`0.9333 → 0.9335`) and ROC-AUC (`0.9759 → 0.9771`) both edge upward.
- **Why `PARTIAL IMPROVEMENT` (Not Unqualified `CLEAR`):** At `val_ev100`, `L2` misses `2` additional fall events (`346/350 = 98.86%` vs. `L0` `348/350 = 99.43%`, within the `1%` protection gate) and lowers low-energy window-level recall (`peak_A < 20 m/s²`: `25.68% → 13.64%`; `F06`: `77.34% → 71.94%`) due to stricter `inner_val` thresholds. At `val_f1_max`, `L2` retains **`100.0%` (`350/350`)** event recall and `0.8694` F1 (`46.76 ep/hr`).
- **Combined Arm `L3` Underperformed `L2`:** Combining activity balancing with hard-negative mining degraded PR-AUC (`0.9301`) and event recall (`342/350 = 97.71%`, exceeding the `1%` gate).

---

## 1. Pooled Out-of-Fold & 5-Fold Comparison (`InceptionLite_L1`, `24,929` Params, `46.27 KB` INT8)

| Arm | Strategy | Policy | Pooled PR-AUC | Pooled ROC-AUC | Event Recall (`350`) | Precision | F1 | F2 | Pure-ADL Ep/hr (Mean ± SD) | FA Dur (s/hr) | INT8 Size |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0** | Uniform baseline | `val_ev100` | `0.9333` | `0.9759` | **`0.9943`** (`348/350`) | `0.9503` | `0.8394` | `0.7845` | `19.30 ± 16.15` | `17.71` | `46.27 KB` |
| **L1** | Activity-balanced | `val_ev100` | `0.9330` | `0.9754` | `0.9800` (`343/350`) | `0.9757` | `0.8148` | `0.7414` | `10.59 ± 7.25` | `9.14` | `46.27 KB` |
| **L2** | **Hard-negative mining** | `val_ev100` | **`0.9335`** | **`0.9771`** | `0.9886` (`346/350`) | `0.9756` | `0.8126` | `0.7386` | **`9.10 ± 6.13`** | **`8.57`** | `46.27 KB` |
| **L3** | Combined `L1 + L2` | `val_ev100` | `0.9301` | `0.9746` | `0.9771` (`342/350`) | `0.9763` | `0.8147` | `0.7411` | `9.38 ± 5.61` | `8.28` | `46.27 KB` |
| **L0** | Uniform baseline | `val_f1_max` | `0.9333` | `0.9759` | `1.0000` (`350/350`) | `0.9023` | `0.8708` | `0.8530` | `45.13 ± 28.86` | `40.27` | `46.27 KB` |
| **L1** | Activity-balanced | `val_f1_max` | `0.9330` | `0.9754` | `1.0000` (`350/350`) | `0.9116` | `0.8661` | `0.8409` | `39.36 ± 32.93` | `35.70` | `46.27 KB` |
| **L2** | **Hard-negative mining** | `val_f1_max` | **`0.9335`** | **`0.9771`** | **`1.0000`** (`350/350`) | `0.9061` | `0.8694` | `0.8488` | `46.76 ± 26.34` | `40.56` | `46.27 KB` |
| **L3** | Combined `L1 + L2` | `val_f1_max` | `0.9301` | `0.9746` | `0.9971` (`349/350`) | `0.8759` | `0.8650` | `0.8586` | `59.95 ± 48.32` | `54.55` | `46.27 KB` |

---

## 2. Direct Answers to Interpretation Questions
- **Does activity balancing (`L1`) reduce false alarms?** Yes (`19.30 → 10.59 ep/hr`, `-45.1%`), but at the cost of `5` additional missed falls (`348 → 343/350`, `98.00%`).
- **Does hard-negative mining (`L2`) improve difficult ADL discrimination?** Yes — cuts `val_ev100` false alarms by **`-52.8%`** (`19.30 → 9.10 ep/hr`) across **`5/5` folds** while improving pooled PR-AUC (`0.9335`) and ROC-AUC (`0.9771`).
- **Does combined `L3` outperform `L1`/`L2`?** No — `L3` has the lowest PR-AUC (`0.9301`) and lowest event recall (`97.71%`).
- **Are low-energy falls protected?** At the event level, `L2` preserves `98.86%` (`346/350`, `-0.57%` vs `L0`) at `val_ev100` and `100.0%` at `val_f1_max`; however, low-energy window-level recall (`peak_A < 20 m/s²`) drops at `val_ev100` (`25.7% → 13.6%`), warranting caution on very soft falls.
- **Deployment Constraints:** All `20/20` models retain `24,929` params, `46.27 KB` full-integer INT8 `.tflite` size, `100%` quantization success, and finite predictions. Real-time ESP32-S3 streaming validation remains a separate future task.
