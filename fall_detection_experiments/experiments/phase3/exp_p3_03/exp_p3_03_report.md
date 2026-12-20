# EXP-P3-03: Loss Function Experiment Report

**Objective:** Evaluate whether overlap-weighted boundary loss and/or focal loss improve held-out fall detection and reduce pure-ADL false alarms on frozen Strategy C2 preprocessing and the exact `29,185`-parameter 1D-CNN.

**Variants Evaluated (5-Fold Nested Subject-Level CV, Identical Frozen Splits & Seeds):**
- **`L0_baseline`** *(Frozen Phase 2B Strategy C2)*: `binary_crossentropy` + inverse-frequency `class_weight` (`~3.52×` on all `y=1` windows).
- **`L1_overlap_weighted_bce`**: `binary_crossentropy` + inverse-frequency base weight multiplied by window `overlap_frac` (`[0.30, 1.00]`) on positive `inner_train` windows.
- **`L2_focal`**: `BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.75, gamma=2.0)`, uniform sample weights.
- **`L3_overlap_weighted_focal`**: `BinaryFocalCrossentropy(alpha=0.75, gamma=2.0)` + positive `sample_weight = overlap_frac` on `inner_train`.
- **`L4_mild_pos_weight_overlap` (Skipped — Not Justified):** `L1` already reduced effective boundary positive weight to `~1.06×–3.52×`, achieving near-ideal calibration (`ECE = 0.0122`) and the best PR-AUC (`0.9240`), while already showing a slight `-1` event squeeze at `val_ev100` (`342/350` vs `343/350`); reducing positive weight further (`< 1.0×` on boundary windows) is not justified.

---

## 1. Pooled Outer-Test Results (All 5 Folds, 15,772 Windows, 350 Fall Events)

| Variant | Operating Point | Events Det (Missed) | Event Rec | Win Rec | Precision | F1 | F2 | PR-AUC | Pure-ADL Ep/hr | FA Dur (s/hr) | Med Lat (s) | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L0_baseline`** | `val_f1_max` | 348 (`2`) | `0.9943` | `0.8249` | `0.8704` | `0.8471` | `0.8336` | `0.9142` | `56.23` | `161.7` | `1.32` | `0.0383` | `0.0342` |
| **`L1_overlap_bce`** | **`val_f1_max`** | **348 (`2`)** | **`0.9943`** | `0.8187` | **`0.8950`** | **`0.8551`** | `0.8329` | **`0.9240`** | **`43.29`** | **`124.8`** | `1.35` | **`0.0318`** | **`0.0122`** |
| `L2_focal` | `val_f1_max` | **349 (`1`)** | **`0.9971`** | `0.8285` | `0.8632` | `0.8455` | `0.8352` | `0.9191` | `54.00` | `162.9` | `1.32` | `0.0547` | `0.1234` |
| `L3_overlap_focal` | `val_f1_max` | **349 (`1`)** | **`0.9971`** | `0.8048` | `0.8872` | `0.8440` | `0.8201` | `0.9173` | `44.63` | `134.8` | `1.36` | `0.0474` | `0.1013` |
| **`L0_baseline`** | `val_f2_max` | 350 (`0`) | `1.0000` | `0.8772` | `0.7872` | `0.8297` | `0.8576` | `0.9142` | `100.85` | `294.2` | `1.26` | `0.0383` | `0.0342` |
| **`L1_overlap_bce`** | `val_f2_max` | 350 (`0`) | `1.0000` | `0.8714` | `0.7785` | `0.8223` | `0.8511` | **`0.9240`** | **`96.39`** | **`292.0`** | `1.30` | **`0.0318`** | **`0.0122`** |
| `L2_focal` | `val_f2_max` | 349 (`1`) | `0.9971` | `0.8758` | `0.7589` | `0.8132` | `0.8497` | `0.9191` | `107.99` | `333.4` | `1.30` | `0.0547` | `0.1234` |
| `L3_overlap_focal` | `val_f2_max` | 349 (`1`) | `0.9971` | `0.8821` | `0.7733` | `0.8241` | `0.8579` | `0.9173` | `102.19` | `313.8` | `1.30` | `0.0474` | `0.1013` |
| **`L0_baseline`** | `val_ev100` | 343 (`7`) | `0.9800` | `0.7146` | `0.9340` | `0.8097` | `0.7498` | `0.9142` | `23.21` | `66.7` | `1.44` | `0.0383` | `0.0342` |
| **`L1_overlap_bce`** | **`val_ev100`** | 342 (`8`) | `0.9771` | `0.7133` | **`0.9557`** | **`0.8169`** | `0.7514` | **`0.9240`** | **`17.40`** | **`48.8`** | `1.46` | **`0.0318`** | **`0.0122`** |
| `L2_focal` | `val_ev100` | 342 (`8`) | `0.9771` | `0.7115` | `0.9203` | `0.8025` | `0.7453` | `0.9191` | `28.11` | `82.0` | `1.46` | `0.0547` | `0.1234` |
| `L3_overlap_focal` | `val_ev100` | **344 (`6`)** | **`0.9829`** | `0.7258` | `0.9318` | `0.8160` | **`0.7593`** | `0.9173` | `25.88` | `75.2` | `1.46` | `0.0474` | `0.1013` |

---

## 2. Fold-Level Consistency (`L1_overlap_weighted_bce` vs. `L0_baseline`)

| Fold | `L0` PR-AUC | **`L1` PR-AUC** | `L0` `f1` Ep/hr | **`L1` `f1` Ep/hr** | `L0` `ev100` Ep/hr (Ev) | **`L1` `ev100` Ep/hr (Ev)** | `L0` ECE → **`L1` ECE** |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `0.8810` | **`0.9015`** (`+0.0205`) | `105.8` | **`62.6`** (`-41%`) | `41.0` (`74/75`) | `43.2` (**`75/75`**) | `0.0507 →` **`0.0283`** |
| 2 | `0.9394` | **`0.9539`** (`+0.0145`) | `27.2` | `41.9` | `6.3` (`48/50`) | **`6.3`** (**`49/50`**) | `0.0266 →` **`0.0221`** |
| 3 | `0.9253` | `0.9242` (`-0.0011`) | `41.6` | **`39.1`** | `31.8` (`75/75`) | **`29.3`** (`74/75`) | `0.0284 →` **`0.0131`** |
| 4 *(U14)* | `0.9242` | **`0.9362`** (`+0.0120`) | `33.8` | **`29.3`** | `15.8` (`73/75`) | **`4.5`** (`71/75`) | `0.0260 →` **`0.0091`** |
| 5 | `0.9111` | **`0.9286`** (`+0.0175`) | `71.7` | **`42.5`** (`-41%`) | `22.4` (`73/75`) | **`4.5`** (`73/75`) | `0.0390 →` **`0.0153`** |

- **`U14` Outer Test (50 Hz Falls, Fold 4):** `L1` jumped `U14` PR-AUC from `0.9085 → 0.9232` (`+0.0147`), ROC-AUC `0.9737 → 0.9787`, and `val_f2_max` F1 `0.8343 → 0.8438` (`25/25` events, Precision `0.8198 → 0.8766`).

---

## 3. Conclusions & Recommendation

1. **Clear Winner — `L1_overlap_weighted_bce`:** Down-weighting low-overlap boundary windows in BCE delivered the strongest overall gain at **zero extra model parameters or ESP32-S3 cost**:
   - **PR-AUC:** `0.9142 → 0.9240` (`+0.0098` pooled; wins 4/5 folds by `+1.2–2.1 pp`, ties Fold 3), including `+0.0147` on `U14`.
   - **Pure-ADL False Alarms:** Cut by **`23.0%`** at `val_f1_max` (`56.23 → 43.29 ep/hr`, `348/350` events) and by **`25.0%`** at `val_ev100` (`23.21 → 17.40 ep/hr`, FA duration `66.7 → 48.8 s/hr`, Precision `0.9557`, `342/350` events).
   - **Out-of-the-Box Calibration:** Cut Brier score by **`16.9%`** (`0.0383 → 0.0318`) and ECE by **`64.3%`** (`0.0342 → 0.0122`) across all 5/5 folds without post-hoc temperature scaling.
2. **Why Focal Loss (`L2`, `L3`) Trailed `L1`:** Both focal variants achieved `349/350 (99.71%)` event recall at `val_f1_max` (and `L3` reached `344/350` at `val_ev100`), but severely degraded probability calibration (`ECE 0.101–0.123`), trailed `L1` on PR-AUC (`0.917–0.919` vs `0.924`), and produced higher pure-ADL FA/hr at `val_ev100` (`25.9–28.1` vs `17.4 ep/hr`).
3. **Recommendation:** Adopt **`L1_overlap_weighted_bce`** as the new Phase 3 training loss baseline on top of Strategy C2 before proceeding to subsequent Phase 3 experiments (e.g., activity-balanced ADL sampling or temporal-order pooling). Note that `17.4–43.3 ep/hr` is still above real-world 24/7 deployment targets.
