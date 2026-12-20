# EXP-P3-04: Read-Only CNN Generalization Audit (`L0` Baseline vs. `L1` Overlap-Weighted BCE)

**Scope:** Strictly read-only audit of frozen Phase 2B Strategy C2 (`L0`) and EXP-P3-03 (`L1_overlap_weighted_bce`) 5-fold outer-test predictions (`15,772` windows, `25` subjects, `350` falls, `619` ADLs). No retraining, no threshold tuning, no file modifications.

---

## 1. Fold-Level Generalization & Convergence (`val_f1_max`)

*Unavailable metadata note:* Per-epoch training/validation loss and PR-AUC history curves were **not persisted** in Phase 2B or EXP-P3-03 artifacts. Available convergence and generalization-gap metrics (`best_epoch / epochs_run`, `best_inner_val_loss`, and `inner_val − outer_test` PR-AUC gap) are reported below:

| Fold | `L0` Ep (Best/Run) | `L1` Ep (Best/Run) | `L0` Val→Test PR-AUC (Gap) | **`L1` Val→Test PR-AUC (Gap)** | `L0` EvRec | **`L1` EvRec** | `L0` Ep/hr | **`L1` Ep/hr** |
|---:|:---:|:---:|---|---|---:|---:|---:|---:|
| 1 | 17/25 | 26/34 | `0.9245 → 0.8810` (`+0.0435`) | **`0.9405 → 0.9015`** (`+0.0390`) | `1.000` | `1.000` | `105.8` | **`62.6`** |
| 2 | 24/32 | 15/23 | `0.9298 → 0.9394` (`-0.0096`) | **`0.9289 → 0.9539`** (`-0.0250`) | `1.000` | `1.000` | `27.2` | `41.9` |
| 3 | 31/39 | 22/30 | `0.9385 → 0.9253` (`+0.0132`) | `0.9380 → 0.9242` (`+0.0138`) | `1.000` | `1.000` | `41.6` | **`39.1`** |
| 4 *(U14)* | 32/40 | 27/35 | `0.9219 → 0.9242` (`-0.0023`) | **`0.9157 → 0.9362`** (`-0.0205`) | `0.973` | `0.973` | `33.8` | **`29.3`** |
| 5 | 18/26 | 14/22 | `0.9000 → 0.9111` (`-0.0111`) | **`0.9145 → 0.9286`** (`-0.0141`) | `1.000` | `1.000` | `71.7` | **`42.5`** |
| **Mean** | 24.4/32.4 | 20.8/28.8 | `0.9229 → 0.9162` (`+0.0067`) | **`0.9275 → 0.9289`** (`-0.0014`) | `0.995` | `0.995` | `56.0` | **`43.1`** |

- **Consistency vs. Subject Dominance:** Cross-fold generalization is **strong and unbiased** overall (mean `val − test` PR-AUC gap `-0.0014` under `L1`; `outer_test` beats `inner_val` on 3/5 folds). **Fold 1 is the sole outlier fold** (`+0.0390` gap, `62.6 ep/hr`), dominated by subject `U05`.

---

## 2. Subject-Level Error Concentration (`subject_level_metrics.csv`)

- **Top FP-Generating Subjects (`val_f1_max`):**
  - **`U05` (young, Fold 1):** `L0 = 51w (210.0 ep/hr, 26.6% share)` → **`L1 = 29w (105.0 ep/hr, 19.5% share)`** (`-50%` ep/hr!).
  - **`U01` (young, Fold 3):** `L0 = 16w (51.0 ep/hr)` → `L1 = 16w (58.3 ep/hr, 10.7% share)`.
  - **`U08` (young, Fold 2):** `L0 = 10w (58.8 ep/hr)` → `L1 = 14w (71.9 ep/hr, 9.4% share)`.
  - **`U03` (young, Fold 4):** `L0 = 14w (28.7 ep/hr)` → `L1 = 13w (38.2 ep/hr, 8.7% share)`.
  - **`U12` (young, Fold 5):** `L0 = 21w (129.3 ep/hr, 10.9% share)` → **`L1 = 10w (79.6 ep/hr, 6.7% share)`** (`-52%` FP windows!).
- **Lowest Held-Out Fall-Subject PR-AUC (`L1`):** `U11` (`0.8987`), `U06` (`0.9119`), `U13` (`0.9130`), `U04` (`0.9169`), `U09` (`0.9206`) — all still achieve **`100%` event recall**. `U14` (50 Hz falls, Fold 4) improved substantially from `0.9085 → 0.9232` PR-AUC (`+1.47 pp`).

---

## 3. Activity-Level Error Analysis (`activity_error_analysis.csv`)

- **ADL False Positives (`L0 → L1` at `val_f1_max`):**
  - **`D05` (Collapse into chair):** `31w (197.8 ep/hr)` → `34w (180.6 ep/hr, 22.8% of all L1 FPs)` — *most resistant to loss re-weighting*.
  - **`D08` (Gentle jump):** `35w (206.6 ep/hr)` → `26w (193.7 ep/hr, 17.4% share)`.
  - **`D07` (Stumble):** `27w (127.9 ep/hr)` → `25w (109.6 ep/hr, 16.8% share)`.
  - **`D09` (Hit table):** `23w (147.3 ep/hr)` → `20w (124.0 ep/hr, 13.4% share)`.
  - **`D04` (Sit/wait/stand — Mode B static):** `16w (58.2 ep/hr)` → **`7w (31.3 ep/hr, -46%!)`**.
  - **Key takeaway:** Top 4 dynamic fall-mimic ADLs (`D05, D08, D07, D09`) now account for **`70.4%` (`105/149`)** of all `L1` pure-ADL FPs (up from `60.4%` under `L0` because `L1` cleaned up gentle/static Mode B FPs like `D04`!).
- **Fall Detection by Type (`F01–F08`):** `L1` improved PR-AUC on **6 of 8** fall types — notably **`F03` backward slip (`0.9316 → 0.9570`, `+2.54 pp`)**, `F05` (`0.9708 → 0.9771`), `F06` (`0.9581 → 0.9631`), and `F02` (`0.9564 → 0.9613`). Both `L0` and `L1` missed only `1` event in `F02` and `1` in `F03` (`348/350 = 99.43%`).

---

## 4. Main Generalization Weaknesses & Architecture Recommendation

### Remaining Structural Weaknesses of the Current 3-Layer 1D-CNN (`29,185` params)
1. **Multi-scale temporal blindness:** Sequential fixed kernels (`7 → 5 → 3`) struggle to simultaneously separate brief `40–100 ms` wrist impacts (`D09` table hit vs. `F03` slip) from `1–2 s` postural/stillness envelopes (`D05` chair collapse, `D08` jump).
2. **Temporal-order blindness (`GlobalAveragePooling1D`):** Global averaging discards whether wrist stillness/orientation occurs *before* vs. *after* impact — preventing the model from distinguishing upright-recovery ADLs (`D07, D08, D09`) from permanent post-fall orientation shifts.
3. **Subject-specific motion variance (`U05`):** Concentrated vigorous ADL execution by a single unseen subject still drives `~20%` of all false alarms.

### Architecture Recommendation: **Lightweight `InceptionTime`-Inspired Multi-Scale 1D-CNN** (with Temporal-Order Pooling)

| Candidate | Fit to Observed Error Profile | ESP32-S3 TinyML Fit | Overfitting Risk (25 Subjects) | Verdict |
|---|---|---|---|---|
| **`InceptionTime`-inspired CNN** *(parallel `k∈{3,7,15}` + `1×1` bottlenecks + 2–3 segment temporal pooling, `<45k` params)* | **Best:** Directly captures both short wrist impacts (`D09/F03`) and long posture/stillness envelopes (`D05/D08/D07`) in parallel | **Excellent:** `<55 KB` INT8, standard Conv1D/Concat ops supported by ESP-NN | **Low–Moderate** (bottlenecks keep params `~30k–45k`) | **RECOMMENDED** |
| **TCN** *(dilated causal Conv1D)* | **Good** receptive field, but causal padding is suboptimal for buffered `2.56 s` windows | **Moderate:** Higher activation RAM & dilation overhead | **Moderate** | Runner-up |
| **ResNet1D** *(deep fixed-kernel residual blocks)* | **Fair:** Fixed-scale kernels do not directly solve multi-scale impulse-vs-posture confusion | **Lower:** Higher param/flash footprint unless heavily shrunk | **Higher** on 14 fall subjects | Not recommended first |
