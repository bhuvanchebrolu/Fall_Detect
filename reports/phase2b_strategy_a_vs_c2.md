# Phase 2B — Controlled Paired Validation Report: Strategy A vs. Strategy C2

**Date:** 2026-12-02  
**Workspace:** `D:\Fall_Detection_Latest`  
**Execution Environment:** Local Windows CPU (Intel Core Ultra 5 125H, 16 GB RAM, Python 3.12.10, TensorFlow 2.19.0 CPU, `intra=6`, `inter=1`, `BELOW_NORMAL_PRIORITY_CLASS`, `tf.config.experimental.enable_op_determinism()`)  
**Experiment Scope:** 10-fold controlled head-to-head comparison (5 paired outer folds × 2 preprocessing strategies) on WEDA-FALL 50 Hz (`969` paired recordings, `25` subjects, `350` falls, `15,772` windows).

---

## 1. Executive Summary

| Dimension | Strategy A (Sanitized Raw-TS Linear) | Strategy C2 (Gap-Aware Burst-Dejittered Linear) | Paired Delta (`C2 - A`) | C2 Win/Loss/Tie (5 Folds) |
|---|---:|---:|---:|:---:|
| **Outer-Fold PR-AUC** (mean ± SD) | `0.9019 ± 0.0274` | **`0.9162 ± 0.0221`** | `+0.0143 ± 0.0149` (`p=0.0984`) | **4 / 1 / 0** |
| **Pooled OOF PR-AUC** (`15,772` windows) | `0.8988` | **`0.9142`** | `+0.0154` | — |
| **Outer-Fold ROC-AUC** (mean ± SD) | `0.9696 ± 0.0117` | **`0.9718 ± 0.0112`** | `+0.0022 ± 0.0041` (`p=0.3059`) | **4 / 1 / 0** |
| **`val_f1_max` F1** (primary balanced) | `0.8328 ± 0.0224` | **`0.8485 ± 0.0245`** | `+0.0157 ± 0.0180` (`p=0.1240`) | **5 / 0 / 0** |
| **`val_f1_max` Recall / Precision** | `0.8034` / `0.8657` | **`0.8242`** / **`0.8753`** | `+0.0208` / `+0.0096` | 4/1/0 · 2/3/0 |
| **`val_f1_max` Event Recall** (pooled) | `0.9880` (`346/350`) | **`0.9947`** (`348/350`) | `+0.0067` (`+2` falls) | **3 / 1 / 1** |
| **`val_f1_max` Pure-ADL Ep FA/hr** | `59.27 ± 28.08` | **`56.00 ± 32.63`** | `-3.27 ± 18.21` (`p=0.7084`) | 2 lower / 3 higher |
| **`val_f1_max` Detection Latency** (median) | `1.382 ± 0.078 s` | **`1.328 ± 0.052 s`** | `-0.054 ± 0.033 s` (`p=0.0213`) | **4 faster / 0 slower / 1 tie** |
| **`val_f2_max` Precision / F1 / F2** | `0.7628` / `0.8135` / `0.8485` | **`0.7905`** / **`0.8323`** / **`0.8600`** | `+0.0277` / `+0.0188` / `+0.0115` | **5/0/0** · **5/0/0** · 3/2/0 |
| **`val_f2_max` Event Recall** (pooled) | `1.0000` (`350/350`) | **`1.0000`** (`350/350`) | `0.0000` | 0 / 0 / 5 |
| **`val_f2_max` Pure-ADL Ep FA/hr** | `123.03 ± 55.53` | **`100.70 ± 41.38`** | `-22.33 ± 18.82` (`p=0.0568`) | **5 lower / 0 higher** |
| **`ref_0.45` Pure-ADL Ep FA/hr** (fixed `0.45`) | `122.48 ± 47.87` | **`106.78 ± 39.50`** | `-15.70 ± 11.16` (`p=0.0346`) | **5 lower / 0 higher** |
| **`U14` Outer-Test PR-AUC** (50 Hz falls, F4) | `0.8987` | **`0.9085`** | `+0.0098` | C2 wins |
| **`U14` Outer-Test F1** (`val_f1` / `val_f2`) | `0.7823` / `0.8263` | **`0.8117`** / **`0.8343`** | `+0.0294` / `+0.0080` | C2 wins both |

**Verdict (Evidence-Based Recommendation):**
- **Adopt Strategy C2 as the standardized offline WEDA-FALL training preprocessing pipeline for Phase 3**, while retaining Strategy A in frozen archives as the historical reference baseline.
- **Why this recommendation is justified:** Strategy C2 improves held-out subject-independent discrimination across folds (`+0.0143` PR-AUC in 4/5 folds; `+0.0157` F1 in 5/5 folds at `val_f1_max`; `+0.0188` F1 and `-22.3` pure-ADL episode FA/hr in 5/5 folds at `val_f2_max`; strict dominance on Recall, Precision, F1, F2, and FP count at every fixed threshold `0.45–0.75`), generalizes **positively** to the 50 Hz `U14` fall subject (`+0.0098` PR-AUC, `+0.0294` F1 at `val_f1_max`), reduces median detection latency (`-54 ms`, `p=0.0213`), and aligns offline training signals much more closely with uniform 50 Hz ESP32-S3 hardware sampling at zero on-device compute or memory cost.
- **Why C2 is NOT a complete deployment solution on its own:** The effect size is consistent and practically worthwhile (`~1.5–2.0` pp F1/PR-AUC gain, `~18%` fewer pure-ADL false-alarm episodes at recall-priority settings), **but pure-ADL false alarms remain far too high for standalone 24/7 deployment under BOTH strategies (`56.0–100.7` episodes/hour on dense scripted ADLs)**, and statistical power with `n=5` outer folds leaves most paired t-tests at `p = 0.05–0.15`. Model architecture, loss/calibration, hard-ADL handling, and temporal post-processing improvements remain essential in Phase 3.

---

## 2. Experimental Control & Integrity Verification

All 10 folds (Strategy A Folds 1–5 and Strategy C2 Folds 1–5) passed complete post-execution integrity checks:

- **Identical Subject Splits & Nested CV:** All 5 outer folds and inner validation splits matched `shared_subject_folds.json` identically between Strategy A and Strategy C2. Zero subject leakage across outer test, inner validation, and inner training partitions.
- **Outer Evaluation Policy:** `inner_train_early_stopped_checkpoint_no_refit` (inner validation used strictly for EarlyStopping restoration and threshold selection; no refit on inner_val; outer test touched once).
- **Identical Model & Training Configuration:** Exact original 1D-CNN (`29,185` parameters, `114.0 KB` float32, `402.71 KB` `.weights.h5`), `Adam(lr=1e-3)`, `binary_crossentropy`, inverse-frequency `class_weight`, `batch_size=64`, `max_epochs=40`, `EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)`, `CLIP=6.0`, training-only augmentation (`3` copies), deterministic seeds (`142, 242, 342, 442, 542`), and `tf_op_determinism=True`.
- **Identical Window Counts:** `15,772` total windows (`2,239` falls `[14.20%]`, `13,533` ADLs `[85.80%]`) with zero per-subject window-count differences between Strategy A and Strategy C2 (`per_subject_window_count_differences = {}`).
- **Preliminary C2 Fold-1 Audit Trail:** Earlier pre-fingerprint smoke-test files were preserved intact in `fall_detection_experiments/experiments/phase2b/strategy_c2/archive_preliminary_smoke_test_fold1/` prior to executing C2 Fold 1 with `--no-resume`.
- **Preservation SHA-256 Verification (Post-Run):**
  - `notebookee6a96e8db (2).ipynb`: `BC61EE69B3B2EF0489D164996FCAA2C6DFE6728FBCCF7B07C3434E1ABF7EBCED` (**MATCH — untouched**)
  - `fall_detection_experiments/baseline/original_notebook_backup.ipynb`: `BC61EE69B3B2EF0489D164996FCAA2C6DFE6728FBCCF7B07C3434E1ABF7EBCED` (**MATCH — untouched**)
  - `model_data (3) (1).h`: `A0FED45086D8F70331B2C8CD7B702FB0A62222E6650A958EA862BBACDDBB8264` (**MATCH — untouched**)

### Completed Fold Fingerprints (24-char Fold-Inclusive SHA-256)

| Fold | Outer Test Subjects | Inner Val Subjects | `U14` Role | Seed | Strategy A Fingerprint | Strategy C2 Fingerprint |
|---:|---|---|---|---:|---|---|
| 1 | `4, 5, 11, 25, 27` | `3, 8, 12` | `inner_train` | 142 | `36777d016a177a22d18b3473` | `bc6794697d26a81e0d47a128` |
| 2 | `8, 10, 23, 24, 26, 28` | `1, 13, 21, 31` | `inner_train` | 242 | `aa6663b61b8425158397ab7f` | `6d48c8049bf1abfd3b1dd0fb` |
| 3 | `1, 9, 13, 31` | `3, 5, 24, 26` | `inner_train` | 342 | `fd8d051c0a0f53b1d8d8e476` | `40528bc1b60fe592ee503495` |
| 4 | `2, 3, 14, 22, 30` | `5, 12, 23, 31` | **`outer_test`** | 442 | `3720eb2a81f473510db8de1e` | `46e037b8625268c493b21f59` |
| 5 | `6, 7, 12, 21, 29` | `3, 5, 23, 25, 30` | `inner_train` | 542 | `ebbf0079757c7b43b4c91b8b` | `d446ef36afa978b778d15e56` |

---

## 3. Paired Fold-Level & Aggregate Performance Comparison

### 3.1 Primary Balanced Operating Point (`val_f1_max`, inner-validation selected)

| Fold | Strat | Thr | Recall | Precision | F1 | F2 | PR-AUC | ROC-AUC | Event Rec | Pure-ADL Ep FA/h | Med Lat (s) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | A | 0.65 | 0.8050 | 0.8033 | 0.8042 | 0.8047 | 0.8610 | 0.9551 | 1.000 (75/75) | 101.50 | 1.38 |
| **1** | C2 | 0.60 | 0.8155 | 0.8021 | **0.8087** | **0.8128** | **0.8810** | **0.9552** | 1.000 (75/75) | 105.82 | **1.32** |
| **2** | A | 0.65 | **0.8464** | 0.8824 | 0.8640 | **0.8534** | 0.9298 | 0.9845 | 0.980 (49/50) | 48.13 | 1.30 |
| **2** | C2 | 0.80 | 0.8150 | **0.9220** | **0.8652** | 0.8344 | **0.9394** | **0.9855** | **1.000 (50/50)** | **27.21** | 1.30 |
| **3** | A | 0.60 | 0.7930 | 0.8524 | 0.8217 | 0.8042 | 0.8883 | 0.9610 | 0.987 (74/75) | 66.00 | 1.46 |
| **3** | C2 | 0.70 | **0.8340** | **0.9044** | **0.8678** | **0.8472** | **0.9253** | **0.9703** | **1.000 (75/75)** | **41.56** | **1.38** |
| **4** | A | 0.75 | 0.7768 | **0.8956** | 0.8320 | 0.7980 | 0.9174 | 0.9759 | **0.987 (74/75)** | **24.76** | 1.31 |
| **4** | C2 | 0.70 | **0.8105** | 0.8750 | **0.8415** | **0.8226** | **0.9242** | **0.9778** | 0.973 (73/75) | 33.76 | **1.26** |
| **5** | A | 0.75 | 0.7958 | **0.8946** | 0.8423 | 0.8138 | **0.9129** | **0.9715** | 0.987 (74/75) | **55.98** | 1.46 |
| **5** | C2 | 0.65 | **0.8458** | 0.8731 | **0.8593** | **0.8512** | 0.9111 | 0.9702 | **1.000 (75/75)** | 71.66 | **1.38** |
| **Mean ± SD** | **A** | `0.68 ± 0.07` | `0.8034 ± 0.0261` | `0.8657 ± 0.0390` | `0.8328 ± 0.0224` | `0.8148 ± 0.0223` | `0.9019 ± 0.0274` | `0.9696 ± 0.0117` | `0.9880 ± 0.0073` | `59.27 ± 28.08` | `1.382 ± 0.078` |
| **Mean ± SD** | **C2** | `0.69 ± 0.07` | **`0.8242 ± 0.0151`** | **`0.8753 ± 0.0458`** | **`0.8485 ± 0.0245`** | **`0.8336 ± 0.0162`** | **`0.9162 ± 0.0221`** | **`0.9718 ± 0.0112`** | **`0.9947 ± 0.0119`** | **`56.00 ± 32.63`** | **`1.328 ± 0.052`** |
| **Paired Δ** | `C2-A` | `+0.01` | `+0.0208` | `+0.0096` | **`+0.0157`** (`5/5`) | `+0.0188` (`4/5`) | **`+0.0143`** (`4/5`) | `+0.0022` (`4/5`) | `+0.0067` | `-3.27` | **`-0.054`** (`p=0.021`) |

**Pooled Outer-Fold Confusion Matrices (`val_f1_max`):**
- **Strategy A:** `TP=1,792 | TN=13,248 | FP=285 (187 pure-ADL, 98 fall-boundary [34.4%]) | FN=447` → Pooled Rec `0.8004`, Prec `0.8628`, F1 `0.8304`, Events `346/350 (98.86%)`
- **Strategy C2:** `TP=1,847 | TN=13,258 | FP=275 (192 pure-ADL, 83 fall-boundary [30.2%]) | FN=392` → Pooled Rec `0.8249`, Prec `0.8704`, F1 `0.8471`, Events `348/350 (99.43%)`

*Key Nuance at `val_f1_max`:* C2 reduced total false negatives by `-55` (`447 → 392`) and total false positives by `-10` (`285 → 275`), cutting missed fall events in half (`4 → 2`). However, because inner validation selected slightly lower thresholds for C2 than A in Folds 1, 4, and 5 (`0.60/0.70/0.65` vs `0.65/0.75/0.75`), pure-ADL episode FA/hr was higher for C2 in those three folds (`+4.3, +9.0, +15.7`) while dropping sharply in Folds 2 and 3 (`-20.9, -24.4`).

---

### 3.2 Safety / Recall-Priority Operating Point (`val_f2_max`, inner-validation selected)

| Fold | Strat | Thr | Recall | Precision | F1 | F2 | Event Rec | Pure-ADL Ep FA/h | FP Total (Pure-ADL / Bnd) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | A | 0.40 | **0.8805** | 0.6699 | 0.7609 | **0.8284** | 1.000 (75/75) | 207.31 | 207 (149 / 58) |
| **1** | C2 | 0.45 | 0.8449 | **0.7070** | **0.7698** | 0.8132 | 1.000 (75/75) | **168.44** | **167** (125 / 42) |
| **2** | A | 0.45 | 0.8934 | 0.7873 | 0.8370 | 0.8700 | 1.000 (50/50) | 83.71 | 77 (59 / 18) |
| **2** | C2 | 0.45 | **0.9154** | **0.8111** | **0.8601** | **0.8924** | 1.000 (50/50) | **75.34** | **68** (50 / 18) |
| **3** | A | 0.35 | 0.8545 | 0.7240 | 0.7838 | 0.8248 | 1.000 (75/75) | 149.12 | 159 (101 / 58) |
| **3** | C2 | 0.40 | **0.8873** | **0.7887** | **0.8351** | **0.8657** | 1.000 (75/75) | **102.67** | **116** (69 / 47) |
| **4** | A | 0.50 | 0.8695 | 0.8162 | 0.8420 | 0.8583 | 1.000 (75/75) | 72.02 | 93 (47 / 46) |
| **4** | C2 | 0.50 | **0.8800** | **0.8261** | **0.8522** | **0.8687** | 1.000 (75/75) | **60.76** | **88** (50 / 38) |
| **5** | A | 0.55 | **0.8729** | 0.8168 | 0.8439 | **0.8611** | 1.000 (75/75) | 103.01 | 94 (65 / 29) |
| **5** | C2 | 0.55 | 0.8708 | **0.8196** | **0.8444** | 0.8601 | 1.000 (75/75) | **96.29** | **92** (65 / 27) |
| **Mean ± SD** | **A** | `0.45 ± 0.08` | `0.8742 ± 0.0143` | `0.7628 ± 0.0642` | `0.8135 ± 0.0385` | `0.8485 ± 0.0205` | `1.0000 ± 0.0000` | `123.03 ± 55.53` | `126.0 ± 55.1` |
| **Mean ± SD** | **C2** | `0.47 ± 0.06` | **`0.8797 ± 0.0256`** | **`0.7905 ± 0.0488`** | **`0.8323 ± 0.0361`** | **`0.8600 ± 0.0290`** | `1.0000 ± 0.0000` | **`100.70 ± 41.38`** | **`106.2 ± 38.0`** |
| **Paired Δ** | `C2-A` | `+0.02` | `+0.0055` | **`+0.0277`** (`5/5`) | **`+0.0188`** (`5/5`) | `+0.0115` (`3/5`) | `0.0000` | **`-22.33`** (`5/5`, `p=0.057`) | **`-19.8`** (`5/5`) |

**Pooled Outer-Fold Confusion Matrices (`val_f2_max`):**
- **Strategy A:** `TP=1,954 | TN=12,903 | FP=630 (421 pure-ADL, 209 fall-boundary [33.2%]) | FN=285` → Events `350/350 (100.0%)`
- **Strategy C2:** `TP=1,964 | TN=13,002 | FP=531 (359 pure-ADL, 172 fall-boundary [32.4%]) | FN=275` → Events `350/350 (100.0%)` (**99 fewer FPs `[-15.7%]` and 10 fewer FNs simultaneously!**)

---

### 3.3 Historical Reference (`0.45`) & Fixed-Threshold Pooled OOF Sensitivity Check

To remove any confound from fold-to-fold threshold selection, the table below evaluates pooled OOF predictions (`15,772` windows) at identical fixed probability thresholds:

| Fixed Threshold | Strategy A (Rec / Prec / F1 / F2 / FP) | Strategy C2 (Rec / Prec / F1 / F2 / FP) | Δ F1 (`C2 - A`) | Δ FP (`C2 - A`) |
|---:|---|---|---:|---:|
| **0.45** *(hist ref)* | `0.8691 / 0.7628 / 0.8125 / 0.8456 / 605` | **`0.8803 / 0.7800 / 0.8271 / 0.8582 / 556`** | **`+0.0146`** | **`-49`** |
| **0.50** | `0.8607 / 0.7875 / 0.8224 / 0.8450 / 520` | **`0.8732 / 0.8029 / 0.8365 / 0.8581 / 480`** | **`+0.0141`** | **`-40`** |
| **0.60** | `0.8356 / 0.8323 / 0.8340 / 0.8350 / 377` | **`0.8495 / 0.8495 / 0.8495 / 0.8495 / 337`** | **`+0.0155`** | **`-40`** |
| **0.65** | `0.8155 / 0.8501 / 0.8325 / 0.8222 / 322` | **`0.8356 / 0.8666 / 0.8508 / 0.8417 / 288`** | **`+0.0183`** | **`-34`** |
| **0.70** | `0.7932 / 0.8702 / 0.8299 / 0.8075 / 265` | **`0.8182 / 0.8816 / 0.8487 / 0.8302 / 246`** | **`+0.0188`** | **`-19`** |
| **0.75** | `0.7651 / 0.8927 / 0.8240 / 0.7876 / 206` | **`0.7928 / 0.9010 / 0.8434 / 0.8123 / 195`** | **`+0.0194`** | **`-11`** |

At `historical_ref_0.45`, C2 reduced fold-level pure-ADL episode FA/hr in **all 5 folds** (`122.48 → 106.78`, `Δ = -15.70 ± 11.16`, `p = 0.0346`) while lifting pooled event recall from `349/350 (99.71%)` to `350/350 (100.0%)`. Across every threshold from `0.45` to `0.75`, C2 strictly Pareto-dominates Strategy A on Recall, Precision, F1, F2, and False Positive count.

---

## 4. `U14` Outer-Test Analysis (Sampling-Rate Shortcut Audit — Fold 4)

A central scientific risk identified in Phase 2A and the Pre-Execution Audit (`reports/phase2b_c2_class_sampling_audit.md`) was that `325/350` WEDA falls (`U01`–`U13`) were sampled at `~39.8 Hz` (4-sample FIFO bursts), whereas all `619` ADLs and `U14`'s `25` falls were sampled at `~49.7 Hz` (5-sample bursts). Because C2's burst dejittering cannot invent unobserved Nyquist bandwidth between 20 Hz and 25 Hz, a slight `40 → 50 Hz` beat signature persisted in C2 (`collin` folder AUC `0.6847`).

Fold 4 isolates `U14` in the outer test set while training exclusively on `40 Hz` falls (`U01, U04, U06–U11, U13`). If C2 were relying more heavily on a `40 Hz` sampling shortcut than Strategy A, `U14` performance would **degrade** under C2. The observed results show the opposite:

| Fold 4 Subset | Metric | Strategy A | Strategy C2 | Delta (`C2 - A`) |
|---|---|---:|---:|---:|
| **`U14` Only (50 Hz falls, `166` fall / `888` ADL win)** | **PR-AUC** | `0.8987` | **`0.9085`** | **`+0.0098`** |
| **`U14` Only** | **ROC-AUC** | `0.9695` | **`0.9737`** | **`+0.0042`** |
| **`U14` Only (`val_f1_max`: A `0.75`, C2 `0.70`)** | Rec / Prec / **F1** / F2 | `0.6928 / 0.8984 / 0.7823 / 0.7260` | **`0.7530 / 0.8803 / 0.8117 / 0.7754`** | **`+0.0294` F1** |
| **`U14` Only (`val_f1_max`)** | Event Rec / Pure-ADL Ep FA/h | `0.960 (24/25)` / `24.69` (`3` win) | `0.960 (24/25)` / `49.37` (`6` win) | `0` events / `+24.68` |
| **`U14` Only (`val_f2_max`: BOTH `thr=0.50`)** | Rec / Prec / **F1** / F2 | `0.8313 / 0.8214 / 0.8263 / 0.8293` | **`0.8494 / 0.8198 / 0.8343 / 0.8433`** | **`+0.0080` F1** |
| **`U14` Only (`val_f2_max`: BOTH `thr=0.50`)** | Event Rec / Pure-ADL Ep FA/h | `1.000 (25/25)` / `65.83` | `1.000 (25/25)` / `74.06` | `0` events / `+8.23` |
| **Non-`U14` (`U02, U03, U22, U30` — 40 Hz falls)** | **PR-AUC** | `0.9271` | **`0.9333`** | **`+0.0062`** |
| **Non-`U14` (`val_f1_max` / `val_f2_max`)** | **F1** | `0.8567` / `0.8501` | `0.8567` / **`0.8616`** | `0.0000` / **`+0.0115`** |

**Interpretation:**
1. **No evidence of C2 shortcut degradation on 50 Hz falls:** C2 improved `U14` PR-AUC by `+0.0098` (even larger than its `+0.0062` gain on the 40 Hz Fold-4 subjects `U02, U03, U22, U30`), and narrowed the `U14` vs. Non-`U14` F1 gap at `val_f1_max` from `-0.0744` (`0.7823` vs `0.8567`) to `-0.0450` (`0.8117` vs `0.8567`).
2. **Residual rate/subject gap still exists:** Under both strategies, `U14` has slightly lower PR-AUC than Non-`U14` (`-0.0284` under A, `-0.0248` under C2), and both strategies missed the same `U14` trial (`F02/U14_R03`) at `val_f1_max` while detecting `25/25` (`100%`) at `val_f2_max`.
3. **Why C2 helped `U14`:** Under Strategy A, raw-timestamp linear interpolation across ~100 ms FIFO pauses created massive artificial flat-ramp artifacts (`52%` collinearity) and clipped 72/350 impact peaks by `>20%`, with distinct burst-aliasing artifacts for 4-sample vs. 5-sample streams. By reconstructing uniform intra-burst spacing, C2 makes `40 Hz` and `50 Hz` waveforms look much more physically consistent after 50 Hz resampling.

---

## 5. Error Analysis & Fold-to-Fold Variability

- **Missed Fall Events (`val_f1_max`):**
  - **Strategy A (`4/350` missed):** `F2:F06/U08_R01`, `F3:F02/U09_R01`, `F4:F02/U14_R03`, `F5:F05/U12_R01`
  - **Strategy C2 (`2/350` missed):** `F4:F03/U02_R03`, `F4:F02/U14_R03` (C2 achieved `100%` event recall in Folds 1, 2, 3, and 5; at `val_f2_max`, both A and C2 detect `350/350`).
- **Top Pure-ADL False-Positive Activities (`val_f1_max`):**
  - **Strategy A (`187` pure-ADL FP windows):** `D08` (`39`), `D09` (`36`), `D07` (`28`), `D05` (`24`), `D02` (`18`).
  - **Strategy C2 (`192` pure-ADL FP windows):** `D08` (`35`), `D05` (`31`), `D07` (`27`), `D09` (`23`), `D04` (`16`).
  - Both models struggle primarily on dynamic high-acceleration ADLs (`D08`, `D05`, `D07`, `D09`). C2 substantially reduced `D09` FPs (`36 → 23`), slightly increased `D05` (`24 → 31`), and lowered fall-boundary FPs (`98 → 83`).
- **Fold-to-Fold Variability:**
  - Fold 1 (`U04, U05, U11, U25, U27`) is consistently the hardest outer fold for both strategies (PR-AUC `0.8610` A vs `0.8810` C2; pure-ADL ep FA/hr `101.5` A vs `105.8` C2 at `val_f1_max`, dropping `207.3 → 168.4` at `val_f2_max`).
  - Fold 3 (`U01, U09, U13, U31`) showed C2's largest gain (`+0.0370` PR-AUC, `+0.0461` F1, `-24.4` ep FA/hr at `val_f1_max`; `+0.0513` F1, `-46.5` ep FA/hr at `val_f2_max`).
  - Fold 5 (`U06, U07, U12, U21, U29`) was the sole fold with a tiny ranking dip (`-0.0018` PR-AUC, `-0.0013` ROC-AUC), though C2 still gained `+0.0169` F1 and `+1` detected fall event (`75/75` vs `74/75`) at `val_f1_max` and `-6.7` ep FA/hr at `val_f2_max`.
  - Overall fold-level SD improved under C2 for PR-AUC (`0.0274 → 0.0221`), `val_f1_max` Recall (`0.0261 → 0.0151`), `val_f1_max` F2 (`0.0223 → 0.0162`), and `val_f2_max` pure-ADL ep FA/hr (`55.5 → 41.4`).

---

## 6. Preprocessing Fidelity, Runtime, Resource Usage & ESP32-S3 Deployment Implications

### 6.1 Offline Preprocessing Comparison (969 Paired Recordings)

| Metric | Strategy A | Strategy C2 | Difference |
|---|---:|---:|---|
| Observed accel / gyro samples | `571,460` / `571,368` | `571,460` / `571,368` | Identical |
| Duplicate gyro timestamps merged | `4` | `4` | Identical |
| Reconstructed intra-burst timestamps (accel / gyro) | `0` / `0` | `447,612` / `447,432` | C2 burst dejittering |
| Interpolated uniform 50 Hz grid samples | `612,636` | `612,636` | Identical |
| Fall peak `\|A\|` mean error / `>20%` drops (`n=350`) | `-11.27%` / `72` | **`-7.58%` / `16`** | **4.5× fewer severe peak drops** |
| Fall peak `\|G\|` mean error / `>20%` drops (`n=350`) | `-12.42%` / `76` | **`-8.46%` / `32`** | **2.4× fewer severe peak drops** |
| Clean standalone preprocessing time (`compare-prep`) | `13.49 s` | `14.15 s` | `+0.66 s` (`+4.9%`, negligible) |
| Per-fold preprocessing time during training (mean) | `12.30 s` (`9.69–14.19s`) | `12.79 s` (`5.86–32.43s`) | Equivalent (`5.9–12.0s` awake) |

### 6.2 Training Runtime & System Telemetry (Safe CPU Policy: `intra=6, inter=1, BELOW_NORMAL`)

| Metric | Strategy A (5 Folds) | Strategy C2 (5 Folds) | Notes |
|---|---:|---:|---|
| Total Wall Time (sum of 5 folds) | `6,818.6 s` (`113.6 min`) | `9,418.4 s` (`157.0 min`) | Includes Windows sleep/idle pauses (A-F5, C2-F1 ep1, C2-F4) |
| Active-Awake Fold Pace | `10.8–17.9 min/fold` (`24.5–26.1 s/ep`) | `7.6–14.4 min/fold` (`17.1–25.3 s/ep`) | Identical compute cost per epoch |
| Epochs Run (Best Epoch) | `(19/27), (16/24), (20/28), (37/40), (32/40)` | `(17/25), (24/32), (31/39), (32/40), (18/26)` | Total epochs: A `159` vs C2 `162` (`+1.9%`) |
| Process Peak RSS | `1,063 – 1,084 MB` | `411 – 1,090 MB` | Stable across all 10 folds |
| Min System Free RAM Observed | `0.56 – 1.44 GB` | `1.12 – 2.58 GB` | Low-RAM safety abort (`<0.25 GB`) never triggered |
| Mean System CPU Utilization | `30.0% – 58.4%` | `15.1% – 29.3%` | Smooth, zero hangs or reboots |

### 6.3 Model & ESP32-S3 Deployment Implications

1. **Zero On-Device Overhead:** Both pipelines train the exact same `29,185`-parameter 1D-CNN (`114.0 KB` float32, `402.71 KB` `.weights.h5`; `~30–35 KB` after INT8 TFLite quantization) on identical `(128, 8)` input windows (`2.56 s` at `50 Hz`, `32`-sample stride = `0.64 s` hop). Python CPU batch-256 latency was `0.11–0.17 ms/window` (`18–35 ms` batch-1 TF eager overhead); on ESP32-S3 TFLite Micro, inference cost is 100% identical.
2. **Train-to-Deploy Domain Alignment:** C2 burst dejittering is **offline training-only** to correct Fitbit Sense Bluetooth/FIFO packet burst timestamps in WEDA-FALL. A real ESP32-S3 IMU polled uniformly at `50 Hz` (`20 ms` hardware timer/DMA) produces smooth continuous waveforms without 100 ms FIFO pauses or 52% flat linear ramps. Training on C2 reduces domain shift between offline WEDA-FALL training data and live ESP32-S3 streaming data.
3. **Critical Deployment Gap Remaining (Both A and C2):** Even with C2's reduction, `56.0` pure-ADL false-alarm episodes/hour (`val_f1_max`) to `100.7` episodes/hour (`val_f2_max`) is unacceptable for real-world wearable deployment. Phase 3 must target false-alarm suppression (post-impact stillness / temporal confirmation, architecture capacity & receptive field, hard-ADL weighting/focal loss, and probability calibration) while preserving `>=98–100%` event recall.

---

## 7. Deliverables Generated

- Per-fold metrics table: `reports/phase2b_fold_metrics.csv`
- Aggregate comparison table: `reports/phase2b_aggregate_metrics.csv`
- Preprocessing audit JSON: `reports/phase2b_preprocessing_comparison.json`
- `U14` outer-test analysis JSON: `reports/phase2b_u14_analysis.json`
- This report: `reports/phase2b_strategy_a_vs_c2.md`
- Complete local archive ZIP: `fall_detection_experiments/experiments/phase2b/phase2b_local_outputs.zip`
- Preserved preliminary C2 Fold 1 smoke test: `fall_detection_experiments/experiments/phase2b/strategy_c2/archive_preliminary_smoke_test_fold1/`
