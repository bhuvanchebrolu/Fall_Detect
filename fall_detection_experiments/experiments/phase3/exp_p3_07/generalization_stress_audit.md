# EXP-P3-07: `InceptionLite_L1` Generalization Stress Audit

**Mode:** Strictly read-only audit of frozen `InceptionLite_L1` (`EXP-P3-06`) vs. `BaselineCNN_L1` (`EXP-P3-03`) across all 5 outer folds (`15,772` windows, `969` recordings, `25` subjects). Zero training, zero threshold tuning, zero artifact edits.

---

## 1. Leakage & Pipeline Integrity Verification

- **Zero Subject / Recording / Window Leakage:** Asserted pairwise disjointness of `inner_train`, `inner_val`, and `outer_test` subjects on all 5 folds; `outer_test` OOF predictions partition all `15,772` windows, `969` trials, and `25` subjects with zero overlap (`seen_win=15,772`, `seen_trials=969`, `seen_subjs=25`).
- **Training-Only Preprocessing & Normalization:** Verified in `run_exp_p3_06.py` that augmentation (`inner_train` only), channel `mu/sd` normalization (`inner_train` augmented only), `L1` overlap sample weights (`inner_train` only), EarlyStopping (`inner_val` only), threshold selection (`inner_val` only), and INT8 representative calibration (`inner_train` only) never touch `outer_test`.
- **Unavailable Metadata Note:** Per-epoch train/val loss and PR-AUC curves were not persisted; convergence and generalization gaps are audited via `best_epoch/epochs_run`, `best_inner_val_loss`, and `inner_val − outer_test` metrics.

---

## 2. Fold-Level Generalization Gaps (`inner_val − outer_test`)

| Fold | Best/Run Ep | `Inc` Val→Test PR-AUC (Gap) | `CNN` Val→Test PR-AUC (Gap) | `Inc` `f1` EvRec / Ep/hr | `Inc` `ev100` EvRec / Ep/hr |
|---:|:---:|---|---|---|---|
| 1 | 16/24 | `0.9479 → 0.9121` (`+0.0357`) | `0.9405 → 0.9015` (`+0.0390`) | `1.000` / `77.7` | `1.000` / `21.6` |
| 2 | 26/34 | `0.9386 → 0.9641` (`-0.0255`) | `0.9289 → 0.9539` (`-0.0250`) | `1.000` / `14.6` | `1.000` / `10.5` |
| 3 | 25/33 | `0.9503 → 0.9333` (`+0.0170`) | `0.9380 → 0.9242` (`+0.0138`) | `1.000` / `66.0` | `1.000` / `46.4` |
| 4 *(U14)* | 30/38 | `0.9446 → 0.9315` (`+0.0131`) | `0.9157 → 0.9362` (`-0.0205`) | `1.000` / `15.8` | `0.973` / `11.3` |
| 5 | 18/26 | `0.9386 → 0.9471` (`-0.0086`) | `0.9145 → 0.9286` (`-0.0141`) | `1.000` / `51.5` | `1.000` / `6.7` |
| **Mean** | 23/31 | `0.9440 → 0.9376` (`+0.0064`) | `0.9275 → 0.9289` (`-0.0014`) | `1.000` / `45.1` | `0.995` / `19.3` |

- `InceptionLite_L1` has a **tiny, well-centered mean generalization gap (`+0.0064` PR-AUC)** and beats `BaselineCNN_L1` on **4 of 5 folds** in outer-test PR-AUC (narrowly trailing only Fold 4 by `-0.0047` while lifting Fold 4 `ev100` event recall `0.947 → 0.973` and `f1` event recall `0.973 → 1.000`!).

---

## 3. Subject-Clustered Bootstrap 95% CIs (`B = 2,000`, 25 Subjects Resampled)

| Metric | `InceptionLite_L1` Mean `[95% CI]` | `BaselineCNN_L1` Mean `[95% CI]` | Diff (`Inc − CNN`) `[95% CI]` | `P(Inc > CNN)` |
|---|---|---|---|---:|
| **PR-AUC** | `0.9332` `[0.9196, 0.9461]` | `0.9238` `[0.9100, 0.9374]` | **`+0.0094` `[+0.0042, +0.0156]`** | **`1.0000`** |
| **`val_f1_max` F1** | `0.8704` `[0.8569, 0.8852]` | `0.8546` `[0.8395, 0.8700]` | **`+0.0159` `[+0.0064, +0.0258]`** | **`0.9995`** |
| **`val_f1_max` Event Rec** | `1.0000` `[1.0000, 1.0000]` | `0.9943` `[0.9857, 1.0000]` | `+0.0057` `[+0.0000, +0.0143]` | `0.8775` |
| **`val_f1_max` Ep/hr** | `44.34` `[27.58, 64.71]` | `43.17` `[30.33, 56.43]` | `+1.17` `[-12.64, +14.79]` | `0.5520` |
| **`val_ev100` F1** | `0.8387` `[0.8122, 0.8649]` | `0.8164` `[0.7935, 0.8398]` | `+0.0224` `[-0.0003, +0.0431]` | `0.9730` |
| **`val_ev100` Event Rec** | **`0.9942` `[0.9815, 1.0000]`** | `0.9771` `[0.9575, 0.9920]` | **`+0.0171` `[+0.0073, +0.0277]`** | **`0.9995`** |
| **`val_ev100` Ep/hr** | `18.77` `[10.81, 27.03]` | `17.40` `[8.25, 27.70]` | `+1.37` `[-7.82, +10.03]` | `0.6055` |

- Subject-clustered bootstrap confirms `InceptionLite_L1`'s gains in **PR-AUC (`P=1.000`)**, **`val_f1_max` F1 (`P=0.9995`)**, and **`val_ev100` Event Recall (`P=0.9995`)** are statistically robust across subject resampling, while pure-ADL FA/hr CIs overlap cleanly (`0` inside CI).

---

## 4. Confidence Distribution & Residual Failure Profile (`confidence_analysis.csv`)

- **Clean Separation on Standard ADLs:** `other_adls` (`n=8,721`) have median `p = 0.0014`, `p90 = 0.046`, and only `0.08%` with `p >= 0.90`.
- **High-Confidence True Falls:** `true_fall_detected_f1` (`n=1,884`) have median `p = 0.9995` (`86.9%` with `p >= 0.90`); missed fall windows (`n=355`, boundary windows) have median `p = 0.177` (`0%` `>= 0.90`).
- **Residual Hard-ADL Tail:** `D08` (`10.4% >= 0.50`, `4.5% >= 0.90`), `D05` (`6.6% >= 0.50`), `D09` (`5.9% >= 0.50`), and `D07` (`5.7% >= 0.50`) remain the sole high-confidence false-positive tail (full subject/fall-type tables in `subject_level_metrics.csv` and `fall_type_metrics.csv`).

---

## 5. Final Classification & External-Validation Recommendation

- **Classification:** **`1. No clear evidence of overfitting within WEDA-FALL.`**
  - Zero leakage across subjects/recordings/windows, tiny mean `val − test` PR-AUC gap (`+0.0064`), fewer parameters (`24,929` vs `29,185`), and `P(Inc > CNN) >= 0.9995` on PR-AUC, `f1`, and `ev100` event recall under 2,000-iteration subject-clustered bootstrap.
- **External-Dataset Validation Necessary?** **YES — strictly necessary before claiming real-world generalization.** WEDA-FALL contains only `14` young fall subjects falling onto mattresses on one wrist sensor (Fitbit Sense FIFO), `11` elderly subjects with no falls/vigorous ADLs, and short scripted ADL clips rather than 24-hour free-living wear. Independent validation on an external wrist-IMU dataset (e.g., SisFall/MobiAct) and live ESP32-S3 hardware recordings is required before deployment claims.
