# EXP-P3-11B — Model & Threshold Freeze Audit

## 1. Frozen `InceptionLite_L1` Model Artifacts
All 5 fold checkpoints from `EXP-P3-06` (`24,929` params, `128 × 8` input, L1 overlap-weighted BCE) are verified on disk:

| Artifact (`fall_detection_experiments/experiments/phase3/exp_p3_06/...`) | Size (bytes) | SHA-256 |
| :--- | :---: | :--- |
| `checkpoints/fold_1_best.weights.h5` | `387,544` | `60e504b69185b48d608ca79e5544e121f9a63ce823f2488383f9b36a707e46d9` |
| `checkpoints/fold_2_best.weights.h5` | `387,544` | `6cb4962282b1c68e144e8efe57be65e38c7fa342c3323c65d2d08af22dd964c9` |
| `checkpoints/fold_3_best.weights.h5` | `387,544` | `e31648d509792adfb5b1b812d676e28b636080a31a6cbbaacc1983d16f46723a` |
| `checkpoints/fold_4_best.weights.h5` | `387,544` | `d516d8e147ab9c5fd8e0a1d623affb54900bf29ab73ff2dba97472ff91384c16` |
| `checkpoints/fold_5_best.weights.h5` | `387,544` | `96d83962d1b5800d35967e9e097af5e80548959621d8ec5c4545f446c8d8b3c4` |
| `checkpoints/fold_1_int8.tflite` (ESP32-S3 ref) | `47,384` | `ee3a10a657ccfd402e0df8aaad08ea7ca426c797f5b29ec72ea1a8bbb43e5d51` |
| `selected_parameters.json` | `2,322` | `e3b16f420fa1930e5047025171cfbc79af621b457f925538270e58d10a9eae7e` |

## 2. Frozen WEDA `inner_val` Thresholds (`selected_parameters.json`)
`0.45` is **NOT** the primary operating threshold; it is only a historical reference. The actual frozen WEDA `inner_val` thresholds are fold-specific:

| Fold | `val_ev100` (Primary) | `val_f1_max` (Secondary) | `historical_ref_0.45` | Paired WEDA Normalizer |
| :---: | :---: | :---: | :---: | :--- |
| Fold 1 | `0.900` | `0.400` | `0.450` | `phase2b/strategy_c2/completed_folds/fold_1_complete.json` |
| Fold 2 | `0.750` | `0.700` | `0.450` | `phase2b/strategy_c2/completed_folds/fold_2_complete.json` |
| Fold 3 | `0.700` | `0.500` | `0.450` | `phase2b/strategy_c2/completed_folds/fold_3_complete.json` |
| Fold 4 | `0.950` | `0.650` | `0.450` | `phase2b/strategy_c2/completed_folds/fold_4_complete.json` |
| Fold 5 | `0.925` | `0.650` | `0.450` | `phase2b/strategy_c2/completed_folds/fold_5_complete.json` |

## 3. External Evaluation Rule (Zero-Leakage Resolution)
- Because `EXP-P3-06` evaluated a 5-fold cross-validated model family without refitting a single production checkpoint, **no single deployment threshold exists**.
- **Frozen Rule for `EXP-P3-11C`:** Evaluate all `5` frozen fold models **independently** on SisFall, each paired strictly with its own WEDA `inner_train` normalizer and its own WEDA `inner_val` threshold (`val_ev100` primary, `val_f1_max` secondary, `0.45` historical reference). Report **5-fold mean ± SD** and all 5 individual fold results.
- **Prohibited:** Selecting the best-performing fold, tuning thresholds on SisFall, or fitting any calibration/normalization on SisFall.
- **Status:** **NO BLOCKER** — rule is completely deterministic and zero-shot.
