# EXP-P3-13A — Training Data Strategy Design

**Final Status:** **`READY FOR TRAINING`** — All 5 frozen folds are verified leak-free, all `63/63` frozen WEDA artifacts + `5/5` `InceptionLite_L1` checkpoints are intact (`0` mismatches), and all four experimental arms (`L0–L3`) are deterministically specified for `EXP-P3-13B`.

---

## 1. Four Experimental Arms (`InceptionLite_L1`, Strategy C2, L1 Loss Fixed)

| Arm | Strategy | Negative (ADL) Weighting Rule (`inner_train` ONLY) | Positive (Fall) Rule |
| :---: | :--- | :--- | :--- |
| **L0** | Original baseline sampling | Uniform ADL weight `w_neg = 1.0` (exact `EXP-P3-06` baseline) | Unchanged L1 `base_pos_w × overlap_frac` |
| **L1** | Activity-balanced ADL sampling | Inverse-sqrt activity weight `w_act = clip(sqrt(N_med / N_act), 0.50, 2.00)` computed on `inner_train` only (`D08` gets `~1.28×`), renormalized so `mean(w_neg) = 1.0` | Unchanged L1 `base_pos_w × overlap_frac` |
| **L2** | Training-only hard-negative mining | Two-stage `inner_train`-only mining: Stage 1 trains L0 on `inner_train` (or scores `inner_train` windows with the fold's frozen `InceptionLite_L1` checkpoint trained only on that fold's `inner_train`); top `10%` highest-scoring `inner_train` ADL windows (`p_tr >= p90`, capped at `<= 5` windows/recording) receive `w_hn = 1.75×` (others `1.0`), renormalized so `mean(w_neg) = 1.0` | Unchanged L1 `base_pos_w × overlap_frac` |
| **L3** | Combined L1 + L2 | `w_comb = clip(w_act × w_hn, 0.50, 2.50)` on `inner_train` ADLs, renormalized so `mean(w_neg) = 1.0` | Unchanged L1 `base_pos_w × overlap_frac` |

## 2. Safeguards & Design Rationale
- **Precomputed `inner_train` Predictions Note:** `EXP-P3-06` persisted `outer_test` OOF predictions only (`precomputed_inner_train_preds_available = False`). Scoring `inner_train` with the fold's own `inner_train`-trained checkpoint is strictly **leak-free** (never sees `inner_val` or `outer_test`), though **training-optimistic**; using a conservative `1.75×` multiplier and per-recording cap (`<= 5` boosted windows/recording) prevents overfitting to noisy outliers.
- **Class Balance Preservation:** Renormalizing `mean(w_neg) = 1.0` guarantees the total negative-to-positive gradient ratio is **identical** to `L0` (`EXP-P3-06`), so hard negatives can never overwhelm fall recall.
- **Duplicate / Recording Domination Prevention:** Weighting is applied via `sample_weight` (zero window duplication), capped at `2.00×` (`L1`), `1.75×` (`L2`), and `2.50×` (`L3`), with at most `5` hard-negative boosted windows per recording.
- **Determinism:** Exact `EXP-P3-06` seeds (`142..542`), `tf_op_determinism=True`, and identical augmentation RNG (`seed + fold_idx`, `inner_train` only).
