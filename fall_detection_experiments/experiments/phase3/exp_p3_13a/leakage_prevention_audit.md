# EXP-P3-13A — Leakage Prevention & Data-Flow Audit

## 1. Verified Data Flow (Zero Leakage)
```
Raw WEDA 50 Hz (frozen C2 cache)
  └─> Frozen 5-fold subject split (shared_subject_folds.json)
        ├─> inner_train subjects (15–17 subjects/fold)
        │     ├─> Augmentation (inner_train ONLY)
        │     ├─> Normalization mu/sd/clip=6.0 (inner_train ONLY)
        │     ├─> Activity balancing & hard-negative mining (inner_train ONLY)
        │     └─> InceptionLite_L1 training (L1 overlap-weighted BCE)
        ├─> inner_val subjects (3–5 subjects/fold, UNMODIFIED)
        │     └─> EarlyStopping & threshold selection (val_ev100, val_f1_max)
        └─> outer_test subjects (4–6 subjects/fold, UNTOUCHED)
              └─> Single final OOF evaluation (never used for mining/tuning)

SisFall (4,505 trials, 38 subjects): STRICTLY EXCLUDED from all training, mining, and model selection.
```

## 2. Verification Checklist
| Requirement | Status | Evidence |
| :--- | :---: | :--- |
| Subject-level separation (`inner_train ∩ inner_val ∩ outer_test = ∅`) | **PASS** | Asserted across all 5 folds (`shared_subject_folds.json`) |
| Recording-level separation | **PASS** | Recordings strictly nested within subjects |
| Window-level separation | **PASS** | Windows never cross recording boundaries |
| Normalization fitted on `inner_train` only | **PASS** | Exact `EXP-P3-06` / `strategy_c2` pipeline |
| Hard-negative selection restricted to `inner_train` | **PASS** | `inner_val` & `outer_test` excluded from mining |
| Threshold selection restricted to `inner_val` | **PASS** | `val_ev100` & `val_f1_max` selected on `inner_val` only |
| Outer-test excluded from all training decisions | **PASS** | Never read during sampling, mining, or training |
| SisFall excluded from training & model selection | **PASS** | Zero SisFall data used in `EXP-P3-13B` |
