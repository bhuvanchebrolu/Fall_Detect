# EXP-P3-08: Reproducibility & Integrity Audit

- **Mode:** Strictly read-only compatibility audit (no training, no model/config/checkpoint/firmware edits, no package installations).
- **Local Data Inspection:** Verified `D:\Fall_Detection_Latest\data\` contains only `weda-dataset` (UP-Fall and SisFall are not yet downloaded locally).
- **Frozen Artifact SHA-256 Verification:** All **`63/63`** frozen Phase 2B, config, baseline, notebook, and `model_data (3) (1).h` files verified unchanged (`0` mismatches).
- **Outputs Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_08/`:**
  - `dataset_compatibility_report.md`
  - `dataset_comparison.csv`
  - `recommended_external_validation_protocol.md`
  - `reproducibility_audit.md`
