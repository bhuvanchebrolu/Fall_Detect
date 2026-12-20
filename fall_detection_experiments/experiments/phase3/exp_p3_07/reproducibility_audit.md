# EXP-P3-07: Reproducibility & Integrity Audit

- **Timestamp (UTC):** `2026-12-03T10:43:42Z`
- **Audit Script:** `fall_detection_experiments/experiments/phase3/exp_p3_07/run_exp_p3_07.py`
- **Mode:** Strictly read-only (zero training, zero tuning, zero edits to checkpoints/predictions/configs/firmware).
- **Bootstrap Reproducibility:** Subject-clustered bootstrap (`B=2000`, `np.random.default_rng(42)`, resampling all 25 subjects with replacement).
- **Leakage Verification:** Asserted `15,772` windows, `969` recordings, and `25` subjects strictly disjoint across all 5 outer folds.
- **Frozen Artifact SHA-256 Verification:** All **`63/63`** frozen Phase 2B, config, baseline, notebook, and `model_data (3) (1).h` files verified unchanged before and after execution (`0` mismatches).
- **Outputs Verified Under `fall_detection_experiments/experiments/phase3/exp_p3_07/`:**
  - `generalization_stress_audit.md`
  - `subject_level_metrics.csv`
  - `fall_type_metrics.csv`
  - `confidence_analysis.csv`
  - `bootstrap_confidence_intervals.csv`
  - `reproducibility_audit.md`
