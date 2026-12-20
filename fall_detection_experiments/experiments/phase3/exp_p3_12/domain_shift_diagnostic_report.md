# EXP-P3-12 — Sensor-Placement Domain-Shift Diagnostic Report

## Classification: **`MIXED DOMAIN SHIFT`**

The cross-location degradation observed in `EXP-P3-11C` (wrist-trained `InceptionLite_L1` → waist-mounted SisFall: `ROC-AUC 0.9324`, `PR-AUC 0.8656`, primary recall `87.75%`, young ADL FA/hr `52.87`, elderly ADL FA/hr `18.37`) is driven by a **mixed domain shift** combining:
1. **Anatomical movement-dynamics shift** (waist angular velocity `|G|` is `2.5×–4.8×` lower than wrist `|G|`, and waist fall jerk is `1.7×–4.3×` lower — **cannot** be removed by any 3D coordinate rotation).
2. **Activity-distribution shift** (SisFall includes vigorous young-only ADLs `D06` fast stairs and `D19` jumping whose peak acceleration `42.6–45.7 m/s²` exceeds seated falls like `F13` `36.2 m/s²`).
3. **Coordinate/gravity-orientation shift** (`60.92°` mean gravity-vector offset between wrist and waist).

Hardware dynamic-range clipping (`±4g` vs. `±16g`: `ΔRec = -0.0002`) and `200 Hz → 50 Hz` decimation (`96.4%` energy retained; only `3.57%` fall energy `>25 Hz`) are **NOT** meaningful drivers of the degradation.

---

## 1. Direct Answers to the Seven Required Questions

1. **Three largest measurable differences between WEDA and SisFall:**
   - **Gyroscope magnitude & angular jerk (rotation-invariant):** WEDA wrist `|G|` mean is `1.455 rad/s` (ADL) / `1.816 rad/s` (Fall) vs. SisFall waist `0.576 rad/s` (ADL) / `0.375 rad/s` (Fall) — a **`2.5×–4.8×`** drop; `|G|` jerk RMS drops **`4.3×`** on falls (`42.22 → 9.85 rad/s²`).
   - **Gravity-vector orientation (`60.92°` offset):** WEDA wrist gravity is distributed across all 3 axes (`[-4.09, -3.52, +2.90] m/s²`, `|ḡ| = 6.13`), whereas SisFall waist gravity is tightly locked to `-Y` (`[+0.12, -8.53, -1.32] m/s²`, `|ḡ| = 8.63`).
   - **Vigorous ADL impact overlap:** SisFall young-only ADLs `D06` (`peak_A = 45.66 m/s²`) and `D19` (`42.63 m/s²`) generate stronger impacts than low-energy falls (`F13` `36.21 m/s²`, missed `F13` trials `27.01 m/s²`).
2. **Differences most strongly associated with model failures:**
   - **False positives:** Concentrated in `D06` fast stairs (`83.1%` unanimous 5-fold FP, `mean_max_prob = 0.9654`, `peak_A = 45.66 m/s²`) and `D19` jumping (`34.2%` unanimous FP, `0.8644`, `peak_A = 42.63 m/s²`). Routine ADLs (`D01–D04`, `D07`, `D12`, `D15–D16`) achieve `96.1%–100.0%` specificity.
   - **Missed falls:** Consistently associated with **low peak acceleration and low angular velocity** at the waist — e.g., `F13` missed trials (`peak_A = 27.01 m/s²`, `peak_G = 4.55 rad/s`), `F09` missed trials (`17.74 m/s²`), `F14` missed trials (`21.65 m/s²`), and `SE06` (sole elderly fall subject, Judo breakfalls: `65.60%` recall).
3. **Primary error attribution:** **Combination (`MIXED DOMAIN SHIFT`)** — anatomical dynamics (`|G|`, jerk) + activity distribution (`D06`/`D19`) + orientation (`60.92°`). Hardware range (`±4g`) and decimation (`3.57%` `>25 Hz` loss) are ruled out.
4. **Shared vs. waist-specific failure modes (`cross_dataset_failure_comparison.csv`):**
   - **Shared:** High-impact non-fall ADLs (`D08/D05/D09/D07` in WEDA; `D06/D19/D08/D11/D18` in SisFall) drive the FP tail; routine walking/jogging/slow transitions are cleanly rejected in both (`>96%` spec).
   - **Waist-specific:** Low-impact / seated falls (`F13`, `F10`, `F11`, `SE06`) suffer recall drops at the waist where wrist-bracing jerk and forearm angular velocity are absent.
5. **Single most justified next improvement (`improvement_recommendation_matrix.csv`):**
   - **Rank #1 (Selected Primary): More diverse vigorous ADL training data (hard-negative mining / multi-activity ADLs)** — directly targets the shared high-impact ADL FP tail (`D06`/`D19`/`D08`) with **zero** inference overhead, **zero** loss of directional posture cues, and **100% ESP32-S3 compatibility** (identical `24,929` params / `46.27 KB` INT8 `.tflite`).
6. **Is further model modification scientifically justified?**
   - **Data-centric training enrichment (vigorous ADLs) YES; architectural overhaul NO.** `InceptionLite_L1` already achieves `0.9324` zero-shot cross-location ROC-AUC with `24,929` params.
7. **ESP32-S3 compatibility:** **100% compatible** — the recommended improvement changes training data diversity only, preserving the exact `46.27 KB` full-integer INT8 `.tflite` model.

---

## 2. Diagnostic E — Orientation vs. Dynamic-Domain Sensitivity (Mathematical Analysis)
- A common 3D rotation `R ∈ SO(3)` aligning SisFall's mean gravity vector (`[+0.014, -0.988, -0.153]`) to WEDA's (`[-0.667, -0.575, +0.474]`) eliminates the `60.92°` static gravity-axis offset.
- However, `||R v||₂ = ||v||₂` is strictly invariant under `SO(3)`. Therefore, **no 3D rotation can eliminate**:
  - The `2.5×–4.8×` drop in `|G|` (`1.455 → 0.576` ADL, `1.816 → 0.375` Fall),
  - The `1.7×–4.3×` drop in acceleration and angular jerk RMS,
  - The `42.6–45.7 m/s²` impact peaks of `D06`/`D19` overlapping with `F13` (`36.2 m/s²`).
- Using magnitude-only features (`A, G`) would sacrifice directional posture-change cues needed to detect low-impact seated falls (`F13`), so it is ranked `#7` and rejected.
