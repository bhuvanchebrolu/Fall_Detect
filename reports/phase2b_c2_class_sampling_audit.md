# Phase 2B — Check 1: C2 Temporal Reconstruction & Class-Dependent Sampling Shortcut Audit

**Audit Date:** 2026-12-02  
**Dataset Audited:** All `969` paired `50Hz` recordings (`15,772` windows) in [`data/weda-dataset/dataset/50Hz`](file:///D:/Fall_Detection_Latest/data/weda-dataset/dataset/50Hz)  
**Machine-Readable Results:** [`reports/phase2b_c2_class_sampling_audit.json`](file:///D:/Fall_Detection_Latest/reports/phase2b_c2_class_sampling_audit.json)

---

## 1. Executive Verdict

**Strategy C2 does NOT eliminate the underlying class-dependent sampling difference (`~40 Hz` Falls vs. `~50 Hz` ADLs).**

- **Before final 50 Hz interpolation:** C2's reconstructed inter-sample intervals remain **strictly class-dependent**: `25.00 ms` median (`mean 25.14 ms`) for `325 / 350` Fall recordings (`U01`–`U13`), versus `20.00 ms` median (`mean 20.14 ms`) for all `619` ADL recordings (`U01`–`U31`) and `U14`'s `25` Fall recordings.
- **After final 50 Hz linear interpolation:** C2 eliminates the massive `~52%` artificial `90 ms` straight-line ramp artifact of Strategy A (collapsing median collinearity from `0.52–0.53` down to `0.000`) and reduces spurious `20–25 Hz` burst-kink noise by `~4×–8×`. **However, a measurable residual sampling signature STILL persists** after resampling `25 ms` (`40 Hz`) trajectories onto a `20 ms` (`50 Hz`) grid (`collin` folder-separability AUC = `0.6847`; `20–25 Hz` band-power folder-separability AUC = `0.6150`).
- **Implication for Phase 2B:** Do **not** assume uniform `50 Hz` output removes sampling-rate shortcuts. Fold 4 (`U14` outer test — the sole `49.7 Hz` Fall subject) is therefore an essential diagnostic: if a model trained on `40 Hz` falls exploits residual `40 Hz`-to-`50 Hz` interpolation artifacts, its generalization to `U14` will degrade.

---

## 2. Reconstructed Inter-Sample Intervals Under C2 (Before Final 50 Hz Grid)

Routine inter-sample intervals ($\Delta t \le 300\text{ ms}$, excluding the rare `> 300 ms` preserved dropouts):

| Cohort | Recordings | Reconstructed Intervals (`n`) | p5 (ms) | p25 (ms) | **Median (ms)** | **Mean (ms)** | Std (ms) | p75 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All ADLs (`D01`–`D11`, all 25 subjects)** | `619` | `400,999` | `14.8` | `18.4` | **`20.00`** | **`20.14`** | `3.91` | `21.6` | `25.8` |
| **Falls `U01`–`U13` (`F01`–`F08`, 4-sample bursts)** | `325` | `151,319` | `18.5` | `23.0` | **`25.00`** | **`25.14`** | `4.81` | `26.8` | `32.3` |
| **Falls `U14` (`F01`–`F08`, 5-sample bursts)** | `25` | `18,170` | `15.6` | `18.6` | **`20.00`** | **`20.14`** | `3.37` | `21.4` | `25.0` |

### Per-Subject Reconstructed Interval Consistency (All 25 Subjects)

| Subject Group | Subjects | ADL Median / Mean $\Delta t$ (ms) | Fall Median / Mean $\Delta t$ (ms) | Class Gap ($\Delta t_{\text{Fall}} - \Delta t_{\text{ADL}}$) |
|---|---|---:|---:|---:|
| Young `U01`–`U05`, `U08`–`U13` | `11` subjects | `20.00` / `20.12–20.17` | **`25.00`** / `25.10–25.17` | **`+5.00 ms` (`40 Hz` vs `50 Hz`)** |
| Young `U06`, `U07` | `2` subjects | `19.80` / `20.15` | **`24.75`** / `25.15–25.17` | **`+4.95 ms` (`40 Hz` vs `50 Hz`)** |
| **Young `U14` (Fold 4 outer test)** | `1` subject | `20.00` / `20.14` | **`20.00`** / `20.14` | **`0.00 ms` (`50 Hz` vs `50 Hz`)** |
| Elderly `U21`–`U31` (ADL-only) | `11` subjects | `19.80–20.00` / `20.08–20.15` | N/A (`0` fall trials) | N/A |

Every single subject in `U01`–`U13` exhibits the exact `+5.0 ms` (`25 ms` vs `20 ms`) Fall-vs-ADL spacing offset; `U14` is the sole Fall subject with matched `20.0 ms` (`50 Hz`) spacing.

---

## 3. Distribution After Final 50 Hz Interpolation (Residual Shortcut Quantification)

To test whether uniform `50.0 Hz` linear interpolation (`dt = 20 ms`) hides or preserves the underlying `40 Hz` vs `50 Hz` difference, we measured three artifact-sensitive indicators on all `15,772` resampled `(128, 8)` windows:

1. **`collin` (Exact linear-segment fraction):** Fraction of interior samples where second difference $\|\mathbf{a}_{t+1} - 2\mathbf{a}_t + \mathbf{a}_{t-1}\|_2 < 10^{-3}$ (detects collinear linear-interpolation segments).
2. **`p20_25` (`20–25 Hz` normalized AC PSD fraction):** Spectral energy strictly above `40 Hz` Nyquist (`20 Hz`) up to `50 Hz` Nyquist (`25 Hz`).
3. **`p15_20` (`15–20 Hz` normalized AC PSD fraction):** Upper-band energy below `40 Hz` Nyquist.

Symmetric separability ROC-AUC (`0.50` = zero shortcut, `1.00` = perfect separation) was computed for both `Fall Label (y=1 vs y=0)` and `Fall Folder (F01–F08 vs D01–D11)` (comparing `Fall40_Bnd` non-fall windows inside `40 Hz` fall folders against `Pure ADL` `50 Hz` windows isolates pure sampling artifacts from fall-impact physics!):

| Strategy | Artifact Feature | Pure ADL (`50 Hz`) Median | `40 Hz` Fall-Folder Non-Fall Boundary Median | `40 Hz` Fall (`y=1`) Median | `U14` (`50 Hz`) Fall (`y=1`) Median | AUC (Fall Label `y`) | AUC (Fall Folder `F` vs `D`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **A (`50 Hz` Raw TS)** | `collin` | `0.5159` (`51.6%`) | `0.5397` (`54.0%`) | `0.5318` (`53.2%`) | `0.5476` (`54.8%`) | `0.5330` | `0.5830` |
| **A (`50 Hz` Raw TS)** | `p20_25` | `0.0155` | `0.0151` | `0.0218` | `0.0190` | `0.6405` | `0.5560` |
| **A (`50 Hz` Raw TS)** | `p15_20` | `0.0198` | `0.0196` | `0.0282` | `0.0248` | `0.6458` | `0.5585` |
| **C2 (Dejittered `50 Hz`)** | `collin` | **`0.0000`** *(mean `0.0046`)* | **`0.0079`** | **`0.0000`** *(mean `0.0107`)* | **`0.0000`** *(mean `0.0075`)* | `0.5753` | **`0.6847`** |
| **C2 (Dejittered `50 Hz`)** | `p20_25` | `0.0019` | **`0.0038`** *(2× ADL)* | `0.0057` | `0.0028` | `0.6328` | **`0.6150`** |
| **C2 (Dejittered `50 Hz`)** | `p15_20` | `0.0063` | `0.0082` | `0.0136` | `0.0110` | `0.6037` | `0.5695` |

### Key Interpretation
1. **Why Strategy A had massive `collin` (`~52%`) and `p20_25` (`~1.5–2.2%`):** Every `90 ms` inter-burst gap generated `~4` collinear straight-line samples, and the abrupt corners at burst boundaries injected high-frequency spectral harmonics across `15–25 Hz` in *both* ADLs and Falls.
2. **Why a subtle residual shortcut persists in Strategy C2 (`AUC(folder) = 0.6847` for `collin`, `0.6150` for `p20_25`):**
   - Resampling a `25 ms`-spaced (`40 Hz`) piecewise-linear trajectory onto a `20 ms`-spaced (`50 Hz`) grid periodically places two `20 ms` grid samples inside adjacent `25 ms` linear segments (beat period $\text{lcm}(20, 25) = 100\text{ ms}$), producing `~1` collinear interior sample per 128-sample window during quiet motion (`Fall40_Bnd` median `0.0079` vs `Pure ADL` `0.0000`) and slight linear-interpolation spectral modulation in `20–25 Hz` (`Fall40_Bnd` `0.0038` vs `Pure ADL` `0.0019`, while `U14` `50 Hz` falls stay low at `0.0028`).
   - Once C2 removes Strategy A's large burst-kink noise floor, this subtler `40 Hz → 50 Hz` resampling signature becomes slightly more distinguishable (`AUC(folder)` `0.6847` vs `0.5830`).
3. **Why this is NOT a blocker for Phase 2B — and how Phase 2B directly tests it:**
   - The existing Phase 2B experiment (A vs. C2) should proceed **without** changing methodology mid-experiment, so we measure both overall 5-fold performance AND specifically **`U14` (`49.7 Hz` falls in Fold 4)**!
   - If C2 improves (or maintains) `U14` outer-test Recall, Precision, F1, and PR-AUC alongside overall 5-fold gains, then C2's impact-peak fidelity wins out over any subtle `40→50 Hz` shortcut. Conversely, if `U14` degrades under C2 relative to A, that is direct evidence of a `40 Hz` shortcut requiring an explicit **Phase 3 anti-aliasing ablation** (e.g., applying a shared `18 Hz` zero-phase low-pass filter to all recordings before resampling).
