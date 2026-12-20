# Phase 2A — Resampling Strategy Comparison & Preprocessing Recommendation

**Date:** 2026-12-02  
**Companion Audit:** [`reports/phase2a_temporal_sampling_audit.md`](file:///D:/Fall_Detection_Latest/reports/phase2a_temporal_sampling_audit.md)  
**Benchmark Script:** [`environment/analyze_temporal_sampling.py`](file:///D:/Fall_Detection_Latest/environment/analyze_temporal_sampling.py)  
**Figures Directory:** [`reports/figures/phase2a/`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a)

---

## 1. Candidate Resampling Strategies Evaluated

All four candidates begin with identical strict file pairing (`*_accel.csv` excluding `*_vertical_accel.csv` + `*_gyro.csv`), stable timestamp sorting (fixing 24 accel / 32 gyro non-monotonic trials), exact-duplicate averaging (fixing 4 gyro trials), and strict overlap synchronization $[t_0, t_1]$:

- **Strategy A (Baseline): Uniform 50.0 Hz Linear Interpolation on Raw Timestamps**  
  Existing pipeline (`np.interp` onto `dt = 20.0 ms`, `128` samples = `2.56 s`).
- **Strategy B: Uniform Observed-Mean Rate (46.4 Hz) Linear Interpolation on Raw Timestamps**  
  `np.interp` onto `dt = 21.55 ms` (`128` samples = `2.76 s`, or `119` samples for `2.56 s`).
- **Strategy C1: Uniform 50.0 Hz PCHIP (Monotone Cubic Hermite) on Raw Timestamps**  
  Shape-preserving `scipy.interpolate.PchipInterpolator` onto `dt = 20.0 ms` (`128` samples = `2.56 s`).
- **Strategy C2: Gap-Aware Burst-Dejittered Reconstruction → Uniform 50.0 Hz Linear Interpolation**  
  Segments buffered packets ($\Delta t \le 30\text{ ms}$ intra-burst, $\Delta t > 30\text{ ms}$ inter-burst). For routine Fitbit flush cycles ($\le 300\text{ ms}$), distributes the $k$ buffered samples uniformly across $(t_{\text{prev\_end}}, t_{\text{curr\_end}}]$, restoring true hardware FIFO spacing (~`20 ms` at `50 Hz`, ~`25 ms` at `40 Hz`). For genuine dropouts (`> 300 ms`, only `4` accel / `6` gyro events in the entire dataset), preserves the dropout gap instead of stretching burst samples across it, then linearly interpolates onto the common `50.0 Hz` uniform grid (`128` samples = `2.56 s`).

---

## 2. Quantitative Comparison Table (All 969 Paired Trials / 350 Fall Trials)

| Evaluation Dimension | **A: 50 Hz Linear (Raw TS)** | **B: 46.4 Hz Linear (Raw TS)** | **C1: 50 Hz PCHIP (Raw TS)** | **C2: Gap-Aware Dejittered 50 Hz** |
|---|---:|---:|---:|---:|
| Target sampling rate | `50.0 Hz` | `46.4 Hz` | `50.0 Hz` | **`50.0 Hz`** |
| Window duration (`128` samples) | `2.56 s` | `2.76 s` *(mismatched)* | `2.56 s` | **`2.56 s`** |
| ESP32-S3 live 50 Hz parity | Poor *(90 ms ramps)* | Poor *(rate + ramps)* | Poor *(90 ms curves)* | **High** *(smooth uniform 50 Hz)* |
| Total windows / Fall windows (`128/32`) | `15,772` / `2,239` | `14,395` / `2,102` | `15,772` / `2,239` | **`15,772` / `2,239`** |
| **Fall $|A|_{\max}$ mean / median error** | `-11.27%` / `-7.42%` | `-12.39%` / `-9.13%` | `-8.55%` / **`-3.47%`** | **`-7.58%`** / `-5.98%` |
| **Fall $|A|_{\max}$ worst-5% (p5) / min error** | `-33.77%` / `-63.43%` | `-35.61%` / `-60.55%` | `-31.69%` / `-62.42%` | **`-19.75%` / `-35.30%`** |
| **Falls losing $>10\%$ peak $|A|$** | `143 / 350` (`40.9%`) | `165 / 350` (`47.1%`) | `111 / 350` (`31.7%`) | **`94 / 350` (`26.9%`)** |
| **Falls losing $>20\%$ peak $|A|$** | `72 / 350` (`20.6%`) | `77 / 350` (`22.0%`) | `59 / 350` (`16.9%`) | **`16 / 350` (`4.6%`)** *(4.5× fewer!)* |
| **Fall $|G|_{\max}$ worst-5% (p5) error** | `-40.62%` | `-42.15%` | `-39.54%` | **`-24.13%`** |
| **Falls losing $>20\%$ peak $|G|$** | `76 / 350` (`21.7%`) | `83 / 350` (`23.7%`) | `74 / 350` (`21.1%`) | **`32 / 350` (`9.1%`)** *(2.4× fewer!)* |
| Fall peak $|A|$ inside annotation | `343 / 350` (`98.0%`) | `346 / 350` (`98.9%`) | `344 / 350` (`98.3%`) | **`346 / 350` (`98.9%`)** |
| Median peak time shift vs. raw flush TS | `+1.0 ms` | `+1.6 ms` | `+1.5 ms` | `-31.0 ms` *(restores pre-flush capture time)* |
| Skips intra-burst samples? | **Yes (`42.76%` bursts skipped)** | **Yes** | **Yes (`42.76%` bursts skipped)** | **No (all burst samples utilized)** |
| Artificial `~90 ms` straight-line ramps? | **Yes (every 100 ms)** | **Yes** | **Yes (S-curve bridges)** | **Eliminated** |
| CPU runtime (all `969` trials) | `0.17 s` | `0.13 s` | `4.22 s` | **`2.35 s`** *(negligible)* |

---

## 3. Illustrative Signal Comparisons & Worst-Case Impact Preservation

Because `42.76%` of multi-sample bursts lie completely between two `20 ms` grid ticks, Strategies A, B, and C1 routinely skip the exact impact peak inside a burst and draw a straight line across the `~90 ms` inter-burst gap:

| Fall Recording | Raw Peak $|A|$ | Strategy A (`50 Hz` Lin) | Strategy B (`46.4 Hz`) | Strategy C1 (`50 Hz` PCHIP) | **Strategy C2 (Dejittered 50 Hz)** |
|---|---:|---:|---:|---:|---:|
| `F05/U14_R02` | `57.92 m/s²` | `21.18 m/s²` (**`-63.4%`**) | `28.11 m/s²` (`-51.5%`) | `21.76 m/s²` (`-62.4%`) | **`51.96 m/s²` (`-10.3%`)** |
| `F08/U11_R03` | `65.20 m/s²` | `29.25 m/s²` (**`-55.1%`**) | `34.83 m/s²` (`-46.6%`) | `29.25 m/s²` (`-55.1%`) | **`62.00 m/s²` (`-4.9%`)** |
| `F08/U04_R04` | `42.96 m/s²` | `23.10 m/s²` (**`-46.2%`**) | `22.99 m/s²` (`-46.5%`) | `23.46 m/s²` (`-45.4%`) | **`40.68 m/s²` (`-5.3%`)** |
| `F06/U01_R01` | `54.03 m/s²` | `23.91 m/s²` (**`-55.8%`**) | `24.67 m/s²` (`-54.3%`) | `25.97 m/s²` (`-51.9%`) | **`43.61 m/s²` (`-19.3%`)** |
| `F05/U10_R03` | `44.57 m/s²` | `27.83 m/s²` (**`-37.6%`**) | `28.12 m/s²` (`-36.9%`) | `27.30 m/s²` (`-38.8%`) | **`40.45 m/s²` (`-9.3%`)** |

Visual evidence saved in [`reports/figures/phase2a/`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a):
- [`fig4_resampling_comparison_fall.png`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a/fig4_resampling_comparison_fall.png) — Representative Fall (`F05/U14_R02`): shows all 6 axes + `|A|` + `|G|` and zoomed impact peak where Strategy A/B/C1 lose `>50–63%` of the impact spike while Strategy C2 preserves it cleanly.
- [`fig5_resampling_comparison_adl.png`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a/fig5_resampling_comparison_adl.png) — Representative High-Impact ADL (`D08/U01_R01`, jumping): confirms ADL movement patterns and impact spikes are also reconstructed smoothly without burst staircasing.
- [`fig6_peak_preservation_benchmark.png`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a/fig6_peak_preservation_benchmark.png) — Quantitative 350-fall summary across all four strategies.

---

## 4. Window Duration Implications (Task 5)

- **At `50.0 Hz` (Strategies A, C1, C2):** `128` samples = **`2.56 s`** (stride `32` = `0.64 s`, `75%` overlap). This matches both the original notebook, the ESP32-S3 firmware ring buffer, and typical fall-impact duration (fall annotations average `~3.0 s` with impact peak at `+1.20 s` from `fall_start`).
- **At `46.4 Hz` (Strategy B):**
  - Keeping `128` samples stretches windows to **`2.76 s`** (`+7.8%` longer) and shrinks dataset volume (`15,772 → 14,395` windows), while mismatching ESP32-S3's `50 Hz` uniform sampling rate (causing a time-scale distortion at deployment).
  - Keeping `2.56 s` requires `119` samples, which is incompatible with the `3`-stage `MaxPooling1D(2)` architecture (`119` is not divisible by `8`) and breaks firmware tensor input shape `(1, 128, 8)`.
- **Why Strategy B is rejected:** Because `46.4 Hz` is merely the weighted average of a bimodal `49.7 Hz` (ADL) / `39.8 Hz` (Fall) split, resampling to `46.4 Hz` matches *neither* cohort, worsens peak attenuation (`77/350` severe drops), and introduces deployment rate mismatch.

---

## 5. Long-Gap Handling Policy

- Across all `969` trials (`~123,000` inter-burst gaps per modality), **zero** gaps exceed `500 ms`, and only **`4` accel** (`max 418 ms`) and **`6` gyro** (`max 430 ms`) gaps exceed `300 ms`.
- **Policy:**
  1. Treat inter-burst intervals $\le 300\text{ ms}$ as routine Fitbit FIFO packet flushes and apply uniform within-burst timestamp dejittering.
  2. For intervals $> 300\text{ ms}$ (`0.004%` of intervals), **do not** stretch the next burst's samples back across the gap; back-space that burst at nominal `20 ms` spacing and linearly bridge only the residual dropout (and log affected windows in metadata for auditability). Because only `8` trials out of `969` have a single `315–430 ms` event, no recordings or substantial regions need to be discarded.

---

## 6. Recommendation & Validation Plan (Task 8)

### Recommended Strategy: **Strategy C2 — Gap-Aware Burst-Dejittered Uniform 50.0 Hz Linear Interpolation**

1. **Why It Is Suitable:**
   - Directly solves the root physical pathology discovered in the data: Fitbit Sense FIFO packet buffering (`42.3×` apparent jerk anomaly, `42.76%` bursts skipped by raw 50 Hz grid).
   - Reduces severe (`> 20%`) fall peak attenuation by **4.5×** (`72 → 16` trials for `|A|`) and **2.4×** (`76 → 32` trials for `|G|`) without cubic overshoot artifacts.
   - Eliminates artificial `~90 ms` straight-line ramps that differ systematically between `40 Hz` falls and `50 Hz` ADLs, reducing both **class-confounded shortcut risk** and **train-to-ESP32-S3 domain shift** (since the ESP32-S3 QMI8658 acquires uniform `50 Hz` samples over I2C with no burst batching).
   - Preserves exact `(128, 8)` shape, `2.56 s` duration, `15,772` windows, `2,239` falls, `98.9%` peak-in-annotation alignment, and negligible CPU overhead (`2.35 s` for all `969` trials).
2. **Assumptions Required:**
   - Consecutive samples within a burst ($\Delta t \le 30\text{ ms}$) were sampled at approximately uniform intervals by the smartwatch IMU hardware during the preceding inter-burst window (strongly supported by the `0.689` vs `0.718 m/s²` $|\Delta \mathbf{a}|$ empirical test).
   - Burst flush timestamps accurately track elapsed wall-clock time across bursts (supported by `346/350` peaks landing inside manual annotations).
3. **What Information Might Be Lost / Residual Risks:**
   - **Residual `20 Hz` vs `25 Hz` Nyquist difference:** Dejittering removes the timestamp-staircase confound, but `325 / 350` fall trials still originate from `~40 Hz` underlying sampling (`20 Hz` Nyquist) whereas ADLs originate from `~50 Hz` (`25 Hz` Nyquist). High-frequency content in `20–25 Hz` still exists only in `50 Hz` trials. *(Future ablation option: test a `18–19 Hz` low-pass filter on all trials to confirm the CNN does not rely on `20–25 Hz` energy.)*
   - **Small timing shift (`-31 ms` median):** Shifting buffered samples backward from flush time to estimated capture time shifts peak timestamps by ~`31 ms` (~`1.5` samples)—negligible compared to the `2.56 s` (`128`-sample) window and `3.0 s` annotation span.
   - **Baseline comparability:** Changing preprocessing from Strategy A to Strategy C2 alters the input waveforms relative to Task 1.
4. **How It Will Be Validated (Controlled Protocol — Not Chasing Higher Scores):**
   - Run **two controlled, leak-free 5-fold `StratifiedGroupKFold` evaluations** using the **exact same CNN architecture, seeds, and subject folds**:
     1. **Baseline-Clean (Strategy A — sanitized raw-timestamp 50 Hz linear)** to establish the pure leak-free baseline equivalent to Task 1's preprocessing.
     2. **Dejittered-Clean (Strategy C2 — gap-aware burst-dejittered 50 Hz linear)** to measure the isolated effect of physically faithful signal reconstruction on Recall, Precision, F1, F2, PR-AUC, event-level recall, and specifically on the **`U14` `50 Hz` fall subject** (crucial domain-generalization check: does a model trained on `40 Hz` falls generalize better to `50 Hz` falls like `U14` and ESP32-S3 under C2 than under A?!).

---

**Waiting for your approval before modifying any training pipeline or implementing the selected preprocessing strategy.**
