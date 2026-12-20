# Phase 2A — Temporal Sampling & Synchronization Audit Report (WEDA-FALL 50 Hz)

**Date:** 2026-12-02  
**Dataset Audited:** [`D:\Fall_Detection_Latest\data\weda-dataset\dataset\50Hz`](file:///D:/Fall_Detection_Latest/data/weda-dataset/dataset/50Hz) (`969` paired accel+gyro recordings, `25` subjects, `19` activity folders)  
**Analysis Script:** [`environment/analyze_temporal_sampling.py`](file:///D:/Fall_Detection_Latest/environment/analyze_temporal_sampling.py)  
**Visualization Script:** [`environment/visualize_resampling.py`](file:///D:/Fall_Detection_Latest/environment/visualize_resampling.py)  
**Raw Quantitative JSON:** [`reports/phase2a_temporal_analysis.json`](file:///D:/Fall_Detection_Latest/reports/phase2a_temporal_analysis.json)

---

## 1. Executive Summary of Critical Discoveries

Three major temporal properties were discovered across the `969` paired `50Hz` recordings—none of which are obvious from the `50Hz/` folder name alone:

1. **Universal Packet-Burst Timestamping (100% of recordings):** Raw samples are **not** uniformly spaced at `20 ms`. Instead, every recording exhibits `4–5`-sample bursts stamped `1–3 ms` apart (`median dt = 2 ms`, instantaneous rate `500 Hz`), separated by `~90 ms` pauses (`p95 = 110 ms`).
2. **Class-Confounded Effective Sampling Rate (`40 Hz` Falls vs. `50 Hz` ADLs):** The previously observed `46.38 Hz` mean rate is **not** a single `46.4 Hz` sensor clock—it is a **bimodal mixture**:
   - **100% of ADL recordings (`619 / 619`, all 25 subjects):** `~49.7 Hz` (`5` samples per `~100 ms` burst).
   - **92.9% of Fall recordings (`325 / 350`, subjects `U01`–`U13`):** **`~39.8 Hz`** (`4` samples per `~100 ms` burst). Only **1 subject (`U14`, `25 / 350` falls)** was recorded at `~49.7 Hz` for falls.
3. **Timestamp Anomalies & Asynchrony:** `24` accel and `32` gyro recordings contain out-of-order (non-monotonic) timestamps (backward jumps up to `-2.30 s`), `4` gyro recordings contain duplicate timestamps, and **`264 / 969` trials have unequal accel/gyro row counts** (`-19` to `+26` rows)—confirming that row-index alignment is invalid.

---

## 2. Task 1 — Raw Timestamp Statistics

### 2.1 Inter-Sample Interval ($\Delta t$) & Burst/Gap Distributions

| Metric | Accelerometer (`969` trials) | Gyroscope (`969` trials) |
|---|---:|---:|
| Sampled $\Delta t$ min / p5 / p25 / **median** | `1 ms` / `1 ms` / `2 ms` / **`2 ms`** | `1 ms` / `1 ms` / `2 ms` / **`2 ms`** |
| Sampled $\Delta t$ mean / p75 / p95 / p99 / max | `21.46 ms` / `10 ms` / `94 ms` / `110 ms` / `418 ms` | `21.47 ms` / `10 ms` / `101 ms` / `115 ms` / `407 ms` |
| Burst length ($\Delta t \le 30\text{ ms}$) min / p25 / **median** / p95 / max | `1` / `4` / **`5`** / `5` / `12` samples | `1` / `4` / **`5`** / `5` / `12` samples |
| Inter-burst gap ($\Delta t > 30\text{ ms}$) p5 / p25 / **median** / p95 / max | `68 ms` / `85 ms` / **`90 ms`** / `110 ms` / `418 ms` | `60 ms` / `77 ms` / **`90 ms`** / `115 ms` / `430 ms` |
| Recording overlap duration min / median / max | `3.144 s` / `11.519 s` / `40.311 s` | `3.144 s` / `11.519 s` / `40.311 s` |
| Non-monotonic recordings (negative raw $\Delta t$) | **24 trials** (min `-1.185 s`) | **32 trials** (min `-2.300 s`) |
| Duplicate-timestamp recordings ($\Delta t = 0$) | **0 trials** | **4 trials** (`D04/U05_R02`, `F02/U07_R02`, `F06/U01_R03`, `F08/U05_R01`) |

### 2.2 Effective Sampling Rate by Cohort & Category (Class-Confound Finding)

| Cohort / Category | Trials | Min (Hz) | Median (Hz) | Mean (Hz) | Std (Hz) | Max (Hz) | Mode Burst Size |
|---|---:|---:|---:|---:|---:|---:|---|
| All ADLs (`D01`–`D11`) | `619` | `48.23` | **`49.68`** | `49.72` | `0.22` | `50.89` | `5` samples / ~100 ms |
| — Young ADLs (`U01`–`U14`) | `462` | `48.23` | `49.67` | `49.70` | `0.21` | `50.68` | `5` samples / ~100 ms |
| — Elderly ADLs (`U21`–`U31`) | `157` | `48.95` | `49.74` | `49.78` | `0.25` | `50.89` | `5` samples / ~100 ms |
| All Falls (`F01`–`F08`) | `350` | `39.21` | **`39.78`** | `40.49` | `2.55` | `49.77` | `4` samples / ~100 ms |
| — Fall subjects `U01`–`U13` (`325` trials) | `325` | `39.21` | **`~39.78`** | `~39.78` | `<0.2` | `<45.0` | `4` samples / ~100 ms |
| — Fall subject `U14` (`25` trials) | `25` | `~49.5` | **`~49.7`** | `~49.7` | `<0.2` | `49.77` | `5` samples / ~100 ms |

### 2.3 Long-Gap Incidence Audit (`> 150 ms` to `> 1000 ms`)

| Gap Threshold | Accel Events (`Trials`) | Gyro Events (`Trials`) | Interpretation |
|---|---:|---:|---|
| `> 150 ms` | `125` (`92` trials) | `328` (`209` trials) | Slight BLE/OS flush jitter (1.5× normal cycle) |
| `> 200 ms` | `13` (`13` trials) | `34` (`31` trials) | Occasional 1-packet delayed flush |
| `> 250 ms` | `7` (`7` trials) | `8` (`8` trials) | Rare short dropout |
| **`> 300 ms`** | **`4` (`4` trials)** | **`6` (`6` trials)** | **Genuine transient dropout** (`max = 418 ms` accel, `430 ms` gyro) |
| `> 500 ms` | **`0`** | **`0`** | No long multi-second dropouts exist in WEDA 50 Hz |

Affected trials with gaps `> 300 ms`: `D01/U06_R01` (gyro `359 ms`), `D01/U07_R03` (gyro `430 ms`), `D04/U07_R02` (accel `400 ms`), `D04/U26_R02` (accel `315 ms`, gyro `323 ms`), `D04/U29_R02` (gyro `404 ms`), `D11/U14_R02` (accel `418 ms`), `F05/U14_R01` (gyro `341 ms`), `F08/U10_R03` (accel `393 ms`, gyro `407 ms`).

Visualizations:
- [`reports/figures/phase2a/fig1_delta_t_and_rate_distributions.png`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a/fig1_delta_t_and_rate_distributions.png)
- [`reports/figures/phase2a/fig3_nonmonotonic_and_duplicate_examples.png`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a/fig3_nonmonotonic_and_duplicate_examples.png)

---

## 3. Task 2 — Investigation of Sampling Behaviour (Facts vs. Hypotheses)

### Directly Observed Facts
1. **Documentation ([`data/weda-dataset/README.md`](file:///D:/Fall_Detection_Latest/data/weda-dataset/README.md)):** Data was collected using a **Fitbit Sense** wrist smartwatch and the open-source `FitbitGatherDataMechanism` tool at nominal `50 Hz`; lower-rate folders (`40Hz`, `25Hz`, `10Hz`, `5Hz`) were derived by subsampling rows from `50Hz` (verified: `25Hz/D01/U01_R01_accel.csv` keeps every 2nd row of `50Hz/D01/U01_R01_accel.csv`).
2. **Packet-Burst Pattern:** Every recording exhibits `4` or `5` consecutive rows stamped `1–3 ms` apart followed by a `~90 ms` gap.
3. **Sample-to-Sample Physical Increment Test (All 969 Trials):**
   - Median $|\Delta \mathbf{a}|$ between consecutive rows **inside a burst** ($\Delta t \le 10\text{ ms}$): **`0.689 m/s²`**
   - Median $|\Delta \mathbf{a}|$ between consecutive rows **across an inter-burst gap** ($\Delta t > 50\text{ ms}$): **`0.718 m/s²`** (ratio `1.04×`, virtually identical despite a `~45×` difference in $\Delta t$!)
   - Median $|\Delta \mathbf{g}|$: **`0.224 rad/s`** intra-burst vs **`0.245 rad/s`** inter-burst.
   - Apparent physical jerk $|\Delta \mathbf{a} / \Delta t|$: **`340.0 m/s³`** intra-burst vs **`8.0 m/s³`** inter-burst — a **`42.3×` artificial jump**!
4. **Raw 50 Hz Grid Skipping Rate:** Out of `123,498` multi-sample bursts across all `969` trials, **`52,807` bursts (`42.76%`) fall completely between two `20 ms` ticks** of a uniform `50 Hz` grid—meaning raw-timestamp interpolation completely bypasses all samples inside nearly half of all bursts!

### Plausible Mechanisms (Explicitly Distinguished as Hypotheses)
- **Most Plausible Hypothesis (Packet Buffering / Flush-Time Stamping):** The Fitbit Sense IMU hardware buffers `4–5` uniformly sampled IMU readings in an internal FIFO over `~100 ms` (`~20 ms` spacing at `50 Hz` or `~25 ms` spacing at `40 Hz`), and the companion logging software stamps each sample upon JavaScript callback / BLE packet arrival (`1–2 ms` loop spacing) rather than preserving hardware sensor-capture timestamps. The `24/32` non-monotonic recordings (backward jumps of `0.36–2.30 s`) are consistent with occasional out-of-order BLE/companion packet arrival.
- **Plausible Hypothesis for `40 Hz` Falls vs. `50 Hz` ADLs:** Subjects `U01`–`U13`'s fall sessions may have experienced lower effective Fitbit OS batch throughput (`4` vs `5` samples per `100 ms` callback) or slightly different logging configuration during the mattress fall-collection sessions than during ADL sessions (and `U14`, age 46, appears to have been collected in a separate session at `50 Hz`). Because the original Fitbit logging scripts are not included in the dataset folder, the exact root cause of the `4`-vs-`5` sample batch difference remains a hypothesis rather than a confirmed fact.

Visualization: [`reports/figures/phase2a/fig2_burst_mechanics_and_sync.png`](file:///D:/Fall_Detection_Latest/reports/figures/phase2a/fig2_burst_mechanics_and_sync.png)

---

## 4. Task 3 — Accelerometer & Gyroscope Synchronization Design

### Observed Synchronization Properties
- **Row-count mismatches:** **`264 / 969` trials (`27.2%`)** have different row counts between `_accel.csv` and `_gyro.csv` (range `-19` to `+26` rows). **Blind row-index alignment is strictly invalid.**
- **Start-time offset $|t_{a,0} - t_{g,0}|$:** median `0.000 s`, p95 `0.000 s`, max `0.360 s`.
- **End-time offset $|t_{a,\text{end}} - t_{g,\text{end}}|$:** median `0.005 s`, p95 `0.025 s`, max `0.479 s`.
- **Overlap trim loss:** Taking the strict common interval $[t_0, t_1] = [\max(t_{a,0}, t_{g,0}), \min(t_{a,\text{end}}, t_{g,\text{end}})]$ loses only **`0.044%` median (`0.128%` mean, max `6.21%`)** of recording duration, and **zero** trials fall below the `2.56 s` minimum window length (`min overlap = 3.144 s`).

### Common Synchronization Pipeline
For every strictly paired `(folder, base)` recording:
1. **Strict file pairing:** Match `*_accel.csv` (excluding `*_vertical_accel.csv`) with exact corresponding `*_gyro.csv`. Fail loudly if unpaired.
2. **Deterministic stream sanitization (independently per modality):**
   - Stable sort (`mergesort`) by timestamp to repair the `24` accel and `32` gyro non-monotonic recordings.
   - Deduplicate identical timestamps (`4` gyro recordings) by averaging sensor readings at identical timestamps, guaranteeing strictly increasing timestamps ($t_{i+1} > t_i$).
3. **Optional gap-aware burst dejittering** (see [`phase2a_resampling_comparison.md`](file:///D:/Fall_Detection_Latest/reports/phase2a_resampling_comparison.md)).
4. **Common temporal grid:** Compute strict overlapping span $[t_0, t_1] = [\max(t_{a,0}, t_{g,0}), \min(t_{a,\text{end}}, t_{g,\text{end}})]$ and resample both modalities onto the exact same uniform time axis `grid = np.arange(t0, t1, 1.0 / F_target)`.
5. **Compute magnitude channels $A$ and $G$ AFTER synchronization & resampling** (preserving exact Euclidean consistency with resampled $a_x, a_y, a_z$ and $g_x, g_y, g_z$).

---

## 5. Task 7 — Annotation Alignment Verification

Verifying `fall_timestamps.csv` against actual sensor peak impact times ($\arg\max |A|$) across all `350` fall trials:
- **Time reference:** Both sensor CSV timestamps (`t = 0.0 s` at trial start) and `fall_timestamps.csv` (`start_time`, `end_time` in seconds from trial start) share the **exact same trial-relative time origin**.
- **Raw peak alignment:** **`348 / 350` (`99.4%`)** of raw fall impact peaks ($|A|_{\max}$) occur strictly inside the annotated `[start_time, end_time]` interval (median offset from `fall_start`: **`+1.20 s`**, p5 `+0.83 s`, p95 `+1.71 s` — right in the center of the typical `3.0 s` annotated fall interval!).
- **Resampled peak alignment:**
  - Strategy A (`50 Hz` linear on raw timestamps): `343 / 350` (`98.0%`) inside `[start_time, end_time]`
  - Strategy B (`46.4 Hz` linear): `346 / 350` (`98.9%`)
  - Strategy C1 (`50 Hz` PCHIP): `344 / 350` (`98.3%`)
  - Strategy C2 (`Gap-aware burst-dejittered 50 Hz` linear): **`346 / 350` (`98.9%`)**
- **Window labeling after resampling:** Retain exact timestamp-overlap labeling on the synchronized uniform grid (`[grid[s], grid[s + 127]]` vs `[fall_start, fall_end]`, positive if `overlap / (wt1 - wt0) >= 0.30`). Under Strategy C2, total window count (`15,772`) and positive fall window count (`2,239`, `14.20%`) remain **identical** to Strategy A.
