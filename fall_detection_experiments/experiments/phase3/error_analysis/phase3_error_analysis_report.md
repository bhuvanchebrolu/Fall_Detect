# Phase 3 — Task 1: Comprehensive Phase 2B Error Analysis Report

**Date:** 2026-12-02  
**Workspace:** `D:\Fall_Detection_Latest`  
**Output Directory:** `fall_detection_experiments/experiments/phase3/error_analysis/`  
**Scope:** Strictly retrospective, read-only error analysis of the frozen Phase 2B 5-fold nested outer-test predictions (`15,772` windows across `969` recordings and `25` subjects) for **Strategy C2** (standardized experimental preprocessing baseline) and **Strategy A** (sanitized raw-timestamp reference). **No models were retrained, no checkpoints were overwritten, and no outer-test labels were used to tune thresholds or select training samples.**

---

## 1. Artifact Verification & Recording-to-Prediction Mapping

Before computing error statistics, `step1_verify_and_build_master.py` independently rebuilt both datasets from `data/weda-dataset/dataset/50Hz/` and verified every OOF prediction row against raw source files, `fall_timestamps.csv`, `shared_subject_folds.json`, and `data/weda-dataset/README.md` (`mapping_verification.json`):

- **100% OOF-to-Recording Alignment (Both A & C2):** All `15,772` windows (`2,239` fall `[14.20%]`, `13,533` negative `[85.80%]`) matched `trial_id`, `window_t0`, `window_t1`, `true_label`, `subject_id`, `activity`, and `is_fall_folder` with **zero mismatches**.
- **100% Paired A vs. C2 Window Alignment:** `0` label disagreements, `0.000 s` timestamp difference (`max_abs_t0_diff_sec = 0.0`), identical outer-fold assignments for every subject, and exact reproduction of all stored fold-level confusion matrices and thresholds (`fold_{1..5}_complete.json`).
- **Annotation Integrity:** All `350` rows in `fall_timestamps.csv` map 1-to-1 to the `350` fall recordings (`F01–F08`), with `0` fall recordings lacking label-1 windows and `0` ADL recordings (`619` trials across `D01–D11`) containing label-1 windows.
- **Verified Activity Taxonomy (from `data/weda-dataset/README.md`):**
  - **ADLs (`D01–D11`):** `D01` Walking, `D02` Jogging, `D03` Walking up/downstairs, `D04` Sit on chair / wait / get up, `D05` Sit / attempt to get up / collapse into chair, `D06` Crouch / tie shoes / get up, `D07` Stumble while walking, `D08` Gentle jump (reach high object), `D09` Hit table with hand, `D10` Clapping hands, `D11` Open/close door.
  - **Falls (`F01–F08`):** `F01–F04` walking falls (fwd/lat/bwd slip, fwd trip), `F05` fall bwd trying to sit, `F06–F08` fainting/falling asleep from sitting (fwd/bwd/lat).
  - **Cohort Asymmetry (Important):** Young subjects (`U01–U14`, `1.77 hr` ADL) performed all 11 ADLs + 8 falls; elderly subjects (`U21–U31`, `0.47 hr` ADL) performed only `D01, D03 (9/11), D04, D09, D10, D11` and **no** falls or high-risk ADLs (`D02, D05, D06, D07, D08`).
- **Frozen Artifact Integrity:** SHA-256 hashes of all `63` frozen Phase 2B, config, baseline, notebook, and firmware-header files were recorded before (`frozen_artifact_hashes_before.json`) and re-verified after analysis: **`63/63` exact matches, `0` modifications**.

---

## 2. Strategy C2 False-Positive Analysis

Across all `619` pure-ADL recordings (`2.241` total ADL hours; `10,472` pure-ADL windows), Strategy C2 produces:
- **`val_f1_max` (primary balanced, fold thresholds `0.60–0.80`):** **`192` pure-ADL FP windows** (`1.83%` of pure-ADL windows) grouped into **`126` episodes** (`56.23 ep/hr` pooled; `56.00 ± 32.63 ep/hr` fold-mean) across `100/619` (`16.2%`) ADL recordings, plus **`83` fall-folder boundary FP windows** (`30.2%` of total `275` FPs).
- **`val_f2_max` (safety/recall-priority, fold thresholds `0.40–0.55`):** **`359` pure-ADL FP windows** (`3.43%`) grouped into **`226` episodes** (`100.9 ep/hr` pooled; `100.70 ± 41.38 ep/hr` fold-mean) across `175/619` (`28.3%`) ADL recordings, plus **`172` fall-folder boundary FP windows** (`32.4%` of total `531` FPs).

### 2.1 False Positives by ADL Activity (Strategy C2 — `val_f1_max` & `val_f2_max`)

| Activity | Verified Name | Recs | ADL Hr | C2 `f1` FP Win (%) | C2 `f1` Ep (Ep/hr) | Longest Run (`f1`) | Isolated Share (`f1`) | Mean FP Prob (`f1`) | `p≥0.9` (`f1`) | C2 `f2` Ep/hr | A `f1` Ep/hr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`D08`** | Gentle jump (reach high object) | 42 | 0.077 | **35 (12.15%)** | **16 (206.6)** | 5 win (`5.10 s`) | 43.8% | 0.820 | 10 | **348.7** | 284.1 |
| **`D05`** | Sit, attempt to get up, collapse into chair | 42 | 0.116 | **31 (6.03%)** | **23 (197.8)** | 4 win (`4.46 s`) | 78.3% | 0.843 | 11 | **318.2** | 172.0 |
| **`D09`** | Hit table with hand | 73 | 0.129 | **23 (4.83%)** | **19 (147.3)** | 3 win (`3.82 s`) | **84.2%** | 0.825 | 6 | **263.5** | 217.0 |
| **`D07`** | Stumble while walking | 42 | 0.110 | **27 (5.71%)** | **14 (127.9)** | **6 win (`5.74 s`)** | 57.1% | **0.882** | **15** | **228.3** | 155.3 |
| `D04` | Sit on chair, wait, get up | 71 | 0.223 | 16 (1.59%) | 13 (58.2) | 2 win (`3.18 s`) | 76.9% | 0.716 | 1 | 129.9 | 31.4 |
| `D06` | Crouch, tie shoes, get up | 42 | 0.173 | 10 (1.21%) | 7 (40.5) | 3 win (`3.82 s`) | 71.4% | 0.744 | 2 | 40.5 | 52.1 |
| `D10` | Clapping hands | 74 | 0.207 | 10 (1.10%) | 7 (33.8) | 2 win (`3.18 s`) | 57.1% | 0.853 | 4 | 57.9 | 62.7 |
| `D02` | Jogging | 42 | 0.211 | 10 (0.96%) | 7 (33.2) | 3 win (`3.82 s`) | 71.4% | 0.842 | 3 | 47.4 | 56.9 |
| `D11` | Open/close door | 71 | 0.231 | 5 (0.47%) | 5 (21.6) | 1 win (`2.54 s`) | **100.0%** | 0.726 | 0 | 60.5 | 4.3 |
| `D01` | Walking | 68 | 0.350 | 11 (0.63%) | 7 (20.0) | 4 win (`4.46 s`) | 71.4% | 0.735 | 1 | 57.1 | 2.9 |
| `D03` | Walking up/downstairs | 52 | 0.413 | 14 (0.65%) | 8 (19.4) | 4 win (`4.46 s`) | 62.5% | 0.825 | 2 | 26.6 | 7.3 |

**Key Activity Findings:**
- **Severe Concentration in Top 4 Fall-Mimic ADLs (`D08, D05, D09, D07`):** These 4 activities represent only **`19.3%`** (`0.432 / 2.241` hr) of ADL duration, yet generate **`60.4%` (`116/192`)** of all C2 `val_f1_max` pure-ADL FP windows and **`57.4%` (`206/359`)** at `val_f2_max`.
- **Highest Confidence & Longest Sequences:** `D07` (Stumble) produces the highest FP confidence (`mean = 0.882`, `15` windows `>= 0.90`) and longest continuous FP sequence (`6` consecutive windows = `5.74 s`, `D07/U05_R01`), followed by `D08` (Gentle jump: `5` consecutive windows = `5.10 s`, `56.2%` of its episodes are multi-window!).
- **Highest Recording Incidence:** `D05` (Collapse into chair) triggers FPs in **`40.5%`** of recordings at `f1` and **`61.9%`** at `f2` (`78.3%` isolated single-window triggers at `f1`).
- **Highest Isolation:** `D09` (Hit table: `84.2%` isolated 1-window impulses) and `D11` (Open/close door: `100%` isolated).
- **Non-Top-4 Surprises:** `D04` (`58.2 ep/hr`), `D01` (`20.0 ep/hr`, dominated by `D01/U25_R01` with `8` FPs), and `D03` (`19.4 ep/hr`, dominated by `U12` with `11` FPs) show meaningful localized false alarms despite gentle kinematics.

### 2.2 Isolated Single-Window Triggers vs. Continuous False-Alarm Episodes

| Strategy & Op | Total Pure-ADL Episodes | Total FP Win | `len=1` (Isolated) | `len=2` | `len=3` | `len=4` | `len=5+` | Isolated % of Episodes | % FP Win in Runs `≥ 2` | Max Run Duration |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C2 `val_f1_max`** | `126` | `192` | **`88`** | `24` | `5` | `5` | `4` | **`69.8%`** | `54.2%` | `5.74 s` |
| **C2 `val_f2_max`** | `226` | `359` | **`152`** | `43` | `15` | `8` | `8` | **`67.3%`** | `57.7%` | `5.74 s` |
| **A `val_f1_max`** | `133` | `187` | `100` | `22` | `4` | `5` | `2` | `75.2%` | `46.5%` | `5.74 s` |
| **A `val_f2_max`** | `275` | `421` | `189` | `53` | `17` | `9` | `7` | `68.7%` | `55.1%` | `6.38 s` |

- **Nearly 70% of all pure-ADL false-alarm episodes (`88/126` at `f1`, `152/226` at `f2`) are isolated 1-window spikes (`2.54 s`).**
- **Descriptive Temporal-Confirmation Diagnostic** (`temporal_confirmation_simulation_descriptive.csv` — *retrospective diagnostic only, not used for tuning*): Requiring `k = 2` consecutive positive windows (`+0.64 s` latency) drops C2 pure-ADL episodes by **`70%`** at `f1` (`56.2 → 17.0 ep/hr`, `341/350 = 97.4%` event recall) and by **`67%`** at `f2` (`100.9 → 33.0 ep/hr`, **`349/350 = 99.7%`** event recall). Requiring `k = 3` at `f2` yields `13.8 ep/hr` (`-86%`) at `97.1%` event recall (`340/350`).

### 2.3 False Positives by Subject & Recording (`false_positive_subject_summary.csv`)

- **Extreme Subject Skew:**
  - **`U05` (young, Fold 1):** **`51` pure-ADL FP windows (`34` episodes, `210.0 ep/hr`)** — **`26.6%` of ALL pure-ADL FPs across all 25 subjects** (`D07:10, D06:8, D04:7, ...`).
  - **`U12` (young, Fold 5):** `21` FP windows (`13` episodes, `129.3 ep/hr`, `D03:11, D09:5, D05:3`).
  - **`U25` (elder, Fold 1):** `10` FP windows (`5` episodes, `161.8 ep/hr`, `D01:8, D04:2` — `8` from a single walking trial `D01/U25_R01`!).
  - **`U01` (Fold 3, `16` win), `U03` (Fold 4, `14` win), `U02` (Fold 4, `10` win), `U06` (`10`), `U08` (`10`).**
  - **Zero-FP Subjects (`5/25`):** `U10` (young) and `U24, U26, U30, U31` (elders) had **`0`** pure-ADL FPs at `val_f1_max`.
- **Young vs. Elder Split:** Young subjects (`U01–U14`) account for **`87.0%`** of C2 `f1` pure-ADL FPs (`62.2 ep/hr` vs. elder `33.8 ep/hr`), largely because elders did not perform `D05, D07, D08`. On shared elder ADLs (`D01, D04, D09, D10`), elder FPs concentrate in `U25` (`D01`), `U23` (`D10`), and `U27` (`D09`).

### 2.4 Two Distinct Biomechanical Failure Modes Behind ADL False Positives

Feature comparison across all `10,472` pure-ADL windows (`feature_comparison_fp_vs_tn_vs_fall.csv`, `feature_by_activity_fp_vs_tn.csv`) reveals **two fundamentally different FP mechanisms**:

1. **Mode A — High-Impact / High-Jerk Impulses + Brief Stillness (`D08, D07, D09, D05, D10, D02`):**
   - Overall ADL-FP vs. ADL-TN medians: `peak_A` `30.10` vs `16.18 m/s²` (`AUC=0.689`), `range_A` `26.36` vs `9.89 m/s²` (`AUC=0.699`), `jerk_max` `580.4` vs `188.2 m/s³` (`AUC=0.666`), `peak_G` `7.01` vs `4.52 rad/s` (`AUC=0.641`), AND **lower post-peak motion** (`post_peak_std_A` `0.560` vs `1.285 m/s²`, `AUC=0.321`).
   - `D09` (Hit table: `peak_A=37.5`, `jerk=1000`, `post_peak_std_A=0.234`) and `D05` (Chair collapse: `peak_A=23.6`, `jerk=737`, `post_peak_std_A=0.231`) produce an abrupt wrist deceleration followed by immediate stillness — mimicking a fall onto a mattress within a `2.56 s` window.
   - `D02` (Jogging) confirms the stillness cue: `D02` TNs actually have *higher* `peak_A` (`41.5`) than `D02` FPs (`31.8`), **but `D02` TNs have `post_peak_std_A = 9.32` vs. FPs `2.29`** — jogging only false-alarms when the subject stops!
2. **Mode B — Low-Energy / Near-Static Postural Transitions (`D04, D11, D01, D06`):**
   - `D04` FPs (`n=16`): `peak_A = 12.21 m/s²`, `range_A = 3.99 m/s²`, `post_peak_std_A = 0.091`!
   - `D11` FPs (`n=5`): `peak_A = 12.13 m/s²`, `range_A = 2.91 m/s²`, `post_peak_std_A = 0.112`!
   - `D01` FPs (`n=11`, mainly `U25`): `peak_A = 12.13 m/s²`, `peak_G = 0.90 rad/s`.
   - **Root Cause:** As shown in Section 3, `37.6%` of positive training windows (`841/2,239`) do NOT contain the impact peak (many are quiet post-fall lying windows after sitting faints `F06–F08`), yet receive full inverse-frequency `class_weight` (`~3.5×`). This forces the CNN to associate subtle wrist tilt + near-zero stillness with "fall".

---

## 3. False-Negative & Event-Level Fall Analysis

### 3.1 Event-Level Performance (`350` Falls Across `F01–F08`)
- **Strategy C2 `val_f2_max`:** **`350/350` (`100.0%`)** fall events detected (zero misses).
- **Strategy C2 `val_f1_max`:** **`348/350` (`99.43%`)** fall events detected (`100%` in Folds 1, 2, 3, and 5; `2` misses in Fold 4):
  1. **`F02/U14_R03`** (Lateral slip, `U14` 50 Hz, Fold 4 — **shared miss with Strategy A at `f1`**, detected by both at `f2`): Soft impact (`peak_A = 27.17 m/s²`, `peak_G = 6.09 rad/s` vs. `F02` median `53.72 m/s²`, `12.59 rad/s`); C2 peaked at `0.639` (just below `thr=0.70`), A peaked at `0.525` (`thr=0.75`).
  2. **`F03/U02_R03`** (Backward slip, `U02`, Fold 4 — **detected by A `0.855`, missed by C2 `0.523` inside annotation at `f1`**, detected by both at `f2`): Sharp, very brief (`< 0.25 s`) impact (`peak_A = 45.04`, `peak_G = 21.07`) where C2 peaked at `0.62` just after `ann_end = 10.0 s` and fired `0.896` at `15.3 s` when the subject stood back up.
- **By Fall Activity & Subject (`fn_by_fallcode`, `fn_by_subject`):** Window-level recall is lowest on `F03` (`0.766`, backward slip) and `F04` (`0.798`, forward trip) and highest on `F05` (`0.863`), `F07` (`0.854`), and `F08` (`0.850`). By subject, window recall ranges from `0.751` (`U04`) and `0.757` (`U14`, 50 Hz falls) up to `0.925` (`U05`) and `0.917` (`U01`).

### 3.2 Where Window-Level False Negatives Concentrate (`392` C2 `f1` FNs)

| Breakdown Axis | Bin | `n` Label-1 Win | Strategy A FN Rate | Strategy C2 FN Rate | Share of All C2 FNs |
|---|---|---:|---:|---:|---:|
| **Contains Impact Peak?** | **`True` (contains peak `\|A\|`)** | `1,398` | `8.66%` | **`5.87%`** (`82` FNs) | `20.9%` |
| **Contains Impact Peak?** | **`False` (boundary / post-fall only)** | `841` | `38.76%` | **`36.86%`** (`310` FNs) | **`79.1%`** |
| **Overlap with Annotation** | `0.30 – 0.50` | `547` | `45.16%` | **`41.50%`** | `57.9%` |
| **Overlap with Annotation** | `0.50 – 0.70` | `551` | `17.06%` | **`15.25%`** | `21.4%` |
| **Overlap with Annotation** | `0.70 – 0.90` | `544` | `8.64%` | **`7.90%`** | `11.0%` |
| **Overlap with Annotation** | `0.90 – 1.00` | `597` | `9.88%` | **`6.37%`** | `9.7%` |
| **Window Center Position** | `before_start` / `after_end` | `269` / `278` | `52.0%` / `38.5%` | **`43.9%` / `39.2%`** | `58.0%` |
| **Window Center Position** | `mid_third` of annotation | `575` | `9.22%` | **`6.09%`** | `8.9%` |

- **79.1% of all window-level false negatives (`310/392`) are label-1 boundary windows that do NOT contain the impact peak.** When a window actually contains the fall impact peak, C2's FN rate is just `5.87%` (a `32%` relative reduction vs. Strategy A's `8.66%`).
- **Weakly vs. Strongly Detected Fall Trials (`fall_feature_vs_detection.csv`):** Comparing the `30` weakly detected fall trials (`< 60%` window recall) against the `128` strongly detected trials (`>= 90%`), weak trials have significantly lower `peak_A` (`44.85` vs `51.77 m/s²`, `p=0.003`), lower `peak_A_over_prefall` (`4.32×` vs `5.14×`, `p=0.001`), later `peak_time_rel_ann` (`0.413` vs `0.353`, `p=0.008`), and lower `post_impact_std_A` (`2.57` vs `4.52`, `p<0.001`).

---

## 4. Strategy A vs. Strategy C2 Paired Error Comparison

Using the exact same `15,772` paired outer-test windows (`shared_and_corrected_errors.csv`):

### 4.1 Window-, Episode-, and Event-Level Error Transitions

| Level | Operating Point | Shared Errors (Both A & C2) | Corrected by C2 (A-only) | New in C2 (C2-only) | Net Change (`C2 - A`) |
|---|---|---:|---:|---:|---:|
| **All FP Windows** | `val_f1_max` | `145` | `140` | `130` | **`-10`** (`285 → 275`) |
| **All FP Windows** | `val_f2_max` | `334` | `296` | `197` | **`-99`** (`630 → 531`) |
| **All FP Windows** | `fixed 0.50` | `285` | `235` | `195` | **`-40`** (`520 → 480`) |
| **All FN Windows** | `val_f1_max` | `310` | **`137`** | `82` | **`-55`** (`447 → 392`) |
| **All FN Windows** | `val_f2_max` | `205` | **`80`** | `70` | **`-10`** (`285 → 275`) |
| **All FN Windows** | `fixed 0.50` | `222` | **`90`** | `62` | **`-28`** (`312 → 284`) |
| **Pure-ADL FP Episodes** | `val_f1_max` | `67` | `66` | `59` | **`-7`** (`133 → 126`) |
| **Pure-ADL FP Episodes** | `val_f2_max` | `150` | **`125`** | `77` | **`-49`** (`275 → 226`) |
| **Pure-ADL FP Episodes** | `fixed 0.50` | `130` | **`110`** | `76` | **`-34`** (`240 → 204`) |
| **Missed Fall Events** | `val_f1_max` | `1` (`F02/U14_R03`) | **`3`** (`F02/U09_R01`, `F05/U12_R01`, `F06/U08_R01`) | `1` (`F03/U02_R03`) | **`-2` misses** (`4 → 2`) |

### 4.2 Critical Trade-off Revealed by Fixed-Threshold (`0.50`) Activity Breakdown
Even at an identical fixed threshold (`0.50`, removing threshold-selection confounds):
- **Where C2 clearly corrects Strategy A errors (High-Impact / High-Frequency Impulses):** `D09` (`-23` FP windows), `D08` (`-15`), `D02` (`-10`), `D10` (`-10`), `D07` (`-8`), `D06` (`-6`). `FP_corrected_by_C2` windows have higher `peak_A` (`28.6 m/s²`) and `peak_G` (`7.59 rad/s`). Preserving clean impulse waveforms rather than smearing FIFO bursts helps the CNN reject sharp non-fall hand/jump impacts.
- **Where C2 introduces new FPs (Moderate / Gentle Postural & Gait ADLs):** `D01` (`+21`), `D03` (`+12`), `D04` (`+10`), `D05` (`+9`). `FP_new_in_C2` windows have lower `peak_A` (`24.1 m/s²`) and `peak_G` (`5.22 rad/s`), concentrated heavily in `D01/U25_R01` (`8` new `f1` FPs) and `D03/U12_R01..02` (`11` new `f1` FPs).

---

## 5. Signal-Level Investigation (`16` Representative Cases)

Sixteen representative recordings (`representative_error_cases.csv`) were plotted with 3-axis acceleration, 3-axis gyroscope, `|A|`, `|G|`, ground-truth fall intervals, and A vs. C2 predicted probabilities (`error_analysis_visualizations/cases/`):

- **Correctly Detected Falls (`DET1` `F01/U10_R03`, `DET2` `F05/U07_R01`, `DET3` `F02/U14_R02`):** Exhibit clear pre-impact dip (`|A| < 5 m/s²`), sharp impact spike (`45–55 m/s²`), high rotation (`|G| > 8 rad/s`), **permanent post-impact gravity-axis shift** across `accel_x/y/z`, and sustained probabilities `p > 0.99` across `6–7` windows. On `U14` (`DET3`), C2 detected `7` windows (`p=0.999`) vs. Strategy A's `4` (`p=0.964`).
- **Missed / Weak Falls (`MIS1` `F02/U14_R03`, `MIS2` `F03/U02_R03`, `MIS3` `F02/U09_R01`, `MIS4` `F07/U02_R03`):**
  - `MIS1` (`F02/U14_R03`): Soft cushioned lateral impact (`peak |A| = 27.2 m/s²`, `|G| = 6.1 rad/s`) that still shows a clear gravity-vector flip (`acc_y` shifts from `-2` to `+8 m/s²`), yet C2 peaks at `0.639` (below `0.70`).
  - `MIS2` (`F03/U02_R03`): Brief `< 0.25 s` backward-slip spike (`45.0 m/s²`, `21.1 rad/s`) where C2 peaks just after `ann_end` (`0.62`), and both A and C2 fire a `p=0.90` false spike at `t=15.3 s` when the subject stands up.
  - `MIS3` (`F02/U09_R01`): Missed by Strategy A inside annotation (`p=0.415`), cleanly recovered by C2 (`3` windows, `p=0.896`).
- **False-Positive ADLs (`FP1` `D08/U03_R01`, `FP2` `D05/U01_R02`, `FP3` `D07/U05_R01`, `FP4` `D09/U27_R03`, `FP5` `D04/U05_R01`):**
  - `FP3` (`D07/U05_R01`, `6` FP windows, `p=0.997`): Violent stumble (`|A| = 59 m/s²`, `|G| = 19 rad/s`) followed by **4 seconds of standing completely still** until clip end. Crucially, `accel_x` remains `-10 m/s²` before AND after the stumble (**no permanent orientation change**).
  - `FP1` (`D08/U03_R01`, `5` FP windows, `p=0.948`): Jump takeoff (`28 m/s²`) → airborne free-fall (`2 m/s²`) → landing (`29 m/s²`) → **2 seconds of standing still**, with `accel_z` returning to `+10 m/s²` (**no permanent orientation change**).
  - **Why the CNN is confused:** `GlobalAveragePooling1D` discards temporal order (pre-impact vs. post-impact orientation), so the CNN cannot easily compare pre-event vs. post-event gravity vectors; combined with a `2.56 s` horizon and `~3.5×` inverse-frequency class weight on non-peak boundary windows, any sharp impact + pause (`FP1–FP4`) or quiet postural shift (`FP5`) triggers a false alarm.
- **Correctly Rejected Hard ADLs (`REJ1` `D08/U14_R02`, `REJ2` `D05/U12_R03`, `REJ3` `D07/U09_R01`, `REJ4` `D09/U01_R01`):** High-acceleration ADL recordings cleanly rejected by C2 (`p = 0.11–0.31`, `0` FPs; note Strategy A falsely triggered on `REJ1` `D08/U14_R02` with `p=0.799`).

---

## 6. Leakage Safeguards & Frozen-Result Verification

- Outer-test predictions were treated **strictly as retrospective evaluation data**. No thresholds, confirmation parameters (`k`), hard-negative subsets, or model weights were tuned or modified.
- All `63` frozen Phase 2B artifacts, configs, baseline backups, original notebook, and `model_data (3) (1).h` passed post-analysis SHA-256 verification (`0` mismatches).
- All Phase 3 interventions proposed in `phase3_research_recommendations.md` must fit every parameter, calibration scalar, and mined hard negative **strictly within `inner_train` / `inner_val` inside each outer fold**.

---

## 7. Complete Deliverable Index

All files are saved under `D:\Fall_Detection_Latest\fall_detection_experiments\experiments\phase3\error_analysis\`:

1. `phase3_error_analysis_report.md` (this report)
2. `phase3_research_recommendations.md` (ranked Phase 3 roadmap)
3. `false_positive_activity_summary.csv` (all 19 activities across A & C2, `f1`, `f2`, `fix050`)
4. `false_positive_subject_summary.csv` (all 25 subjects, young vs. elder, top activities)
5. `false_negative_fall_summary.csv` (all 350 fall events with signal features & A/C2 detection)
6. `shared_and_corrected_errors.csv` (every window where A or C2 erred, with A vs. C2 transition labels)
7. `representative_error_cases.csv` (metadata & selection rules for all 16 plotted cases)
8. `error_analysis_visualizations/` (`9` summary charts `01–09_*.png` + `16` 5-panel signal plots in `cases/`)
9. Supporting audit artifacts: `mapping_verification.json`, `frozen_artifact_hashes_before.json`, `false_positive_recording_summary.csv`, `false_positive_episodes_c2.csv`, `false_negative_window_breakdown.csv`, `temporal_confirmation_simulation_descriptive.csv`, `feature_comparison_fp_vs_tn_vs_fall.csv`.
