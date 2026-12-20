# Phase 3 — Research Recommendations (Evidence-Based Roadmap)

**Status:** Planning / Analysis Only — **No Phase 3 training or model modifications have been executed.**  
**Standardized Preprocessing Baseline:** Strategy C2 (gap-aware burst-dejittered 50 Hz uniform linear interpolation, `burst_gap=30ms`, `long_gap=300ms`).  
**Primary Objective for Phase 3:** Dramatically reduce pure-ADL false alarms (currently `56.0` episodes/hr at `val_f1_max` and `100.7` episodes/hr at `val_f2_max`) while preserving `>= 98–100%` subject-independent fall event recall and staying within ESP32-S3 TinyML memory/latency budgets (`< 60 KB` INT8 flash/RAM, `< 15 ms` on-device inference).

---

## 1. Root-Cause Summary Driving These Recommendations

Phase 3 Task 1 error analysis (`phase3_error_analysis_report.md`) revealed **four concrete mechanisms** behind Strategy C2's errors:

1. **69.8% of pure-ADL false alarms (`88/126` episodes at `val_f1_max`) are isolated single-window triggers (`len = 1`, `2.54 s`)**, whereas genuine falls typically trigger multi-window sequences across the impact + post-impact interval.
2. **Two distinct ADL false-positive failure modes exist:**
   - **Mode A (High-Impact / High-Jerk Impulses — `60.4%` of pure-ADL FPs from 4 ADLs):** `D08` (Gentle jump: `206.6 ep/hr`), `D05` (Collapse into chair: `197.8 ep/hr`), `D09` (Hit table: `147.3 ep/hr`), and `D07` (Stumble: `127.9 ep/hr`, highest confidence `mean_prob=0.882`, longest run `6` windows = `5.74 s`). These combine fall-like wrist acceleration spikes (`24–39 m/s²`, `jerk 710–1,000 m/s³`) with either brief airborne dips (`D08/D07`) or immediate post-impact stillness (`D05/D09`, `post_peak_std_A ≈ 0.23 m/s²`).
   - **Mode B (Low-Energy Postural / Static Transitions — newly exposed under C2):** `D04` (Sit/wait/stand: `peak_A=12.2 m/s²`, `post_peak_std_A=0.091`), `D11` (Open/close door: `peak_A=12.1 m/s²`, `post_peak_std_A=0.112`), and `D01` (Walking, e.g. elder `U25` `D01/U25_R01`: `peak_A=12.1 m/s²`). These are caused by **label-1 boundary/post-impact windows without an impact peak** (`841/2,239 = 37.6%` of all positive windows!) combined with aggressive inverse-frequency `class_weight` (`~3.5×`), which pressures the CNN to predict "fall" on low-energy quiet windows.
3. **79.1% of all window-level false negatives (`310/392` at `val_f1_max`) occur in label-1 windows that do NOT contain the impact peak** (`36.9%` FN rate vs. only `5.9%` when the window contains the impact peak). At the **event level**, C2 already detects **`348/350 (99.43%)`** at `val_f1_max` and **`350/350 (100.0%)`** at `val_f2_max`.
4. **Severe subject concentration:** A single subject (`U05`, Fold 1) generates `26.6%` (`51/192`) of all pure-ADL FP windows (`210.0 ep/hr`), and `U12` (Fold 5) + `U25` (Fold 1) add another `16.1%`. Meanwhile `5` subjects (`U10, U24, U26, U30, U31`) have **zero** pure-ADL FPs.

---

## 2. Detailed Recommendations by Intervention Area

### 2.1 Temporal Confirmation (Highest Immediate ROI, Zero Retraining Risk)
- **Evidence:** On frozen C2 OOF predictions (descriptive diagnostic only — not tuned on outer test), requiring `k = 2` consecutive positive windows (`+0.64 s` latency) reduces pure-ADL episode FA/hr by **70%** at `val_f1_max` (`56.2 → 17.0 ep/hr`) and by **67%** at `val_f2_max` (`100.9 → 33.0 ep/hr`) while keeping `val_f2_max` event recall at **`349/350 (99.7%)`**! At `k = 3`, `val_f2_max` drops to `13.8 ep/hr` (`-86%`) at `97.1%` event recall (`340/350`).
- **Proposed Experiment (`EXP-P3-01`):**
  - Evaluate 3 lightweight, stateful ESP32-S3-compatible confirmation rules, with all parameters `(threshold, k)` or `(t_high, t_low, EMA_alpha)` selected **strictly on `inner_val`** inside each outer fold:
    1. **`k`-of-`m` consecutive windows** (`k ∈ {2, 3}`, or `2-of-3` sliding buffer).
    2. **Probability hysteresis / EMA smoothing** (e.g., 2-window mean `p_bar >= tau` or dual-threshold trigger + confirm).
    3. **Post-trigger stillness / recovery veto (3–5 s follow-up check):** Reject alarms where the wrist immediately resumes rhythmic locomotion (`D07` stumble, `D02` jogging, `D03` stairs) or upright activity within 3 s after the trigger (note: WEDA clips are short, so validate carefully on recordings with sufficient post-event tail).
- **ESP32-S3 Cost:** ~10 lines of C, `< 32 bytes` RAM, `0 ms` overhead.

### 2.2 Threshold Calibration & Event-Level Operating-Point Selection
- **Evidence:** Inner-validation currently maximizes **window-level F1/F2** on a coarse `0.05` grid, causing fold-to-fold threshold jitter (`0.60–0.80` for C2 `val_f1_max`) and mismatched false-alarm rates (e.g., Folds 1, 4, 5 selected lower thresholds than Strategy A, driving pure-ADL FPs up on those folds even when PR-AUC was higher). Furthermore, window-level F1 treats a missed boundary window equally to a missed fall event!
- **Proposed Experiment (`EXP-P3-02`):**
  - **Temperature Scaling on `inner_val`:** Fit a single scalar temperature `T > 0` on `inner_val` logits to calibrate probabilities across folds (reduces fold-to-fold threshold variance without changing ranking).
  - **Event-Aware Threshold Selection on `inner_val`:** Select `(tau, k)` on `inner_val` by minimizing `pure_ADL_episode_FA_per_hour` subject to an explicit safety constraint (e.g., `inner_val event_recall >= 0.98` or `1.00`, with a `0.01–0.02` grid).
- **Anti-Leakage Safeguard:** Both `T` and `(tau, k)` must be fitted strictly on `inner_val` per outer fold; outer-test subjects remain completely untouched.

### 2.3 Class Weighting, Label-Boundary Handling & Alternative Loss Functions
- **Evidence:** Currently, every window with `overlap >= 0.30` receives hard label `y = 1` AND full inverse-frequency weight (`~3.5×`). Because `37.6%` of label-1 windows do not even contain the impact peak, the model is heavily penalized for not predicting `1.0` on quiet post-fall or pre-fall windows — directly causing **Mode B low-energy FPs** (`D04`, `D11`, `D01`).
- **Proposed Experiment (`EXP-P3-03`):**
  - **Overlap-Weighted / Soft-Boundary Loss (preferred first test):** Weight each positive window proportionally to its overlap fraction (or down-weight boundary windows without the impact peak to `0.25–0.5×` while keeping impact-containing windows at `1.0×`), and evaluate **mild class weights** (`pos_weight ∈ {1.0, 1.5, 2.0}` instead of `~3.5×` inverse frequency).
  - **Binary Focal Loss (`gamma ∈ {1.5, 2.0}`, `alpha ∈ {0.5, 0.75}`):** Automatically down-weights easy TNs (thousands of quiet walking/standing windows where `p < 0.01`) and concentrates gradient on hard ADL impulses (`D05/D07/D08/D09`) and soft falls (`F02/F05`) without needing manual hard-negative mining.
  - **Label Smoothing (`eps = 0.05`) on boundary windows only:** Prevents overconfident `p > 0.95` false positives on ambiguous transitions.
- **Overfitting Risk:** Low to Moderate (must tune `gamma/alpha` strictly on `inner_val`).

### 2.4 Hard-Negative Mining (Strictly Within-Fold, Training-Subjects-Only)
- **Evidence:** `60.4%` of C2 pure-ADL FPs come from just 4 activities (`D08, D05, D07, D09`), and Mode A FPs share sharp impact peaks (`24–39 m/s²`) with falls while differing subtly in pre-impact free-fall, rotational trajectory, and post-impact posture.
- **Proposed Experiment (`EXP-P3-04`):**
  - **Strict Anti-Leakage Protocol (MANDATORY):** Never use outer-test predictions or outer-test subject IDs (`U05`, `U12`, `U25`, etc.) to select hard negatives! Instead, inside each outer fold `f`:
    1. Run **Stage 1** baseline model on `inner_train` (or nested OOF inside `inner_train` via a 4-fold inner split so training-set memorization does not mask hard negatives!).
    2. Identify the top `10–20%` highest-probability negative windows **strictly within `inner_train` subjects**.
    3. **Stage 2 (Fine-tune / Retrain):** Upweight (`2×–3×`) or oversample those mined `inner_train` hard negatives (capped at `<= 25%` of negative batch volume to prevent catastrophic drift on easy ADLs like `D01/D03`).
- **Overfitting Risk:** **Moderate-to-High** if done naively on in-sample `inner_train` errors (can overfit specific training subjects' idiosyncrasies and hurt unseen subjects); **nested OOF mining inside `inner_train`** + capped weight (`<= 2×`) mitigates this.

### 2.5 ADL Sampling Strategy (Activity-Aware Balanced Sampling)
- **Evidence:** WEDA-FALL ADL durations are highly skewed: `D01` (`0.35 hr`) and `D03` (`0.41 hr`) provide `34%` of all ADL time, whereas the 4 hardest fall-mimic ADLs (`D08` `0.077 hr`, `D07` `0.110 hr`, `D05` `0.116 hr`, `D09` `0.129 hr`) provide only **`19.3%`** of ADL time! Furthermore, elderly subjects (`U21–U31`) did NOT perform `D02, D05, D06, D07, D08`.
- **Proposed Experiment (`EXP-P3-05`):**
  - **Activity-Balanced Negative Batch Sampling (label-free w.r.t. outer test):** Instead of uniform sampling over negative windows, sample negative windows with **inverse-activity-count / square-root-balanced weights** across `D01–D11` (and fall-folder pre/post-fall negatives) within `inner_train`, so short high-risk ADLs (`D08, D07, D05, D09`) receive equal gradient representation alongside long walking/stairs clips (`D01, D03`).
  - **Targeted Hard-ADL Augmentation:** Apply the existing 3D-rotation + time-warp augmentation to `inner_train` negative windows (especially underrepresented short ADLs) with the same diversity as fall windows, preventing the CNN from memorizing narrow wrist orientations for `D05/D08/D09`.
- **Overfitting Risk:** Low (uses only dataset activity balance inside `inner_train`, no outer-test feedback).

### 2.6 Lightweight Architecture & Context-Window Improvements (ESP32-S3 Friendly)
- **Evidence:** The current 3-layer 1D-CNN (`kernels 7, 5, 3`, `29,185` params) has a limited local receptive field and receives only a `2.56 s` window (`128` samples). It struggles to distinguish a `1 s` impact + `1.5 s` pause (`D05` chair collapse, `D09` table hit, `D08` jump) from a true fall onto a mattress, and its global average pooling discards **temporal ordering** (whether stillness occurs *before* vs. *after* the impact!).
- **Proposed Experiments (`EXP-P3-06` & `EXP-P3-07`):**
  1. **`EXP-P3-06` — Temporal-Order-Preserving Lightweight CNN (`~30k–45k` params, `< 50 KB` INT8):**
     - Replace pure `GlobalAveragePooling1D` with **multi-segment temporal pooling** (e.g., split the final feature map into 3 temporal thirds `[pre, impact, post]` and pool each, or `GlobalAveragePooling1D + GlobalMaxPooling1D` concat) so the classifier explicitly sees *before-vs-after* dynamics!
     - Add **dilated Conv1D** (`dilation_rate = 2, 4`) or a lightweight **Squeeze-and-Excitation (SE)** block across channels to capture longer post-impact stillness and weight `|A|`/`|G|` vs. 3-axis orientation shifts.
  2. **`EXP-P3-07` — Extended Context Window (`192` or `256` samples = `3.84–5.12 s` at `50 Hz`, same `32`-sample stride):**
     - Gives the model enough post-impact horizon inside a single forward pass to see whether the user stands up / keeps walking (`D07` stumble, `D08` jump, `D04` sit-stand) vs. remains down after a fall.
     - Note: Must verify WEDA recording length compatibility (some short ADL clips like `D08/U03_R01` are ~5–6 s long!) and ESP32-S3 RAM/latency impact (`2×` activation buffer, still `< 40 KB` arena).

---

## 3. Ranked Phase 3 Experiment Roadmap

Experiments are ranked by **expected impact-to-risk ratio** (execute sequentially or as controlled ablations against the frozen Strategy C2 baseline on the exact same 5 outer folds):

| Rank | ID | Proposed Experiment | Primary Target | Expected Usefulness | Implementation Complexity | Overfitting Risk | ESP32-S3 Impact |
|---:|---|---|---|---|---|---|---|
| **1** | `EXP-P3-01` | **Temporal Confirmation (`k=2`, `2-of-3`, EMA hysteresis) tuned on `inner_val`** | Eliminates `~70%` of isolated 1-window ADL FPs (`D09, D05, D04, D11`) | **Very High** (`56→17` or `101→33` ep/hr at `97.4–99.7%` event recall) | **Very Low** (post-processing on existing C2 OOFs/inner_val; zero retraining) | **Low** (1–2 scalar params tuned on `inner_val`) | Zero (`< 32 B` RAM) |
| **2** | `EXP-P3-02` | **Temperature Scaling + Event-Aware `(tau, k)` Selection on `inner_val`** | Stabilizes fold-to-fold thresholds; aligns tuning with event recall & FA/hr | **High** (reduces threshold variance & Fold 1/4/5 FA spikes) | **Low** (post-hoc calibration on `inner_val` logits; zero retraining) | **Low** (1 scalar `T` + operating point on `inner_val`) | Zero (1 float divide) |
| **3** | `EXP-P3-03` | **Overlap-Weighted Boundary Loss + Focal Loss / Mild `pos_weight`** | Fixes Mode B static FPs (`D04, D11, D01`) & focuses on hard ADL impulses | **High** (directly fixes the `37.6%` non-peak positive window distortion) | **Low–Medium** (loss/sample-weight change in `phase2b_runner.py`) | **Low–Medium** (2 hyperparams `gamma/alpha` on `inner_val`) | Zero (identical weights/ops) |
| **4** | `EXP-P3-05` | **Activity-Balanced ADL Sampling + Diverse ADL Augmentation (`inner_train` only)** | Fixes `D08/D07/D05/D09` underrepresentation (`19.3%` of ADL time) | **Medium–High** (improves decision boundary on top-4 hard ADLs) | **Low–Medium** (weighted sampler inside `inner_train`) | **Low** (uses activity counts only, no test feedback) | Zero |
| **5** | `EXP-P3-06` | **Temporal-Order Pooling (3-segment / Avg+Max) + Dilated Conv1D / SE Block** | Lets CNN distinguish pre-impact vs. post-impact stillness & orientation change | **Medium–High** (fixes GAP temporal-order blindness on `D05/D08/D09`) | **Medium** (new Keras model, verify `< 50 KB` INT8 TFLite export) | **Medium** (more capacity on 25 subjects — keep `< 45k` params) | Low (`+5–15 KB` INT8, `< 2 ms`) |
| **6** | `EXP-P3-04` | **Within-Fold Nested Hard-Negative Mining (`inner_train` only, capped `2×`)** | Targets residual high-confidence hard negatives (`D07, D08, D05`) | **Medium** (additive after Focal Loss + balanced sampling) | **Medium–High** (2-stage nested training per fold; `2×` CPU time) | **Moderate–High** (risk of overfitting training subjects' quirks) | Zero |
| **7** | `EXP-P3-07` | **Extended Context Window (`3.84–5.12 s`) + Post-Event Stillness Context** | Separates stumble/jump recovery from genuine falls | **Medium** (limited by short `5–7 s` WEDA clips; high value in real wear) | **Medium–High** (changes windowing, input tensor & short-clip coverage) | **Medium** (fewer training windows on short clips) | Medium (`1.5–2×` activation RAM & latency) |

---

## 4. Mandatory Phase 3 Safeguards & Evaluation Protocol

1. **Frozen Baseline & Splits:** Keep `shared_subject_folds.json`, Strategy A outputs, Strategy C2 outputs, `original_notebook_backup.ipynb`, and `model_data (3) (1).h` permanently frozen.
2. **Strict Anti-Leakage:** Every calibration parameter (`T`), temporal rule (`k`, `tau`), loss hyperparameter, and mined hard negative must be derived **exclusively from `inner_train` / `inner_val`** inside each outer fold. Never use outer-test subject identities (`U05, U12, U25`) or outer-test error counts to tune any Phase 3 method.
3. **Required Reporting Metrics for Every Phase 3 Experiment:** Report paired 5-fold outer-test results against the frozen Strategy C2 baseline on:
   - Event-level recall (`x/350`), median detection latency (`s`), pure-ADL episode FA/hr (overall + young vs. elder + `D05/D07/D08/D09`), window PR-AUC/ROC-AUC/F1/F2, `U14` Fold-4 generalization, fold-to-fold SD, and ESP32-S3 parameter/INT8-size/latency budget.
4. **Recommended Execution Sequence:** Start with **zero-retraining experiments (`EXP-P3-01` + `EXP-P3-02`)** first (runs in seconds on existing saved OOF/val outputs, immediately establishing the post-processing ceiling), then stack **`EXP-P3-03` (loss/boundary weighting)** and **`EXP-P3-05` (activity-balanced ADL sampling)** before testing architecture changes (`EXP-P3-06`).
