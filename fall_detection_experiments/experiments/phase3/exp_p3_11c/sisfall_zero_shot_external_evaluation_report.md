# EXP-P3-11C — SisFall Zero-Shot Cross-Location External Evaluation Report

## Final Classification: **`PARTIAL`**

**Evidence Summary:** The frozen wrist-trained `InceptionLite_L1` model demonstrates **meaningful zero-shot cross-location discrimination** on waist-mounted SisFall (`4,505` trials, `107,980` windows, `38` unseen participants: trial-level **ROC-AUC `0.9324 ± 0.0055`**, **PR-AUC `0.8656 ± 0.0370`**, and **`90.83%` elderly ADL specificity** at **`18.37 ep/hr`** under the primary `val_ev100` policy). However, **waist-versus-wrist anatomical domain shift** causes substantial weaknesses: overall fall-trial recall drops from `99.43%` (WEDA) to **`87.75% ± 3.85%`** (`65.60%` on the sole elderly fall subject `SE06`), and high-impact young ADLs (`D06` fast stairs, `D19` jumping) drive young ADL false alarms to **`52.87 ep/hr`**.

> **Interpretation Safeguards:** This is a **wrist-to-waist cross-location stress test**, NOT wrist-to-wrist generalization and NOT proof of real-world deployment readiness. Detection latency is **`UNAVAILABLE`** (SisFall lacks manual fall-onset timestamps).

---

## 1. Headline Results (5-Fold Mean ± SD, `4,505` Trials, `38` Subjects)

| Configuration | Role | Fall Recall Overall (`1,798`) | Fall Recall Young (`1,723`) | Fall Recall Elder `SE06` (`75`, `N=1`) | ADL Spec Overall (`2,707`) | ADL Spec Young (`1,807`) | ADL Spec Elder (`900`) | ADL Trial FP/hr | ADL Episode FA/hr (Young / Elder) | Trial ROC-AUC | Trial PR-AUC | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native + `val_ev100`** | **PRIMARY** | **`0.8775 ± 0.0385`** | `0.8872 ± 0.0379` | `0.6560 ± 0.0808` | **`0.8503 ± 0.0578`** | `0.8215 ± 0.0520` | **`0.9083 ± 0.0759`** | `27.88 ± 10.77` | **`40.91 ± 13.85`** (`52.87` / **`18.37`**) | **`0.9324`** | **`0.8656`** | `UNAVAILABLE` |
| Native + `val_f1_max` | Secondary | `0.9601 ± 0.0166` | `0.9639 ± 0.0161` | `0.8720 ± 0.0495` | `0.7054 ± 0.0649` | `0.6785 ± 0.0544` | `0.7597 ± 0.0957` | `54.86 ± 12.09` | `85.43 ± 20.35` (`101.63` / `54.93`) | `0.9324` | `0.8656` | `UNAVAILABLE` |
| Native + `0.45` | Secondary (Hist.) | `0.9765 ± 0.0100` | `0.9782 ± 0.0106` | `0.9387 ± 0.0307` | `0.6301 ± 0.0253` | `0.6107 ± 0.0269` | `0.6693 ± 0.0397` | `68.88 ± 4.71` | `108.65 ± 12.85` (`124.56` / `78.66`) | `0.9324` | `0.8656` | `UNAVAILABLE` |
| `±4g` Clip + `val_ev100` | Secondary (Abl.) | `0.8773 ± 0.0384` | `0.8869 ± 0.0378` | `0.6560 ± 0.0808` | `0.8504 ± 0.0579` | `0.8216 ± 0.0520` | `0.9083 ± 0.0759` | `27.86 ± 10.78` | `40.88 ± 13.83` (`52.82` / `18.37`) | `0.9323` | `0.8654` | `UNAVAILABLE` |

### Key Finding from `±4g` Range-Shift Ablation
Clipping SisFall `ADXL345` (`±16g`) to WEDA's Fitbit Sense range (`±4g`) changed recall by `-0.0002` and episode FA/hr by `-0.03 ep/hr`. **Therefore, the performance gap vs. WEDA is caused by waist-vs-wrist anatomical/kinematic domain shift, NOT sensor dynamic-range clipping.**

---

## 2. Subject-Clustered Bootstrap 95% CIs (`B = 2,000`, Primary `val_ev100`)
- **Overall (38 subjects, stratified):** Fall Recall `[84.04%, 91.10%]`, ADL Specificity `[82.81%, 86.78%]`, Episode FA/hr `[35.75, 46.96]`, Trial FP/hr `[24.56, 32.05]`.
- **Young (`SA01–SA23`, 23 subjects):** Fall Recall `[85.64%, 91.50%]`, ADL Specificity `[79.32%, 84.56%]`, Episode FA/hr `[45.73, 61.44]`.
- **Elderly ADLs (`SE01–SE15`, 15 subjects, 900 trials, 5.05 hr):** ADL Specificity `[88.40%, 93.13%]`, Episode FA/hr `[12.94, 24.28]`.
- **Elderly Falls (`SE06` ONLY, `N = 1` subject, `75` trials):** `65.60%` (Wilson 95% CI `[54.05%, 75.12%]` over 75 trials; **cannot** be generalized to the elderly population).

---

## 3. Error & Subgroup Breakdown (Primary `val_ev100`)
- **Hardest Fall Types (`fall_type_metrics.csv`):** `F13` (forward fall while sitting/fainting: `73.33% ± 6.85%`), `F11` (backward fall trying to sit: `80.33% ± 14.94%`), `F10` (forward fall trying to sit: `80.84% ± 3.87%`). Strongest: `F05` (`95.67%`), `F15` (`94.17%`), `F06` (`93.33%`).
- **Hardest ADL Types (`adl_type_metrics.csv`):** Almost all false alarms concentrate in two high-impact young-only ADLs: **`D06`** (fast stairs: `4.58%` spec, `294.11 ep/hr`) and **`D19`** (jumping: `31.67%` spec, `308.00 ep/hr`), followed by `D08` (quick sit: `76.84%`, `82.74 ep/hr`) and `D18` (stumble: `78.67%`, `66.50 ep/hr`). Routine ADLs (`D01–D04`, `D07`, `D12`, `D15–D16`) achieve **`96.1%–100.0%` specificity** (`0.00–2.60 ep/hr`).
- **Hardest Participants (`subject_level_metrics.csv`):** Lowest fall recall: `SE06` (`65.60%`, Judo expert with controlled breakfalls), `SA03` (`69.07%`), `SA10` (`76.53%`). Worst ADL specificity: `SA22` (`57.22%`, `122.34 ep/hr`), `SA13` (`73.16%`, `82.84 ep/hr`), `SE12` (`82.37%`, `38.12 ep/hr`). Best elderly ADL rejection: `SE01` (`97.29%`, `3.90 ep/hr`), `SE13` (`95.25%`, `8.47 ep/hr`).
