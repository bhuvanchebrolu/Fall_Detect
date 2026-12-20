# EXP-P3-14 — Zero-Shot SisFall Validation Report: L0 vs. L2

## Final Classification: **`PARTIAL`**

**Evidence Summary:** On the completely unseen waist-mounted SisFall dataset (`4,505` trials, `107,980` windows, `38` participants), `L2` (training-only hard-negative mining) **strongly transfers false-alarm suppression** (`40.91 → 25.50 ep/hr`, `-37.7%` overall; **`18.37 → 5.99 ep/hr`, `-67.4%` on elderly ADLs**; `P = 1.0000`) while slightly increasing trial-level ROC-AUC (`0.9325 → 0.9339`). However, under the wrist-to-waist domain shift, `L2`'s stricter WEDA-selected `val_ev100` thresholds reduce overall fall-trial recall by **`-7.79%`** (`87.75% → 79.97%`, 95% CI `[-8.97%, -6.57%]`) and `SE06` (`N = 1` elderly fall subject) recall by `-13.07%` (`65.60% → 52.53%`), with threshold-free PR-AUC essentially unchanged (`0.8666 → 0.8649`).

> **Scope Note:** SisFall uses **waist-mounted** sensors; this is a wrist-to-waist cross-location stress test, NOT wrist-to-wrist generalization. Detection latency is `UNAVAILABLE`.

---

## 1. Paired L0 vs. L2 Comparison (`4,505` Identical Trials, 5-Fold Mean ± SD)

| Metric | L0 (`EXP-P3-11C`) | L2 (`EXP-P3-13B`) | Paired Diff (`L2 − L0`) | Bootstrap 95% CI (`B=2,000`, 38 Subj.) |
| :--- | :---: | :---: | :---: | :---: |
| **Fall-Trial Recall (Overall, `1,798`)** | `0.8775 ± 0.0385` | `0.7997 ± 0.0580` | **`-0.0779 ± 0.0679`** | `[-0.0897, -0.0657]` (`P = 0.0000`) |
| **Fall-Trial Recall (`SE06` Elder, `N=1`, `75`)** | `0.6560 ± 0.0808` | `0.5253 ± 0.0992` | `-0.1307 ± 0.0881` | Single subject (`N=1`) |
| **ADL-Trial Specificity (Overall, `2,707`)** | `0.8503 ± 0.0578` | **`0.9139 ± 0.0111`** | **`+0.0636 ± 0.0552`** | `[+0.0572, +0.0713]` (`P = 1.0000`) |
| **Episode ADL FA/hr (Overall, `14.535` hr)** | `40.91 ± 13.85` | **`25.50 ± 3.98`** | **`-15.41 ± 16.86`** (`-37.7%`) | `[-17.36, -13.76]` (`P = 1.0000`) |
| **Episode ADL FA/hr (Young `SA01–SA23`)** | `52.87 ± 15.67` | **`35.85 ± 6.90`** | **`-17.02 ± 20.98`** (`-32.2%`) | — |
| **Episode ADL FA/hr (Elder `SE01–SE15`)** | `18.37 ± 14.14` | **`5.99 ± 2.24`** | **`-12.38 ± 11.93`** (`-67.4%`) | — |
| **Trial ROC-AUC (Overall)** | `0.9325 ± 0.0054` | **`0.9339 ± 0.0094`** | `+0.0014 ± 0.0099` | — |
| **Trial PR-AUC (Overall)** | `0.8666 ± 0.0341` | `0.8649 ± 0.0375` | `-0.0017 ± 0.0234` | — |

## 2. Interpretation
- `L2` dramatically stabilizes and lowers cross-fold false-alarm variance on SisFall (`SD` drops `13.85 → 3.98 ep/hr` overall, `14.14 → 2.24 ep/hr` on elderly ADLs).
- Because threshold-free `ROC-AUC` (`+0.0014`) and `PR-AUC` (`-0.0017`) are essentially unchanged, `L2`'s SisFall behavior is primarily a **shift along the ROC/PR operating curve** toward much higher specificity (`91.39%`, `5.99 ep/hr` elderly) at the expense of `-7.79%` waist fall recall.
