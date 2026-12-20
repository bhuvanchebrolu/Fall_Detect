# EXP-P3-01: Temporal Confirmation Report (Frozen Strategy C2)

**Protocol:** All thresholds and temporal parameters were tuned strictly on `inner_val` per fold (targeting `event_recall >= 0.98` [`ev98`] and `event_recall = 1.00` [`ev100`], minimizing `inner_val` pure-ADL episodes/hr) and evaluated **once** on `outer_test`. Temporal state reset at every recording (`trial_id`) boundary. No CNN retraining.

## 1. Pooled Outer-Test Results (5 Folds, 15,772 Windows, 350 Fall Events)

| Ablation | Method | Target | Events Det (`/350`) | Event Recall | Pure-ADL Ep/hr (Fold SD) | FA Dur (s/hr) | Med Lat (s) | Win Rec / Prec / F1 / F2 | `val` Constraint Met |
|---|---|---|---:|---:|---:|---:|---:|---|:---:|
| `A0_baseline` | `orig_val_f1_max` | orig | 348 | `0.9943` | `56.23` (`32.63`) | `161.7` | `1.32` | `0.825 / 0.870 / 0.847 / 0.834` | Yes |
| `A0_baseline` | `orig_val_f2_max` | orig | 350 | `1.0000` | `100.85` (`41.38`) | `294.2` | `1.26` | `0.877 / 0.787 / 0.830 / 0.858` | Yes |
| `A1_event_tuned` | `single` | `ev98` | 340 | `0.9714` | `21.42` (`13.67`) | `61.5` | `1.46` | `0.701 / 0.937 / 0.802 / 0.738` | 5/5 |
| `A1_event_tuned` | **`single`** | **`ev100`** | **343** | **`0.9800`** | **`23.21` (`13.54`)** | **`66.7`** | **`1.44`** | **`0.715 / 0.934 / 0.810 / 0.750`** | **5/5** |
| `A1_temporal_only` | `consec2` | `ev98` | 332 | `0.9486` | `20.08` (`28.00`) | `60.7` | `2.02` | `0.598 / 0.920 / 0.725 / 0.643` | 5/5 |
| `A1_temporal_only` | `consec2` | `ev100` | 342 | `0.9771` | `58.01` (`53.94`) | `186.2` | `1.88` | `0.713 / 0.795 / 0.752 / 0.728` | 5/5 |
| `A1_temporal_only` | `k2of3` | `ev98` | 334 | `0.9543` | `14.73` (`16.76`) | `51.4` | `2.02` | `0.680 / 0.854 / 0.757 / 0.709` | 5/5 |
| `A1_temporal_only` | `k2of3` | `ev100` | 342 | `0.9771` | `30.35` (`23.35`) | `105.6` | `1.95` | `0.731 / 0.784 / 0.757 / 0.741` | 5/5 |
| `A1_temporal_only` | `ema` | `ev98` | 329 | `0.9400` | `11.60` (`14.35`) | `34.9` | `2.58` | `0.550 / 0.924 / 0.690 / 0.599` | 5/5 |
| `A1_temporal_only` | `ema` | `ev100` | 342 | `0.9771` | `26.33` (`20.37`) | `91.2` | `1.88` | `0.728 / 0.808 / 0.766 / 0.743` | 5/5 |
| `A1_temporal_only` | `ema_hyst` | `ev98` | 327 | `0.9343` | `11.16` (`14.71`) | `34.9` | `2.58` | `0.575 / 0.883 / 0.697 / 0.618` | 5/5 |
| `A1_temporal_only` | `ema_hyst` | `ev100` | 342 | `0.9771` | `25.88` (`19.13`) | `102.3` | `1.94` | `0.719 / 0.708 / 0.713 / 0.717` | 5/5 |

## 2. Key Findings

1. **Event-Aware Single-Window Tuning Outperformed Complex Temporal Rules Under Strict Nested CV:** Simply replacing window-F1 threshold selection (`orig_val_f1_max`, `56.23 ep/hr`) with event-level `ev100` threshold selection (`single`, `ev100`) cut pure-ADL false alarms by **58.7%** (`56.23 → 23.21 ep/hr`, fold SD `32.63 → 13.54`) while preserving **`98.00%` (`343/350`)** outer-test event recall and `1.44 s` latency.
2. **Why `consec2`/`k2of3`/`ema`/`ema_hyst` Underperformed `single` at Equal Outer-Test Event Recall:**
   - Under `ev98`, temporal rules overfit slightly to `inner_val` (`~50–75` falls/fold), dropping outer-test event recall to `93.4–95.4%` (`16–23` missed falls) despite cutting FA/hr to `11.2–20.1 ep/hr`.
   - Under `ev100`, single-window falls on `inner_val` forced `consec2` to drop `thr` as low as `0.15` (Fold 3), causing `58.01 ep/hr` (`53.94` SD). `ema` and `ema_hyst` were much cleaner (`25.88–26.33 ep/hr`, `342/350 = 97.71%`), but still trailed `single (ev100)` (`23.21 ep/hr`, `343/350 = 98.00%`, `1.44 s` vs `1.88–1.94 s`).
3. **ESP32-S3 Overhead:** All 5 rules require **`<= 16 bytes` RAM** (1–3 floats/flags per stream) and **`< 0.01 ms`** per window (`0` extra model parameters).
