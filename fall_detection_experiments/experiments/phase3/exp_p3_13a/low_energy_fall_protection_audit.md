# EXP-P3-13A — Low-Energy Fall Protection Audit

## 1. Distribution of Low-Energy Falls (`peak_A < 20 m/s²`) in WEDA `inner_train`
- Across all 5 frozen folds, `inner_train` contains **`261–319` low-energy fall windows** (`19.3%–20.3%` of all `1,287–1,593` `inner_train` fall windows).
- **Fall types most at risk of low-energy underrepresentation:**
  - **`F06`** (`n=278` windows, `14` subjects): lowest median `peak_A` (`36.78 m/s²`) and highest low-energy share (**`30.2% < 20 m/s²`**).
  - **`F08`** (`n=358` windows, `14` subjects): second-lowest median `peak_A` (`38.61 m/s²`, **`21.8% < 20 m/s²`**).
  - **`F01`** (`23.2% < 20 m/s²`, median `50.32 m/s²`) and **`F04`** (`19.6% < 20 m/s²`).

## 2. Hard Protection Rules Enforced in `EXP-P3-13B`
1. **Zero Fall Downsampling:** `100%` of `inner_train` fall windows across all 8 fall types (`F01–F08`) are retained in every arm (`L0–L3`).
2. **Exact L1 Overlap Weighting Preserved:** Positive sample weights `base_pos_w × overlap_frac` are untouched.
3. **Negative Weight Renormalization:** ADL weights are strictly renormalized to `mean(w_neg) = 1.0`, guaranteeing total negative gradient mass cannot exceed `L0` and cannot suppress low-energy falls.
4. **Untouched Validation & Test:** `inner_val` and `outer_test` distributions are never modified.
5. **Mandatory Low-Energy Recall Gate:** `EXP-P3-13B` must report `F06`, `F08`, and `peak_A < 20 m/s²` fall recall separately alongside overall event recall; any arm that drops overall event recall below `L0` by `> 1%` (`> 3` missed falls) is rejected regardless of FA/hr reduction.
