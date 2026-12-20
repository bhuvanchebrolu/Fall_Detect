# EXP-P3-13C — Low-Energy Window-Level vs. Event-Level Reconciliation

- **Window-Level Calculation Reconciled:** In `EXP-P3-13B`, `25.68%` (`L0`: `113 / 440`) and `13.64%` (`L2`: `60 / 440`) were computed across **positive windows (`true_label == 1`) with window `peak_A < 20 m/s²`**. These `440` windows are predominantly **pre-impact / post-impact boundary windows** inside higher-energy fall recordings, NOT whole low-energy fall events.
- **Event-Level Reality (`low_energy_event_level_comparison.csv`):**
  - **`recording peak_A < 20 m/s²`:** **`0 / 350` fall events** exist in WEDA-FALL (`L0 = N/A`, `L2 = N/A`).
  - **`recording peak_A < 30 m/s²` (9 lowest-energy fall events):** **`L0 = 7 / 9 (77.78%)`**, **`L2 = 7 / 9 (77.78%)`** (**`Δ = 0` events**). Both models miss the exact same two `U14` `F08` recordings (`F08/U14_R03` `20.89 m/s²`, `F08/U14_R04` `25.23 m/s²`).
  - **`recording peak_A >= 30 m/s²` (341 events):** `L0 = 341 / 341 (100.0%)`, `L2 = 339 / 341 (99.41%)` (`Δ = -2`).
- **Conclusion:** The reported `25.7% → 13.6%` window-level drop reflects sharper boundary-window suppression by `L2` rather than low-energy fall-event failure.
