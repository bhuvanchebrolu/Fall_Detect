"""Phase 2A — Visualization Generator for Temporal Sampling Audit & Resampling Comparison.

Generates publication-quality figures saved under reports/figures/phase2a/:
  1. fig1_delta_t_and_rate_distributions.png  (dt histogram, effective Hz by ADL/Fall & cohort, burst length, inter-burst gap)
  2. fig2_burst_mechanics_and_sync.png        (timestamp staircase, intra vs inter |dA| & apparent jerk, accel/gyro sync diffs)
  3. fig3_nonmonotonic_and_duplicate_examples.png (real non-monotonic and duplicate-timestamp recordings)
  4. fig4_resampling_comparison_fall.png      (representative Fall recording F05/U14_R02: 8 channels + zoomed impact peak)
  5. fig5_resampling_comparison_adl.png       (representative High-Impact ADL recording D08/U01_R01: 8 channels + zoomed peak)
  6. fig6_peak_preservation_benchmark.png     (350-fall quantitative comparison of |A| & |G| peak attenuation across A, B, C1, C2)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuse exact helper functions from analyze_temporal_sampling.py
from analyze_temporal_sampling import (
    ACCEL_COLS,
    BURST_GAP_THRESHOLD_SEC,
    DIR_50,
    GYRO_COLS,
    PROJECT_ROOT,
    REPORT_DIR,
    SUBJ_RE,
    dejitter_burst_timestamps,
    load_ts_lut,
    resample_linear,
    resample_pchip,
    sanitize_stream,
    segment_bursts,
)

FIG_DIR = REPORT_DIR / "figures" / "phase2a"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def load_pair(folder: str, base: str):
    df_a = pd.read_csv(DIR_50 / folder / f"{base}_accel.csv")
    df_g = pd.read_csv(DIR_50 / folder / f"{base}_gyro.csv")
    ta_raw = df_a["accel_time_list"].to_numpy(dtype=np.float64)
    va_raw = df_a[ACCEL_COLS].to_numpy(dtype=np.float64)
    tg_raw = df_g["gyro_time_list"].to_numpy(dtype=np.float64)
    vg_raw = df_g[GYRO_COLS].to_numpy(dtype=np.float64)
    return ta_raw, va_raw, tg_raw, vg_raw


def plot_fig1_distributions():
    """Collect lightweight per-trial stats & dt samples to plot Figure 1."""
    dt_ms_sample = []
    hz_adl_young, hz_adl_elder, hz_fall = [], [], []
    burst_lens_adl, burst_lens_fall = [], []
    inter_gaps_ms = []
    fall_50hz_subjects = set()
    fall_40hz_subjects = set()

    for idx, folder in enumerate(sorted(p.name for p in DIR_50.iterdir() if p.is_dir())):
        is_fall = folder.upper().startswith("F")
        for fn in sorted(os.listdir(DIR_50 / folder)):
            if not (fn.endswith("_accel.csv") and not fn.endswith("_vertical_accel.csv")):
                continue
            base = fn[: -len("_accel.csv")]
            subj = int(SUBJ_RE.match(base).group(1))
            t = pd.read_csv(DIR_50 / folder / fn, usecols=["accel_time_list"])["accel_time_list"].to_numpy(dtype=np.float64)
            t = np.unique(np.sort(t))
            dt = np.diff(t)
            hz = (len(t) - 1) / (t[-1] - t[0])
            if is_fall:
                hz_fall.append(hz)
                if hz >= 45.0:
                    fall_50hz_subjects.add(subj)
                else:
                    fall_40hz_subjects.add(subj)
            elif subj >= 21:
                hz_adl_elder.append(hz)
            else:
                hz_adl_young.append(hz)

            if len(dt_ms_sample) < 250000:
                dt_ms_sample.extend((dt * 1000.0).tolist())

            bursts = segment_bursts(t, BURST_GAP_THRESHOLD_SEC)
            lens = [e - s for s, e in bursts]
            if is_fall:
                burst_lens_fall.extend(lens)
            else:
                burst_lens_adl.extend(lens)
            inter_gaps_ms.extend((dt[dt > BURST_GAP_THRESHOLD_SEC] * 1000.0).tolist())

    print(f"Fall ~50Hz subjects: {sorted(fall_50hz_subjects)} | Fall ~40Hz subjects: {sorted(fall_40hz_subjects)}")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # Panel A: Bimodal delta-t histogram (0 to 150 ms)
    dt_arr = np.asarray(dt_ms_sample)
    axes[0, 0].hist(dt_arr[dt_arr <= 150], bins=75, color="#2563eb", alpha=0.85, edgecolor="none")
    axes[0, 0].axvline(20.0, color="#dc2626", linestyle="--", lw=1.4, label="Nominal 50 Hz (20 ms)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("A. Raw Accelerometer Δt Distribution (Log Scale)")
    axes[0, 0].set_xlabel("Inter-sample interval Δt (ms)")
    axes[0, 0].set_ylabel("Count (log scale)")
    axes[0, 0].legend()

    # Panel B: Effective Sampling Rate by Cohort (revealing 40 Hz Fall vs 50 Hz ADL split!)
    bins_hz = np.linspace(38, 52, 45)
    axes[0, 1].hist(hz_adl_young, bins=bins_hz, alpha=0.7, label=f"ADL Young (n={len(hz_adl_young)}, ~49.7 Hz)", color="#16a34a")
    axes[0, 1].hist(hz_adl_elder, bins=bins_hz, alpha=0.7, label=f"ADL Elderly (n={len(hz_adl_elder)}, ~49.8 Hz)", color="#0ea5e9")
    axes[0, 1].hist(hz_fall, bins=bins_hz, alpha=0.8, label=f"Falls F01–F08 (n={len(hz_fall)}, 92.9% at ~39.8 Hz)", color="#dc2626")
    axes[0, 1].axvline(50.0, color="black", linestyle="--", lw=1.2, label="Nominal 50 Hz")
    axes[0, 1].set_title("B. Effective Trial Sampling Rate by Cohort (Class Confound!)")
    axes[0, 1].set_xlabel("Effective Sampling Rate (Hz)")
    axes[0, 1].set_ylabel("Number of Recordings")
    axes[0, 1].legend()

    # Panel C: Burst Length Distribution (ADL vs Fall)
    b_bins = np.arange(0.5, 10.5, 1.0)
    axes[1, 0].hist(burst_lens_adl, bins=b_bins, density=True, alpha=0.65, label="ADLs (mode = 5 samples/burst)", color="#16a34a")
    axes[1, 0].hist(burst_lens_fall, bins=b_bins, density=True, alpha=0.65, label="Falls (mode = 4 samples/burst)", color="#dc2626")
    axes[1, 0].set_xticks(range(1, 10))
    axes[1, 0].set_title("C. Burst Length Distribution (Samples per ~100 ms Packet)")
    axes[1, 0].set_xlabel("Samples per Burst (Δt ≤ 30 ms)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].legend()

    # Panel D: Inter-burst gap distribution (30 to 200 ms, plus >200 ms tail count)
    g_arr = np.asarray(inter_gaps_ms)
    axes[1, 1].hist(g_arr[g_arr <= 200], bins=60, color="#7c3aed", alpha=0.85)
    axes[1, 1].axvline(np.median(g_arr), color="#dc2626", linestyle="--", lw=1.4, label=f"Median = {np.median(g_arr):.1f} ms")
    axes[1, 1].axvline(np.percentile(g_arr, 95), color="#f59e0b", linestyle=":", lw=1.5, label=f"p95 = {np.percentile(g_arr, 95):.1f} ms")
    axes[1, 1].set_title(f"D. Inter-Burst Gap Distribution (n={len(g_arr):,}; >300 ms: {int((g_arr>300).sum())} events)")
    axes[1, 1].set_xlabel("Inter-Burst Gap (ms)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].legend()

    fig.suptitle("WEDA-FALL 50 Hz — Raw Timestamp & Sampling Rate Audit (All 969 Paired Recordings)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig1_delta_t_and_rate_distributions.png")
    plt.close(fig)


def plot_fig2_burst_mechanics(summary: dict):
    """Timestamp staircase (Raw vs Dejittered) + empirical |dA| / jerk proof + sync diffs."""
    ta_raw, va_raw, tg_raw, vg_raw = load_pair("F01", "U01_R01")
    ta, va = sanitize_stream(ta_raw, va_raw)
    ta_dj, _ = dejitter_burst_timestamps(ta)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    # Panel A: Staircase plot over first 0.7 s
    m = ta <= 0.70
    idx_s = np.arange(int(m.sum()))
    axes[0].plot(idx_s, ta[m] * 1000, "o-", ms=4, color="#dc2626", label="Raw timestamps (Fitbit burst flush)")
    axes[0].plot(idx_s, ta_dj[m] * 1000, "s--", ms=3.5, color="#16a34a", label="Burst-dejittered timestamps (C2)")
    axes[0].set_title("A. Timestamp Staircase (F01/U01_R01, First 0.7 s)")
    axes[0].set_xlabel("Sample Index")
    axes[0].set_ylabel("Timestamp (ms)")
    axes[0].legend()

    # Panel B: Empirical burst-buffering proof (|dA| vs Apparent Jerk)
    eb = summary["task2_empirical_burst_evidence"]
    cats = ["Intra-Burst\n(Δt ≤ 10 ms)", "Inter-Burst\n(Δt > 50 ms)"]
    da_vals = [eb["intra_burst_dt_le_10ms_median_dA_ms2"]["median"], eb["inter_burst_dt_gt_50ms_median_dA_ms2"]["median"]]
    jerk_vals = [eb["intra_burst_apparent_jerk_ms3"]["median"], eb["inter_burst_apparent_jerk_ms3"]["median"]]

    ax_b = axes[1]
    x = np.arange(2)
    w = 0.35
    b1 = ax_b.bar(x - w / 2, da_vals, w, color="#2563eb", label="Median |Δa| (m/s²)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats)
    ax_b.set_ylabel("Median |Δa| (m/s²)", color="#2563eb")
    ax_b.set_ylim(0, 1.1)
    ax_b2 = ax_b.twinx()
    b2 = ax_b2.bar(x + w / 2, jerk_vals, w, color="#f97316", label="Apparent Jerk |Δa/Δt| (m/s³)")
    ax_b2.set_ylabel("Median Apparent Jerk (m/s³)", color="#f97316")
    ax_b2.grid(False)
    ax_b.set_title(f"B. Physical Evidence of FIFO Buffering\n(Similar |Δa|, {eb['apparent_jerk_ratio_intra_over_inter']}× Apparent Jerk)")
    for rect, val in zip(b1, da_vals):
        ax_b.text(rect.get_x() + rect.get_width() / 2, val + 0.03, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, color="#1d4ed8")
    for rect, val in zip(b2, jerk_vals):
        ax_b2.text(rect.get_x() + rect.get_width() / 2, val + 8, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, color="#c2410c")

    # Panel C: Accel vs Gyro row count mismatches across all 969 trials
    row_diffs = []
    for folder in sorted(p.name for p in DIR_50.iterdir() if p.is_dir()):
        for fn in sorted(os.listdir(DIR_50 / folder)):
            if fn.endswith("_accel.csv") and not fn.endswith("_vertical_accel.csv"):
                base = fn[: -len("_accel.csv")]
                na = sum(1 for _ in open(DIR_50 / folder / fn, "rb")) - 1
                ng = sum(1 for _ in open(DIR_50 / folder / f"{base}_gyro.csv", "rb")) - 1
                row_diffs.append(na - ng)
    axes[2].hist(row_diffs, bins=np.arange(-20.5, 27.5, 1.0), color="#0d9488", alpha=0.85)
    axes[2].axvline(0, color="black", linestyle="--", lw=1.2)
    axes[2].set_title(f"C. Accel − Gyro Row Count Difference\n({sum(d != 0 for d in row_diffs)}/969 trials have unequal rows)")
    axes[2].set_xlabel("Row Count Difference (N_accel − N_gyro)")
    axes[2].set_ylabel("Number of Trials")

    fig.suptitle("Burst-Buffering Evidence & Accel/Gyro Synchronization Audit", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig2_burst_mechanics_and_sync.png")
    plt.close(fig)


def plot_fig3_anomalies():
    """Plot actual non-monotonic (D02/U08_R03 accel) and duplicate-timestamp (F06/U01_R03 gyro) anomalies."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))

    # Non-monotonic example: D02/U08_R03 accel (min_dt = -1.185 s)
    df_nm = pd.read_csv(DIR_50 / "D02" / "U08_R03_accel.csv")
    t_nm = df_nm["accel_time_list"].to_numpy(dtype=np.float64)
    neg_idx = int(np.where(np.diff(t_nm) < 0)[0][0])
    s, e = max(0, neg_idx - 15), min(len(t_nm), neg_idx + 20)
    axes[0].plot(np.arange(s, e), t_nm[s:e], "o-", color="#dc2626", ms=4, label="Raw unsorted timestamps")
    axes[0].plot(np.arange(s, e), np.sort(t_nm)[s:e], "--", color="#16a34a", lw=1.6, label="After sort sanitization")
    axes[0].axvline(neg_idx, color="#f59e0b", linestyle=":", lw=1.5, label=f"Backward jump Δt={t_nm[neg_idx+1]-t_nm[neg_idx]:.3f}s")
    axes[0].set_title("A. Non-Monotonic Timestamp Example (D02/U08_R03 Accel)")
    axes[0].set_xlabel("Raw CSV Row Index")
    axes[0].set_ylabel("Timestamp (s)")
    axes[0].legend()

    # Duplicate timestamp example: F06/U01_R03 gyro
    df_dp = pd.read_csv(DIR_50 / "F06" / "U01_R03_gyro.csv")
    t_dp = np.sort(df_dp["gyro_time_list"].to_numpy(dtype=np.float64))
    dup_idx = int(np.where(np.diff(t_dp) == 0)[0][0])
    s2, e2 = max(0, dup_idx - 12), min(len(t_dp), dup_idx + 15)
    axes[1].plot(np.arange(s2, e2), t_dp[s2:e2], "o-", color="#2563eb", ms=4, label="Sorted raw gyro timestamps")
    axes[1].scatter([dup_idx, dup_idx + 1], [t_dp[dup_idx], t_dp[dup_idx + 1]], color="#dc2626", s=65, zorder=5,
                    label=f"Duplicate timestamp t={t_dp[dup_idx]:.3f}s")
    axes[1].set_title("B. Duplicate Timestamp Example (F06/U01_R03 Gyro)")
    axes[1].set_xlabel("Sorted Row Index")
    axes[1].set_ylabel("Timestamp (s)")
    axes[1].legend()

    fig.suptitle("Observed Raw Timestamp Anomalies (24 Accel / 32 Gyro Non-Monotonic; 4 Gyro Duplicates)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_nonmonotonic_and_duplicate_examples.png")
    plt.close(fig)


def plot_signal_comparison(folder: str, base: str, out_name: str, title_prefix: str, fall_interval=None):
    """Plot Accel X/Y/Z, Gyro X/Y/Z, |A|, |G| + zoomed impact peak comparing Raw, A, B, C1, C2."""
    ta_raw, va_raw, tg_raw, vg_raw = load_pair(folder, base)
    ta, va = sanitize_stream(ta_raw, va_raw)
    tg, vg = sanitize_stream(tg_raw, vg_raw)
    t0, t1 = max(float(ta[0]), float(tg[0])), min(float(ta[-1]), float(tg[-1]))

    grid_50 = np.arange(t0, t1, 1.0 / 50.0)
    grid_464 = np.arange(t0, t1, 1.0 / 46.4)
    a_A, g_A = resample_linear(ta, va, grid_50), resample_linear(tg, vg, grid_50)
    a_B, g_B = resample_linear(ta, va, grid_464), resample_linear(tg, vg, grid_464)
    a_C1, g_C1 = resample_pchip(ta, va, grid_50), resample_pchip(tg, vg, grid_50)

    ta_dj, _ = dejitter_burst_timestamps(ta)
    tg_dj, _ = dejitter_burst_timestamps(tg)
    t0_dj, t1_dj = max(float(ta_dj[0]), float(tg_dj[0])), min(float(ta_dj[-1]), float(tg_dj[-1]))
    grid_dj = np.arange(t0_dj, t1_dj, 1.0 / 50.0)
    a_C2, g_C2 = resample_linear(ta_dj, va, grid_dj), resample_linear(tg_dj, vg, grid_dj)

    raw_mag_a = np.linalg.norm(va, axis=1)
    raw_mag_g = np.linalg.norm(vg, axis=1)
    peak_t = float(ta[int(np.argmax(raw_mag_a))])

    fig, axes = plt.subplots(4, 2, figsize=(15, 11.5))

    def shade_fall(ax):
        if fall_interval is not None:
            ax.axvspan(fall_interval[0], fall_interval[1], color="#fecaca", alpha=0.35, label="Annotated Fall")

    # Row 0: Accel X/Y/Z (Raw vs A vs C2 across full trial)
    for col_idx, (ax_name, ax_obj) in enumerate([("Accel X (m/s²)", axes[0, 0]), ("Accel Y (m/s²)", axes[0, 1])]):
        shade_fall(ax_obj)
        ax_obj.plot(ta, va[:, col_idx], ".", color="#94a3b8", ms=2.5, alpha=0.6, label="Raw samples")
        ax_obj.plot(grid_50, a_A[:, col_idx], "-", color="#dc2626", lw=1.0, alpha=0.85, label="A: 50Hz Linear (raw ts)")
        ax_obj.plot(grid_dj, a_C2[:, col_idx], "-", color="#16a34a", lw=1.1, alpha=0.9, label="C2: Dejittered 50Hz")
        ax_obj.set_ylabel(ax_name)
        ax_obj.set_title(ax_name)
        if col_idx == 0:
            ax_obj.legend(loc="upper right", ncol=2)

    # Row 1: Accel Z & Gyro X/Y/Z summary (Accel Z left, Gyro X/Y/Z right)
    shade_fall(axes[1, 0])
    axes[1, 0].plot(ta, va[:, 2], ".", color="#94a3b8", ms=2.5, alpha=0.6, label="Raw")
    axes[1, 0].plot(grid_50, a_A[:, 2], "-", color="#dc2626", lw=1.0, label="A: 50Hz Linear")
    axes[1, 0].plot(grid_dj, a_C2[:, 2], "-", color="#16a34a", lw=1.1, label="C2: Dejittered 50Hz")
    axes[1, 0].set_title("Accel Z (m/s²)")
    axes[1, 0].set_ylabel("m/s²")

    shade_fall(axes[1, 1])
    for gi, (gn, gc) in enumerate([("Gyro X", "#2563eb"), ("Gyro Y", "#16a34a"), ("Gyro Z", "#f97316")]):
        axes[1, 1].plot(grid_dj, g_C2[:, gi], "-", color=gc, lw=1.0, label=f"{gn} (C2)")
    axes[1, 1].set_title("Gyroscope X / Y / Z (C2 Dejittered 50 Hz)")
    axes[1, 1].set_ylabel("rad/s")
    axes[1, 1].legend(loc="upper right", ncol=3)

    # Row 2: Full-trial Magnitudes |A| and |G|
    shade_fall(axes[2, 0])
    axes[2, 0].plot(ta, raw_mag_a, ".", color="#64748b", ms=2.5, alpha=0.55, label=f"Raw (max={raw_mag_a.max():.1f})")
    axes[2, 0].plot(grid_50, np.linalg.norm(a_A, axis=1), "-", color="#dc2626", lw=1.0, label=f"A: 50Hz Lin (max={np.linalg.norm(a_A, axis=1).max():.1f})")
    axes[2, 0].plot(grid_dj, np.linalg.norm(a_C2, axis=1), "-", color="#16a34a", lw=1.15, label=f"C2: Dejit 50Hz (max={np.linalg.norm(a_C2, axis=1).max():.1f})")
    axes[2, 0].set_title("Acceleration Magnitude |A| (Full Trial)")
    axes[2, 0].set_ylabel("|A| (m/s²)")
    axes[2, 0].legend(loc="upper right")

    shade_fall(axes[2, 1])
    axes[2, 1].plot(tg, raw_mag_g, ".", color="#64748b", ms=2.5, alpha=0.55, label=f"Raw (max={raw_mag_g.max():.1f})")
    axes[2, 1].plot(grid_50, np.linalg.norm(g_A, axis=1), "-", color="#dc2626", lw=1.0, label=f"A: 50Hz Lin (max={np.linalg.norm(g_A, axis=1).max():.1f})")
    axes[2, 1].plot(grid_dj, np.linalg.norm(g_C2, axis=1), "-", color="#16a34a", lw=1.15, label=f"C2: Dejit 50Hz (max={np.linalg.norm(g_C2, axis=1).max():.1f})")
    axes[2, 1].set_title("Gyroscope Magnitude |G| (Full Trial)")
    axes[2, 1].set_ylabel("|G| (rad/s)")
    axes[2, 1].legend(loc="upper right")

    # Row 3: ZOOMED ±0.45 s around peak impact comparing ALL 4 strategies + raw samples!
    z0, z1 = peak_t - 0.45, peak_t + 0.45
    for ax_z, is_g in [(axes[3, 0], False), (axes[3, 1], True)]:
        if not is_g:
            mr = (ta >= z0) & (ta <= z1)
            ax_z.plot(ta[mr], raw_mag_a[mr], "ko", ms=4.5, alpha=0.75, label="Raw samples (burst ts)")
            mA = (grid_50 >= z0) & (grid_50 <= z1)
            mB = (grid_464 >= z0) & (grid_464 <= z1)
            mC2 = (grid_dj >= z0) & (grid_dj <= z1)
            ax_z.plot(grid_50[mA], np.linalg.norm(a_A[mA], axis=1), "r-o", ms=3, lw=1.3, label="A: 50Hz Linear (raw ts)")
            ax_z.plot(grid_464[mB], np.linalg.norm(a_B[mB], axis=1), color="#f59e0b", ls="--", lw=1.2, label="B: 46.4Hz Linear")
            ax_z.plot(grid_50[mA], np.linalg.norm(a_C1[mA], axis=1), color="#7c3aed", ls=":", lw=1.4, label="C1: 50Hz PCHIP (raw ts)")
            ax_z.plot(grid_dj[mC2], np.linalg.norm(a_C2[mC2], axis=1), color="#16a34a", marker="s", ms=3, lw=1.6, label="C2: Dejittered 50Hz Linear")
            ax_z.set_title(f"Zoomed Impact Peak |A| ({z0:.2f}s – {z1:.2f}s)")
            ax_z.set_ylabel("|A| (m/s²)")
        else:
            mr = (tg >= z0) & (tg <= z1)
            ax_z.plot(tg[mr], raw_mag_g[mr], "ko", ms=4.5, alpha=0.75, label="Raw samples (burst ts)")
            mA = (grid_50 >= z0) & (grid_50 <= z1)
            mB = (grid_464 >= z0) & (grid_464 <= z1)
            mC2 = (grid_dj >= z0) & (grid_dj <= z1)
            ax_z.plot(grid_50[mA], np.linalg.norm(g_A[mA], axis=1), "r-o", ms=3, lw=1.3, label="A: 50Hz Linear (raw ts)")
            ax_z.plot(grid_464[mB], np.linalg.norm(g_B[mB], axis=1), color="#f59e0b", ls="--", lw=1.2, label="B: 46.4Hz Linear")
            ax_z.plot(grid_50[mA], np.linalg.norm(g_C1[mA], axis=1), color="#7c3aed", ls=":", lw=1.4, label="C1: 50Hz PCHIP (raw ts)")
            ax_z.plot(grid_dj[mC2], np.linalg.norm(g_C2[mC2], axis=1), color="#16a34a", marker="s", ms=3, lw=1.6, label="C2: Dejittered 50Hz Linear")
            ax_z.set_title(f"Zoomed Peak |G| ({z0:.2f}s – {z1:.2f}s)")
            ax_z.set_ylabel("|G| (rad/s)")
        ax_z.set_xlabel("Time (s)")
        ax_z.legend(loc="upper right", fontsize=7.8)

    fig.suptitle(f"{title_prefix}: {folder}/{base} — Raw vs. Candidate Resampling Strategies", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(FIG_DIR / out_name)
    plt.close(fig)


def plot_fig6_benchmark(summary: dict):
    """Bar chart comparing fall impact peak attenuation across all 350 falls for Strategies A, B, C1, C2."""
    sc = summary["task4_resampling_comparison"]
    names = ["A: 50Hz\nLinear (Raw)", "B: 46.4Hz\nLinear (Raw)", "C1: 50Hz\nPCHIP (Raw)", "C2: 50Hz\nDejittered"]
    keys = ["A_50Hz_linear", "B_46.4Hz_linear", "C1_50Hz_pchip", "C2_50Hz_dejittered_linear"]
    colors = ["#dc2626", "#f59e0b", "#7c3aed", "#16a34a"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    x = np.arange(len(keys))

    # Panel A: Severe (>20%) fall peak drops out of 350 falls
    d20_a = [sc[k]["fall_peak_a_drop_gt_20pct_trials"] for k in keys]
    d20_g = [sc[k]["fall_peak_g_drop_gt_20pct_trials"] for k in keys]
    w = 0.36
    b1 = axes[0].bar(x - w / 2, d20_a, w, color="#2563eb", label="|A| Peak Drop >20%")
    b2 = axes[0].bar(x + w / 2, d20_g, w, color="#f97316", label="|G| Peak Drop >20%")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Fall Trials Affected (out of 350)")
    axes[0].set_title("A. Severe (>20%) Peak Attenuation Count\n(Lower is Better)")
    axes[0].legend()
    for r in list(b1) + list(b2):
        h = r.get_height()
        axes[0].text(r.get_x() + r.get_width() / 2, h + 1.5, f"{int(h)}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: 5th-percentile (worst-tail) peak |A| & |G| error (%)
    p5_a = [abs(sc[k]["fall_peak_a_pct_err"]["p5"]) for k in keys]
    p5_g = [abs(sc[k]["fall_peak_g_pct_err"]["p5"]) for k in keys]
    b3 = axes[1].bar(x - w / 2, p5_a, w, color="#2563eb", label="|A| 5th-Pct Loss (%)")
    b4 = axes[1].bar(x + w / 2, p5_g, w, color="#f97316", label="|G| 5th-Pct Loss (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("Worst-5% Tail Peak Loss (%)")
    axes[1].set_title("B. Tail Peak Attenuation (5th Percentile)\n(Lower is Better)")
    axes[1].legend()
    for r in list(b3) + list(b4):
        h = r.get_height()
        axes[1].text(r.get_x() + r.get_width() / 2, h + 0.8, f"-{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # Panel C: Mean peak |A| loss (%) and CPU runtime
    mean_a = [abs(sc[k]["fall_peak_a_pct_err"]["mean"]) for k in keys]
    bars = axes[2].bar(x, mean_a, color=colors, alpha=0.88)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names)
    axes[2].set_ylabel("Mean Fall Impact |A| Loss (%)")
    axes[2].set_title("C. Mean |A| Peak Attenuation & Runtime\n(All 969 Trials)")
    for r, k in zip(bars, keys):
        h = r.get_height()
        rt = sc[k]["cpu_time_all_969_trials_sec"]
        axes[2].text(r.get_x() + r.get_width() / 2, h + 0.3, f"-{h:.1f}%\n({rt:.2f}s)", ha="center", va="bottom", fontsize=8.3)

    fig.suptitle("Quantitative Resampling Benchmark Across All 350 WEDA-FALL Fall Trials", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig6_peak_preservation_benchmark.png")
    plt.close(fig)


def main():
    summary = json.loads((REPORT_DIR / "phase2a_temporal_analysis.json").read_text(encoding="utf-8"))
    ts_lut = load_ts_lut()

    plot_fig1_distributions()
    plot_fig2_burst_mechanics(summary)
    plot_fig3_anomalies()
    # Representative Fall recording where burst-skipping under Strategy A is vividly visible: F05/U14_R02
    plot_signal_comparison("F05", "U14_R02", "fig4_resampling_comparison_fall.png", "Representative Fall", fall_interval=ts_lut[("F05", "U14_R02")])
    # Representative High-Impact ADL recording: D08/U01_R01 (gently jumping)
    plot_signal_comparison("D08", "U01_R01", "fig5_resampling_comparison_adl.png", "Representative High-Impact ADL (Jumping)", fall_interval=None)
    plot_fig6_benchmark(summary)

    print("Generated Phase 2A figures:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
