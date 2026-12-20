"""Phase 2A — Comprehensive Temporal Sampling & Resampling Strategy Analyzer for WEDA-FALL 50Hz.

Memory-efficient streaming analysis (loads one paired recording at a time) covering:
  - Task 1: Raw timestamp statistics, delta-t distributions, burst lengths, inter-burst gaps,
            effective Hz across ADL/Fall and Young/Elderly cohorts, non-monotonic & duplicate cases.
  - Task 2: Empirical burst-buffering test (intra-burst vs inter-burst |dA|, |dG|, and apparent jerk).
  - Task 3: Accel <-> Gyro synchronization (start/end diffs, row-count mismatches, overlap retention).
  - Task 4 & 5: Quantitative comparison of 4 resampling strategies across all 969 paired trials:
            A  = Raw timestamps -> Uniform 50.0 Hz linear interpolation (existing pipeline)
            B  = Raw timestamps -> Uniform 46.4 Hz linear interpolation (observed effective rate)
            C1 = Raw timestamps -> Uniform 50.0 Hz PCHIP (monotone cubic Hermite)
            C2 = Gap-aware burst-dejittered timestamps -> Uniform 50.0 Hz linear interpolation
  - Task 7: Fall annotation [start_time, end_time] alignment vs actual impact peaks (|A|_max, |G|_max).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.interpolate import PchipInterpolator

PROJECT_ROOT = Path(r"D:\Fall_Detection_Latest")
DATASET_ROOT = PROJECT_ROOT / "data" / "weda-dataset" / "dataset"
DIR_50 = DATASET_ROOT / "50Hz"
TS_CSV = DATASET_ROOT / "fall_timestamps.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ACCEL_COLS = ["accel_x_list", "accel_y_list", "accel_z_list"]
GYRO_COLS = ["gyro_x_list", "gyro_y_list", "gyro_z_list"]
SUBJ_RE = re.compile(r"^U(\d+)_R(\d+)$", re.IGNORECASE)

BURST_GAP_THRESHOLD_SEC = 0.030   # > 30 ms separates buffered packet bursts (intra-burst is ~1-10 ms)
LONG_GAP_THRESHOLD_SEC = 0.300    # > 300 ms flagged as genuine transmission dropout (not routine ~100 ms flush)


def sanitize_stream(t_raw: np.ndarray, vals_raw: np.ndarray):
    """Sort by timestamp and average exact duplicate timestamps (preserves all data deterministically)."""
    order = np.argsort(t_raw, kind="mergesort")
    t_sorted = t_raw[order]
    v_sorted = vals_raw[order]

    uniq_t, inv, counts = np.unique(t_sorted, return_inverse=True, return_counts=True)
    if len(uniq_t) == len(t_sorted):
        return t_sorted, v_sorted

    # Average rows sharing identical timestamp
    v_dedup = np.zeros((len(uniq_t), v_sorted.shape[1]), dtype=np.float64)
    for col in range(v_sorted.shape[1]):
        np.add.at(v_dedup[:, col], inv, v_sorted[:, col])
        v_dedup[:, col] /= counts
    return uniq_t, v_dedup


def segment_bursts(t: np.ndarray, gap_thresh: float = BURST_GAP_THRESHOLD_SEC):
    """Return list of (start_idx, end_idx_exclusive) slices for each burst."""
    if len(t) == 0:
        return []
    dt = np.diff(t)
    breaks = np.where(dt > gap_thresh)[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(t)]))
    return list(zip(starts.tolist(), ends.tolist()))


def dejitter_burst_timestamps(
    t: np.ndarray,
    gap_thresh: float = BURST_GAP_THRESHOLD_SEC,
    long_gap_thresh: float = LONG_GAP_THRESHOLD_SEC,
    nominal_dt: float = 0.020,
):
    """Reconstruct uniform within-burst timestamps for FIFO-buffered bursts while respecting long gaps.

    For burst i with k samples ending at flush time t_end_i:
      - If preceded by a routine inter-burst interval (t_end_i - t_end_{i-1} <= long_gap_thresh):
        distribute the k samples uniformly over (t_end_{i-1}, t_end_i] so the last sample sits at t_end_i.
      - If first burst or preceded by a true long dropout (> long_gap_thresh):
        back-space the k samples by nominal_dt ending at t_end_i (clamped >= t_prev_end + 1e-4 if not first),
        leaving the true dropout gap intact (never stretching samples across a real dropout).
    """
    bursts = segment_bursts(t, gap_thresh=gap_thresh)
    t_adj = np.empty_like(t, dtype=np.float64)
    prev_end_t = None
    long_gaps_preserved = 0

    for b_idx, (s, e) in enumerate(bursts):
        k = e - s
        t_end = float(t[e - 1])
        if b_idx == 0:
            # First burst: anchor at t[s]..t[e-1] or nominal spacing backward from t_end?
            # If k samples arrived at start (t[0]=0.0), forward-space by min(nominal_dt, next_gap/k)
            if k == 1:
                t_adj[s] = t_end
            else:
                # Place first sample at t[s] and space by nominal_dt if it fits before next burst
                if len(bursts) > 1:
                    next_start = float(t[bursts[1][0]])
                    avail = max(next_start - float(t[s]), (k - 1) * 1e-3)
                    step = min(nominal_dt, avail / max(k, 1))
                else:
                    step = nominal_dt
                t_adj[s:e] = float(t[s]) + np.arange(k, dtype=np.float64) * step
                t_end = float(t_adj[e - 1])
        else:
            inter_gap = t_end - prev_end_t
            if inter_gap <= long_gap_thresh and inter_gap > 0:
                # Routine buffer flush: k samples acquired uniformly across (prev_end_t, t_end]
                step = inter_gap / k
                t_adj[s:e] = prev_end_t + np.arange(1, k + 1, dtype=np.float64) * step
            else:
                # True long dropout (> 300 ms): preserve dropout gap; back-space k samples at nominal_dt
                long_gaps_preserved += 1
                span = (k - 1) * nominal_dt
                start_here = max(prev_end_t + 1e-3, t_end - span)
                if k == 1:
                    t_adj[s] = t_end
                else:
                    t_adj[s:e] = np.linspace(start_here, t_end, k)
        prev_end_t = float(t_adj[e - 1])

    # Safety assertion: strictly monotonic
    assert np.all(np.diff(t_adj) > 0), "Dejittered timestamps must be strictly increasing!"
    return t_adj, long_gaps_preserved


def resample_linear(t_src: np.ndarray, v_src: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.empty((len(grid), v_src.shape[1]), dtype=np.float64)
    for c in range(v_src.shape[1]):
        out[:, c] = np.interp(grid, t_src, v_src[:, c])
    return out


def resample_pchip(t_src: np.ndarray, v_src: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = np.empty((len(grid), v_src.shape[1]), dtype=np.float64)
    for c in range(v_src.shape[1]):
        pchip = PchipInterpolator(t_src, v_src[:, c], extrapolate=False)
        out[:, c] = pchip(grid)
    # Handle tiny floating-point boundary edges if any
    if np.isnan(out).any():
        lin = resample_linear(t_src, v_src, grid)
        out = np.where(np.isnan(out), lin, out)
    return out


def load_ts_lut() -> dict:
    ts = pd.read_csv(TS_CSV)
    lut = {}
    for _, r in ts.iterrows():
        raw = str(r["filename"]).replace(".csv", "").strip().replace("\\", "/")
        act, base = raw.split("/", 1)
        base = "_".join(base.split("_")[:2])
        lut[(act.strip(), base.strip())] = (float(r["start_time"]), float(r["end_time"]))
    return lut


def pct_summary(arr) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if len(a) == 0:
        return {}
    return {
        "count": int(len(a)),
        "min": round(float(np.min(a)), 5),
        "p5": round(float(np.percentile(a, 5)), 5),
        "p25": round(float(np.percentile(a, 25)), 5),
        "median": round(float(np.median(a)), 5),
        "mean": round(float(np.mean(a)), 5),
        "std": round(float(np.std(a, ddof=1)) if len(a) > 1 else 0.0, 5),
        "p75": round(float(np.percentile(a, 75)), 5),
        "p95": round(float(np.percentile(a, 95)), 5),
        "p99": round(float(np.percentile(a, 99)), 5),
        "max": round(float(np.max(a)), 5),
    }


def main():
    t_wall_start = time.perf_counter()
    vm0 = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    print(f"Starting Phase 2A analysis | Free RAM: {vm0.available/1024**3:.2f} GB | RSS: {proc.memory_info().rss/1024**2:.1f} MB")

    ts_lut = load_ts_lut()
    folders = sorted(p.name for p in DIR_50.iterdir() if p.is_dir())

    # Discover strictly paired (accel, gyro) trials
    paired_trials = []
    for folder in folders:
        files = os.listdir(DIR_50 / folder)
        a_bases = {f[: -len("_accel.csv")] for f in files if f.lower().endswith("_accel.csv") and not f.lower().endswith("_vertical_accel.csv")}
        g_bases = {f[: -len("_gyro.csv")] for f in files if f.lower().endswith("_gyro.csv")}
        assert a_bases == g_bases, f"Mismatch in {folder}: {a_bases ^ g_bases}"
        for b in sorted(a_bases):
            paired_trials.append((folder, b))

    print(f"Verified {len(paired_trials)} strictly paired (accel, gyro) trials across {len(folders)} folders.")

    # Accumulators (lightweight scalars & histograms — no raw waveforms kept in RAM)
    all_dt_a_sample = []
    all_dt_g_sample = []
    burst_lens_a, burst_lens_g = [], []
    inter_gaps_a, inter_gaps_g = [], []
    eff_hz_a, eff_hz_g = [], []
    eff_hz_by_group = {"ADL": [], "Fall": [], "Young": [], "Elderly": []}
    durations = []
    row_diffs = []
    start_diffs, end_diffs, overlap_loss_pcts = [], [], []

    nonmono_details_a, nonmono_details_g = [], []
    dup_details_a, dup_details_g = [], []

    # Empirical burst-buffering test accumulators
    intra_da, inter_da = [], []
    intra_dg, inter_dg = [], []
    intra_jerk_a, inter_jerk_a = [], []

    # Long gap counters
    gap_thresholds = [0.15, 0.20, 0.25, 0.30, 0.50, 1.00]
    gap_counts_a = {str(g): 0 for g in gap_thresholds}
    gap_counts_g = {str(g): 0 for g in gap_thresholds}
    trials_with_gap_a = {str(g): 0 for g in gap_thresholds}
    trials_with_gap_g = {str(g): 0 for g in gap_thresholds}
    extreme_gaps = []  # gaps > 0.30 s

    # Resampling strategy benchmark accumulators
    strat_names = ["A_50Hz_linear", "B_46.4Hz_linear", "C1_50Hz_pchip", "C2_50Hz_dejittered_linear"]
    strat_metrics = {
        s: {
            "cpu_time_sec": 0.0,
            "all_peak_a_rel_err": [],
            "fall_peak_a_rel_err": [],
            "fall_peak_a_abs_err": [],
            "fall_peak_g_rel_err": [],
            "fall_peak_g_abs_err": [],
            "fall_peak_a_time_shift_ms": [],
            "fall_peak_in_annotation": 0,
            "fall_peak_within_0_5s_of_annotation": 0,
            "rms_a_rel_err": [],
            "total_windows_128": 0,
            "fall_windows_128": 0,
        }
        for s in strat_names
    }
    raw_fall_peak_in_annot = 0
    raw_fall_peak_within_0_5s = 0
    raw_fall_peak_offsets = []
    fall_peak_case_records = []  # find illustrative fall trials with large peak attenuation under Strategy A

    # Raw-timestamp sample-skipping check under Strategy A (how many bursts have 0 grid points falling inside?)
    total_bursts_checked = 0
    bursts_completely_skipped_by_50hz = 0

    for idx_t, (folder, base) in enumerate(paired_trials):
        is_fall = folder.upper().startswith("F")
        subj = int(SUBJ_RE.match(base).group(1))
        is_elderly = subj >= 21
        tid = f"{folder}/{base}"

        df_a = pd.read_csv(DIR_50 / folder / f"{base}_accel.csv")
        df_g = pd.read_csv(DIR_50 / folder / f"{base}_gyro.csv")

        ta_raw = df_a["accel_time_list"].to_numpy(dtype=np.float64)
        va_raw = df_a[ACCEL_COLS].to_numpy(dtype=np.float64)
        tg_raw = df_g["gyro_time_list"].to_numpy(dtype=np.float64)
        vg_raw = df_g[GYRO_COLS].to_numpy(dtype=np.float64)

        row_diffs.append(len(ta_raw) - len(tg_raw))

        # Check raw non-monotonicity
        neg_a = np.where(np.diff(ta_raw) < 0)[0]
        if len(neg_a) > 0:
            nonmono_details_a.append({
                "trial": tid, "count": int(len(neg_a)),
                "min_dt_sec": round(float(np.min(np.diff(ta_raw))), 5),
            })
        neg_g = np.where(np.diff(tg_raw) < 0)[0]
        if len(neg_g) > 0:
            nonmono_details_g.append({
                "trial": tid, "count": int(len(neg_g)),
                "min_dt_sec": round(float(np.min(np.diff(tg_raw))), 5),
            })

        # Sort & check duplicates
        ta_s = np.sort(ta_raw)
        tg_s = np.sort(tg_raw)
        da_zero = int(np.sum(np.diff(ta_s) == 0))
        dg_zero = int(np.sum(np.diff(tg_s) == 0))
        if da_zero > 0:
            dup_details_a.append({"trial": tid, "duplicate_pairs": da_zero})
        if dg_zero > 0:
            dup_details_g.append({"trial": tid, "duplicate_pairs": dg_zero})

        # Sanitize (sort + average exact duplicates)
        ta, va = sanitize_stream(ta_raw, va_raw)
        tg, vg = sanitize_stream(tg_raw, vg_raw)

        dta = np.diff(ta)
        dtg = np.diff(tg)
        # Keep representative sample of dt values for exact histogram without blowing RAM
        if idx_t % 3 == 0:
            all_dt_a_sample.extend(dta.tolist())
            all_dt_g_sample.extend(dtg.tolist())

        # Effective Hz per trial
        hz_a = (len(ta) - 1) / (ta[-1] - ta[0])
        hz_g = (len(tg) - 1) / (tg[-1] - tg[0])
        eff_hz_a.append(hz_a)
        eff_hz_g.append(hz_g)
        eff_hz_by_group["Fall" if is_fall else "ADL"].append(hz_a)
        eff_hz_by_group["Elderly" if is_elderly else "Young"].append(hz_a)

        # Burst & gap analysis
        b_a = segment_bursts(ta, BURST_GAP_THRESHOLD_SEC)
        b_g = segment_bursts(tg, BURST_GAP_THRESHOLD_SEC)
        burst_lens_a.extend([e - s for s, e in b_a])
        burst_lens_g.extend([e - s for s, e in b_g])

        gaps_a = dta[dta > BURST_GAP_THRESHOLD_SEC]
        gaps_g = dtg[dtg > BURST_GAP_THRESHOLD_SEC]
        inter_gaps_a.extend(gaps_a.tolist())
        inter_gaps_g.extend(gaps_g.tolist())

        for gthr in gap_thresholds:
            ca = int(np.sum(dta > gthr))
            cg = int(np.sum(dtg > gthr))
            gap_counts_a[str(gthr)] += ca
            gap_counts_g[str(gthr)] += cg
            if ca > 0:
                trials_with_gap_a[str(gthr)] += 1
            if cg > 0:
                trials_with_gap_g[str(gthr)] += 1

        if len(dta) and float(np.max(dta)) > 0.30:
            extreme_gaps.append({"trial": tid, "modality": "accel", "max_gap_sec": round(float(np.max(dta)), 4), "count_gt_300ms": int(np.sum(dta > 0.30))})
        if len(dtg) and float(np.max(dtg)) > 0.30:
            extreme_gaps.append({"trial": tid, "modality": "gyro", "max_gap_sec": round(float(np.max(dtg)), 4), "count_gt_300ms": int(np.sum(dtg > 0.30))})

        # Empirical burst-buffering test: |dA| and |dA/dt| inside bursts (<= 10ms) vs across gaps (> 50ms)
        dva = np.linalg.norm(np.diff(va, axis=0), axis=1)
        dvg = np.linalg.norm(np.diff(vg, axis=0), axis=1)
        m_intra_a = dta <= 0.010
        m_inter_a = dta > 0.050
        m_intra_g = dtg <= 0.010
        m_inter_g = dtg > 0.050
        if np.any(m_intra_a):
            intra_da.append(float(np.median(dva[m_intra_a])))
            intra_jerk_a.append(float(np.median(dva[m_intra_a] / dta[m_intra_a])))
        if np.any(m_inter_a):
            inter_da.append(float(np.median(dva[m_inter_a])))
            inter_jerk_a.append(float(np.median(dva[m_inter_a] / dta[m_inter_a])))
        if np.any(m_intra_g):
            intra_dg.append(float(np.median(dvg[m_intra_g])))
        if np.any(m_inter_g):
            inter_dg.append(float(np.median(dvg[m_inter_g])))

        # Sync metrics
        t0 = max(float(ta[0]), float(tg[0]))
        t1 = min(float(ta[-1]), float(tg[-1]))
        t_union_span = max(float(ta[-1]), float(tg[-1])) - min(float(ta[0]), float(tg[0]))
        dur = t1 - t0
        durations.append(dur)
        start_diffs.append(abs(float(ta[0]) - float(tg[0])))
        end_diffs.append(abs(float(ta[-1]) - float(tg[-1])))
        overlap_loss_pcts.append(100.0 * max(0.0, t_union_span - dur) / max(t_union_span, 1e-9))

        # Raw peaks within overlapping [t0, t1]
        ma_ov = (ta >= t0) & (ta <= t1)
        mg_ov = (tg >= t0) & (tg <= t1)
        raw_mag_a = np.linalg.norm(va[ma_ov], axis=1)
        raw_mag_g = np.linalg.norm(vg[mg_ov], axis=1)
        raw_peak_a = float(np.max(raw_mag_a))
        raw_peak_a_t = float(ta[ma_ov][int(np.argmax(raw_mag_a))])
        raw_peak_g = float(np.max(raw_mag_g))
        raw_rms_a = float(np.sqrt(np.mean(raw_mag_a ** 2)))

        fs, fe = ts_lut.get((folder, base), (None, None))
        if is_fall and fs is not None:
            if fs <= raw_peak_a_t <= fe:
                raw_fall_peak_in_annot += 1
            if (fs - 0.5) <= raw_peak_a_t <= (fe + 0.5):
                raw_fall_peak_within_0_5s += 1
            raw_fall_peak_offsets.append(raw_peak_a_t - fs)

        # Common uniform grids
        grid_50 = np.arange(t0, t1, 1.0 / 50.0)
        grid_464 = np.arange(t0, t1, 1.0 / 46.4)

        # Count how many bursts have ZERO 50 Hz grid points inside [t_burst_start, t_burst_end]
        for s, e in b_a:
            if e - s >= 2:
                total_bursts_checked += 1
                bs, be = float(ta[s]), float(ta[e - 1])
                if not np.any((grid_50 >= bs) & (grid_50 <= be)):
                    bursts_completely_skipped_by_50hz += 1

        # Evaluate all 4 strategies
        # Strategy A: 50 Hz Linear on raw timestamps
        t_s0 = time.perf_counter()
        a_A = resample_linear(ta, va, grid_50)
        g_A = resample_linear(tg, vg, grid_50)
        strat_metrics["A_50Hz_linear"]["cpu_time_sec"] += time.perf_counter() - t_s0

        # Strategy B: 46.4 Hz Linear on raw timestamps
        t_s0 = time.perf_counter()
        a_B = resample_linear(ta, va, grid_464)
        g_B = resample_linear(tg, vg, grid_464)
        strat_metrics["B_46.4Hz_linear"]["cpu_time_sec"] += time.perf_counter() - t_s0

        # Strategy C1: 50 Hz PCHIP on raw timestamps
        t_s0 = time.perf_counter()
        a_C1 = resample_pchip(ta, va, grid_50)
        g_C1 = resample_pchip(tg, vg, grid_50)
        strat_metrics["C1_50Hz_pchip"]["cpu_time_sec"] += time.perf_counter() - t_s0

        # Strategy C2: Gap-aware Burst-Dejittered -> 50 Hz Linear
        t_s0 = time.perf_counter()
        ta_dj, _ = dejitter_burst_timestamps(ta)
        tg_dj, _ = dejitter_burst_timestamps(tg)
        t0_dj = max(float(ta_dj[0]), float(tg_dj[0]))
        t1_dj = min(float(ta_dj[-1]), float(tg_dj[-1]))
        grid_50_dj = np.arange(t0_dj, t1_dj, 1.0 / 50.0)
        a_C2 = resample_linear(ta_dj, va, grid_50_dj)
        g_C2 = resample_linear(tg_dj, vg, grid_50_dj)
        strat_metrics["C2_50Hz_dejittered_linear"]["cpu_time_sec"] += time.perf_counter() - t_s0

        res_map = {
            "A_50Hz_linear": (grid_50, a_A, g_A),
            "B_46.4Hz_linear": (grid_464, a_B, g_B),
            "C1_50Hz_pchip": (grid_50, a_C1, g_C1),
            "C2_50Hz_dejittered_linear": (grid_50_dj, a_C2, g_C2),
        }

        per_trial_peak_a = {}
        for sname, (gr, ar, gr_v) in res_map.items():
            sm = strat_metrics[sname]
            mag_a = np.linalg.norm(ar, axis=1)
            mag_g = np.linalg.norm(gr_v, axis=1)
            pk_a = float(np.max(mag_a))
            pk_a_t = float(gr[int(np.argmax(mag_a))])
            pk_g = float(np.max(mag_g))
            rms_a = float(np.sqrt(np.mean(mag_a ** 2)))
            per_trial_peak_a[sname] = pk_a

            rel_a = (pk_a - raw_peak_a) / max(raw_peak_a, 1e-6)
            rel_g = (pk_g - raw_peak_g) / max(raw_peak_g, 1e-6)
            sm["all_peak_a_rel_err"].append(rel_a)
            sm["rms_a_rel_err"].append((rms_a - raw_rms_a) / max(raw_rms_a, 1e-6))

            if is_fall:
                sm["fall_peak_a_rel_err"].append(rel_a)
                sm["fall_peak_a_abs_err"].append(pk_a - raw_peak_a)
                sm["fall_peak_g_rel_err"].append(rel_g)
                sm["fall_peak_g_abs_err"].append(pk_g - raw_peak_g)
                sm["fall_peak_a_time_shift_ms"].append((pk_a_t - raw_peak_a_t) * 1000.0)
                if fs is not None:
                    if fs <= pk_a_t <= fe:
                        sm["fall_peak_in_annotation"] += 1
                    if (fs - 0.5) <= pk_a_t <= (fe + 0.5):
                        sm["fall_peak_within_0_5s_of_annotation"] += 1

            # Window counts at 128 samples, stride 32, OVERLAP_THRESH=0.30
            for s_idx in range(0, len(gr) - 128 + 1, 32):
                sm["total_windows_128"] += 1
                if is_fall and fs is not None:
                    wt0, wt1 = float(gr[s_idx]), float(gr[s_idx + 127])
                    ov = max(0.0, min(wt1, fe) - max(wt0, fs))
                    if ov / (wt1 - wt0) >= 0.30:
                        sm["fall_windows_128"] += 1

        if is_fall:
            fall_peak_case_records.append({
                "trial": tid,
                "raw_peak_a": round(raw_peak_a, 3),
                "A_peak_a": round(per_trial_peak_a["A_50Hz_linear"], 3),
                "B_peak_a": round(per_trial_peak_a["B_46.4Hz_linear"], 3),
                "C1_peak_a": round(per_trial_peak_a["C1_50Hz_pchip"], 3),
                "C2_peak_a": round(per_trial_peak_a["C2_50Hz_dejittered_linear"], 3),
                "A_attenuation_pct": round(100.0 * (per_trial_peak_a["A_50Hz_linear"] - raw_peak_a) / max(raw_peak_a, 1e-6), 2),
                "C2_attenuation_pct": round(100.0 * (per_trial_peak_a["C2_50Hz_dejittered_linear"] - raw_peak_a) / max(raw_peak_a, 1e-6), 2),
            })

    # Summarize strategy benchmarks
    strat_summary = {}
    for sname, sm in strat_metrics.items():
        fa_rel = np.asarray(sm["fall_peak_a_rel_err"]) * 100.0
        fg_rel = np.asarray(sm["fall_peak_g_rel_err"]) * 100.0
        t_shift = np.asarray(sm["fall_peak_a_time_shift_ms"])
        strat_summary[sname] = {
            "cpu_time_all_969_trials_sec": round(sm["cpu_time_sec"], 3),
            "fall_peak_a_pct_err": pct_summary(fa_rel),
            "fall_peak_a_drop_gt_10pct_trials": int(np.sum(fa_rel < -10.0)),
            "fall_peak_a_drop_gt_20pct_trials": int(np.sum(fa_rel < -20.0)),
            "fall_peak_a_abs_err_ms2": pct_summary(sm["fall_peak_a_abs_err"]),
            "fall_peak_g_pct_err": pct_summary(fg_rel),
            "fall_peak_g_drop_gt_10pct_trials": int(np.sum(fg_rel < -10.0)),
            "fall_peak_g_drop_gt_20pct_trials": int(np.sum(fg_rel < -20.0)),
            "fall_peak_a_time_shift_ms": pct_summary(t_shift),
            "fall_peak_in_annotation_count": sm["fall_peak_in_annotation"],
            "fall_peak_within_0_5s_count": sm["fall_peak_within_0_5s_of_annotation"],
            "rms_a_pct_err": pct_summary(np.asarray(sm["rms_a_rel_err"]) * 100.0),
            "total_windows_128": sm["total_windows_128"],
            "fall_windows_128": sm["fall_windows_128"],
            "fall_window_pct": round(100.0 * sm["fall_windows_128"] / max(sm["total_windows_128"], 1), 2),
        }

    fall_peak_case_records.sort(key=lambda r: r["A_attenuation_pct"])

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t_wall_start, 2),
        "ram_peak_rss_mb": round(proc.memory_info().rss / 1024**2, 1),
        "n_paired_trials": len(paired_trials),
        "task1_raw_timestamps": {
            "dt_accel_sec_sampled_1_in_3_trials": pct_summary(all_dt_a_sample),
            "dt_gyro_sec_sampled_1_in_3_trials": pct_summary(all_dt_g_sample),
            "effective_hz_accel": pct_summary(eff_hz_a),
            "effective_hz_gyro": pct_summary(eff_hz_g),
            "effective_hz_by_cohort": {k: pct_summary(v) for k, v in eff_hz_by_group.items()},
            "burst_length_samples_accel": pct_summary(burst_lens_a),
            "burst_length_samples_gyro": pct_summary(burst_lens_g),
            "inter_burst_gap_sec_accel": pct_summary(inter_gaps_a),
            "inter_burst_gap_sec_gyro": pct_summary(inter_gaps_g),
            "recording_duration_sec": pct_summary(durations),
            "non_monotonic_accel_count": len(nonmono_details_a),
            "non_monotonic_gyro_count": len(nonmono_details_g),
            "non_monotonic_accel_samples": nonmono_details_a[:10],
            "non_monotonic_gyro_samples": nonmono_details_g[:10],
            "duplicate_accel_count": len(dup_details_a),
            "duplicate_gyro_count": len(dup_details_g),
            "duplicate_gyro_all": dup_details_g,
            "long_gap_event_counts_accel": gap_counts_a,
            "long_gap_event_counts_gyro": gap_counts_g,
            "trials_with_gap_accel": trials_with_gap_a,
            "trials_with_gap_gyro": trials_with_gap_g,
            "extreme_gaps_gt_300ms": extreme_gaps,
        },
        "task2_empirical_burst_evidence": {
            "intra_burst_dt_le_10ms_median_dA_ms2": pct_summary(intra_da),
            "inter_burst_dt_gt_50ms_median_dA_ms2": pct_summary(inter_da),
            "intra_burst_dt_le_10ms_median_dG_rads": pct_summary(intra_dg),
            "inter_burst_dt_gt_50ms_median_dG_rads": pct_summary(inter_dg),
            "intra_burst_apparent_jerk_ms3": pct_summary(intra_jerk_a),
            "inter_burst_apparent_jerk_ms3": pct_summary(inter_jerk_a),
            "apparent_jerk_ratio_intra_over_inter": round(float(np.median(intra_jerk_a) / max(np.median(inter_jerk_a), 1e-6)), 1),
            "total_multiframe_bursts_checked": total_bursts_checked,
            "bursts_completely_skipped_by_50hz_grid": bursts_completely_skipped_by_50hz,
            "pct_bursts_skipped_by_raw_50hz_grid": round(100.0 * bursts_completely_skipped_by_50hz / max(total_bursts_checked, 1), 2),
        },
        "task3_synchronization": {
            "row_count_diff_accel_minus_gyro": pct_summary(row_diffs),
            "trials_with_unequal_row_counts": int(np.sum(np.asarray(row_diffs) != 0)),
            "start_time_diff_sec": pct_summary(start_diffs),
            "end_time_diff_sec": pct_summary(end_diffs),
            "overlap_loss_pct": pct_summary(overlap_loss_pcts),
        },
        "task4_resampling_comparison": strat_summary,
        "task7_annotation_alignment": {
            "total_fall_trials": 350,
            "raw_peak_inside_annotation": raw_fall_peak_in_annot,
            "raw_peak_within_0_5s_of_annotation": raw_fall_peak_within_0_5s,
            "raw_peak_offset_from_fall_start_sec": pct_summary(raw_fall_peak_offsets),
        },
        "worst_strategy_A_fall_peak_attenuations": fall_peak_case_records[:15],
    }

    out_path = REPORT_DIR / "phase2a_temporal_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== Phase 2A Analysis Finished in {out['wall_time_sec']}s (RSS {out['ram_peak_rss_mb']} MB) ===")
    print(f"Effective Hz (accel): median={out['task1_raw_timestamps']['effective_hz_accel']['median']}, "
          f"mean={out['task1_raw_timestamps']['effective_hz_accel']['mean']}, "
          f"range=[{out['task1_raw_timestamps']['effective_hz_accel']['min']}, {out['task1_raw_timestamps']['effective_hz_accel']['max']}]")
    print(f"Burst length (accel): median={out['task1_raw_timestamps']['burst_length_samples_accel']['median']} samples, "
          f"p95={out['task1_raw_timestamps']['burst_length_samples_accel']['p95']}, max={out['task1_raw_timestamps']['burst_length_samples_accel']['max']}")
    print(f"Inter-burst gap (accel): median={out['task1_raw_timestamps']['inter_burst_gap_sec_accel']['median']*1000:.1f} ms, "
          f"p95={out['task1_raw_timestamps']['inter_burst_gap_sec_accel']['p95']*1000:.1f} ms, "
          f"max={out['task1_raw_timestamps']['inter_burst_gap_sec_accel']['max']*1000:.1f} ms")
    print(f"Long gaps >300ms: accel={gap_counts_a['0.3']} events ({trials_with_gap_a['0.3']} trials), "
          f"gyro={gap_counts_g['0.3']} events ({trials_with_gap_g['0.3']} trials)")
    print(f"Burst buffering test: intra |dA|={out['task2_empirical_burst_evidence']['intra_burst_dt_le_10ms_median_dA_ms2']['median']:.3f} vs "
          f"inter |dA|={out['task2_empirical_burst_evidence']['inter_burst_dt_gt_50ms_median_dA_ms2']['median']:.3f} m/s^2 | "
          f"Apparent jerk ratio={out['task2_empirical_burst_evidence']['apparent_jerk_ratio_intra_over_inter']}x!")
    print(f"Bursts completely skipped by raw 50Hz grid: {out['task2_empirical_burst_evidence']['pct_bursts_skipped_by_raw_50hz_grid']}%")
    print(f"Unequal accel/gyro row counts: {out['task3_synchronization']['trials_with_unequal_row_counts']}/969 trials")
    print("\n--- Fall Impact Peak |A| Attenuation Across 350 Fall Trials ---")
    for sname, s in strat_summary.items():
        print(f"  {sname:26s} | median_err={s['fall_peak_a_pct_err']['median']:+6.2f}% | p5_err={s['fall_peak_a_pct_err']['p5']:+6.2f}% | "
              f"drop>10%={s['fall_peak_a_drop_gt_10pct_trials']:3d}/350 | drop>20%={s['fall_peak_a_drop_gt_20pct_trials']:3d}/350 | "
              f"time_shift_med={s['fall_peak_a_time_shift_ms']['median']:+6.1f}ms | win={s['total_windows_128']} (falls={s['fall_windows_128']})")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
