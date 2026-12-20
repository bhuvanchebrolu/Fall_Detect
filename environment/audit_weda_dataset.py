"""Memory-efficient WEDA-FALL 50Hz file-pairing and dataset-integrity auditor.

Streams one CSV at a time (never loads the entire dataset into RAM) and verifies:
  1. Available RAM before/after inspection.
  2. Exact filename taxonomy (accel vs vertical_accel vs gyro vs orientation vs other).
  3. Whether CSV columns hold scalar floats or serialized arrays/lists.
  4. Standard accel <-> gyro pairing and unmatched files.
  5. Timestamp alignment, monotonicity, duplicates, NaNs, gaps, and actual sampling rate (Hz).
  6. vertical_accel and orientation modality structure and columns.
  7. fall_timestamps.csv mapping to F01..F08 recordings, duplicates, invalid/out-of-bounds intervals.
  8. Exact trial-by-trial parseability, subject ID distribution, and window counts (matching 128/32/50Hz).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(r"D:\Fall_Detection_Latest")
DATASET_ROOT = PROJECT_ROOT / "data" / "weda-dataset" / "dataset"
DIR_50 = DATASET_ROOT / "50Hz"
TS_CSV = DATASET_ROOT / "fall_timestamps.csv"
REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ACCEL_COLS = ["accel_x_list", "accel_y_list", "accel_z_list"]
GYRO_COLS = ["gyro_x_list", "gyro_y_list", "gyro_z_list"]
SUBJ_RE = re.compile(r"^U(\d+)_R(\d+)$", re.IGNORECASE)

# Suffix classification order matters: check _vertical_accel.csv BEFORE _accel.csv!
SUFFIX_RULES = [
    ("vertical_accel", "_vertical_accel.csv"),
    ("accel", "_accel.csv"),
    ("gyro", "_gyro.csv"),
    ("orientation", "_orientation.csv"),
]


def classify_filename(fname: str):
    low = fname.lower()
    for mod, suf in SUFFIX_RULES:
        if low.endswith(suf):
            base = fname[: -len(suf)]
            return mod, base
    return "other", fname


def inspect_value_format(series: pd.Series) -> dict:
    non_null = series.dropna()
    sample_vals = non_null.head(3).tolist()
    dtype_str = str(series.dtype)
    looks_like_list = False
    if series.dtype == object or dtype_str == "string" or dtype_str == "str":
        for v in sample_vals:
            s = str(v).strip()
            if s.startswith("[") or "," in s:
                looks_like_list = True
    return {
        "dtype": dtype_str,
        "looks_like_serialized_list": looks_like_list,
        "sample_values": [repr(v) for v in sample_vals],
    }


def main():
    vm_start = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    ram_before = {
        "system_total_gb": round(vm_start.total / 1024**3, 2),
        "system_available_gb": round(vm_start.available / 1024**3, 2),
        "system_used_pct": vm_start.percent,
        "process_rss_mb": round(proc.memory_info().rss / 1024**2, 1),
    }

    assert DIR_50.is_dir(), f"Missing 50Hz dir: {DIR_50}"
    assert TS_CSV.is_file(), f"Missing fall_timestamps.csv: {TS_CSV}"

    folders = sorted(p.name for p in DIR_50.iterdir() if p.is_dir())
    adl_folders = [f for f in folders if f.upper().startswith("D")]
    fall_folders = [f for f in folders if f.upper().startswith("F")]

    # 1. File taxonomy & pairing across all 19 folders
    mod_counts = Counter()
    folder_mod_counts = {}
    trials_by_key = defaultdict(set)  # (folder, base) -> set of modalities
    unexpected_files = []
    invalid_base_names = []

    for folder in folders:
        f_counts = Counter()
        for p in sorted((DIR_50 / folder).iterdir()):
            if not p.is_file():
                continue
            mod, base = classify_filename(p.name)
            mod_counts[mod] += 1
            f_counts[mod] += 1
            if mod == "other":
                unexpected_files.append(f"{folder}/{p.name}")
            else:
                trials_by_key[(folder, base)].add(mod)
                if not SUBJ_RE.match(base):
                    invalid_base_names.append(f"{folder}/{p.name} (base={base})")
        folder_mod_counts[folder] = dict(f_counts)

    # Pairing analysis (strictly standard 'accel' + 'gyro')
    paired_keys = []
    accel_only_keys = []
    gyro_only_keys = []
    other_unpaired_keys = []  # e.g. vertical_accel or orientation without standard accel+gyro

    for key in sorted(trials_by_key.keys()):
        mods = trials_by_key[key]
        has_a = "accel" in mods
        has_g = "gyro" in mods
        if has_a and has_g:
            paired_keys.append(key)
        elif has_a and not has_g:
            accel_only_keys.append((key, sorted(mods)))
        elif has_g and not has_a:
            gyro_only_keys.append((key, sorted(mods)))
        else:
            other_unpaired_keys.append((key, sorted(mods)))

    # Inspect sample CSV structure & formats for each modality
    modality_samples = {}
    for mod, suf in SUFFIX_RULES:
        sample_path = None
        for folder, base in paired_keys:
            cand = DIR_50 / folder / f"{base}{suf}"
            if cand.is_file():
                sample_path = cand
                break
        if sample_path is not None:
            df_s = pd.read_csv(sample_path, nrows=5)
            modality_samples[mod] = {
                "sample_file": str(sample_path.relative_to(DATASET_ROOT)),
                "columns": df_s.columns.tolist(),
                "column_formats": {c: inspect_value_format(df_s[c]) for c in df_s.columns},
            }

    # 2. Inspect fall_timestamps.csv thoroughly
    ts_df = pd.read_csv(TS_CSV)
    ts_raw_rows = len(ts_df)
    ts_entries_list = []
    ts_key_counts = Counter()
    ts_invalid_rows = []
    ts_lut = {}

    for idx, r in ts_df.iterrows():
        raw_fn = str(r["filename"]).strip()
        cleaned = raw_fn.replace(".csv", "").replace("\\", "/")
        if "/" not in cleaned:
            ts_invalid_rows.append({"row": int(idx), "reason": "no_slash", "raw": raw_fn})
            continue
        act, base_part = cleaned.split("/", 1)
        base = "_".join(base_part.split("_")[:2])
        key = (act.strip(), base.strip())
        ts_key_counts[key] += 1
        try:
            fs = float(r["start_time"])
            fe = float(r["end_time"])
        except Exception:
            ts_invalid_rows.append({"row": int(idx), "reason": "non_numeric_time", "key": key})
            continue
        if not (math.isfinite(fs) and math.isfinite(fe)):
            ts_invalid_rows.append({"row": int(idx), "reason": "non_finite_time", "key": key, "fs": fs, "fe": fe})
            continue
        if fe <= fs:
            ts_invalid_rows.append({"row": int(idx), "reason": "end_le_start", "key": key, "fs": fs, "fe": fe})
            continue
        ts_entries_list.append({"row": int(idx), "key": key, "raw_filename": raw_fn, "start": fs, "end": fe})
        ts_lut[key] = (fs, fe)

    ts_duplicate_keys = {f"{k[0]}/{k[1]}": v for k, v in ts_key_counts.items() if v > 1}
    paired_set = set(paired_keys)
    paired_fall_keys = {k for k in paired_keys if k[0].upper().startswith("F")}
    ts_keys = set(ts_lut.keys())

    ts_orphan_annotations = sorted(f"{k[0]}/{k[1]}" for k in (ts_keys - paired_set))
    fall_trials_missing_ts = sorted(f"{k[0]}/{k[1]}" for k in (paired_fall_keys - ts_keys))
    ts_on_adl_folders = sorted(f"{k[0]}/{k[1]}" for k in ts_keys if not k[0].upper().startswith("F"))

    # 3. Stream-audit EVERY paired (accel + gyro) trial
    parse_errors = []
    short_trials_lt_256s = []
    nan_trials = []
    non_monotonic_a = []
    non_monotonic_g = []
    dup_ts_a = []
    dup_ts_g = []
    large_gap_a = []  # dt > 0.1s (5x nominal 0.02s)
    large_gap_g = []
    ts_start_diffs = []
    ts_end_diffs = []
    overlap_durations = []
    median_hz_a = []
    median_hz_g = []
    mean_hz_a = []
    mean_hz_g = []
    all_dt_a_p95 = []
    all_dt_g_p95 = []
    ts_out_of_bounds = []
    fall_trials_zero_pos_win = []

    accel_ranges = {"min": [math.inf] * 3, "max": [-math.inf] * 3}
    gyro_ranges = {"min": [math.inf] * 3, "max": [-math.inf] * 3}
    mag_a_rest_medians = []
    mag_g_medians = []

    subj_stats = defaultdict(lambda: {
        "adl_trials": 0, "fall_trials": 0, "adl_windows": 0, "fall_windows": 0,
        "pure_adl_windows": 0, "fall_boundary_windows": 0, "adl_dur_sec": 0.0, "fall_dur_sec": 0.0
    })

    total_windows = 0
    total_fall_windows = 0
    total_adl_windows = 0

    for folder, base in paired_keys:
        a_path = DIR_50 / folder / f"{base}_accel.csv"
        g_path = DIR_50 / folder / f"{base}_gyro.csv"
        tid = f"{folder}/{base}"
        is_fall = folder.upper().startswith("F")
        m_sub = SUBJ_RE.match(base)
        subj_id = int(m_sub.group(1)) if m_sub else -1

        try:
            a = pd.read_csv(a_path)
            g = pd.read_csv(g_path)
        except Exception as exc:
            parse_errors.append({"trial": tid, "error": str(exc)})
            continue

        req_a = ["accel_time_list"] + ACCEL_COLS
        req_g = ["gyro_time_list"] + GYRO_COLS
        if not all(c in a.columns for c in req_a) or not all(c in g.columns for c in req_g):
            parse_errors.append({"trial": tid, "error": f"missing_columns a={a.columns.tolist()} g={g.columns.tolist()}"})
            continue

        if a[req_a].isna().any().any() or g[req_g].isna().any().any():
            nan_trials.append(tid)

        ta_raw = a["accel_time_list"].to_numpy(dtype=np.float64)
        tg_raw = g["gyro_time_list"].to_numpy(dtype=np.float64)

        if np.any(np.diff(ta_raw) < 0):
            non_monotonic_a.append(tid)
        if np.any(np.diff(tg_raw) < 0):
            non_monotonic_g.append(tid)

        a = a.sort_values("accel_time_list")
        g = g.sort_values("gyro_time_list")
        ta = a["accel_time_list"].to_numpy(dtype=np.float64)
        tg = g["gyro_time_list"].to_numpy(dtype=np.float64)

        dta = np.diff(ta)
        dtg = np.diff(tg)
        if np.any(dta == 0):
            dup_ts_a.append((tid, int(np.sum(dta == 0))))
        if np.any(dtg == 0):
            dup_ts_g.append((tid, int(np.sum(dtg == 0))))

        dta_pos = dta[dta > 0]
        dtg_pos = dtg[dtg > 0]
        if len(dta_pos):
            median_hz_a.append(float(1.0 / np.median(dta_pos)))
            mean_hz_a.append(float(1.0 / np.mean(dta_pos)))
            all_dt_a_p95.append(float(np.percentile(dta_pos, 95)))
            if float(np.max(dta_pos)) > 0.1:
                large_gap_a.append((tid, round(float(np.max(dta_pos)), 4)))
        if len(dtg_pos):
            median_hz_g.append(float(1.0 / np.median(dtg_pos)))
            mean_hz_g.append(float(1.0 / np.mean(dtg_pos)))
            all_dt_g_p95.append(float(np.percentile(dtg_pos, 95)))
            if float(np.max(dtg_pos)) > 0.1:
                large_gap_g.append((tid, round(float(np.max(dtg_pos)), 4)))

        ts_start_diffs.append(float(abs(ta[0] - tg[0])))
        ts_end_diffs.append(float(abs(ta[-1] - tg[-1])))
        t0, t1 = max(ta[0], tg[0]), min(ta[-1], tg[-1])
        dur = float(t1 - t0)
        overlap_durations.append(dur)

        # Value range checks (units verification: m/s^2 vs g, rad/s vs deg/s)
        av = a[ACCEL_COLS].to_numpy(dtype=np.float64)
        gv = g[GYRO_COLS].to_numpy(dtype=np.float64)
        for ci in range(3):
            accel_ranges["min"][ci] = min(accel_ranges["min"][ci], float(np.nanmin(av[:, ci])))
            accel_ranges["max"][ci] = max(accel_ranges["max"][ci], float(np.nanmax(av[:, ci])))
            gyro_ranges["min"][ci] = min(gyro_ranges["min"][ci], float(np.nanmin(gv[:, ci])))
            gyro_ranges["max"][ci] = max(gyro_ranges["max"][ci], float(np.nanmax(gv[:, ci])))
        mag_a_rest_medians.append(float(np.median(np.linalg.norm(av, axis=1))))
        mag_g_medians.append(float(np.median(np.linalg.norm(gv, axis=1))))

        # Check fall_timestamps bounds relative to trial [t0, t1]
        fs, fe = ts_lut.get((folder, base), (None, None))
        if is_fall and fs is not None:
            if fs < t0 - 0.5 or fe > t1 + 0.5 or fe <= t0 or fs >= t1:
                ts_out_of_bounds.append({
                    "trial": tid, "t0": round(t0, 3), "t1": round(t1, 3),
                    "fall_start": fs, "fall_end": fe,
                })

        if dur < 128.0 / 50.0:
            short_trials_lt_256s.append({"trial": tid, "duration_sec": round(dur, 3)})
            continue

        # Exact window count & labeling check (matches notebook make_windows)
        grid = np.arange(t0, t1, 1.0 / 50.0)
        n_samples = len(grid)
        if n_samples < 128:
            short_trials_lt_256s.append({"trial": tid, "duration_sec": round(dur, 3), "n_samples": n_samples})
            continue

        n_win_fall = 0
        n_win_adl = 0
        for s_idx in range(0, n_samples - 128 + 1, 32):
            wt0, wt1 = grid[s_idx], grid[s_idx + 127]
            if is_fall and fs is not None:
                ov = max(0.0, min(wt1, fe) - max(wt0, fs))
                lbl = int(ov / (wt1 - wt0) >= 0.30)
            else:
                lbl = int(is_fall)
            if lbl == 1:
                n_win_fall += 1
            else:
                n_win_adl += 1

        if is_fall and n_win_fall == 0:
            fall_trials_zero_pos_win.append({"trial": tid, "t0": round(t0, 2), "t1": round(t1, 2), "fs": fs, "fe": fe})

        total_windows += n_win_fall + n_win_adl
        total_fall_windows += n_win_fall
        total_adl_windows += n_win_adl

        st = subj_stats[subj_id]
        if is_fall:
            st["fall_trials"] += 1
            st["fall_dur_sec"] += dur
            st["fall_windows"] += n_win_fall
            st["adl_windows"] += n_win_adl
            st["fall_boundary_windows"] += n_win_adl
        else:
            st["adl_trials"] += 1
            st["adl_dur_sec"] += dur
            st["adl_windows"] += n_win_adl
            st["pure_adl_windows"] += n_win_adl

    # Check whether any modality files exist for vertical_accel or orientation without accel+gyro
    vert_count = mod_counts["vertical_accel"]
    std_accel_count = mod_counts["accel"]
    gyro_count = mod_counts["gyro"]
    orient_count = mod_counts["orientation"]

    vm_end = psutil.virtual_memory()
    ram_after = {
        "system_available_gb": round(vm_end.available / 1024**3, 2),
        "system_used_pct": vm_end.percent,
        "process_rss_mb": round(proc.memory_info().rss / 1024**2, 1),
    }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(DATASET_ROOT),
        "ram_before": ram_before,
        "ram_after": ram_after,
        "folders": {"total": len(folders), "adl": adl_folders, "fall": fall_folders},
        "file_counts_by_modality": dict(mod_counts),
        "folder_modality_counts": folder_mod_counts,
        "unexpected_files": unexpected_files,
        "invalid_base_names": invalid_base_names,
        "pairing": {
            "total_unique_trial_keys": len(trials_by_key),
            "valid_accel_gyro_pairs": len(paired_keys),
            "accel_without_gyro": [{"trial": f"{k[0]}/{k[1]}", "modalities": m} for k, m in accel_only_keys],
            "gyro_without_accel": [{"trial": f"{k[0]}/{k[1]}", "modalities": m} for k, m in gyro_only_keys],
            "other_unpaired": [{"trial": f"{k[0]}/{k[1]}", "modalities": m} for k, m in other_unpaired_keys],
        },
        "modality_samples": modality_samples,
        "annotations": {
            "raw_rows": ts_raw_rows,
            "valid_parsed": len(ts_entries_list),
            "unique_keys": len(ts_lut),
            "duplicate_keys": ts_duplicate_keys,
            "invalid_rows": ts_invalid_rows,
            "orphan_annotations_no_paired_recording": ts_orphan_annotations,
            "paired_fall_trials_missing_annotation": fall_trials_missing_ts,
            "annotations_pointing_to_adl_folders": ts_on_adl_folders,
            "annotations_out_of_trial_bounds": ts_out_of_bounds,
            "fall_trials_producing_zero_pos_windows": fall_trials_zero_pos_win,
        },
        "signal_and_timestamp_quality": {
            "parse_errors": parse_errors,
            "nan_trials": nan_trials,
            "non_monotonic_accel_trials": len(non_monotonic_a),
            "non_monotonic_gyro_trials": len(non_monotonic_g),
            "dup_timestamp_accel_trials": len(dup_ts_a),
            "dup_timestamp_gyro_trials": len(dup_ts_g),
            "large_gap_gt_100ms_accel_trials": len(large_gap_a),
            "large_gap_gt_100ms_gyro_trials": len(large_gap_g),
            "sample_large_gaps_accel": large_gap_a[:10],
            "sample_large_gaps_gyro": large_gap_g[:10],
            "short_trials_lt_2_56s": short_trials_lt_256s,
            "start_time_diff_sec": {
                "median": round(float(np.median(ts_start_diffs)), 4),
                "p95": round(float(np.percentile(ts_start_diffs, 95)), 4),
                "max": round(float(np.max(ts_start_diffs)), 4),
            },
            "end_time_diff_sec": {
                "median": round(float(np.median(ts_end_diffs)), 4),
                "p95": round(float(np.percentile(ts_end_diffs, 95)), 4),
                "max": round(float(np.max(ts_end_diffs)), 4),
            },
            "overlap_duration_sec": {
                "min": round(float(np.min(overlap_durations)), 3),
                "median": round(float(np.median(overlap_durations)), 3),
                "max": round(float(np.max(overlap_durations)), 3),
            },
            "sampling_rate_accel_hz": {
                "median_of_trial_medians": round(float(np.median(median_hz_a)), 2),
                "min_trial_median": round(float(np.min(median_hz_a)), 2),
                "max_trial_median": round(float(np.max(median_hz_a)), 2),
                "mean_of_trial_means": round(float(np.mean(mean_hz_a)), 2),
                "p95_dt_ms_median": round(float(np.median(all_dt_a_p95) * 1000.0), 2),
            },
            "sampling_rate_gyro_hz": {
                "median_of_trial_medians": round(float(np.median(median_hz_g)), 2),
                "min_trial_median": round(float(np.min(median_hz_g)), 2),
                "max_trial_median": round(float(np.max(median_hz_g)), 2),
                "mean_of_trial_means": round(float(np.mean(mean_hz_g)), 2),
                "p95_dt_ms_median": round(float(np.median(all_dt_g_p95) * 1000.0), 2),
            },
            "accel_value_range": {
                "min_xyz": [round(v, 3) for v in accel_ranges["min"]],
                "max_xyz": [round(v, 3) for v in accel_ranges["max"]],
                "median_trial_magnitude_A": round(float(np.median(mag_a_rest_medians)), 3),
            },
            "gyro_value_range": {
                "min_xyz": [round(v, 3) for v in gyro_ranges["min"]],
                "max_xyz": [round(v, 3) for v in gyro_ranges["max"]],
                "median_trial_magnitude_G": round(float(np.median(mag_g_medians)), 3),
            },
        },
        "window_projection": {
            "total_windows": total_windows,
            "fall_windows": total_fall_windows,
            "adl_windows": total_adl_windows,
            "fall_pct": round(100.0 * total_fall_windows / max(total_windows, 1), 2),
            "unique_subjects": len(subj_stats),
            "fall_plus_adl_subjects": sorted(s for s, d in subj_stats.items() if d["fall_windows"] > 0),
            "adl_only_subjects": sorted(s for s, d in subj_stats.items() if d["fall_windows"] == 0),
            "per_subject": {str(s): {k: (round(v, 2) if isinstance(v, float) else v) for k, v in subj_stats[s].items()} for s in sorted(subj_stats)},
        },
    }

    json_path = REPORT_DIR / "weda_dataset_integrity_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print crisp console summary
    print("=== WEDA-FALL 50Hz Integrity Audit Complete ===")
    print(f"RAM before: {ram_before['system_available_gb']} GB free (proc {ram_before['process_rss_mb']} MB) | "
          f"RAM after: {ram_after['system_available_gb']} GB free (proc {ram_after['process_rss_mb']} MB)")
    print(f"Modalities: accel={std_accel_count}, vertical_accel={vert_count}, gyro={gyro_count}, orientation={orient_count}, other={mod_counts['other']}")
    print(f"Pairing   : valid_pairs={len(paired_keys)}, accel_only={len(accel_only_keys)}, gyro_only={len(gyro_only_keys)}, other_unpaired={len(other_unpaired_keys)}")
    print(f"Timestamps: rows={ts_raw_rows}, valid={len(ts_entries_list)}, dups={len(ts_duplicate_keys)}, invalid={len(ts_invalid_rows)}, "
          f"orphan_ts={len(ts_orphan_annotations)}, fall_missing_ts={len(fall_trials_missing_ts)}, out_of_bounds={len(ts_out_of_bounds)}")
    print(f"Quality   : parse_err={len(parse_errors)}, nans={len(nan_trials)}, short<2.56s={len(short_trials_lt_256s)}, "
          f"non_mono(a/g)={len(non_monotonic_a)}/{len(non_monotonic_g)}, dup_ts(a/g)={len(dup_ts_a)}/{len(dup_ts_g)}, "
          f"gap>100ms(a/g)={len(large_gap_a)}/{len(large_gap_g)}")
    print(f"Rate (Hz) : accel median={summary['signal_and_timestamp_quality']['sampling_rate_accel_hz']['median_of_trial_medians']} Hz "
          f"(range {summary['signal_and_timestamp_quality']['sampling_rate_accel_hz']['min_trial_median']}–{summary['signal_and_timestamp_quality']['sampling_rate_accel_hz']['max_trial_median']}), "
          f"gyro median={summary['signal_and_timestamp_quality']['sampling_rate_gyro_hz']['median_of_trial_medians']} Hz "
          f"(range {summary['signal_and_timestamp_quality']['sampling_rate_gyro_hz']['min_trial_median']}–{summary['signal_and_timestamp_quality']['sampling_rate_gyro_hz']['max_trial_median']})")
    print(f"Units chk : median |A|={summary['signal_and_timestamp_quality']['accel_value_range']['median_trial_magnitude_A']} (expect ~9.8 m/s^2), "
          f"median |G|={summary['signal_and_timestamp_quality']['gyro_value_range']['median_trial_magnitude_G']}")
    print(f"Windows   : total={total_windows} (falls={total_fall_windows} [{summary['window_projection']['fall_pct']}%], adls={total_adl_windows})")
    print(f"Subjects  : {len(subj_stats)} total -> {len(summary['window_projection']['fall_plus_adl_subjects'])} Fall+ADL, "
          f"{len(summary['window_projection']['adl_only_subjects'])} ADL-only")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()
