"""Phase 2B — Controlled Local Validation Runner: Strategy A vs. Strategy C2.

Strictly controlled head-to-head comparison using:
  - Identical frozen nested subject-level splits (StratifiedGroupKFold outer & inner)
  - Identical original 1D-CNN architecture (29,185 params), optimizer, loss, augmentation, seeds
  - Separate preprocessing pipelines (A: sanitized raw-ts 50Hz linear; C2: gap-aware burst-dejittered 50Hz linear)
  - Conservative CPU threading (default 6 intra / 1 inter) + Windows BELOW_NORMAL process priority
    so the laptop stays smooth and responsive with zero UI hangs
  - Pre-allocated in-place normalization & per-epoch RAM/CPU monitoring with low-memory safety abort
  - Atomic per-fold checkpointing with fold-inclusive SHA-256 config fingerprints for safe resumption

Modes:
  python environment/phase2b_runner.py --mode preflight
  python environment/phase2b_runner.py --mode compare-prep
  python environment/phase2b_runner.py --mode run --strategy strategy_a --folds 1
  python environment/phase2b_runner.py --mode aggregate
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore", category=UserWarning, module="keras")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"
REPORT_DIR = PROJECT_ROOT / "reports"
EXP_ROOT = PROJECT_ROOT / "fall_detection_experiments" / "experiments" / "phase2b"
SHARED_FOLDS_PATH = EXP_ROOT / "shared_subject_folds.json"
LOCAL_ZIP_PATH = EXP_ROOT / "phase2b_local_outputs.zip"

ACCEL_COLS = ["accel_x_list", "accel_y_list", "accel_z_list"]
GYRO_COLS = ["gyro_x_list", "gyro_y_list", "gyro_z_list"]
SIGNAL_COLS = ACCEL_COLS + GYRO_COLS + ["A", "G"]
SUBJ_RE = re.compile(r"^U(\d+)_R(\d+)$", re.IGNORECASE)
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)

# Safety floor: abort cleanly if system free RAM drops below this AND usage > 98%
MIN_SAFE_FREE_RAM_GB = 0.25


# ============================================================================
# 1. SYSTEM RESPONSIVENESS, CPU THREADING & REPRODUCIBILITY
# ============================================================================
def configure_safe_local_cpu(intra_threads: int = 6, inter_threads: int = 1, below_normal: bool = True) -> dict:
    """Configure conservative CPU thread caps and BELOW_NORMAL priority so Windows never hangs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = str(intra_threads)
    os.environ["TF_NUM_INTRAOP_THREADS"] = str(intra_threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = str(inter_threads)

    prio_applied = "default"
    if below_normal and os.name == "nt":
        try:
            proc = psutil.Process(os.getpid())
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            prio_applied = "BELOW_NORMAL_PRIORITY_CLASS"
        except Exception as exc:
            prio_applied = f"unchanged ({exc})"

    import tensorflow as tf

    tf_thread_note = "configured"
    try:
        tf.config.threading.set_intra_op_parallelism_threads(int(intra_threads))
        tf.config.threading.set_inter_op_parallelism_threads(int(inter_threads))
    except RuntimeError as exc:
        tf_thread_note = f"already_initialized ({exc})"

    return {
        "intra_op_threads": int(intra_threads),
        "inter_op_threads": int(inter_threads),
        "process_priority": prio_applied,
        "tf_thread_status": tf_thread_note,
    }


def set_all_seeds(seed: int, enable_tf_det: bool = True) -> dict:
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf_det = False
    note = "disabled"
    if enable_tf_det:
        try:
            tf.config.experimental.enable_op_determinism()
            tf_det = True
            note = "enabled"
        except Exception as exc:
            note = f"unavailable: {exc}"
    return {"seed": int(seed), "tf_op_determinism": tf_det, "note": note}


def compute_fold_fingerprint(cfg: dict, fmeta: dict, fold_seed: int) -> str:
    """Hash strategy, preprocessing, augmentation, model, training, validation, complete fold assignment & seed."""
    payload = {
        "strategy_id": cfg["strategy_id"],
        "preprocessing": cfg["preprocessing"],
        "augmentation": cfg["augmentation"],
        "model_architecture": cfg["model_architecture"],
        "training": cfg["training"],
        "validation": cfg["validation"],
        "reproducibility": cfg["reproducibility"],
        "fold_assignment": fmeta,
        "fold_seed": int(fold_seed),
        "outer_eval_model_policy": "inner_train_early_stopped_checkpoint_no_refit",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def parse_subject_id(base: str) -> int:
    m = SUBJ_RE.match(base.strip())
    if not m:
        raise ValueError(f"Invalid trial basename '{base}' (expected U##_R##)")
    sid = int(m.group(1))
    if sid <= 0:
        raise ValueError(f"Non-positive subject ID {sid} in '{base}'")
    return sid


def sanitize_stream(t_raw: np.ndarray, v_raw: np.ndarray):
    order = np.argsort(t_raw, kind="mergesort")
    ts, vs = t_raw[order], v_raw[order]
    uniq_t, inv, counts = np.unique(ts, return_inverse=True, return_counts=True)
    if len(uniq_t) == len(ts):
        return ts, vs, 0
    v_dedup = np.zeros((len(uniq_t), vs.shape[1]), dtype=np.float64)
    for col in range(vs.shape[1]):
        np.add.at(v_dedup[:, col], inv, vs[:, col])
        v_dedup[:, col] /= counts
    return uniq_t, v_dedup, int(len(ts) - len(uniq_t))


def segment_bursts(t: np.ndarray, gap_thresh: float = 0.030):
    dt = np.diff(t)
    breaks = np.where(dt > gap_thresh)[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(t)]))
    return list(zip(starts.tolist(), ends.tolist()))


def dejitter_burst_timestamps(t: np.ndarray, gap_thresh: float = 0.030, long_gap_thresh: float = 0.300, nominal_dt: float = 0.020):
    bursts = segment_bursts(t, gap_thresh=gap_thresh)
    t_adj = np.empty_like(t, dtype=np.float64)
    prev_end_t = None
    long_gaps_preserved = 0
    ts_reconstructed = 0

    for b_idx, (s, e) in enumerate(bursts):
        k = e - s
        t_end = float(t[e - 1])
        if b_idx == 0:
            if k == 1:
                t_adj[s] = t_end
            else:
                if len(bursts) > 1:
                    next_start = float(t[bursts[1][0]])
                    avail = max(next_start - float(t[s]), (k - 1) * 1e-3)
                    step = min(nominal_dt, avail / max(k, 1))
                else:
                    step = nominal_dt
                t_adj[s:e] = float(t[s]) + np.arange(k, dtype=np.float64) * step
                ts_reconstructed += k - 1
        else:
            inter_gap = t_end - prev_end_t
            if 0.0 < inter_gap <= long_gap_thresh:
                step = inter_gap / k
                t_adj[s:e] = prev_end_t + np.arange(1, k + 1, dtype=np.float64) * step
                ts_reconstructed += k - 1
            else:
                long_gaps_preserved += 1
                span = (k - 1) * nominal_dt
                start_here = max(prev_end_t + 1e-3, t_end - span)
                if k == 1:
                    t_adj[s] = t_end
                else:
                    t_adj[s:e] = np.linspace(start_here, t_end, k)
                    ts_reconstructed += k - 1
        prev_end_t = float(t_adj[e - 1])

    assert np.all(np.diff(t_adj) > 0), "Dejittered timestamps not strictly monotonic!"
    return t_adj, long_gaps_preserved, ts_reconstructed


def load_ts_lookup(ts_path: Path) -> dict:
    ts = pd.read_csv(ts_path)
    lut = {}
    for _, r in ts.iterrows():
        raw = str(r["filename"]).replace(".csv", "").strip().replace("\\", "/")
        act, base = raw.split("/", 1)
        base = "_".join(base.split("_")[:2])
        fs, fe = float(r["start_time"]), float(r["end_time"])
        assert math.isfinite(fs) and math.isfinite(fe) and fe > fs
        lut[(act.strip(), base.strip())] = (fs, fe)
    return lut


# ============================================================================
# 2. INDEPENDENT PREPROCESSING PIPELINES (A vs C2)
# ============================================================================
def build_dataset_for_config(cfg: dict):
    t_start = time.perf_counter()
    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / 1024**2

    ds_root = PROJECT_ROOT / cfg["dataset"]["dataset_root"]
    dir_50 = ds_root / "50Hz"
    ts_lut = load_ts_lookup(ds_root / "fall_timestamps.csv")

    p_cfg = cfg["preprocessing"]
    use_c2 = bool(p_cfg["burst_dejitter"])
    freq = float(p_cfg["target_freq_hz"])
    window = int(p_cfg["window_samples"])
    step = int(p_cfg["stride_samples"])
    ov_thr = float(p_cfg["overlap_label_threshold"])
    burst_gap = float(p_cfg.get("burst_gap_threshold_sec") or 0.030)
    long_gap = float(p_cfg.get("long_gap_threshold_sec") or 0.300)
    nom_dt = float(p_cfg.get("nominal_dt_sec") or 0.020)

    folders = sorted(p.name for p in dir_50.iterdir() if p.is_dir())
    raw_windows, labels, subjects, activities = [], [], [], []
    win_trial_ids, win_t0, win_t1, win_is_fall_folder = [], [], [], []
    trial_records = []

    stats = {
        "strategy_id": cfg["strategy_id"],
        "paired_recordings": 0,
        "skipped_recordings": 0,
        "observed_accel_samples": 0,
        "observed_gyro_samples": 0,
        "dedup_removed_accel": 0,
        "dedup_removed_gyro": 0,
        "reconstructed_timestamps_accel": 0,
        "reconstructed_timestamps_gyro": 0,
        "interpolated_grid_samples_total": 0,
        "long_gaps_gt_300ms_accel": 0,
        "long_gaps_gt_300ms_gyro": 0,
        "fall_peak_a_rel_errs": [],
        "fall_peak_g_rel_errs": [],
        "fall_peak_in_annotation": 0,
    }

    for folder in folders:
        is_fall = folder.upper().startswith("F")
        files = os.listdir(dir_50 / folder)
        a_bases = {f[:-len("_accel.csv")] for f in files if f.lower().endswith("_accel.csv") and not f.lower().endswith("_vertical_accel.csv")}
        g_bases = {f[:-len("_gyro.csv")] for f in files if f.lower().endswith("_gyro.csv")}
        assert a_bases == g_bases, f"Unpaired files in {folder}: {a_bases ^ g_bases}"

        for base in sorted(a_bases):
            subj = parse_subject_id(base)
            df_a = pd.read_csv(dir_50 / folder / f"{base}_accel.csv")
            df_g = pd.read_csv(dir_50 / folder / f"{base}_gyro.csv")
            ta_raw, va_raw = df_a["accel_time_list"].to_numpy(np.float64), df_a[ACCEL_COLS].to_numpy(np.float64)
            tg_raw, vg_raw = df_g["gyro_time_list"].to_numpy(np.float64), df_g[GYRO_COLS].to_numpy(np.float64)
            assert np.isfinite(ta_raw).all() and np.isfinite(va_raw).all() and np.isfinite(tg_raw).all() and np.isfinite(vg_raw).all()

            ta, va, da_rm = sanitize_stream(ta_raw, va_raw)
            tg, vg, dg_rm = sanitize_stream(tg_raw, vg_raw)
            stats["observed_accel_samples"] += len(ta)
            stats["observed_gyro_samples"] += len(tg)
            stats["dedup_removed_accel"] += da_rm
            stats["dedup_removed_gyro"] += dg_rm

            t0_raw, t1_raw = max(float(ta[0]), float(tg[0])), min(float(ta[-1]), float(tg[-1]))
            raw_pk_a = float(np.max(np.linalg.norm(va[(ta >= t0_raw) & (ta <= t1_raw)], axis=1)))
            raw_pk_g = float(np.max(np.linalg.norm(vg[(tg >= t0_raw) & (tg <= t1_raw)], axis=1)))

            if use_c2:
                ta_use, lg_a, rec_a = dejitter_burst_timestamps(ta, burst_gap, long_gap, nom_dt)
                tg_use, lg_g, rec_g = dejitter_burst_timestamps(tg, burst_gap, long_gap, nom_dt)
                stats["reconstructed_timestamps_accel"] += rec_a
                stats["reconstructed_timestamps_gyro"] += rec_g
                stats["long_gaps_gt_300ms_accel"] += lg_a
                stats["long_gaps_gt_300ms_gyro"] += lg_g
            else:
                ta_use, tg_use = ta, tg
                stats["long_gaps_gt_300ms_accel"] += int(np.sum(np.diff(ta) > long_gap))
                stats["long_gaps_gt_300ms_gyro"] += int(np.sum(np.diff(tg) > long_gap))

            t0, t1 = max(float(ta_use[0]), float(tg_use[0])), min(float(ta_use[-1]), float(tg_use[-1]))
            if t1 - t0 < window / freq:
                stats["skipped_recordings"] += 1
                continue
            grid = np.arange(t0, t1, 1.0 / freq)
            if len(grid) < window:
                stats["skipped_recordings"] += 1
                continue

            stats["paired_recordings"] += 1
            stats["interpolated_grid_samples_total"] += len(grid)

            sig = np.empty((len(grid), 8), dtype=np.float32)
            for c in range(3):
                sig[:, c] = np.interp(grid, ta_use, va[:, c]).astype(np.float32)
            for c in range(3):
                sig[:, 3 + c] = np.interp(grid, tg_use, vg[:, c]).astype(np.float32)
            sig[:, 6] = np.sqrt((sig[:, 0:3] ** 2).sum(axis=1))
            sig[:, 7] = np.sqrt((sig[:, 3:6] ** 2).sum(axis=1))

            fs, fe = ts_lut.get((folder, base), (None, None))
            if is_fall:
                assert fs is not None
                pk_a, pk_g = float(np.max(sig[:, 6])), float(np.max(sig[:, 7]))
                pk_t = float(grid[int(np.argmax(sig[:, 6]))])
                stats["fall_peak_a_rel_errs"].append((pk_a - raw_pk_a) / max(raw_pk_a, 1e-6))
                stats["fall_peak_g_rel_errs"].append((pk_g - raw_pk_g) / max(raw_pk_g, 1e-6))
                if fs <= pk_t <= fe:
                    stats["fall_peak_in_annotation"] += 1

            tid = f"{folder}/{base}"
            n_fw, n_aw = 0, 0
            for s_idx in range(0, len(grid) - window + 1, step):
                wt0, wt1 = float(grid[s_idx]), float(grid[s_idx + window - 1])
                if is_fall and fs is not None:
                    ov = max(0.0, min(wt1, fe) - max(wt0, fs))
                    lbl = int(ov / (wt1 - wt0) >= ov_thr)
                else:
                    lbl = 0
                raw_windows.append(sig[s_idx : s_idx + window])
                labels.append(lbl)
                subjects.append(subj)
                activities.append(folder)
                win_trial_ids.append(tid)
                win_t0.append(wt0)
                win_t1.append(wt1)
                win_is_fall_folder.append(is_fall)
                n_fw += lbl
                n_aw += (1 - lbl)

            trial_records.append({
                "trial_id": tid, "subject_id": subj, "activity": folder, "is_fall_folder": is_fall,
                "duration_sec": float(grid[-1] - grid[0]), "fall_start": np.nan if fs is None else fs,
                "fall_end": np.nan if fe is None else fe, "has_annotated_fall_event": bool(is_fall and fs is not None),
                "n_windows": n_fw + n_aw, "n_fall_windows": n_fw, "n_adl_windows": n_aw,
            })

    X = np.asarray(raw_windows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    groups = np.asarray(subjects, dtype=np.int32)
    assert X.ndim == 3 and X.shape[1:] == (window, 8) and np.isfinite(X).all() and np.all(groups > 0)

    fa = np.asarray(stats.pop("fall_peak_a_rel_errs")) * 100.0
    fg = np.asarray(stats.pop("fall_peak_g_rel_errs")) * 100.0
    stats.update({
        "total_windows": int(len(y)),
        "fall_windows": int(y.sum()),
        "adl_windows": int((y == 0).sum()),
        "fall_window_pct": round(100.0 * float(y.mean()), 2),
        "unique_subjects": int(len(np.unique(groups))),
        "per_subject_window_counts": {
            str(int(s)): {"total": int((groups == s).sum()), "falls": int((y[groups == s] == 1).sum()), "adls": int((y[groups == s] == 0).sum())}
            for s in sorted(np.unique(groups))
        },
        "fall_peak_a_mean_err_pct": round(float(np.mean(fa)), 2),
        "fall_peak_a_p5_err_pct": round(float(np.percentile(fa, 5)), 2),
        "fall_peak_a_drop_gt_20pct": int(np.sum(fa < -20.0)),
        "fall_peak_g_mean_err_pct": round(float(np.mean(fg)), 2),
        "fall_peak_g_p5_err_pct": round(float(np.percentile(fg, 5)), 2),
        "fall_peak_g_drop_gt_20pct": int(np.sum(fg < -20.0)),
        "processing_time_sec": round(time.perf_counter() - t_start, 2),
        "array_size_mb": round(X.nbytes / 1024**2, 2),
        "process_rss_before_mb": round(rss_before_mb, 1),
        "process_rss_after_mb": round(proc.memory_info().rss / 1024**2, 1),
    })

    return {
        "X": X, "y": y, "groups": groups, "acts": np.asarray(activities),
        "win_trial_ids": np.asarray(win_trial_ids), "win_t0": np.asarray(win_t0, dtype=np.float64),
        "win_t1": np.asarray(win_t1, dtype=np.float64), "win_is_fall_folder": np.asarray(win_is_fall_folder, dtype=bool),
        "trials_df": pd.DataFrame(trial_records), "stats": stats,
    }


def build_or_load_shared_folds(X, y, groups, seed: int = 42) -> dict:
    if SHARED_FOLDS_PATH.is_file():
        return json.loads(SHARED_FOLDS_PATH.read_text(encoding="utf-8"))
    outer_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds, seen_te = {}, []
    for fold_idx, (tr_idx, te_idx) in enumerate(outer_sgkf.split(X, y, groups=groups), start=1):
        tr_subjs = sorted(int(s) for s in np.unique(groups[tr_idx]))
        te_subjs = sorted(int(s) for s in np.unique(groups[te_idx]))
        assert set(tr_subjs).isdisjoint(set(te_subjs)) and len(np.unique(y[te_idx])) == 2
        seen_te.extend(te_subjs)
        inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 100 + fold_idx)
        chosen = None
        for r_tr, r_val in inner_sgkf.split(X[tr_idx], y[tr_idx], groups=groups[tr_idx]):
            if len(np.unique(y[tr_idx[r_tr]])) == 2 and len(np.unique(y[tr_idx[r_val]])) == 2:
                chosen = (tr_idx[r_tr], tr_idx[r_val])
                break
        assert chosen is not None
        in_tr_s = sorted(int(s) for s in np.unique(groups[chosen[0]]))
        in_val_s = sorted(int(s) for s in np.unique(groups[chosen[1]]))
        assert set(in_tr_s).isdisjoint(set(in_val_s)) and set(in_tr_s).isdisjoint(set(te_subjs)) and set(in_val_s).isdisjoint(set(te_subjs))
        assert set(in_tr_s) | set(in_val_s) == set(tr_subjs)
        u14_role = "outer_test" if 14 in te_subjs else ("inner_val" if 14 in in_val_s else "inner_train")
        folds[str(fold_idx)] = {"fold": fold_idx, "outer_test_subjects": te_subjs, "inner_val_subjects": in_val_s, "inner_train_subjects": in_tr_s, "u14_role": u14_role}
    assert sorted(seen_te) == sorted(int(s) for s in np.unique(groups))
    SHARED_FOLDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SHARED_FOLDS_PATH.write_text(json.dumps(folds, indent=2), encoding="utf-8")
    return folds


# ============================================================================
# 3. EXACT ORIGINAL AUGMENTATION & ORIGINAL CNN
# ============================================================================
def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q

def time_warp(w, rng, max_rate=0.15):
    rate = 1.0 + rng.uniform(-max_rate, max_rate)
    n = len(w)
    src = np.clip(np.arange(n) * rate, 0, n - 1)
    out = np.empty_like(w)
    for c in range(w.shape[1]):
        out[:, c] = np.interp(src, np.arange(n), w[:, c])
    return out

def augment_one(w, rng, aug_cfg):
    v = w.copy()
    if rng.random() < aug_cfg["time_warp_prob"]:
        v = time_warp(v, rng, aug_cfg["time_warp_max_rate"])
    R = random_rotation(rng)
    v[:, 0:3] = v[:, 0:3] @ R.T
    v[:, 3:6] = v[:, 3:6] @ R.T
    v[:, 0:3] *= 1.0 + rng.normal(0, aug_cfg["scale_err_std"])
    v[:, 3:6] *= 1.0 + rng.normal(0, aug_cfg["scale_err_std"])
    v[:, 0:3] += rng.uniform(-aug_cfg["acc_bias_range"], aug_cfg["acc_bias_range"], size=3)
    v[:, 0:3] += rng.normal(0, aug_cfg["acc_noise_sigma"], size=(len(v), 3))
    v[:, 3:6] += rng.normal(0, aug_cfg["gyr_noise_sigma"], size=(len(v), 3))
    q = aug_cfg["dataset_quant"]
    v[:, 0:3] += rng.uniform(-q / 2, q / 2, size=(len(v), 3))
    v[:, 6] = np.sqrt((v[:, 0:3] ** 2).sum(axis=1))
    v[:, 7] = np.sqrt((v[:, 3:6] ** 2).sum(axis=1))
    return v.astype(np.float32)

def augment_set_inplace_alloc(Xs, ys, aug_cfg, rng):
    n = len(Xs)
    n_copies = int(aug_cfg["n_aug_per_window"])
    out_X = np.empty((n * (1 + n_copies), Xs.shape[1], Xs.shape[2]), dtype=np.float32)
    out_y = np.empty(n * (1 + n_copies), dtype=np.int32)
    out_X[:n], out_y[:n] = Xs, ys
    for c_idx in range(n_copies):
        base = (c_idx + 1) * n
        for i in range(n):
            out_X[base + i] = augment_one(Xs[i], rng, aug_cfg)
        out_y[base : base + n] = ys
    return out_X, out_y

def build_original_cnn(lr: float = 1e-3):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(128, 8))
    x = layers.Conv1D(32, 7, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Conv1D(64, 5, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv1D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)

    m = models.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy", metrics=["accuracy"])
    assert m.count_params() == 29185
    return m


# ============================================================================
# 4. METRICS & SAFE RESOURCE MONITOR CALLBACK
# ============================================================================
def compute_binary_metrics(y_true, y_prob, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec = tp / max(tp + fn, 1)
    prec = tp / max(tp + fp, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
    f2 = (5.0 * prec * rec) / max(4.0 * prec + rec, 1e-12)
    roc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    pr = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else float("nan")
    return {"threshold": float(thr), "recall": float(rec), "precision": float(prec), "f1": float(f1), "f2": float(f2),
            "pr_auc": pr, "roc_auc": roc, "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}

def select_val_thresholds(y_val, p_val):
    df = pd.DataFrame([compute_binary_metrics(y_val, p_val, float(t)) for t in THRESHOLDS])
    df["dist_050"] = np.abs(df["threshold"] - 0.50)
    f1_thr = float(df.sort_values(["f1", "recall", "dist_050"], ascending=[False, False, True]).iloc[0]["threshold"])
    f2_thr = float(df.sort_values(["f2", "recall", "dist_050"], ascending=[False, False, True]).iloc[0]["threshold"])
    return {"val_f1_max": f1_thr, "val_f2_max": f2_thr, "historical_ref_0.45": 0.45}, df.drop(columns=["dist_050"])

def compute_fp_and_events(oof_df: pd.DataFrame, fold_trials_df: pd.DataFrame, pred_col: str) -> dict:
    neg = oof_df[oof_df["true_label"] == 0]
    pure_adl, fall_bnd = neg[~neg["is_fall_folder"]], neg[neg["is_fall_folder"]]
    fp_tot, fp_adl, fp_bnd = int(neg[pred_col].sum()), int(pure_adl[pred_col].sum()), int(fall_bnd[pred_col].sum())
    adl_dur_sec = float(fold_trials_df.loc[~fold_trials_df["is_fall_folder"], "duration_sec"].sum())
    adl_hr = adl_dur_sec / 3600.0 if adl_dur_sec > 0 else float("nan")
    ep_cnt = 0
    for _, grp in pure_adl.sort_values(["trial_id", "window_t0"]).groupby("trial_id"):
        pr = grp[pred_col].to_numpy(dtype=int)
        ep_cnt += int(np.sum((pr == 1) & (np.concatenate(([0], pr[:-1])) == 0)))
    fall_trials = fold_trials_df[fold_trials_df["has_annotated_fall_event"]]
    n_ev, n_det, lat_start = len(fall_trials), 0, []
    for _, tr in fall_trials.iterrows():
        tw = oof_df[oof_df["trial_id"] == tr["trial_id"]].sort_values("window_t0")
        det = tw[(tw["true_label"] == 1) & (tw[pred_col] == 1)]
        if len(det) > 0:
            n_det += 1
            lat_start.append(float(det.iloc[0]["window_t1"]) - float(tr["fall_start"]))
    return {
        "fp_total": fp_tot, "fp_pure_adl": fp_adl, "fp_fall_boundary": fp_bnd,
        "fp_fall_boundary_share_pct": round(100.0 * fp_bnd / max(fp_tot, 1), 2),
        "adl_duration_sec": round(adl_dur_sec, 2),
        "window_fa_per_hour_pure_adl": round(fp_adl / adl_hr, 2) if adl_hr > 0 else float("nan"),
        "episode_fa_per_hour_pure_adl": round(ep_cnt / adl_hr, 2) if adl_hr > 0 else float("nan"),
        "fall_events_total": int(n_ev), "fall_events_detected": int(n_det),
        "event_recall": float(n_det / max(n_ev, 1)),
        "latency_median_sec": round(float(np.median(lat_start)), 3) if lat_start else float("nan"),
        "latency_mean_sec": round(float(np.mean(lat_start)), 3) if lat_start else float("nan"),
    }


def make_resource_callback(label: str):
    from tensorflow.keras import callbacks

    class ResourceMonitorCallback(callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.proc = psutil.Process(os.getpid())
            self.peak_rss_mb = 0.0
            self.min_free_ram_gb = 999.0
            self.sys_cpu_pcts = []
            self.epoch_secs = []
            self.t_ep = None
            self.aborted_low_ram = False
            psutil.cpu_percent(interval=None)  # prime counter

        def on_epoch_begin(self, epoch, logs=None):
            self.t_ep = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            dt = time.perf_counter() - self.t_ep
            self.epoch_secs.append(dt)
            rss = self.proc.memory_info().rss / 1024**2
            vm = psutil.virtual_memory()
            free_gb = vm.available / 1024**3
            cpu_pct = psutil.cpu_percent(interval=None)
            self.peak_rss_mb = max(self.peak_rss_mb, rss)
            self.min_free_ram_gb = min(self.min_free_ram_gb, free_gb)
            self.sys_cpu_pcts.append(cpu_pct)
            vl = float((logs or {}).get("val_loss", float("nan")))
            tl = float((logs or {}).get("loss", float("nan")))
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"  [{label}] ep {epoch+1:2d} ({dt:4.1f}s) | loss={tl:.4f} val_loss={vl:.4f} | "
                    f"RSS={rss:.0f}MB | SysFreeRAM={free_gb:.2f}GB | SysCPU={cpu_pct:.1f}%",
                    flush=True,
                )
            if free_gb < MIN_SAFE_FREE_RAM_GB and vm.percent > 98.0:
                self.aborted_low_ram = True
                self.model.stop_training = True
                print(f"  [SAFETY ABORT] Low free RAM ({free_gb:.2f} GB, {vm.percent:.1f}% used) — stopping cleanly to prevent system hang!", flush=True)

    return ResourceMonitorCallback()


# ============================================================================
# 5. PREFLIGHT, RUN FOLDS, AGGREGATE & ZIP PACKAGING
# ============================================================================
def run_preflight(intra_threads: int, inter_threads: int):
    cpu_cfg = configure_safe_local_cpu(intra_threads=intra_threads, inter_threads=inter_threads, below_normal=True)
    import tensorflow as tf

    vm = psutil.virtual_memory()
    cpu_now = psutil.cpu_percent(interval=0.5)
    disk_d = psutil.disk_usage("D:\\")
    dir_50 = PROJECT_ROOT / "data" / "weda-dataset" / "dataset" / "50Hz"
    ts_csv = PROJECT_ROOT / "data" / "weda-dataset" / "dataset" / "fall_timestamps.csv"
    folds_ok = SHARED_FOLDS_PATH.is_file()
    folds = json.loads(SHARED_FOLDS_PATH.read_text(encoding="utf-8")) if folds_ok else {}

    print("=== Phase 2B Local Resource Preflight ===")
    print(f"  Python / TF         : {sys.version.split()[0]} / TensorFlow {tf.__version__}")
    print(f"  CPU Cores           : {psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical (current load: {cpu_now:.1f}%)")
    print(f"  Safe CPU Config     : intra={cpu_cfg['intra_op_threads']}, inter={cpu_cfg['inter_op_threads']}, priority={cpu_cfg['process_priority']}")
    print(f"  System RAM          : {vm.available/1024**3:.2f} GB free / {vm.total/1024**3:.2f} GB total ({vm.percent:.1f}% used)")
    print(f"  D: Disk Free        : {disk_d.free/1024**3:.2f} GB free")
    print(f"  Dataset 50Hz / TS   : {dir_50.is_dir()} / {ts_csv.is_file()}")
    print(f"  Frozen Shared Folds : {folds_ok} (Fold 4 U14 role = {folds.get('4', {}).get('u14_role', 'N/A')})")
    if vm.available / 1024**3 < 0.50:
        print("  [WARN] Free RAM is below 0.50 GB; close heavy background apps if possible before multi-fold runs.")
    else:
        print("  [OK] Memory headroom sufficient for single-fold sequential CPU training (~250-450 MB RSS).")


def run_strategy_folds(cfg_path: Path, fold_list: list[int], resume: bool, intra_threads: int, inter_threads: int):
    cpu_cfg = configure_safe_local_cpu(intra_threads=intra_threads, inter_threads=inter_threads, below_normal=True)
    import tensorflow as tf
    from tensorflow.keras import callbacks

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    sid = cfg["strategy_id"]
    out_dir = PROJECT_ROOT / cfg["output_dir"]
    ckpt_dir = out_dir / "checkpoints"
    cache_dir = out_dir / "completed_folds"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    proc = psutil.Process(os.getpid())
    vm0 = psutil.virtual_memory()
    print(
        f"\n=== Running {sid} | folds={fold_list} | intra={cpu_cfg['intra_op_threads']} inter={cpu_cfg['inter_op_threads']} "
        f"| prio={cpu_cfg['process_priority']} | Free RAM={vm0.available/1024**3:.2f} GB ===",
        flush=True,
    )

    bundle = build_dataset_for_config(cfg)
    prep_sec = bundle["stats"]["processing_time_sec"]
    print(f"  Preprocessed {sid} in {prep_sec:.2f}s (X shape={bundle['X'].shape}, {bundle['stats']['array_size_mb']:.1f} MB)", flush=True)

    X, y, groups = bundle["X"], bundle["y"], bundle["groups"]
    shared_folds = build_or_load_shared_folds(X, y, groups, seed=int(cfg["reproducibility"]["seed"]))
    seed = int(cfg["reproducibility"]["seed"])
    clip_val = float(cfg["preprocessing"]["clip_std"])
    aug_cfg, tr_cfg = cfg["augmentation"], cfg["training"]

    for fold_idx in fold_list:
        fmeta = shared_folds[str(fold_idx)]
        fold_seed = seed + fold_idx * 100
        fold_fp = compute_fold_fingerprint(cfg, fmeta, fold_seed)

        cache_json = cache_dir / f"fold_{fold_idx}_complete.json"
        cache_oof = cache_dir / f"fold_{fold_idx}_oof.csv"
        if resume and cache_json.is_file() and cache_oof.is_file():
            prev = json.loads(cache_json.read_text(encoding="utf-8"))
            if (
                prev.get("fold_fingerprint") == fold_fp
                and prev.get("outer_test_subjects") == fmeta["outer_test_subjects"]
                and prev.get("inner_val_subjects") == fmeta["inner_val_subjects"]
                and prev.get("inner_train_subjects") == fmeta["inner_train_subjects"]
            ):
                m1 = prev["outer_test_metrics"]["val_f1_max"]
                print(f"[{sid} Fold {fold_idx}] RESUMED (fp={fold_fp[:12]}) | Rec={m1['recall']:.4f} Prec={m1['precision']:.4f} F1={m1['f1']:.4f} PR-AUC={m1['pr_auc']:.4f}", flush=True)
                continue

        t0_fold = time.perf_counter()
        det_info = set_all_seeds(fold_seed, enable_tf_det=bool(cfg["reproducibility"]["tf_op_determinism"]))

        in_tr_mask = np.isin(groups, fmeta["inner_train_subjects"])
        in_val_mask = np.isin(groups, fmeta["inner_val_subjects"])
        out_te_mask = np.isin(groups, fmeta["outer_test_subjects"])
        assert not np.any(in_tr_mask & in_val_mask) and not np.any(in_tr_mask & out_te_mask) and not np.any(in_val_mask & out_te_mask)
        assert int(in_tr_mask.sum() + in_val_mask.sum() + out_te_mask.sum()) == len(y)

        X_tr_aug, y_tr_aug = augment_set_inplace_alloc(X[in_tr_mask], y[in_tr_mask], aug_cfg, np.random.default_rng(seed + fold_idx))
        X_val, y_val = X[in_val_mask].copy(), y[in_val_mask]
        X_te, y_te = X[out_te_mask].copy(), y[out_te_mask]

        mu = X_tr_aug.mean(axis=(0, 1)).astype(np.float32)
        sd = X_tr_aug.std(axis=(0, 1)).astype(np.float32)
        sd = np.where(sd == 0.0, 1e-6, sd).astype(np.float32)

        X_tr_aug -= mu; X_tr_aug /= sd; clip_tr = float(np.mean(np.abs(X_tr_aug) > clip_val)); np.clip(X_tr_aug, -clip_val, clip_val, out=X_tr_aug)
        X_val -= mu; X_val /= sd; clip_val_f = float(np.mean(np.abs(X_val) > clip_val)); np.clip(X_val, -clip_val, clip_val, out=X_val)
        X_te -= mu; X_te /= sd; clip_te_f = float(np.mean(np.abs(X_te) > clip_val)); np.clip(X_te, -clip_val, clip_val, out=X_te)

        n_pos, n_neg = max(int(y_tr_aug.sum()), 1), max(int((y_tr_aug == 0).sum()), 1)
        cw = {0: len(y_tr_aug) / (2.0 * n_neg), 1: len(y_tr_aug) / (2.0 * n_pos)}

        tf.keras.backend.clear_session()
        set_all_seeds(fold_seed, enable_tf_det=bool(cfg["reproducibility"]["tf_op_determinism"]))
        model = build_original_cnn(lr=float(tr_cfg["learning_rate"]))
        ckpt_path = ckpt_dir / f"fold_{fold_idx}_best.weights.h5"
        res_cb = make_resource_callback(f"{sid}-F{fold_idx}")

        t_train0 = time.perf_counter()
        hist = model.fit(
            X_tr_aug, y_tr_aug, epochs=int(tr_cfg["max_epochs"]), batch_size=int(tr_cfg["batch_size"]),
            validation_data=(X_val, y_val), class_weight=cw,
            callbacks=[
                callbacks.EarlyStopping(monitor="val_loss", patience=int(tr_cfg["early_stopping_patience"]), restore_best_weights=True),
                callbacks.ModelCheckpoint(filepath=str(ckpt_path), monitor="val_loss", save_best_only=True, save_weights_only=True),
                res_cb,
            ],
            verbose=0,
        )
        train_sec = round(time.perf_counter() - t_train0, 2)
        del X_tr_aug, y_tr_aug
        gc.collect()

        if res_cb.aborted_low_ram:
            raise MemoryError(f"Aborted {sid} Fold {fold_idx} cleanly due to critically low system RAM (< {MIN_SAFE_FREE_RAM_GB} GB).")

        val_losses = [float(v) for v in hist.history["val_loss"]]
        best_epoch = int(np.argmin(val_losses) + 1)
        best_val_loss = float(np.min(val_losses))

        val_prob = model.predict(X_val, batch_size=256, verbose=0).ravel().astype(np.float64)
        sel_thrs, val_sweep_df = select_val_thresholds(y_val, val_prob)

        t_inf0 = time.perf_counter()
        te_prob = model.predict(X_te, batch_size=256, verbose=0).ravel().astype(np.float64)
        inf_b256 = round(1000.0 * (time.perf_counter() - t_inf0) / max(len(X_te), 1), 4)
        _ = model(X_te[:1], training=False)
        t_s1 = time.perf_counter()
        for i in range(min(50, len(X_te))):
            _ = model(X_te[i : i + 1], training=False)
        inf_b1 = round(1000.0 * (time.perf_counter() - t_s1) / min(50, len(X_te)), 3)

        out_te_indices = np.where(out_te_mask)[0]
        oof_df = pd.DataFrame({
            "window_index": out_te_indices.astype(int), "outer_fold": fold_idx, "subject_id": groups[out_te_indices].astype(int),
            "trial_id": bundle["win_trial_ids"][out_te_indices], "activity": bundle["acts"][out_te_indices],
            "is_fall_folder": bundle["win_is_fall_folder"][out_te_indices], "window_t0": bundle["win_t0"][out_te_indices],
            "window_t1": bundle["win_t1"][out_te_indices], "true_label": y_te.astype(int), "predicted_probability": te_prob,
            "selected_threshold": sel_thrs["val_f1_max"], "predicted_class": (te_prob >= sel_thrs["val_f1_max"]).astype(int),
            "val_f2_threshold": sel_thrs["val_f2_max"], "predicted_class_f2": (te_prob >= sel_thrs["val_f2_max"]).astype(int),
            "predicted_class_ref_045": (te_prob >= 0.45).astype(int),
        })

        fold_trials_te = bundle["trials_df"][bundle["trials_df"]["subject_id"].isin(fmeta["outer_test_subjects"])].copy()
        col_map = {"val_f1_max": "predicted_class", "val_f2_max": "predicted_class_f2", "historical_ref_0.45": "predicted_class_ref_045"}
        outer_metrics, inner_metrics, fp_events = {}, {}, {}
        for crit, thr_v in sel_thrs.items():
            inner_metrics[crit] = compute_binary_metrics(y_val, val_prob, thr_v)
            outer_metrics[crit] = compute_binary_metrics(y_te, te_prob, thr_v)
            fp_events[crit] = compute_fp_and_events(oof_df, fold_trials_te, col_map[crit])

        u14_eval = None
        if fmeta["u14_role"] == "outer_test":
            u14_oof = oof_df[oof_df["subject_id"] == 14]
            u14_trials = fold_trials_te[fold_trials_te["subject_id"] == 14]
            u14_eval = {
                crit: {**compute_binary_metrics(u14_oof["true_label"].to_numpy(), u14_oof["predicted_probability"].to_numpy(), thr_v),
                       **compute_fp_and_events(u14_oof, u14_trials, col_map[crit])}
                for crit, thr_v in sel_thrs.items()
            }

        total_sec = round(time.perf_counter() - t0_fold, 2)
        meta = {
            "strategy_id": sid,
            "fold_fingerprint": fold_fp,
            "fold": fold_idx,
            "fold_seed": fold_seed,
            "outer_eval_model_policy": "inner_train_early_stopped_checkpoint_no_refit",
            "cpu_config": cpu_cfg,
            "determinism": det_info,
            "outer_test_subjects": fmeta["outer_test_subjects"],
            "inner_val_subjects": fmeta["inner_val_subjects"],
            "inner_train_subjects": fmeta["inner_train_subjects"],
            "u14_role": fmeta["u14_role"],
            "preprocessing_time_sec": prep_sec,
            "best_epoch": best_epoch,
            "epochs_run": len(val_losses),
            "best_inner_val_loss": best_val_loss,
            "train_time_sec": train_sec,
            "sec_per_epoch_mean": round(float(np.mean(res_cb.epoch_secs)), 2) if res_cb.epoch_secs else None,
            "total_fold_time_sec": total_sec,
            "peak_rss_mb": round(res_cb.peak_rss_mb, 1),
            "min_system_free_ram_gb": round(res_cb.min_free_ram_gb, 2),
            "sys_cpu_pct_mean": round(float(np.mean(res_cb.sys_cpu_pcts)), 1) if res_cb.sys_cpu_pcts else None,
            "sys_cpu_pct_max": round(float(np.max(res_cb.sys_cpu_pcts)), 1) if res_cb.sys_cpu_pcts else None,
            "model_params": 29185,
            "model_float32_kb": 114.0,
            "weights_h5_kb": round(ckpt_path.stat().st_size / 1024.0, 2) if ckpt_path.is_file() else None,
            "inference_ms_per_window_batch256": inf_b256,
            "inference_ms_per_window_batch1": inf_b1,
            "normalization": {"mean": [float(v) for v in mu], "std": [float(v) for v in sd], "clip": clip_val,
                              "clip_frac_tr": clip_tr, "clip_frac_val": clip_val_f, "clip_frac_te": clip_te_f},
            "selected_thresholds": sel_thrs,
            "inner_val_metrics": inner_metrics,
            "outer_test_metrics": outer_metrics,
            "outer_test_fp_events": fp_events,
            "u14_outer_test_eval": u14_eval,
        }

        oof_tmp = cache_dir / f"fold_{fold_idx}_oof.csv.tmp"
        thr_tmp = cache_dir / f"fold_{fold_idx}_val_thresholds.csv.tmp"
        meta_tmp = cache_dir / f"fold_{fold_idx}_complete.json.tmp"
        oof_df.to_csv(oof_tmp, index=False)
        val_sweep_df.to_csv(thr_tmp, index=False)
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(oof_tmp, cache_oof)
        os.replace(thr_tmp, cache_dir / f"fold_{fold_idx}_val_thresholds.csv")
        os.replace(meta_tmp, cache_json)

        m1, m2, ev1 = outer_metrics["val_f1_max"], outer_metrics["val_f2_max"], fp_events["val_f1_max"]
        print(
            f"[{sid} Fold {fold_idx}] DONE {total_sec:5.1f}s (train={train_sec:5.1f}s, {meta['sec_per_epoch_mean']}s/ep, "
            f"ep={best_epoch:2d}/{len(val_losses):2d}, peakRSS={meta['peak_rss_mb']:.0f}MB, minFreeRAM={meta['min_system_free_ram_gb']:.2f}GB, "
            f"sysCPU={meta['sys_cpu_pct_mean']}%) | fp={fold_fp[:12]} | "
            f"F1-thr={m1['threshold']:.2f}: Rec={m1['recall']:.4f} Prec={m1['precision']:.4f} F1={m1['f1']:.4f} F2={m1['f2']:.4f} "
            f"PR-AUC={m1['pr_auc']:.4f} ROC-AUC={m1['roc_auc']:.4f} EvRec={ev1['event_recall']:.3f} | "
            f"F2-thr={m2['threshold']:.2f}: Rec={m2['recall']:.4f} Prec={m2['precision']:.4f}",
            flush=True,
        )

        del model, X_val, X_te
        tf.keras.backend.clear_session()
        gc.collect()

    del bundle, X, y, groups
    gc.collect()


def run_aggregate():
    fold_rows, agg_rows, u14_summary = [], [], {}

    for sid in ["strategy_a", "strategy_c2"]:
        cache_dir = EXP_ROOT / sid / "completed_folds"
        metas = []
        for f in range(1, 6):
            p = cache_dir / f"fold_{f}_complete.json"
            if not p.is_file():
                raise FileNotFoundError(f"Missing completed fold {f} for {sid}: {p}")
            metas.append(json.loads(p.read_text(encoding="utf-8")))

        oof_all = pd.concat([pd.read_csv(cache_dir / f"fold_{f}_oof.csv") for f in range(1, 6)], ignore_index=True)
        assert len(oof_all) == 15772 and oof_all["window_index"].nunique() == 15772
        oof_all.sort_values("window_index").to_csv(EXP_ROOT / sid / "oof_predictions.csv", index=False)

        for crit in ["val_f1_max", "val_f2_max", "historical_ref_0.45"]:
            c_rows = []
            for m in metas:
                om, vm, fe = m["outer_test_metrics"][crit], m["inner_val_metrics"][crit], m["outer_test_fp_events"][crit]
                row = {
                    "strategy": sid, "criterion": crit, "fold": m["fold"], "u14_role": m["u14_role"],
                    "fold_fingerprint": m.get("fold_fingerprint", ""),
                    "selected_threshold": om["threshold"], "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                    "train_time_sec": m["train_time_sec"], "inference_ms_batch1": m["inference_ms_per_window_batch1"],
                    "inference_ms_batch256": m["inference_ms_per_window_batch256"], "peak_rss_mb": m["peak_rss_mb"],
                    "sys_cpu_pct_mean": m.get("sys_cpu_pct_mean"), "min_free_ram_gb": m.get("min_system_free_ram_gb"),
                    "val_recall": vm["recall"], "val_precision": vm["precision"], "val_f1": vm["f1"], "val_f2": vm["f2"],
                    "recall": om["recall"], "precision": om["precision"], "f1": om["f1"], "f2": om["f2"],
                    "pr_auc": om["pr_auc"], "roc_auc": om["roc_auc"],
                    "tp": om["tp"], "tn": om["tn"], "fp": om["fp"], "fn": om["fn"],
                    "fp_pure_adl": fe["fp_pure_adl"], "fp_fall_boundary": fe["fp_fall_boundary"],
                    "fp_fall_boundary_share_pct": fe["fp_fall_boundary_share_pct"],
                    "window_fa_per_hour_pure_adl": fe["window_fa_per_hour_pure_adl"],
                    "episode_fa_per_hour_pure_adl": fe["episode_fa_per_hour_pure_adl"],
                    "fall_events_total": fe["fall_events_total"], "fall_events_detected": fe["fall_events_detected"],
                    "event_recall": fe["event_recall"], "latency_median_sec": fe["latency_median_sec"],
                }
                fold_rows.append(row); c_rows.append(row)

            df_c = pd.DataFrame(c_rows)
            agg_rows.append({
                "strategy": sid, "criterion": crit,
                "thresholds": str([round(v, 2) for v in df_c["selected_threshold"].tolist()]),
                "recall_mean": round(float(df_c["recall"].mean()), 4), "recall_std": round(float(df_c["recall"].std(ddof=1)), 4),
                "precision_mean": round(float(df_c["precision"].mean()), 4), "precision_std": round(float(df_c["precision"].std(ddof=1)), 4),
                "f1_mean": round(float(df_c["f1"].mean()), 4), "f1_std": round(float(df_c["f1"].std(ddof=1)), 4),
                "f2_mean": round(float(df_c["f2"].mean()), 4), "f2_std": round(float(df_c["f2"].std(ddof=1)), 4),
                "pr_auc_mean": round(float(df_c["pr_auc"].mean()), 4), "pr_auc_std": round(float(df_c["pr_auc"].std(ddof=1)), 4),
                "roc_auc_mean": round(float(df_c["roc_auc"].mean()), 4), "roc_auc_std": round(float(df_c["roc_auc"].std(ddof=1)), 4),
                "tp_total": int(df_c["tp"].sum()), "tn_total": int(df_c["tn"].sum()),
                "fp_total": int(df_c["fp"].sum()), "fn_total": int(df_c["fn"].sum()),
                "fp_pure_adl_total": int(df_c["fp_pure_adl"].sum()), "fp_fall_boundary_total": int(df_c["fp_fall_boundary"].sum()),
                "fp_fall_boundary_share_pct": round(100.0 * float(df_c["fp_fall_boundary"].sum()) / max(float(df_c["fp"].sum()), 1.0), 2),
                "window_fa_per_hour_mean": round(float(df_c["window_fa_per_hour_pure_adl"].mean()), 2),
                "episode_fa_per_hour_mean": round(float(df_c["episode_fa_per_hour_pure_adl"].mean()), 2),
                "event_recall_mean": round(float(df_c["event_recall"].mean()), 4), "event_recall_std": round(float(df_c["event_recall"].std(ddof=1)), 4),
                "latency_median_sec_mean": round(float(df_c["latency_median_sec"].mean()), 3),
                "train_time_total_sec": round(float(df_c["train_time_sec"].sum()), 1),
                "inference_ms_batch1_mean": round(float(df_c["inference_ms_batch1"].mean()), 3),
                "model_params": 29185, "model_float32_kb": 114.0,
            })

        for m in metas:
            if m["u14_role"] == "outer_test":
                u14_summary[sid] = {"fold": m["fold"], "selected_thresholds": m["selected_thresholds"], "u14_eval": m["u14_outer_test_eval"]}

    pd.DataFrame(fold_rows).to_csv(REPORT_DIR / "phase2b_fold_metrics.csv", index=False)
    pd.DataFrame(agg_rows).to_csv(REPORT_DIR / "phase2b_aggregate_metrics.csv", index=False)
    (REPORT_DIR / "phase2b_u14_analysis.json").write_text(json.dumps(u14_summary, indent=2), encoding="utf-8")

    # Package single Kaggle-compatible ZIP archive
    with zipfile.ZipFile(LOCAL_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in [
            "configs/strategy_a.json",
            "configs/strategy_c2.json",
            "reports/phase2b_preprocessing_comparison.json",
            "reports/phase2b_fold_metrics.csv",
            "reports/phase2b_aggregate_metrics.csv",
            "reports/phase2b_u14_analysis.json",
            "reports/phase2b_c2_class_sampling_audit.md",
            "reports/phase2b_strategy_a_vs_c2.md",
        ]:
            p = PROJECT_ROOT / rel
            if p.is_file():
                zf.write(p, arcname=rel)
        for p in sorted(EXP_ROOT.rglob("*")):
            if p.is_file() and p.resolve() != LOCAL_ZIP_PATH.resolve():
                zf.write(p, arcname=p.relative_to(PROJECT_ROOT).as_posix())

    print(f"Aggregated metrics & created ZIP: {LOCAL_ZIP_PATH} ({LOCAL_ZIP_PATH.stat().st_size / 1024:.1f} KB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preflight", "compare-prep", "run", "aggregate"], required=True)
    parser.add_argument("--strategy", choices=["strategy_a", "strategy_c2"], default="strategy_a")
    parser.add_argument("--folds", type=str, default="1,2,3,4,5")
    parser.add_argument("--intra-threads", type=int, default=6)
    parser.add_argument("--inter-threads", type=int, default=1)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.mode == "preflight":
        run_preflight(args.intra_threads, args.inter_threads)
    elif args.mode == "compare-prep":
        # Reuse lightweight compare-prep
        cfg_a = json.loads((CONFIG_DIR / "strategy_a.json").read_text(encoding="utf-8"))
        cfg_c2 = json.loads((CONFIG_DIR / "strategy_c2.json").read_text(encoding="utf-8"))
        b_a = build_dataset_for_config(cfg_a)
        folds = build_or_load_shared_folds(b_a["X"], b_a["y"], b_a["groups"], seed=42)
        sa = b_a["stats"]; del b_a; gc.collect()
        b_c2 = build_dataset_for_config(cfg_c2)
        sc = b_c2["stats"]; del b_c2; gc.collect()
        (REPORT_DIR / "phase2b_preprocessing_comparison.json").write_text(
            json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), "strategy_a": sa, "strategy_c2": sc, "shared_subject_folds": folds}, indent=2),
            encoding="utf-8",
        )
        print("Saved phase2b_preprocessing_comparison.json")
    elif args.mode == "run":
        fold_list = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
        run_strategy_folds(CONFIG_DIR / f"{args.strategy}.json", fold_list, resume=not args.no_resume, intra_threads=args.intra_threads, inter_threads=args.inter_threads)
    elif args.mode == "aggregate":
        run_aggregate()


if __name__ == "__main__":
    main()
